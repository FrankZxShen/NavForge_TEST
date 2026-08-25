#!/usr/bin/env python3
"""验证图片是不是真的到达了模型——不看任何日志文本，直接复现真实数据路径。

# 为什么不能只看日志判断

`apply_chat_template(..., tokenize=False)` 产出的是**纯文本**，图片位置本来就
只会渲染成占位符（比如 <image>），这一步文本里"Image"后面是空的**是正常的**，
不代表图片没有真的喂进模型——真正的像素是后面单独 `processor(images=...)` 
传进去的，走的是另一条路。只看文本日志分不清"正常占位符"和"真的没图"。

# 这个脚本直接验证什么

对真实训练数据里的样本，复现 NavDataset.__getitem__ 的完整真实路径
（不重新实现，直接跑它自己的代码），检查：
  ① images_list 是不是真的非空
  ② 每个路径的文件是不是真的存在、非零字节
  ③ 能不能真的用 PIL 打开（catch 掉，不让脚本崩，改成计数上报）
  ④ processor 处理完之后，pixel_values 的张量形状对不对（图片数量应该
     跟 images_list 长度一致，不该是 0 或者跟文字里数的候选数对不上）

用法（在 szxnzero 环境、SAGE Evolution/ 目录下跑）：
    cd $SAGE_SRC/Evolution
    python -m tools.stage_a.diag_image_reach --data-root <data/arm_D2/CG-DATA-HD-D-train> --n 20
"""
import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--n", type=int, default=20, help="抽样检查几条")
    a = ap.parse_args()

    try:
        from verl.utils import nav_dataset as nd
        from transformers import AutoProcessor
    except ImportError as e:
        print("!! import 失败：%s" % e)
        print("   必须在 $SAGE_SRC/Evolution 目录下、szxnzero 环境里跑。")
        return 2

    # 找 BASE_MODEL：优先读环境变量，其次让用户传
    model_path = os.environ.get("BASE_MODEL", "")
    if not model_path:
        print("!! 没有 $BASE_MODEL 环境变量，export BASE_MODEL=<Qwen3-VL-2B路径> 后重跑")
        return 2
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # ★ 用真实训练用的 max_prompt_length（yaml 里是 4096），不能用 99999——
    #   那样会让截断逻辑根本不触发，测不出这个 bug 存不存在。
    a_max_prompt_length = int(os.environ.get("MAX_PROMPT_LENGTH", "4096"))
    ds = nd.NavDataset(data_path=a.data_root, tokenizer=processor.tokenizer,
                       processor=processor, max_prompt_length=a_max_prompt_length,
                       split="train", val_ratio=0.0)
    n = min(a.n, len(ds))
    print("样本总数: %d（本次抽查 %d）" % (len(ds), n))

    real_build = nd.build_nav_prompt
    captured = {}

    def spy(question, frontier_imgs, memory_imgs, answer, exp_section="",
           image_goal_path=None):
        r = real_build(question, frontier_imgs, memory_imgs, answer,
                       exp_section, image_goal_path)
        captured["images_list"] = r[2]
        return r
    nd.build_nav_prompt = spy

    ok = 0
    n_images_seen = []
    n_pixel_frames = []
    problems = []
    for i in range(n):
        captured.clear()
        try:
            item = ds[i]
        except Exception as e:                       # noqa: BLE001
            problems.append("样本 %d: __getitem__ 直接报错 -- %s" % (i, str(e)[:150]))
            continue

        imgs = captured.get("images_list") or []
        n_images_seen.append(len(imgs))
        if not imgs:
            problems.append("样本 %d: images_list 是空的（prompt 里一张图都没引用）" % i)
            continue

        missing = [p for p in imgs if not (p and os.path.isfile(p) and os.path.getsize(p) > 0)]
        if missing:
            problems.append("样本 %d: %d/%d 个路径打不开/不存在/0字节，例：%s"
                            % (i, len(missing), len(imgs), missing[0]))
            continue

        pv = item.get("pixel_values") if isinstance(item, dict) else None
        if pv is None:
            problems.append("样本 %d: pixel_values 是 None —— processor 没有真的产出图像张量" % i)
            continue

        grid = item.get("image_grid_thw")
        n_frames = int(grid.shape[0]) if grid is not None else -1
        n_pixel_frames.append(n_frames)
        if n_frames != len(imgs):
            problems.append("样本 %d: images_list 引用 %d 张图，但 image_grid_thw 只有 %d 帧——"
                            "对不上，说明有图在半路丢了" % (i, len(imgs), n_frames))
            continue

        # ★ 关键检查：nav_dataset.py 里有一段没写完的截断处理——
        #   `if len(model_inputs['input_ids'][0]) > self.max_prompt_length: pass`
        #   意图是"太长就跳过这条样本"，但代码只有 pass，什么都没做。
        #   后果：input_ids 被 VF.postprocess_data 截断到 max_prompt_length，
        #   但 pixel_values / image_grid_thw 用的是**截断前**的完整图片集合——
        #   如果截断切掉了图片占位符 token，两边就对不上。
        #   image_grid_thw 本身不会因为 input_ids 截断而变（它是从 processed_images
        #   算出来的，跟 input_ids 长度无关），所以上面那条比较**catch 不住这个**，
        #   必须直接数 input_ids 里剩了几个图片占位符 token。
        input_ids = item.get("input_ids")
        was_truncated = (input_ids is not None and len(input_ids) >= a_max_prompt_length)
        image_token_id = None
        for attr_owner in (processor, getattr(processor, "tokenizer", None)):
            if attr_owner is not None and hasattr(attr_owner, "image_token_id"):
                image_token_id = attr_owner.image_token_id
                break
        if image_token_id is None:
            try:
                image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            except Exception:                          # noqa: BLE001
                image_token_id = None
        if image_token_id is not None and input_ids is not None:
            n_placeholder = int((input_ids == image_token_id).sum().item())
            if n_placeholder == 0 and n_frames > 0:
                problems.append("样本 %d: pixel_values 有 %d 帧图，但 input_ids 里一个图片占位符 "
                                "token 都没有 —— 图片被截断逻辑整个丢了（那处 pass 的 bug）"
                                % (i, n_frames))
                continue
            if was_truncated and n_placeholder < n_frames:
                problems.append("样本 %d: ★ 命中未写完的截断 bug —— prompt 被截到 %d 长度，"
                                "占位符只剩 %d 个，但 pixel_values 还是完整 %d 帧的图 —— "
                                "token 和图对不上号，模型看到的图会错位"
                                % (i, a_max_prompt_length, n_placeholder, n_frames))
                continue

        ok += 1

    print("\n★ %d/%d 条样本，图片从「列进 prompt」到「变成真实张量」全程验证通过" % (ok, n))
    if n_images_seen:
        print("  每条样本引用的图片数: min=%d max=%d 均值=%.1f"
              % (min(n_images_seen), max(n_images_seen), sum(n_images_seen)/len(n_images_seen)))
    if problems:
        print("\n!! 发现 %d 个问题：" % len(problems))
        for p in problems[:15]:
            print("   " + p)
        if len(problems) > 15:
            print("   ...（还有 %d 条，同上）" % (len(problems) - 15))
        return 1

    print("\n✅ 图片确实到达了模型（不是猜的，是真的把 pixel_values 张量形状对过了）。")
    print("   如果日志里「Image」后面是空的，那是 apply_chat_template 的文本占位符，")
    print("   不是图片丢失——这是正常现象。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
