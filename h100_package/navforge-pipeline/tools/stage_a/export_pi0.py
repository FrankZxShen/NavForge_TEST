#!/usr/bin/env python3
"""r1b 难度筛 · 用 π_0 以 GRPO 相同的采样参数(n=4, temperature=1.0)过训练集。

使用补丁 0004 的 build_nav_prompt 构造与训练/评测逐字一致的 prompt，
对每个训练样本生成 n 条 rollout，产出 prefilter_difficulty 的输入。

usage:
  python export_pi0.py --model <base_model> --data <CG-DATA-train-dir> \
      --out pi0_on_<ARM>.jsonl --n 4 --sage-root <SAGE> [--limit N]
"""
import argparse, json, os, random, sys, time

import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor


def load_nav_fns(sage_root):
    """Import build_nav_prompt / resolve_object_crops from the patched nav_dataset."""
    sys.path.insert(0, os.path.join(sage_root, "Evolution"))
    from verl.utils.nav_dataset import build_nav_prompt, resolve_object_crops
    return build_nav_prompt, resolve_object_crops


def build_sample_prompt(sample, build_nav_prompt, resolve_object_crops, rollout_ratio):
    """Replicate patched NavDataset.__getitem__ candidate building -> prompt parts."""
    seed_path = sample["seed_path"]
    y_idx = sample["y_idx"]

    all_images = []
    for (p_idx, fname), meta in sample["metadata_map"].items():
        point_dir = os.path.join(seed_path, f"point_{p_idx}")
        path = os.path.join(point_dir, fname)
        if not os.path.exists(path):
            continue
        if fname.endswith("_120.png") or fname.endswith("_left.png"):
            view_label = "120"
        elif fname.endswith("_-120.png") or fname.endswith("_right.png"):
            view_label = "-120"
        else:
            view_label = "center"
        all_images.append({"path": path, "meta": meta, "label": view_label, "point_idx": p_idx})

    gt = {
        "path": sample["y_images"]["center"]["path"],
        "meta": sample["y_images"]["center"]["meta"],
        "label": "center",
        "point_idx": y_idx,
        "is_answer": True,
    }

    pool = [img for img in all_images if not (img["path"] == gt["path"])]
    if len(pool) >= 3:
        sampled = random.sample(pool, 3)
    else:
        sampled = pool.copy()
        z_idx = random.choice(sample["possible_z_indices"])
        z_dir = os.path.join(seed_path, f"point_{z_idx}")
        img_z_name = f"point_{z_idx}.png"
        img_z_path = os.path.join(z_dir, img_z_name)
        if not os.path.exists(img_z_path):
            img_z_name = f"point_{z_idx}_front.png"
            img_z_path = os.path.join(z_dir, img_z_name)
        meta_z = sample["metadata_map"].get((z_idx, img_z_name), {"labels": "", "scene_graph": ""})
        fallback = [
            {"path": sample["y_images"]["left"]["path"], "meta": sample["y_images"]["left"]["meta"], "label": "120", "point_idx": y_idx},
            {"path": sample["y_images"]["right"]["path"], "meta": sample["y_images"]["right"]["meta"], "label": "-120", "point_idx": y_idx},
            {"path": img_z_path, "meta": meta_z, "label": "center", "point_idx": z_idx},
        ]
        for f in fallback:
            if len(sampled) >= 3:
                break
            if all(x["path"] != f["path"] for x in sampled) and f["path"] != gt["path"]:
                sampled.append(f)

    def classify(view_label, p_idx):
        if view_label in ("120", "-120") and p_idx == y_idx:
            return "Frontier Image"
        if view_label == "center" and p_idx < y_idx:
            return "Frontier Image"
        if view_label == "center" and p_idx == y_idx:
            return "Memory Image" if y_idx == sample.get("target_idx", -1) else "Frontier Image"
        return "Memory Image"

    candidates = [dict(gt, category=classify(gt["label"], gt["point_idx"]))]
    for img in sampled:
        candidates.append(dict(img, is_answer=False,
                               category=classify(img["label"], img["point_idx"])))

    random.shuffle(candidates)
    frontier_imgs = [c for c in candidates if c["category"] == "Frontier Image"]
    memory_imgs = [c for c in candidates if c["category"] == "Memory Image"]

    retrieved_experience = sample.get("retrieved_experience", "None")
    exp_section = ""
    if random.random() < rollout_ratio and retrieved_experience != "None":
        exp_section = (
            "<EXP>\nGuidance from Memory:\n" + retrieved_experience +
            "\n(Instruction: Carefully check if any candidate image contains the visual cues "
            "mentioned in the 'IF' condition of this experience. If a match is found, strictly "
            "prioritize that path as per the 'THEN' rule.)\n</EXP>\n\n"
        )

    sys_prompt, content, images_list, ground_truth = build_nav_prompt(
        question=sample["generated_question"],
        frontier_imgs=frontier_imgs,
        memory_imgs=resolve_object_crops(memory_imgs),
        answer=sample.get("answer", ""),
        exp_section=exp_section,
        image_goal_path=sample.get("image_goal_path"),
    )
    return sys_prompt, content, images_list, ground_truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--sage-root", required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--rollout-ratio", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=47)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    a = ap.parse_args()

    build_nav_prompt, resolve_object_crops = load_nav_fns(a.sage_root)
    sys.path.insert(0, os.path.join(a.sage_root, "Evolution"))
    from verl.utils.nav_dataset import NavDataset

    random.seed(a.seed)

    print("Loading model + processor ...", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="cuda:0")
    processor = AutoProcessor.from_pretrained(a.model)
    model.eval()
    print("Model loaded.", flush=True)

    ds = NavDataset(a.data, tokenizer=processor.tokenizer, processor=processor,
                    max_prompt_length=4096, split="train", val_ratio=0.0)
    n_samples = len(ds.samples)
    print(f"Train samples: {n_samples}", flush=True)
    if a.limit:
        n_samples = min(n_samples, a.limit)

    out = open(a.out, "w")
    t0 = time.time()
    n_written = 0

    for i in range(n_samples):
        sample = ds.samples[i]
        seed_path = sample["seed_path"]
        seed_name = os.path.basename(seed_path)
        seed_json = os.path.join(seed_path, f"{seed_name}.json")

        house_id = goal_type = ""
        try:
            with open(seed_json) as f:
                meta = json.load(f)
            house_id = meta.get("house_id", "")
            goal_type = meta.get("task_format", "")
        except Exception:
            pass

        sys_prompt, content, images_list, ground_truth = build_sample_prompt(
            sample, build_nav_prompt, resolve_object_crops, a.rollout_ratio)
        if not ground_truth or not images_list:
            continue

        processed_images = []
        for p in images_list:
            try:
                im = Image.open(p).convert("RGB")
                im = im.resize((256, 256), Image.BICUBIC)
                processed_images.append(im)
            except Exception:
                processed_images.append(Image.new("RGB", (256, 256), color="black"))

        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {"role": "user", "content": content},
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        group_id = str(i)
        sample_id = str(i)
        with torch.no_grad():
            for _ in range(a.n):
                try:
                    model_inputs = processor(
                        images=processed_images, text=[prompt],
                        add_special_tokens=False, return_tensors="pt").to("cuda:0")
                    out_ids = model.generate(
                        **model_inputs, max_new_tokens=a.max_new_tokens,
                        do_sample=True, temperature=a.temperature, top_p=1.0,
                        pad_token_id=processor.tokenizer.eos_token_id)
                    input_len = model_inputs["input_ids"].shape[1]
                    resp = processor.tokenizer.decode(
                        out_ids[0][input_len:], skip_special_tokens=True).strip()
                except Exception as e:
                    print(f"[{i}] generate error: {e}", flush=True)
                    resp = ""
                out.write(json.dumps({
                    "group_id": group_id, "sample_id": sample_id,
                    "house_id": house_id, "goal_type": goal_type,
                    "response": resp, "ground_truth": ground_truth,
                }, ensure_ascii=False) + "\n")
                n_written += 1

        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{n_samples} ({time.time()-t0:.0f}s, {n_written} rollouts)", flush=True)

    out.close()
    print(f"Done: {n_written} rollouts from {n_samples} samples in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
