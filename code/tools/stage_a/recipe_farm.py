#!/usr/bin/env python3
"""**后台场景农场** —— 按 recipe 持续生成 Holodeck 场景，跑完自动打成可上传的 tar。

一条命令下去就不用管了：**自动重试、自动跳过、可中断续跑、结束出 tar**。

# 设计要点（每一条都对应踩过的坑）

    ① **一栋一个子进程，跑完就退** —— Holodeck 会在某一级崩（floor_plan 房间重叠是
       高发点）。子进程崩了不影响农场，记账继续下一个。
    ② **续跑** —— 已存在的场景文件直接跳过；ledger 里记过 `ok` 的 job 不重做。
       Ctrl-C 之后原样再敲一次命令即可。
    ③ **每成功一栋立刻 `corpus add`** —— 卡 30 丢过 16 栋房子。攒到最后再入库，
       中途挂掉就全没了。
    ④ **超时硬杀** —— 单栋超过 `--timeout-min` 直接 kill，不让一栋卡死整晚。
    ⑤ **最后自动 `scene_pack build` + `check` + 打 tar** ——
       只带用到的 Objaverse 资产（22 GB → 几百 MB），对面解压即用。

# 用法

    python -m tools.stage_a.recipe_farm --selftest

    # 前台看着跑
    python -m tools.stage_a.recipe_farm run --config farm.json

    # 后台跑一晚（推荐）
    nohup python -m tools.stage_a.recipe_farm run --config farm.json \\
        > $WORK/farm.out 2>&1 &
    tail -f $WORK/farm.out

    # 随时看进度（另开一个终端）
    python -m tools.stage_a.recipe_farm status --config farm.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

_MOD = "tools.stage_a.holodeck_generation_pipeline"
#: ledger 里代表"这栋不用再做"的状态。**holodeck_generation_pipeline 用 generated，不是 ok。**
_DONE_STATUS = ("generated", "existing", "ok")


# ---------------------------------------------------------------------------
def load_recipes(paths, per_recipe):
    """从 `*_failure_clusters.json` 里抽 recipe。**格式变了也不炸，尽力找。**"""
    out = []
    for p in paths:
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        items = data if isinstance(data, list) else (
            data.get("clusters") or data.get("failure_clusters") or
            data.get("items") or [])
        for it in (items if isinstance(items, list) else []):
            if not isinstance(it, dict):
                continue
            q = (it.get("scene_recipe") or it.get("recipe") or "").strip()
            if not q:
                continue
            out.append({"query": q,
                        "failure_reason": (it.get("failure_reason") or "").strip(),
                        "source": os.path.basename(p),
                        "n": int(per_recipe)})
    return out


def job_id(query, index):
    h = hashlib.sha256(query.encode("utf-8")).hexdigest()[:8]
    return "farm_%s_%02d" % (h, index)


def done_jobs(ledger):
    """ledger 里已经成功的 job_id。**续跑靠它。**"""
    ok = set()
    if not os.path.isfile(ledger):
        return ok
    with open(ledger, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            # ⚠ holodeck_generation_pipeline 写的是 "generated"（成功）/ "existing"（已在盘上）/
            #   "failed"。2026-08-12 修：原来只认 "ok"/"existing"，导致 33 栋已生成
            #   的房子在续跑时被判为未完成、整批重做。
            if r.get("kind") == "generation" and r.get("status") in _DONE_STATUS:
                if r.get("job_id"):
                    ok.add(r["job_id"])
    return ok


def plan(cfg):
    """展开成一个个 job。**同一 recipe 的多栋分开成独立 job，好断点续跑。**"""
    recipes = load_recipes(cfg["clusters"], cfg.get("per_recipe", 5))
    jobs = []
    for rec in recipes:
        for i in range(rec["n"]):
            jobs.append({"job_id": job_id(rec["query"], i), "query": rec["query"],
                         "failure_reason": rec["failure_reason"],
                         "source": rec["source"]})
    return jobs


# ---------------------------------------------------------------------------
def run_one(cfg, job, log):
    """起一个子进程生成一栋。**返回 (ok, 秒, 简短原因)。绝不抛异常出去。**"""
    cmd = [sys.executable, "-m", _MOD, "generate-one",
           "--scene-dir", cfg["scene_dir"], "--ledger", cfg["ledger"],
           "--corpus", cfg["corpus"], "--asset-root", cfg["asset_root"],
           "--holodeck-repo", cfg["holodeck_repo"],
           "--timeout-minutes", str(cfg.get("timeout_min", 25)),
           "--job-id", job["job_id"], "--query", job["query"],
           "--tag", cfg.get("tag", "farm_targeted"),
           "--failure-reason", job.get("failure_reason", "")]
    t0 = time.time()
    # ★ 外层再套一层硬超时：内层 SIGALRM 偶尔杀不掉卡在 C 扩展里的调用
    hard = int(cfg.get("timeout_min", 25) * 60) + 120
    # ★★ 2026-08-12：第一次跑批 27 次失败里有 21 次是
    #   `FileNotFoundError: Failed to download open_clip_pytorch_model.bin …
    #    SSLError: CERTIFICATE_VERIFY_FAILED (huggingface.co)`
    #   —— **权重本来就在本地**（CLIP 1.59 GB / SBERT 3.6 GB，离线加载实测都成功），
    #   是 HF 每次启动都去联网校验，网络一抖就整栋失败。强制离线即可。
    env = dict(os.environ)
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    try:
        p = subprocess.run(cmd, cwd=cfg["code_dir"], capture_output=True,
                           text=True, timeout=hard, env=env)
        ok = p.returncode == 0
        why = "" if ok else (p.stderr or p.stdout or "")[-300:].replace("\n", " ")
    except subprocess.TimeoutExpired:
        ok, why = False, "hard timeout %ds（外层 kill）" % hard
    except Exception as exc:                                    # noqa: BLE001
        ok, why = False, "%s: %s" % (type(exc).__name__, str(exc)[:200])
    dt = time.time() - t0
    log("  %-22s %-4s %6.1fs %s" % (job["job_id"], "OK" if ok else "FAIL", dt, why[:120]))
    return ok, dt, why



def check_weights(code_dir):
    """开跑前确认两个权重能**离线**加载。缺了就早报，别等 60 栋各挂一次。"""
    probe = (
        "import os,sys\n"
        "os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'\n"
        "import open_clip\n"
        "open_clip.create_model_and_transforms('ViT-L-14', pretrained='laion2b_s32b_b82k')\n"
        "from sentence_transformers import SentenceTransformer\n"
        "SentenceTransformer('all-mpnet-base-v2', device='cpu')\n"
        "print('WEIGHTS_OK')\n")
    r = subprocess.run([sys.executable, "-c", probe], cwd=code_dir,
                       capture_output=True, text=True, timeout=600)
    ok = "WEIGHTS_OK" in (r.stdout or "")
    return ok, ((r.stderr or r.stdout or "")[-400:] if not ok else "")


def farm(cfg):
    os.makedirs(cfg["scene_dir"], exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(cfg["ledger"])) or ".", exist_ok=True)

    def log(msg):
        line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
        print(line, flush=True)
        with open(cfg["log"], "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    ok_w, why_w = check_weights(cfg["code_dir"])
    log("权重离线自检 %s" % ("OK" if ok_w else "**FAIL**"))
    if not ok_w:
        log(why_w)
        log("权重缺失。ModelScope 兜底（在 holodeck-mac 里跑）：")
        log("  pip install modelscope")
        log("  modelscope download --model AI-ModelScope/CLIP-ViT-L-14-laion2B-s32B-b82K")
        log("  modelscope download --model AI-ModelScope/all-mpnet-base-v2")
        log("下完把文件放进 ~/.cache/huggingface/hub 对应目录后重跑。")
        return {"planned": 0, "skipped": 0, "ok": 0, "fail": 0, "weights_missing": True}

    jobs = plan(cfg)
    already = done_jobs(cfg["ledger"])
    todo = [j for j in jobs if j["job_id"] not in already]
    log("=" * 76)
    log("场景农场启动 ｜ 计划 %d 栋 ｜ 已完成 %d ｜ **本次要跑 %d**"
        % (len(jobs), len(already), len(todo)))
    log("recipe %d 条 ｜ 每条 %d 栋 ｜ 单栋超时 %s min"
        % (len(set(j["query"] for j in jobs)), cfg.get("per_recipe", 5),
           cfg.get("timeout_min", 25)))
    log("=" * 76)

    n_ok = n_fail = 0
    deadline = (time.time() + cfg["max_hours"] * 3600) if cfg.get("max_hours") else None
    for k, job in enumerate(todo, 1):
        if deadline and time.time() > deadline:
            log("到达 --max-hours 上限，停止排队（剩 %d 栋，下次续跑）" % (len(todo) - k + 1))
            break
        log("[%d/%d] %s" % (k, len(todo), job["query"][:70]))
        ok, _dt, _why = run_one(cfg, job, log)
        n_ok += int(ok)
        n_fail += int(not ok)
    log("-" * 76)
    log("生成结束 ｜ 成功 %d ｜ 失败 %d" % (n_ok, n_fail))
    return {"planned": len(jobs), "skipped": len(already), "ok": n_ok, "fail": n_fail}


# ---------------------------------------------------------------------------
def package(cfg, log=print):
    """打包：`scene_pack build` → `check` → 连同回执文件打成一个可上传的 tar。"""
    pack = cfg["pack_dir"]
    shutil.rmtree(pack, ignore_errors=True)
    r = subprocess.run(
        [sys.executable, "-m", "tools.stage_a.scene_pack", "build",
         "--scenes", cfg["scene_dir"], "--asset-root", cfg["asset_root"],
         "--out", pack, "--thor-commit", cfg.get("thor_commit", "")],
        cwd=cfg["code_dir"], capture_output=True, text=True)
    log(r.stdout.strip() or r.stderr.strip()[-500:])

    c = subprocess.run(
        [sys.executable, "-m", "tools.stage_a.scene_pack", "check", "--pack", pack],
        cwd=cfg["code_dir"], capture_output=True, text=True)
    log("check → %s" % ("PASS" if c.returncode == 0 else "**FAIL**"))
    log(c.stdout.strip()[:600])

    # 把交接文档、ledger、失败原因一起放进包，**对面解压即用**
    for extra in cfg.get("extra_files", []):
        if os.path.isfile(extra):
            shutil.copyfile(extra, os.path.join(pack, os.path.basename(extra)))
    if os.path.isfile(cfg["ledger"]):
        shutil.copyfile(cfg["ledger"], os.path.join(pack, "generation_ledger.jsonl"))

    tar_path = cfg["tar"]
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(pack, arcname=os.path.basename(pack))
    size = os.path.getsize(tar_path)
    h = hashlib.sha256()
    with open(tar_path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    log("=" * 76)
    log("**tar 就绪** %s" % tar_path)
    log("  大小 %.1f MB ｜ sha256 %s" % (size / 1048576, h.hexdigest()))
    log("  上传后：tar xzf %s" % os.path.basename(tar_path))
    log("=" * 76)
    return {"tar": tar_path, "bytes": size, "sha256": h.hexdigest(),
            "pack_ok": c.returncode == 0}


# ---------------------------------------------------------------------------
def default_config(work, repo):
    code = os.path.join(repo, "code")
    return {
        "code_dir": code,
        "scene_dir": os.path.join(work, "farm_scenes"),
        "ledger": os.path.join(work, "farm_ledger.jsonl"),
        "log": os.path.join(work, "farm.log"),
        "corpus": os.path.join(work, "corpus"),
        "asset_root": os.path.join(work, "holodeck_mac", "objathor-assets",
                                   "2023_09_23", "assets"),
        "holodeck_repo": os.path.join(work, "holodeck_mac", "Holodeck"),
        "clusters": [os.path.join(work, "c44_failure_clusters.json"),
                     os.path.join(work, "c43_failure_clusters.json")],
        "per_recipe": 10,
        "timeout_min": 25,
        "max_hours": 10,
        "tag": "farm_targeted",
        "thor_commit": "8524eadda94df0ab2dbb2ef5a577e4d37c712897",
        "pack_dir": os.path.join(work, "farm_scene_pack"),
        "tar": os.path.join(work, "navforge_farm_pack.tar.gz"),
        "extra_files": [os.path.join(repo, "HANDOFF_UBUNTU_2026-08-12.md"),
                        os.path.join(work, "c44_failure_clusters.json"),
                        os.path.join(work, "c43_failure_clusters.json")],
    }


def status(cfg):
    jobs = plan(cfg)
    ok = done_jobs(cfg["ledger"])
    n_scene = len([f for f in os.listdir(cfg["scene_dir"])
                   if f.endswith(".json")]) if os.path.isdir(cfg["scene_dir"]) else 0
    print("计划 %d ｜ 已完成 %d ｜ 剩余 %d ｜ 盘上场景 %d 栋"
          % (len(jobs), len(ok), len(jobs) - len(ok), n_scene))
    return {"planned": len(jobs), "done": len(ok), "scenes_on_disk": n_scene}


# ---------------------------------------------------------------------------
def selftest():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="farm_")
    cl = os.path.join(tmp, "clusters.json")
    # 三种可能的 JSON 形状都要认
    with open(cl, "w", encoding="utf-8") as fh:
        json.dump({"clusters": [
            {"failure_reason": "loops in living room",
             "scene_recipe": "a flat where the bathroom is behind the kitchen"},
            {"failure_reason": "misses hallway", "scene_recipe": "a long hallway with side rooms"},
            {"failure_reason": "no recipe here"}]}, fh)
    cl2 = os.path.join(tmp, "list.json")
    with open(cl2, "w", encoding="utf-8") as fh:
        json.dump([{"recipe": "a studio with a separate toilet"}], fh)
    with open(os.path.join(tmp, "broken.json"), "w", encoding="utf-8") as fh:
        fh.write("{not json")

    cfg = default_config(tmp, tmp)
    cfg["clusters"] = [cl, cl2, os.path.join(tmp, "broken.json"),
                       os.path.join(tmp, "nope.json")]
    cfg["per_recipe"] = 2
    jobs = plan(cfg)

    led = cfg["ledger"]
    with open(led, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "generation", "status": "ok",
                             "job_id": jobs[0]["job_id"]}) + "\n")
        fh.write(json.dumps({"kind": "generation", "status": "failed",
                             "job_id": jobs[1]["job_id"]}) + "\n")
        fh.write("坏行\n")
    ok = done_jobs(led)

    checks = [
        ("三条 recipe 展开成 3×2=6 个 job（没 recipe 的那条被跳过）",
         len(jobs) == 6, len(jobs)),
        ("★ 坏 JSON / 缺文件不炸，尽力解析", len({j["query"] for j in jobs}) == 3,
         sorted({j["query"][:20] for j in jobs})),
        ("list 形状和 dict.clusters 形状都认",
         any("studio" in j["query"] for j in jobs), True),
        ("★ 续跑：ledger 里 ok 的算完成，failed 的要重做",
         jobs[0]["job_id"] in ok and jobs[1]["job_id"] not in ok, sorted(ok)),
        ("ledger 里的坏行不炸", len(ok) == 1, len(ok)),
        ("job_id 由 query 内容决定（同 query 同 id，可续跑）",
         job_id("abc", 0) == job_id("abc", 0) != job_id("abd", 0), "ok"),
        ("同一 recipe 的多栋 job_id 不同", jobs[0]["job_id"] != jobs[1]["job_id"], "ok"),
        ("默认配置带 thor_commit（对面加载要用）",
         len(default_config(tmp, tmp)["thor_commit"]) == 40, "ok"),
        ("默认把交接文档打进包", any("HANDOFF" in x for x in
                                 default_config(tmp, tmp)["extra_files"]), "ok"),
    ]
    good = True
    for lab, g, got in checks:
        print("[%s] %-50s got=%s" % ("PASS" if g else "FAIL", lab, got))
        good &= bool(g)
    shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if good else "FAIL"))
    return 0 if good else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("run", "package", "status", "init"):
        s = sub.add_parser(name)
        s.add_argument("--config", default="")
        s.add_argument("--work", default=os.environ.get("WORK", ""))
        s.add_argument("--repo", default=os.environ.get("NAVFORGE", ""))
        if name == "run":
            s.add_argument("--no-package", action="store_true",
                           help="只生成不打包（打包可以事后单独跑）")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.cmd:
        ap.error("需要子命令 run / package / status / init")

    if a.config and os.path.isfile(a.config):
        with open(a.config, encoding="utf-8") as fh:
            cfg = json.load(fh)
    else:
        if not (a.work and a.repo):
            ap.error("没有 --config 时需要 --work 和 --repo（或设 WORK / NAVFORGE）")
        cfg = default_config(a.work, a.repo)
        if a.config:
            with open(a.config, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh, ensure_ascii=False, indent=1)
            print("已写默认配置：%s（可改完再 run）" % a.config)

    if a.cmd == "init":
        print(json.dumps(cfg, ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "status":
        status(cfg)
        return 0
    if a.cmd == "package":
        r = package(cfg)
        return 0 if r["pack_ok"] else 2

    res = farm(cfg)
    if getattr(a, "no_package", False):
        print("跳过打包（--no-package）。事后：recipe_farm package --config ...")
        return 0
    if res["ok"] == 0 and res["skipped"] == 0:
        print("**一栋都没生成出来，不打包。** 看 %s" % cfg["log"])
        return 2
    r = package(cfg)
    return 0 if r["pack_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
