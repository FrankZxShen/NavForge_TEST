#!/usr/bin/env python3
"""**Holodeck 场景包** —— 把场景和它用到的 Objaverse 资产打成一个自带依赖的包。

# 为什么需要

Holodeck 的场景 JSON 只有约 44 KB，但里面全是 `assetId` 引用：

    {"id": "tv_stand-0 (living room)", "assetId": "05f425e193a24c699df5a69f1117fc66", ...}

**只把 JSON 传给 Ubuntu，那边渲不出来** —— 除非它也有那份 22 GB / 50,092 个目录的
Objaverse 资产库。而实测：

    一栋房子用到的唯一 assetId  = 14 个
    单个资产目录                = 0.6 MB（pkl.gz + albedo/emission/normal.jpg）
    ⇒ 30 栋去重后约 200–420 个资产 ≈ **150–250 MB**

**所以正确做法是只带用到的那部分**，包体从 22 GB 降到几百 MB。

# 包长什么样

    <pack>/
      scenes/            每栋一个 house JSON
      assets/            **只含被引用的** assetId 目录
      manifest.json      场景清单 / assetId→场景 映射 / 每个文件的 sha256
      README.md          Ubuntu 侧怎么用（asset root 指哪、要哪个 ai2thor commit）

# 用法

    python -m tools.stage_a.scene_pack --selftest
    python -m tools.stage_a.scene_pack build \\
      --scenes  "$WORK/c43_scenes" \\
      --asset-root "$WORK/holodeck_mac/objathor-assets/2023_09_23/assets" \\
      --out "$WORK/c43_scene_pack" --thor-commit <Holodeck 固定的那个 commit>
    python -m tools.stage_a.scene_pack check --pack "$WORK/c43_scene_pack"

`check` 在**发出去之前**和**Ubuntu 收到之后**各跑一次：确认每个场景引用的
assetId 都在包里。**缺资产是最容易到了对面才发现的错。**
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil

#: 场景 JSON 里可能装物体的键。Holodeck 把物体分散在好几个列表里。
_OBJECT_KEYS = ("objects", "floor_objects", "wall_objects", "small_objects",
                "selected_objects")
_OBJATHOR_ASSET_ID = re.compile(r"^[0-9a-f]{32}$")


def scene_asset_ids(scene):
    """一栋房子引用的全部 assetId。**分散在多个键里，漏一个就缺资产。**"""
    ids = set()
    for key in _OBJECT_KEYS:
        for obj in (scene.get(key) or []):
            if isinstance(obj, dict) and obj.get("assetId"):
                ids.add(str(obj["assetId"]))
    return ids


def scene_summary(scene):
    """给清单用的一行画像：房型 + 物体名 + 目标候选。"""
    rooms = [str(r.get("roomType") or r.get("id") or "") for r in (scene.get("rooms") or [])]
    names = []
    for key in _OBJECT_KEYS:
        for obj in (scene.get(key) or []):
            if isinstance(obj, dict):
                # ⚠ 身份读 Holodeck 自己的 object_name / roomId，
                #   **不要读 THOR metadata**（那里 Holodeck 物体 objectType 全是 Undefined）
                n = obj.get("object_name") or obj.get("id")
                if n:
                    names.append(str(n))
    return {"rooms": rooms, "n_rooms": len(rooms),
            "n_objects": len(names), "object_names": sorted(set(names))[:40],
            "query": scene.get("query", "")}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(65536), b""):
            h.update(blk)
    return h.hexdigest()[:12]


def build(scenes_dir, asset_root, out, thor_commit="", copy_assets=True):
    os.makedirs(os.path.join(out, "scenes"), exist_ok=True)
    os.makedirs(os.path.join(out, "assets"), exist_ok=True)

    paths = sorted(glob.glob(os.path.join(scenes_dir, "**", "*.json"), recursive=True))
    entries, wanted, missing_assets, bad = [], set(), {}, []

    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                sc = json.load(fh)
        except (OSError, ValueError) as exc:
            bad.append({"path": p, "why": str(exc)[:80]})
            continue
        if not sc.get("rooms"):
            bad.append({"path": p, "why": "没有 rooms，不像 Holodeck 场景"})
            continue
        name = os.path.basename(p)
        dst = os.path.join(out, "scenes", name)
        shutil.copyfile(p, dst)
        ids = scene_asset_ids(sc)
        runtime_ids = {aid for aid in ids if _OBJATHOR_ASSET_ID.fullmatch(aid)}
        bundled_ids = ids - runtime_ids
        wanted |= runtime_ids
        entries.append(dict(scene_summary(sc), file=name, sha256=_sha(dst),
                            asset_ids=sorted(ids),
                            runtime_asset_ids=sorted(runtime_ids),
                            bundled_asset_ids=sorted(bundled_ids),
                            n_assets=len(ids)))

    copied, total_bytes = [], 0
    for aid in sorted(wanted):
        src = os.path.join(asset_root, aid)
        dst = os.path.join(out, "assets", aid)
        if not os.path.isdir(src):
            missing_assets.setdefault(aid, []).extend(
                e["file"] for e in entries if aid in e["asset_ids"])
            continue
        if copy_assets and not os.path.isdir(dst):
            shutil.copytree(src, dst)
        copied.append(aid)
        if os.path.isdir(dst):
            total_bytes += sum(os.path.getsize(os.path.join(r, f))
                               for r, _d, fs in os.walk(dst) for f in fs)

    all_ids = {aid for e in entries for aid in e["asset_ids"]}
    bundled_ids = {aid for e in entries for aid in e["bundled_asset_ids"]}
    man = {"schema": "navforge.scene_pack.v2",
           "n_scenes": len(entries), "n_unique_assets": len(all_ids),
           "n_runtime_assets": len(wanted),
           "n_bundled_thor_assets": len(bundled_ids),
           "bundled_thor_asset_ids": sorted(bundled_ids),
           "n_assets_copied": len(copied),
           "assets_bytes": total_bytes,
           "assets_mb": round(total_bytes / 1048576, 1),
           "thor_commit": thor_commit,
           "asset_root_hint": "assets/",
           "missing_assets": {k: v[:3] for k, v in missing_assets.items()},
           "unreadable_scenes": bad,
           "scenes": entries}
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
    _write_readme(out, man)
    return man


def _write_readme(out, man):
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("""# NavForge 场景包（Holodeck）

自带依赖：`scenes/` 是房子，`assets/` 是**这些房子用到的** Objaverse 资产子集。
不需要在这边再下 22 GB 的完整资产库。

```
场景 %d 栋 ｜ 唯一 assetId %d 个（外置 Objaverse %d / THOR 内置 %d）｜ 外置资产体积 %.1f MB
ai2thor commit: %s
```

## 用法

```python
import json, os
from ai2thor.controller import Controller
from ai2thor.hooks.procedural_asset_hook import ProceduralAssetHookRunner

PACK = os.path.dirname(os.path.abspath(__file__))
hook = ProceduralAssetHookRunner(asset_directory=os.path.join(PACK, "assets"),
                                 asset_symlink=True, verbose=True)
house = json.load(open(os.path.join(PACK, "scenes", "<某栋>.json")))
c = Controller(commit_id="%s", scene=house, action_hook_runner=hook,
               width=512, height=512, fieldOfView=120,
               renderDepthImage=True, renderInstanceSegmentation=True)
```

## ⚠ 两条必须知道的

1. **物体身份读场景 JSON，不要读 THOR metadata。**
   THOR 里 Holodeck 物体的 `objectType` 全是 `Undefined`（实测 14/14）。
   身份在场景 JSON 里：`object_name` 给类别、`roomId` 给房间归属。
   ObjectNav 的目标定义、语义标签、房间标签一律从这里取。
2. **收到后先跑一次完整性检查**：
   `python -m tools.stage_a.scene_pack check --pack <本目录>`
   缺资产会在加载时才炸，检查一次几秒钟。
""" % (man["n_scenes"], man["n_unique_assets"], man["n_runtime_assets"],
       man["n_bundled_thor_assets"], man["assets_mb"],
       man["thor_commit"] or "（未记录，问 mac 侧）",
       man["thor_commit"] or "<commit>"))


def check(pack):
    """**发出去之前和收到之后各跑一次。** 缺资产是最容易到了对面才发现的错。"""
    mp = os.path.join(pack, "manifest.json")
    if not os.path.isfile(mp):
        return {"ok": False, "why": "没有 manifest.json，这不是一个场景包"}
    with open(mp, encoding="utf-8") as fh:
        man = json.load(fh)

    miss_scene, miss_asset, tampered = [], [], []
    have = set(os.listdir(os.path.join(pack, "assets"))) \
        if os.path.isdir(os.path.join(pack, "assets")) else set()
    for e in man["scenes"]:
        p = os.path.join(pack, "scenes", e["file"])
        if not os.path.isfile(p):
            miss_scene.append(e["file"])
            continue
        if _sha(p) != e["sha256"]:
            tampered.append(e["file"])
        # Non-hex assetIds (e.g. Fridge_14, Laptop_21) are prefabs bundled in
        # the pinned THOR player, not Objaverse runtime directories.
        for aid in e.get("runtime_asset_ids", e["asset_ids"]):
            if aid not in have:
                miss_asset.append((e["file"], aid))
    return {"ok": not (miss_scene or miss_asset or tampered),
            "n_scenes": man["n_scenes"], "n_assets_present": len(have),
            "missing_scenes": miss_scene[:5],
            "missing_assets": miss_asset[:5], "n_missing_assets": len(miss_asset),
            "tampered": tampered[:5]}


# ---------------------------------------------------------------------------
def selftest():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="pack_")
    sc_dir = os.path.join(tmp, "scenes_src")
    a_root = os.path.join(tmp, "assets_src")
    os.makedirs(sc_dir); os.makedirs(a_root)

    def asset(aid):
        d = os.path.join(a_root, aid); os.makedirs(d)
        with open(os.path.join(d, "albedo.jpg"), "w") as fh:
            fh.write("x" * 100)

    a1, a2, a3 = ("1" * 32, "2" * 32, "3" * 32)
    missing = "f" * 32
    for aid in (a1, a2, a3):
        asset(aid)

    # ★ 物体故意分散在三个不同的键里 —— 漏读任何一个就会缺资产
    s1 = {"rooms": [{"roomType": "living room"}],
          "objects": [{"id": "sofa-0 (living room)", "object_name": "sofa-0",
                       "roomId": "living room", "assetId": a1}],
          "floor_objects": [{"object_name": "rug-0", "assetId": a2}],
          "small_objects": [{"object_name": "mug-0", "assetId": a3},
                            {"object_name": "laptop-0", "assetId": "Laptop_21"}],
          "query": "a living room"}
    s2 = {"rooms": [{"roomType": "bedroom"}, {"roomType": "bathroom"}],
          "objects": [{"object_name": "bed-0", "roomId": "bedroom", "assetId": a1},
                      {"object_name": "toilet-0", "roomId": "bathroom",
                       "assetId": missing}]}
    for n, s in (("s1.json", s1), ("s2.json", s2)):
        with open(os.path.join(sc_dir, n), "w", encoding="utf-8") as fh:
            json.dump(s, fh)
    with open(os.path.join(sc_dir, "broken.json"), "w", encoding="utf-8") as fh:
        fh.write("{not json")

    out = os.path.join(tmp, "pack")
    man = build(sc_dir, a_root, out, thor_commit="abc123")
    chk = check(out)

    # 篡改一个场景 → check 要抓到
    with open(os.path.join(out, "scenes", "s1.json"), "a", encoding="utf-8") as fh:
        fh.write(" ")
    chk2 = check(out)

    checks = [
        ("两栋合法场景入包（坏 JSON 被剔除）", man["n_scenes"] == 2, man["n_scenes"]),
        ("★ 三个键里的外置 assetId 都被收集，内置 prefab 也记账",
         man["n_unique_assets"] == 5 and man["n_runtime_assets"] == 4
         and man["bundled_thor_asset_ids"] == ["Laptop_21"], man["n_unique_assets"]),
        ("★ 缺失的资产被点名，不静默放过",
         missing in man["missing_assets"], list(man["missing_assets"])),
        ("存在的资产真的被复制进来", man["n_assets_copied"] == 3, man["n_assets_copied"]),
        ("坏 JSON 记进 unreadable_scenes", len(man["unreadable_scenes"]) == 1,
         man["unreadable_scenes"]),
        ("★ check 报出缺资产（发出去之前就该发现）",
         (not chk["ok"]) and chk["n_missing_assets"] == 1, chk["n_missing_assets"]),
        ("★ 场景被改动 ⇒ check 判 tampered", chk2["tampered"] == ["s1.json"],
         chk2["tampered"]),
        ("清单记了房型与物体名（身份来自 object_name/roomId）",
         man["scenes"][0]["rooms"] == ["living room"]
         and "sofa-0" in man["scenes"][0]["object_names"],
         man["scenes"][0]["object_names"]),
        ("README 写了 thor_commit 与'别读 THOR metadata'",
         "abc123" in open(os.path.join(out, "README.md"), encoding="utf-8").read()
         and "objectType" in open(os.path.join(out, "README.md"), encoding="utf-8").read(),
         "ok"),
    ]
    ok = True
    for lab, g, got in checks:
        print("[%s] %-50s got=%s" % ("PASS" if g else "FAIL", lab, got))
        ok &= bool(g)
    shutil.rmtree(tmp, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build")
    b.add_argument("--scenes", required=True)
    b.add_argument("--asset-root", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--thor-commit", default="")
    b.add_argument("--no-copy-assets", action="store_true",
                   help="只算清单不拷资产（先看包会多大）")
    c = sub.add_parser("check")
    c.add_argument("--pack", required=True)
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    if a.cmd == "build":
        man = build(a.scenes, a.asset_root, a.out, a.thor_commit,
                    copy_assets=not a.no_copy_assets)
        print("=" * 80)
        print("场景 %d 栋 ｜ 唯一资产 %d 个 ｜ 已拷 %d ｜ **资产体积 %.1f MB**"
              % (man["n_scenes"], man["n_unique_assets"],
                 man["n_assets_copied"], man["assets_mb"]))
        if man["missing_assets"]:
            print("**缺资产 %d 个**（这些房子在对面渲不出来）：%s"
                  % (len(man["missing_assets"]), list(man["missing_assets"])[:5]))
        if man["unreadable_scenes"]:
            print("读不了的场景 %d 个" % len(man["unreadable_scenes"]))
        print("=" * 80)
        return 2 if man["missing_assets"] else 0
    if a.cmd == "check":
        r = check(a.pack)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0 if r["ok"] else 2
    ap.error("需要子命令 build / check")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
