#!/usr/bin/env python3
"""从 SAGE 评测的 pkl 产物重建 per-subtask JSONL（供 eval_compare 与回传）。

usage:
  python reconstruct_subtasks.py --results <exp_dir> --out pi0_heldout.jsonl \
      --split-json /path/to/eval_split.json [--group heldout]
"""
import argparse, glob, json, os, pickle


def load_pkl_merged(d, name):
    splits = sorted(glob.glob(os.path.join(d, f"{name}_*.pkl")))
    if not splits:
        p = os.path.join(d, f"{name}.pkl")
        return pickle.load(open(p, "rb")) if os.path.isfile(p) else {}
    merged = {}
    for sp in splits:
        with open(sp, "rb") as f:
            part = pickle.load(f)
        if part and isinstance(next(iter(part.values())), list):
            # per-task-type list -> not keyed by subtask_id; skip
            return {}
        merged.update(part)
    return merged


def goal_type_lookup(content_dir):
    """scene_name -> {episode_idx -> {subtask_idx -> goal_type}}"""
    out = {}
    for f in os.listdir(content_dir):
        if not f.endswith(".json"):
            continue
        house = f.split(".")[0]
        d = json.load(open(os.path.join(content_dir, f)))
        ep_map = {}
        for ep_idx, ep in enumerate(d["episodes"]):
            t_map = {}
            for st_idx, task in enumerate(ep["tasks"]):
                t_map[st_idx] = task[1]  # [obj, type, obj_id]
            ep_map[ep_idx] = t_map
        out[house] = ep_map
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--content-dir", default="/workdir/szx/NavForge_TEST/SAGE/data/goat_bench/val_unseen/content")
    a = ap.parse_args()

    succ = load_pkl_merged(a.results, "success_by_distance")
    spl = load_pkl_merged(a.results, "spl_by_distance")
    gt = goal_type_lookup(a.content_dir)

    rows = []
    for subtask_id in sorted(succ):
        # subtask_id = "{scene_id}_{episode_idx}_{subtask_idx}"
        parts = subtask_id.rsplit("_", 2)
        if len(parts) != 3:
            continue
        scene_id, ep_idx, st_idx = parts[0], int(parts[1]), int(parts[2])
        house = scene_id.split("-", 1)[1]
        gtype = gt.get(house, {}).get(ep_idx, {}).get(st_idx, "?")
        rows.append({
            "subtask_id": subtask_id,
            "scene_id": scene_id,
            "episode_idx": ep_idx,
            "goal_type": gtype,
            "success_by_distance": bool(succ[subtask_id]),
            "spl_by_distance": float(spl.get(subtask_id, 0.0)),
        })

    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} subtasks -> {a.out}")


if __name__ == "__main__":
    main()
