#!/usr/bin/env python3
"""SAGE 决策记录器 —— 给 GOAT-Bench / A-EQA 评测加结构化失败记录。

# 为什么要这个

SAGE 原本只把 VLM 的响应写进**文本日志**，且**完全没有记**：
  ① 当时有哪些候选（只记了选中的那个 index）
  ② 哪个候选才是对的（没有 oracle）
  ③ 决策 ↔ frontier 图片文件的对应关系
  ④ 解析失败被 `break` 掉的 subtask（既不算成功也不算失败，连轨迹都没有）

④ 尤其要命：裸 Qwen3-VL-2B 大概率答不出 `Frontier Image i\\nReason:` 这个格式，
`query_vlm_for_response` 解析失败直接 `return None` → 主循环 `break`。
**最坏情况是跑完一整轮，大部分 subtask 是 invalid 而不是 fail，
能用来归因的失败帧一张都没有 —— 而你不知道。**

# oracle：合法地算 regret_m

红线 2：`regret_m` 只能由模拟器 + oracle 算，**不许从答对答错反推**（卡 37 犯过）。

本模块用 SAGE 自己判成败的那个函数算 oracle：

    calc_agent_subtask_distance(cand_world_pos, subtask_metadata["viewpoints"], pathfinder)

⇒ 和 benchmark 的成功判定同源，不是我们另造的一套。

    regret_m = d(chosen) − min_i d(candidate_i)

有了它才能把七种失败成因里**不属于 frontier 选择**的那几种挡在归因之外
（检测器没认出目标 / snapshot 聚类失败 / 撞步数上限 / 目标不可达）——
给那些造场景是治不了病的。

# 设计约束

**任何一个钩子都不许让评测崩。** 每个公开方法整体 try/except，
出错只记一行 `recorder_error`，绝不向上抛。评测跑一轮不便宜，
记录器有 bug 不能连累主流程。

# 用法

由 `patches/0002-sage-decision-recorder.patch` 在 SAGE 里挂钩子调用。
环境变量控制，**不设就完全不启用**（零侵入）：

    export NAVFORGE_RECORD_DIR=$WORK/sage_records      # 不设 = 关闭

产出两个 JSONL：

    decisions.jsonl   每个决策点一行（候选 / 选择 / oracle / regret_m / 原始响应）
    episodes.jsonl    每个 subtask 一行（成败 / outcome / 步数 / 终止原因）

用 `tools.stage_a.sage_decisions` 读它们。
"""

from __future__ import annotations

import json
import os
import threading
import time

SCHEMA_DECISION = "navforge.sage_decision.v1"
SCHEMA_EPISODE = "navforge.sage_episode.v1"

# outcome 取值（episodes.jsonl）——  ★ 归因只吃 fail_* ，abort_* 要单独记账
OUTCOME_SUCCESS = "success"
OUTCOME_FAIL_WRONG_PLACE = "fail_wrong_place"   # 走完了但停在错的位置
OUTCOME_FAIL_TIMEOUT = "fail_timeout"           # 撞满 num_step
OUTCOME_ABORT_PARSE = "abort_parse"             # ★ VLM 输出格式解析失败
OUTCOME_ABORT_SETPOINT = "abort_setpoint"       # set_next_navigation_point 失败

_LAST_FRAME_ERROR = [None]


def _save_frame(src, save_path):
    """把候选的像素存成 256x256 PNG。失败返回 None，不抛。

    ★ src 必须是**像素**（ndarray / tensor），不是文件名字符串：
      Frontier.image / SnapShot.image 都是 SAGE 内部的文件名
      （tsdf_planner.py:427 的 f"{cnt_step}_{i}.png"），对它 b64decode 必然失败。
      frontier 的像素在 .feature；snapshot 的像素要从 scene.all_observations 取。
      仍兼容 base64 字符串输入。
    """
    if src is None or not save_path:
        return None
    try:
        import base64
        from io import BytesIO
        import numpy as np
        from PIL import Image

        if isinstance(src, str):
            image = Image.open(BytesIO(base64.b64decode(src)))
        else:
            arr = src.detach().cpu().numpy() if hasattr(src, "detach") else np.asarray(src)
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            image = Image.fromarray(arr)

        image = image.convert("RGB").resize((256, 256), Image.BICUBIC)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        image.save(save_path, format="PNG")
        return save_path
    except Exception as exc:
        _LAST_FRAME_ERROR[0] = repr(exc)
        return None



def _jsonable(value):
    """numpy / torch / Path 一律转成能进 json 的东西。失败就给 None，不抛。"""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return _jsonable(tolist())
        except Exception:
            return None
    try:
        item = getattr(value, "item", None)
        if callable(item):
            return _jsonable(item())
    except Exception:
        pass
    try:
        return str(value)
    except Exception:
        return None


def _finite(value):
    """geodesic 距离可能是 inf（不可达）。json 里 inf 不合法，转 None。"""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


class DecisionRecorder:
    """把 SAGE 评测的决策与结局落成 JSONL。所有方法都不抛异常。"""

    def __init__(self, out_dir=None, run_tag=""):
        self.enabled = False
        self._lock = threading.Lock()
        self._errors = 0
        self._cur = None
        try:
            out_dir = out_dir or os.environ.get("NAVFORGE_RECORD_DIR", "")
            if not out_dir:
                return                      # 没配就彻底关闭，零侵入
            os.makedirs(out_dir, exist_ok=True)
            suffix = f"_{run_tag}" if run_tag else ""
            self.out_dir = out_dir
            self.decisions_path = os.path.join(out_dir, f"decisions{suffix}.jsonl")
            self.episodes_path = os.path.join(out_dir, f"episodes{suffix}.jsonl")
            self.frames_dir = os.path.join(out_dir, "frames")
            self.enabled = True
        except Exception:
            self.enabled = False

    # -- 内部 ---------------------------------------------------------------

    def _append(self, path, row):
        try:
            line = json.dumps(row, ensure_ascii=False)
        except Exception:
            self._errors += 1
            return
        try:
            with self._lock, open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            self._errors += 1

    @staticmethod
    def _frontier_world_pos(tsdf_planner, frontier, agent_pts):
        """Frontier.position 是**体素坐标**，要转 habitat 世界坐标。

        转法照抄 `tsdf_planner.py:495-499`：
            normal = pos * voxel_size + vol_origin[:2] ; 补上当前楼层高度 ; → habitat

        ★ 高度取 `agent_pts[1]` 不是 `agent_pts[-1]`（A100 卡 47 实测修正）。
          `tsdf_planner` 那里写的是 `pts[-1]`，但它在 `:448` **先做过
          `pos_habitat_to_normal(pts)`** —— normal 帧 z 朝上，所以 [-1] 才是高度。
          这里拿到的 `agent_pts` 是**未转换的 habitat 帧**（y 朝上），
          主循环 `run_goatbench_evaluation.py:149` 的 `floor_height = pts[1]` 就是证据。
          取错会把 frontier 抬到离地 ~8 m ⇒ pathfinder 找不到路 ⇒ **regret_m 恒 None**。
        """
        try:
            import numpy as np

            normal = (
                np.asarray(frontier.position, dtype=float)
                * tsdf_planner._voxel_size
                + tsdf_planner._vol_origin[:2]
            )
            normal = np.append(normal, float(agent_pts[1]))   # ★ [1] 不是 [-1]
            try:
                from src.habitat import pos_normal_to_habitat
            except Exception:
                # 绕 x 轴 +90°，抄自 src/habitat.py。内联一份是为了让本模块
                # 脱离 SAGE 也能自测 —— 能 import 时一律以 SAGE 的为准。
                def pos_normal_to_habitat(pts):
                    return np.dot(pts, np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]))
            return pos_normal_to_habitat(normal)
        except Exception:
            return None

    @staticmethod
    def _snapshot_world_pos(snapshot, objects):
        """快照的世界坐标 = 其 cluster 内物体 bbox 中心的均值（habitat 帧）。

        ★ r1c 新增。与 `tsdf_planner.set_next_navigation_point` 对 SnapShot 的
          做法同源（那里取 cluster 物体中心的均值作 snapshot_center），
          区别只是这里不转体素、直接留在 habitat 世界坐标，好让
          `calc_agent_subtask_distance` 直接用。
        """
        try:
            import numpy as np

            cluster = list(getattr(snapshot, "cluster", []) or [])
            pts = []
            for obj_id in cluster:
                obj = (objects or {}).get(obj_id)
                if obj is None:
                    continue
                center = getattr(obj.get("bbox", None), "center", None)
                if center is None:
                    continue
                pts.append(np.asarray(center, dtype=float))
            if not pts:
                return None
            return np.mean(np.stack(pts), axis=0)
        except Exception:
            return None

    @staticmethod
    def _geodesic(world_pos, viewpoints, pathfinder):
        """到目标视点的测地距离 —— 用 SAGE 判成败的同一个函数，保证同源。"""
        if world_pos is None:
            return None
        try:
            from src.utils import calc_agent_subtask_distance

            return _finite(calc_agent_subtask_distance(world_pos, viewpoints, pathfinder))
        except Exception:
            return None

    # -- VLM 原始输入输出暂存 ------------------------------------------------
    # query_vlm_for_response 里 logging 完就把 outputs/reason 丢了，
    # 而它的返回值只有 (choice, n_filtered)。这里由钩子在丢弃前存一份。

    def stash_vlm_io(self, outputs=None, reason=None, parse_ok=None):
        if not self.enabled:
            return
        try:
            self._vlm_io = {
                "raw_response": _jsonable(outputs),
                "reason": _jsonable(reason),
                "parse_ok": parse_ok,
            }
        except Exception:
            self._errors += 1

    def _take_vlm_io(self):
        io = getattr(self, "_vlm_io", None)
        self._vlm_io = None
        return io or {"raw_response": None, "reason": None, "parse_ok": None}

    # -- 公开钩子 -----------------------------------------------------------

    def start_subtask(self, subtask_id="", scene_id="", episode_id="",
                      subtask_idx=-1, goal_type="", subtask_metadata=None,
                      num_step=-1):
        if not self.enabled:
            return
        try:
            meta = subtask_metadata or {}
            self._cur = {
                "subtask_id": str(subtask_id),
                "scene_id": str(scene_id),
                "episode_id": str(episode_id),
                "subtask_idx": int(subtask_idx),
                "goal_type": str(goal_type),
                "question": _jsonable(meta.get("question")),
                "goal_class": _jsonable(meta.get("class")),
                "num_step_budget": int(num_step),
                "t0": time.time(),
                "n_decisions": 0,
                "n_parse_ok": 0,
                "n_multi_cand": 0,
                "n_regret_pos": 0,
                "last_step": -1,
            }
            self._vlm_io = None
        except Exception:
            self._errors += 1
            self._cur = None

    def record_decision(self, cnt_step=-1, global_step=-1, agent_pts=None,
                        tsdf_planner=None, scene=None, subtask_metadata=None,
                        chosen=None):
        """★ 核心：把候选列表 + 选择 + oracle + regret_m 记下来。"""
        if not self.enabled:
            return
        try:
            meta = subtask_metadata or {}
            viewpoints = meta.get("viewpoints")
            pathfinder = getattr(scene, "pathfinder", None)
            io = self._take_vlm_io()

            candidates = []
            chosen_idx = None
            # frontier 的顺序就是 prompt 里 "Frontier Image i" 的 i
            #   —— eval_utils_gpt_goatbench.py:244 `f"Frontier Image {i}"` 按 enumerate 走，
            #      而 query_vlm_goatbench.py 传的是 `tsdf_planner.frontiers` 原序。
            frontiers = list(getattr(tsdf_planner, "frontiers", []) or [])
            sid_frames = (self._cur or {}).get("subtask_id", "")
            for i, fr in enumerate(frontiers):
                world = self._frontier_world_pos(tsdf_planner, fr, agent_pts)
                # 像素在 .feature；.image 只是 SAGE 内部文件名（跨 episode 重名）
                rel = None
                px = getattr(fr, "feature", None)
                if px is not None and sid_frames:
                    rel = f"{sid_frames}/frontier/{int(cnt_step):03d}_{i}.png"
                    if _save_frame(px, os.path.join(self.frames_dir, rel)) is None:
                        rel = None
                candidates.append({
                    "kind": "frontier",
                    "idx": i,
                    "image": rel,
                    "image_name": _jsonable(getattr(fr, "image", None)),
                    "image_save_failed": rel is None,
                    "save_error": _LAST_FRAME_ERROR[0] if rel is None else None,
                    "pos": _jsonable(world),
                    "geodesic_to_goal": self._geodesic(world, viewpoints, pathfinder),
                })
                try:
                    if chosen is not None and fr is chosen:
                        chosen_idx = i
                except Exception:
                    pass

            chosen_kind = type(chosen).__name__ if chosen is not None else None
            is_frontier_choice = chosen_kind == "Frontier"

            # ★ r1c：把 Memory 快照也列成候选。
            #   旧版只列 frontier ⇒ 选 Memory 时 regret_m 恒为 None ⇒ 归因包
            #   （筛选条件 regret_m>0）把「误判收口」整类失败 100% 排除掉。
            #   实测 π_0 有 72% 的失败属于这一类（在中位 5.93 m 外宣告找到），
            #   却从未被诊断过。见 docs/STATUS.md §5。
            chosen_pos = chosen_idx          # 选中项在 candidates 列表里的下标
            snapshots = dict(getattr(scene, "snapshots", {}) or {})
            objects = getattr(scene, "objects", {}) or {}
            # query_vlm_for_response 返回的是**新构造**的 SnapShot，只有 .image
            # 与 scene.snapshots 的键一致，所以按 image 匹配。
            chosen_snap_id = (getattr(chosen, "image", None)
                              if chosen_kind == "SnapShot" else None)
            for j, (snap_id, snap) in enumerate(snapshots.items()):
                world = self._snapshot_world_pos(snap, objects)
                # ★ r1c: 快照也要落帧 —— 归因「为什么以为找到了」看的正是这张图。
                #   像素在 scene.all_observations[snap_id]（内存里的原始观测）。
                rel_s = None
                obs = getattr(scene, "all_observations", None) or {}
                px_s = obs.get(snap_id)
                if px_s is not None and sid_frames:
                    safe = str(snap_id).replace("/", "_")
                    rel_s = f"{sid_frames}/snapshot/{int(cnt_step):03d}_{safe}"
                    if not rel_s.endswith(".png"):
                        rel_s += ".png"
                    if _save_frame(px_s, os.path.join(self.frames_dir, rel_s)) is None:
                        rel_s = None
                candidates.append({
                    "kind": "snapshot",
                    "idx": j,
                    "image": rel_s,
                    "image_name": _jsonable(snap_id),
                    "image_save_failed": rel_s is None,
                    "save_error": _LAST_FRAME_ERROR[0] if rel_s is None else None,
                    "pos": _jsonable(world),
                    "geodesic_to_goal": self._geodesic(world, viewpoints, pathfinder),
                    "n_objects": len(list(getattr(snap, "cluster", []) or [])),
                })
                if chosen_snap_id is not None and snap_id == chosen_snap_id:
                    chosen_idx = j                    # 类内下标
                    chosen_pos = len(candidates) - 1  # 列表内位置

            # oracle：所有候选（frontier + snapshot）里测地距离最小的那个
            usable = [c for c in candidates if c["geodesic_to_goal"] is not None]
            oracle_best, regret_m = None, None
            if usable:
                best = min(usable, key=lambda c: c["geodesic_to_goal"])
                oracle_best = {"kind": best["kind"], "idx": best["idx"]}
                if chosen_pos is not None and 0 <= chosen_pos < len(candidates):
                    d_chosen = candidates[chosen_pos]["geodesic_to_goal"]
                    if d_chosen is not None:
                        regret_m = round(d_chosen - best["geodesic_to_goal"], 4)

            agent_d = self._geodesic(agent_pts, viewpoints, pathfinder)
            row = {
                "schema": SCHEMA_DECISION,
                "subtask_id": (self._cur or {}).get("subtask_id", ""),
                "scene_id": (self._cur or {}).get("scene_id", ""),
                "goal_type": (self._cur or {}).get("goal_type", ""),
                "question": (self._cur or {}).get("question"),
                "step": int(cnt_step),
                "global_step": int(global_step),
                "agent_pos": _jsonable(agent_pts),
                "agent_geodesic_to_goal": agent_d,
                "n_candidates": len(candidates),
                "n_frontiers": len(frontiers),
                "n_snapshot_candidates": len(snapshots),
                "n_snapshots": len(getattr(scene, "snapshots", {}) or {}),
                "candidates": candidates,
                "chosen": {"kind": chosen_kind, "idx": chosen_idx},
                # 选了 Snapshot 意味着"我认为已经找到了" —— 卡 37 的 M1 机制
                "chose_snapshot": chosen_kind == "SnapShot",
                "oracle_best": oracle_best,
                "regret_m": regret_m,
                "raw_response": io["raw_response"],
                "reason": io["reason"],
                "parse_ok": True if io["parse_ok"] is None else bool(io["parse_ok"]),
            }
            self._append(self.decisions_path, row)

            if self._cur is not None:
                self._cur["n_decisions"] += 1
                self._cur["last_step"] = int(cnt_step)
                if row["parse_ok"]:
                    self._cur["n_parse_ok"] += 1
                if len(candidates) >= 2:
                    self._cur["n_multi_cand"] += 1
                if regret_m is not None and regret_m > 0:
                    self._cur["n_regret_pos"] += 1
        except Exception:
            self._errors += 1

    def record_abort(self, cnt_step=-1, outcome=OUTCOME_ABORT_PARSE, detail=""):
        """★ 缺口 C：被 break 掉的 subtask 也要留痕，否则它凭空消失。"""
        if not self.enabled:
            return
        try:
            io = self._take_vlm_io()
            self._append(self.decisions_path, {
                "schema": SCHEMA_DECISION,
                "subtask_id": (self._cur or {}).get("subtask_id", ""),
                "scene_id": (self._cur or {}).get("scene_id", ""),
                "step": int(cnt_step),
                "aborted": True,
                "abort_outcome": outcome,
                "abort_detail": str(detail)[:400],
                "raw_response": io["raw_response"],
                "reason": io["reason"],
                "parse_ok": False if outcome == OUTCOME_ABORT_PARSE else io["parse_ok"],
            })
            if self._cur is not None:
                self._cur["pending_abort"] = outcome
        except Exception:
            self._errors += 1

    def end_subtask(self, success_by_distance=None, success_by_snapshot=None,
                    agent_subtask_distance=None, n_steps=-1, n_snapshots=-1,
                    n_frames=-1):
        if not self.enabled:
            return
        try:
            cur = self._cur or {}
            abort = cur.get("pending_abort")
            if abort:
                outcome = abort
            elif bool(success_by_distance):
                outcome = OUTCOME_SUCCESS
            elif n_steps >= 0 and cur.get("num_step_budget", -1) > 0 \
                    and n_steps >= cur["num_step_budget"] - 1:
                outcome = OUTCOME_FAIL_TIMEOUT
            else:
                outcome = OUTCOME_FAIL_WRONG_PLACE

            self._append(self.episodes_path, {
                "schema": SCHEMA_EPISODE,
                "subtask_id": cur.get("subtask_id", ""),
                "scene_id": cur.get("scene_id", ""),
                "episode_id": cur.get("episode_id", ""),
                "subtask_idx": cur.get("subtask_idx", -1),
                "goal_type": cur.get("goal_type", ""),
                "question": cur.get("question"),
                "goal_class": cur.get("goal_class"),
                "outcome": outcome,
                "success_by_distance": None if success_by_distance is None
                                       else bool(success_by_distance),
                "success_by_snapshot": None if success_by_snapshot is None
                                       else bool(success_by_snapshot),
                "final_distance": _finite(agent_subtask_distance),
                "n_steps": int(n_steps),
                "num_step_budget": cur.get("num_step_budget", -1),
                "n_decisions": cur.get("n_decisions", 0),
                "n_parse_ok": cur.get("n_parse_ok", 0),
                "n_multi_cand": cur.get("n_multi_cand", 0),
                "n_regret_pos": cur.get("n_regret_pos", 0),
                "n_snapshots": int(n_snapshots),
                "n_frames": int(n_frames),
                "wall_clock_s": round(time.time() - cur.get("t0", time.time()), 2),
                "recorder_errors": self._errors,
            })
        except Exception:
            self._errors += 1
        finally:
            self._cur = None
            self._vlm_io = None


# ---------------------------------------------------------------------------
# 单例：钩子从这里拿，避免在 SAGE 里到处传对象

_RECORDER = None


def get_recorder():
    global _RECORDER
    if _RECORDER is None:
        tag = os.environ.get("NAVFORGE_RECORD_TAG", "")
        _RECORDER = DecisionRecorder(run_tag=tag)
    return _RECORDER


# ---------------------------------------------------------------------------

def _selftest():
    import tempfile

    ok, fail = 0, 0

    def check(name, cond):
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print("  [FAIL] %s" % name)

    # 1) 不配目录 = 彻底关闭，且所有方法安全
    r = DecisionRecorder(out_dir="")
    check("未配置时 enabled=False", r.enabled is False)
    r.start_subtask(); r.record_decision(); r.record_abort(); r.end_subtask()
    check("未配置时调用不抛", True)

    with tempfile.TemporaryDirectory() as d:
        r = DecisionRecorder(out_dir=d)
        check("配置后 enabled=True", r.enabled is True)

        # 2) 全是垃圾入参也不许抛
        r.start_subtask(subtask_id="s0", subtask_metadata={"question": "q"}, num_step=50)
        r.record_decision(cnt_step=0, agent_pts=None, tsdf_planner=None,
                          scene=None, subtask_metadata=None, chosen=None)
        check("垃圾入参不抛", True)

        # 3) oracle / regret_m 用假对象算对
        class Frontier:            # ★ 类名必须叫 Frontier —— 记录器按
            def __init__(self, pos, img):   #   type(chosen).__name__ 判断类型
                self.position, self.image = pos, img

        class _Planner:
            _voxel_size = 0.1

            def __init__(self, frs):
                import numpy as np
                self.frontiers = frs
                self._vol_origin = np.array([0.0, 0.0, 0.0])

        class _PF:
            pass

        import numpy as np
        far = Frontier(np.array([100.0, 0.0]), "f0.png")
        near = Frontier(np.array([10.0, 0.0]), "f1.png")
        planner = _Planner([far, near])

        # 用真实换算：normal = pos*0.1 → far=(10,0,0), near=(1,0,0)
        # geodesic 用桩：直接返回 x 坐标绝对值（habitat 变换后 x 不变）
        # ⚠ 必须打在**本模块的类对象**上 —— `python -m` 下本模块是 __main__，
        #   再 import 一次会拿到第二份副本，打在那上面对这里无效。
        orig = DecisionRecorder._geodesic
        DecisionRecorder._geodesic = staticmethod(
            lambda world_pos, vp, pf: None if world_pos is None else abs(float(world_pos[0])))
        try:
            r.start_subtask(subtask_id="s1", num_step=50)
            r.record_decision(cnt_step=3, agent_pts=[0.0, 0.0, 0.0], tsdf_planner=planner,
                              scene=_PF(), subtask_metadata={"viewpoints": []}, chosen=far)
        finally:
            DecisionRecorder._geodesic = orig

        rows = [json.loads(x) for x in open(os.path.join(d, "decisions.jsonl"))]
        last = rows[-1]
        check("记下两个候选", last["n_candidates"] == 2)
        # image 现在是**落帧相对路径**（无 feature 就是 None）；
        # SAGE 内部文件名挪到 image_name
        check("候选保留 SAGE 文件名", last["candidates"][0]["image_name"] == "f0.png")
        check("无 feature 时不落帧", last["candidates"][0]["image"] is None)
        check("oracle 选中更近的那个", last["oracle_best"]["idx"] == 1)
        check("regret_m = 10 - 1 = 9", abs(last["regret_m"] - 9.0) < 1e-6)
        check("chosen 索引正确", last["chosen"]["idx"] == 0)

        # 3c) ★ r1c：选 Memory 时也要算出 regret（旧版恒为 None）
        class SnapShot:                      # 类名必须叫 SnapShot
            def __init__(self, image, cluster):
                self.image, self.cluster = image, cluster

        class _Box:
            def __init__(self, c): self.center = c

        import numpy as _np
        # 两个快照：near 在 x=1（离目标近），far 在 x=20（远）
        snaps = {"near.png": SnapShot("near.png", [1]), "far.png": SnapShot("far.png", [2])}
        objs = {1: {"bbox": _Box(_np.array([1.0, 0.0, 0.0]))},
                2: {"bbox": _Box(_np.array([20.0, 0.0, 0.0]))}}

        class _Scene:
            snapshots = snaps
            objects = objs
            pathfinder = None

        planner3 = _Planner([])              # 没有 frontier，只有快照候选
        orig3 = DecisionRecorder._geodesic
        DecisionRecorder._geodesic = staticmethod(
            lambda world_pos, vp, pf: None if world_pos is None else abs(float(world_pos[0])))
        try:
            r.start_subtask(subtask_id="s_snap", num_step=50)
            # 选了远的那个 far.png ⇒ regret 应为 20 − 1 = 19
            r.record_decision(cnt_step=2, agent_pts=[0.0, 0.0, 0.0], tsdf_planner=planner3,
                              scene=_Scene(), subtask_metadata={"viewpoints": []},
                              chosen=SnapShot("far.png", [2]))
        finally:
            DecisionRecorder._geodesic = orig3
        rowsS = [json.loads(x) for x in open(os.path.join(d, "decisions.jsonl"))]
        lastS = rowsS[-1]
        check("快照进了候选列表", lastS["n_snapshot_candidates"] == 2)
        # ★ 快照落帧：给 _Scene 挂 all_observations 才会存图
        import numpy as _np4
        class _Scene2:
            snapshots = snaps
            objects = objs
            pathfinder = None
            all_observations = {"near.png": (_np4.random.rand(360,360,4)*255).astype("uint8"),
                                "far.png":  (_np4.random.rand(360,360,4)*255).astype("uint8")}
        orig4 = DecisionRecorder._geodesic
        DecisionRecorder._geodesic = staticmethod(
            lambda world_pos, vp, pf: None if world_pos is None else abs(float(world_pos[0])))
        try:
            r.start_subtask(subtask_id="s_snapframe", num_step=50)
            r.record_decision(cnt_step=5, agent_pts=[0.0,0.0,0.0], tsdf_planner=planner3,
                              scene=_Scene2(), subtask_metadata={"viewpoints": []},
                              chosen=SnapShot("far.png", [2]))
        finally:
            DecisionRecorder._geodesic = orig4
        rw = [json.loads(x) for x in open(os.path.join(d, "decisions.jsonl"))][-1]
        sc = [c for c in rw["candidates"] if c["kind"] == "snapshot"]
        check("快照帧落盘成功", all(not c["image_save_failed"] for c in sc))
        check("快照帧路径含 subtask", sc[0]["image"].startswith("s_snapframe/snapshot/"))
        check("快照帧文件存在", os.path.isfile(os.path.join(d, "frames", sc[0]["image"])))
        check("保留 SAGE 原文件名", sc[0]["image_name"] in ("near.png", "far.png"))
        check("选 Memory 也算出 regret", lastS["regret_m"] is not None)
        check("regret = 20 - 1 = 19", abs((lastS["regret_m"] or 0) - 19.0) < 1e-6)
        check("oracle 指向更近的快照", (lastS["oracle_best"] or {}).get("idx") == 0)
        check("chose_snapshot 标记正确", lastS["chose_snapshot"] is True)

        # 4) abort 要留痕，且 outcome 由它决定
        r.start_subtask(subtask_id="s2", num_step=50)
        r.record_abort(cnt_step=1, outcome=OUTCOME_ABORT_PARSE, detail="bad format")
        r.end_subtask(success_by_distance=False, n_steps=1)
        eps = [json.loads(x) for x in open(os.path.join(d, "episodes.jsonl"))]
        check("abort 写进 episodes", eps[-1]["outcome"] == OUTCOME_ABORT_PARSE)

        # 5) 撞满步数 → timeout，不是 wrong_place
        r.start_subtask(subtask_id="s3", num_step=50)
        r.end_subtask(success_by_distance=False, n_steps=49)
        eps = [json.loads(x) for x in open(os.path.join(d, "episodes.jsonl"))]
        check("撞满步数判 timeout", eps[-1]["outcome"] == OUTCOME_FAIL_TIMEOUT)

        # 6) 成功
        r.start_subtask(subtask_id="s4", num_step=50)
        r.end_subtask(success_by_distance=True, n_steps=12, agent_subtask_distance=0.4)
        eps = [json.loads(x) for x in open(os.path.join(d, "episodes.jsonl"))]
        check("成功判 success", eps[-1]["outcome"] == OUTCOME_SUCCESS)

        # 7) inf 距离不能进 json
        check("inf → None", _finite(float("inf")) is None)

        # 8) VLM 原始输出暂存后取出即清空
        r.stash_vlm_io(outputs="Frontier Image 1", reason="hallway", parse_ok=True)
        io1 = r._take_vlm_io()
        io2 = r._take_vlm_io()
        check("stash 取出正确", io1["raw_response"] == "Frontier Image 1")
        check("stash 取一次就清空", io2["raw_response"] is None)

    print("selftest: %d/%d" % (ok, ok + fail))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    raise SystemExit(_selftest() if a.selftest else
                     (print("只有 --selftest；实际记录由 patches/0002 挂钩子调用") or 0))
