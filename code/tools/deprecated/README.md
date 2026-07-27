# deprecated/ — 已停用的 Stage A 首版脚本（**不要运行，不要据其结论行动**）

这三个脚本是 2026-07-27 Ubuntu 侧 Stage A 首次执行的产物。经审计（`logs/STAGE_A_AUDIT.md`），
它们的科学结论**全部不成立**：核心概念（把 navmesh island 当 dead-end）、参考执行体
（用了全局路径 oracle）、以及新判据（恒真的同义反复）三处都有致命缺陷，
且 A+B 反标定所要求的统计量（AUC / held-out / 阴性对照）根本没有实现。

保留它们只为溯源，**不作为任何结论的依据**。

| 文件 | 主要缺陷 | 详见 |
|---|---|---|
| `stage_a_hm3d_deadend.py` | island ≠ dead-end；`step_toward_nav` 内部调 `find_path`（全知 oracle）；无 AUC / 无 held-out | AUDIT §1 §3 §4 |
| `stage_a_navmesh_qc.py` | `passage_width` 恒为默认 1.0 → narrow 判据永不触发、shortcut 权重全同；重复定义 `load_scene`；重新引入 PI 已舍弃的 narrow 与已延期的 hub/shortcut | AUDIT §2 §6 |
| `stage_a5_new_criterion.py` | `is_trap` 恒为 True（`min(2r, 0.34) <= 0.34`）→ 对照组恒空、"验证"无信息量 | AUDIT §1 |

**替代实现**：`code/tools/stage_a/`（见 `stage_a/agent_protocol.md` 与 `REPRODUCE_STAGE_A.md`）。
