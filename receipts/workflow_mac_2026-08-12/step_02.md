# Step 02 · 冻结 π ObjectNav

- 策略：只读 `reference_body.py` + 冻结 `semantic_v3`；未修改冻结文件。
- 22 栋全部尝试加载；21 栋完成 THOR load，19 栋构造出 57 条 episode（每栋 3 条）。
- 结果：39 条成功、18 条失败。这里只记事实，不作判据、臂比较或显著性解释。
- 每条 episode 追加到 `$WORK/c43_episodes.jsonl`，保存每个 frontier 决策的附近物体、房间、候选方向、选择、结果及完整轨迹。
- 目标类别严格来自场景 JSON `object_name`，房间严格来自 `roomId`；每条均记 `thor_metadata_used_for_identity=false`。
- 失败记账：2 栋 THOR 可加载但只有 1 个 reachable position，未伪造零距离 episode；1 栋在 `GetReachablePositions` 报 reachable position beyond scene bounds。原始错误见 `$WORK/c43_load_failures.jsonl`。
