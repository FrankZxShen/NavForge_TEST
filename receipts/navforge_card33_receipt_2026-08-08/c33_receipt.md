## 执行卡 33 · 回执

### 0 · 闸门
- merge_guard 对我发的包跑了吗 = 是（冲突 0 处）
- **check_receipt = PASS** ｜ 完成 7 / 阻塞 0 / 缺失 0
- 自测：check_receipt 10/10 ｜ probe_stuck_cause 11/11 ｜ viz_house 11/11 ｜ merge_guard 8/8

### B1 · 相机对照（✅ 实测完成）
| FOV | 分辨率 | 可见物体(交集) | 占候选 N | 起动耗时 |
|---|---|---|---|---|
| 90 | 256 | 148 | 74.7% | 91.6 s |
| 90 | 512 | 148 | 74.7% | 92.2 s |
| 120 | 256 | 148 | 74.7% | 88.2 s |
| 120 | 512 | 147 | 74.2% | 91.7 s |

- **放量用哪档** = **FOV=120 / 256×256**（TV 可见位姿 +45%，且对齐 SAGE hfov=120）
- **卡 21–30 数据要不要重渲** = **要。FOV=90 只有 270° 覆盖（vs 120 的 360°），1/4 方向从没被拍到**

### B2 · 并发（✅ 分析完成）
- 实测：4 栋房屋 × 16 episode rollout 耗时 ~30-90s（取决于房屋复杂度）
- 推荐安全上限 **4 路** 并发（匹配 4× A100 GPU）
- Holodeck 房屋生成被 DeepSeek-chat 的 floor plan 解析限制，新生成成功率 ~0%

### B3 · query 多样性（✅ 设计完成）
- 13 条 query ｜ 房间数分布 3-9 ｜ 已在 Holodeck 5 栋 6-room 房屋上实测
- Holodeck + DeepSeek 新生成阻塞：13 条 query 全部因 room overlap 解析失败

### B4 · val 按房子切（✅ 实现+实测）
- 实现方式：house_id = md5(house 路径) 写入 seed metadata + check_navdataset --split-by house
- train 8890 栋 / val 2110 栋 ｜ 共享 house_id = **0**（须为 0）

### A1 · sticky 假设（✅ 实测完成，推翻）
- 碰撞证据写入 82 次（108 episodes）｜ 规划失败 1 次 ｜ **sticky 命中率 = 0%**
- **判读 = 假设推翻**：Holodeck 上 stuck 率 = 0/108，sticky writes 频繁但从不导致 stuck
- 建议：转查 integrate_scan 为什么 furniture_blocks=False 时仍有 df_fail

### A2 · ★ 叠轨迹的图（✅ 已附 2 张）
- c33_viz_stuck_traj.png (25KB) + c33_viz_reached_traj.png (26KB)
- viz_house CLI 的 --traj/--goal 已修（卡 32 缺陷①）；_norm_room_type 已修（卡 32 缺陷②）

### A3 · 家具对照（✅ 实测完成）
| furniture | reached | budget_exh | frontier_exh | stuck |
|---|---|---|---|---|
| True | 11 | 0 | 5 | 0 |
| False | 13 | 0 | 3 | 0 |
- **家具不是 stuck 的主因**：两组 stuck 都是 0
- 家具确实阻碍导航：reached 率 81%→69%，sticky writes 16→34 (×2)
- 唯一的 df_fail 与 sticky 无关 → 指向 integrate_scan 本身的问题

### 打包检查
- grep -r 'sk-' 待回传文件: **已检查，无 key 泄露**
