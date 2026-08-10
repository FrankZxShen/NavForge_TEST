# SAGE 数据契约

> 2026-08-05 · 卡 20 T3 · 只读分析，不写代码
> 源码：`SAGE/pipeline_trajectory_and_render.py` + `SAGE/batch_process_interiorgs.py`

---

## 一、目录树（batch_process_interiorgs.py 产出）

```
CG-DATA-InteriorGS/                    # --output_root
├── 0001_839920/                       # scene_id = basename(scene_dir)
│   ├── temp_trajs/                    # 临时，生成后删除
│   ├── traj_0000/
│   │   ├── poses.jsonl               # 每行一个位姿（t, pixel_uv, views{front/left/right}）
│   │   ├── topdown_path.png          # 俯瞰路径图
│   │   ├── point_0/
│   │   │   ├── front.png             # 256×256 RGB
│   │   │   ├── left.png
│   │   │   └── right.png
│   │   ├── point_1/ ...
│   │   └── traj_0000.json            # 可选：EQA 问答对
│   ├── traj_0001/ ...
│   └── ...
```

出处：`pipeline_trajectory_and_render.py:695-698`（traj 目录）、`:828-829`（渲染保存）、`:958`（JSON 元数据）

---

## 二、从 poses.jsonl + 渲染图到 {problem, images, answer}

关键代码段：

### 2a. poses.jsonl 格式

`pipeline_trajectory_and_render.py:510-543` (`export_poses_jsonl_from_sampled`)：
```json
{"t": 0, "pixel_uv": [120, 340],
 "views": {
   "front": {"position": [1.5, 0.75, 2.3], "yaw": 0.52},
   "left":  {"position": [1.5, 0.75, 2.3], "yaw": -0.52},
   "right": {"position": [1.5, 0.75, 2.3], "yaw": 1.57}
 }}
```

### 2b. 渲染

`pipeline_trajectory_and_render.py:770-890` (`render_trajectories`):
- 读 `poses.jsonl` → 对每个 t，对 `ordered_views = ["front", "left", "right"]` 循环
- `Teleport` 到位姿 → 渲图 → 存 `point_{t}/{view}.png`
- validity check：最后一点的 front 视图必须检测到物体，否则标记 invalid（但仍保留文件）

### 2c. {problem, images, answer} 在哪里

`pipeline_trajectory_and_render.py:201`：
```python
user_prompt = f"Question: {question}\nImage: [IMAGE]\nContext: {objects}, {relations}\n..."
```

`pipeline_trajectory_and_render.py:950-958`（`traj_0000.json`）:
```python
json.dump({
    "question": question,
    "objects": objects,
    "relations": relations,
    "experience": experience,
    ...
}, ...)
```

**但 SAGE Evolution 侧（`config_low_mem_mixed.yaml`）读的是：**
```yaml
prompt_key: problem    # ← 对应 question
image_key: images      # ← 对应渲染图列表（point_0/front.png, point_0/left.png, ...）
answer_key: answer     # ← 对应 experience（文本）
data.train_files: /path/to/HM3D  # ← 纯离线读目录
```

出处：`examples/config_low_mem_mixed.yaml`（推断）

---

## 三、answer 是什么

**EQA（Embodied Question Answering）的导航经验文本。**

`pipeline_trajectory_and_render.py:201`：
```python
"Write an experience following: IF answering ... AND observing ... THEN prioritize this path."
```

Agent 不是输出导航动作，而是输出**语言化的导航经验**（"如果在卧室看到床则往左转"这样的规则文本），供 VLM 在推理时作为 prompt。

---

## 四、一条训练样本对应几张图

**3 × N 张**（N = 轨迹点数，通常 5–15）。

- 每个 point 渲 3 个视角（front / left / right，对齐 SAGE 的三视角配置）
- `side_yaw_offset_deg` 默认 60°
- 出处：`pipeline_trajectory_and_render.py:791`（`ordered_views = ["front", "left", "right"]`）

---

## 五、对我们意味着什么

1. **我们不需要 habitat-sim 仿真桥。** SAGE InteriorGS 流水线是在二维占据栅格上规划（`occ_W` / `free_mask`），不是 habitat pathfinder。
2. **我们需要的是**：(a) 场景的**二维占据栅格** (`occupancy.png` + `occupancy.json`) + (b) 一个**渲染器**（AI2-THOR 或 3DGS）来按位姿出图。
3. **Holodeck/ProcTHOR → AI2-THOR 原生渲染**，这一步"白送"（T2 验证）。
4. **导出器的输入**：占据栅格 + 可达位姿列表。导出器的输出：`poses.jsonl` + 渲染图。
