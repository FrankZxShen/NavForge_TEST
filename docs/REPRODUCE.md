# NavForge_TEST · 本地复现手册

> 机器: A100 40GB ×3, CUDA 12.8, Kernel 6.8
> 基准: 原 H100 机器 (driver mismatch → torch CPU, 与原机一致)
> 更新时间: 2026-07-24

---

## 0. 环境就绪状态

| 组件 | 路径 | 状态 |
|------|------|:----:|
| NavForge_TEST | `/workdir/szx/NavForge_TEST` | ✅ |
| Infinigen | `/workdir/szx/infinigen` | ✅ |
| UE 5.5.4 | `/workdir/szx/UE5.5.4` | ✅ |
| SPEAR | `/workdir/szx/spear_workspace/spear` | ✅ |
| DINOv2 | `/workdir/szx/Models/dinov2-base` | ✅ |
| conda: spear-env | torch 2.13, transformers, pyarrow, sklearn, tqdm, modelscope | ✅ |
| conda: infinigen | bpy 4.2.0, shapely, trimesh | ⚠️ 缺 pxr |
| GPU | 3× A100 40GB | ✅ |
| Vulkan | nvidia_icd.json | ⚠️ 需 export |

### 已修复的配置

- `user_config_editor.yaml`: 两处 `/PATH/TO` 已替换为实际路径
- `CLIENT_INTERNAL_TIMEOUT_SECONDS`: 60→180 (适配重场景)
- `env.sh`: 环境变量一键加载脚本

### 不可用的功能

| 功能 | 原因 | 影响 |
|------|------|------|
| `extract_scene_geometry.py` | 缺 pxr (USD Python bindings) | **不影响 10 个已有场景**（configs/ 下有全部提取结果）；仅影响对新 Infinigen 场景做几何提取 |
| torch CUDA | 驱动太旧 (CUDA 12.8 < cu130) | 与原机一致，DINOv2 走 CPU 约 1-2min/96 图 |
| lookahead RGB 重新生成 | 需 UE 运行中采集 | **已有分析结果可读**（parquet/csv/json 均完整）；但若要从头跑 predict_outcome.py 需先生成 RGB |

---

## 1. 环境初始化（每次新 shell 执行一次）

```bash
source /workdir/szx/NavForge_TEST/env.sh
conda activate spear-env
```

`env.sh` 内容:
```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export NAVFORGE_OUT=/workdir/szx/NavForge_TEST/results
export OUTCOME_ENCODER=/workdir/szx/Models/dinov2-base
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/workdir/szx/NavForge_TEST/code/tools:$PYTHONPATH
```

---

## 2. 复现路线（三层，由易到难）

### 🟢 第 1 层：验证已有分析结果（立即可做，无需 UE）

所有 Phase 0 分析产物均在 `results/branches/` 下：

```bash
cd /workdir/szx/NavForge_TEST/code/sim
source /workdir/szx/NavForge_TEST/env.sh
conda activate spear-env
```

| # | 实验 | 查看方式 | 关键文件 |
|---|------|---------|---------|
| 1.1 | Gate(i): U 预测 Spearman | 读已有报告 | `results/branches/outcome_report_Multi_lookahead.json` |
| 1.2 | Gate(ii): blindspot 分类 AUC | 读已有报告 | `results/branches/analyze_report_Multi.json` |
| 1.3 | 多场景 LOSO | 读已有报告 | `results/branches/pooled_loso_report.json` |
| 1.4 | H1' 检验 (ridge_bootstrap) | 读已有报告 | `results/branches/h1_report.json` |
| 1.5 | H1' 检验 (deep_ensemble) | 读已有报告 | `results/branches/h1_report_deepens.json` |
| 1.6 | 全量预测数据 | pandas 读取 | `results/branches/pooled_loso_predictions.csv` (576 行 OOF) |
| 1.7 | 决策点分析 | pandas 读取 | `results/branches/h1_decision_points_deepens.csv` (144 决策点) |

**快速验证 H1' 结论:**
```bash
cd /workdir/szx/NavForge_TEST/code/sim
python -c "
import json
r = json.load(open('/workdir/szx/NavForge_TEST/results/branches/h1_report_deepens.json'))
print(f'H1弱形式: Spearman(OPE,regret)={r[\"spearman_bs_regret\"]:.3f}, p={r[\"p_bs_regret\"]:.4f}')
print(f'H1强形式: AUC(conf→fail)={r[\"auc_conf_fail\"]:.3f}')
print(f'裁决: {r[\"verdict\"]}')
"
```

### 🟡 第 2 层：从已有 parquet 数据重新跑分析（无需 UE，需要 DINOv2 编码）

> ⚠️ 需要 look-ahead RGB 图像。当前 results/branches/ 下**没有** rgb/ 子目录。
> 需要先通过 UE 生成（见第 3 层），或从原机器拷贝 `<NAVFORGE_OUT>/branches/rgb/`。

**如果有 RGB 图像**，执行:

```bash
cd /workdir/szx/NavForge_TEST/code/sim
source /workdir/szx/NavForge_TEST/env.sh
conda activate spear-env

# 1) DINOv2 编码 + ridge 回归
python predict_outcome.py --tag Multi --obs lookahead

# 2) 结构性失败分类 + blindspot 分析
python analyze_outcome.py --tag Multi

# 3) 10 场景留一法（需要全部场景的 lookahead 图）
python pooled_loso_outcome.py

# 4) H1' 检验（含深度集成不确定度）
python pi_blindspot_h1.py --uncertainty deep_ensemble

# 5) H1' 检验（ridge bootstrap 对比）
python pi_blindspot_h1.py --uncertainty ridge_boot

# 6) 可视化
python viz_branches.py --tag Multi
```

### 🔴 第 3 层：UE 全流水线（需要 GPU + Vulkan headless）

#### 3.0 前置检查

```bash
# 确认 UE 可执行
test -x /workdir/szx/UE5.5.4/Engine/Binaries/Linux/UnrealEditor && echo "UE OK" || echo "UE MISSING"
# 确认 Vulkan
test -f /usr/share/vulkan/icd.d/nvidia_icd.json && echo "Vulkan OK" || echo "Vulkan MISSING"
# 确认 SPEAR 已编译
test -f /workdir/szx/spear_workspace/spear/cpp/unreal_projects/SpearSim/SpearSim.uproject && echo "SPEAR OK"
```

#### 3.1 平台演示（一个场景端到端）

以 M1 场景为例:

```bash
# 步骤 1: 离线几何提取 (infinigen env)
conda activate infinigen
cd /workdir/szx/NavForge_TEST/code/pipeline
# 注意: 如下步骤需要 pxr，当前环境缺失。
# 但 M1/Multi/Trap1-9 的提取结果已在 configs/ 目录，可跳过:
ls /workdir/szx/NavForge_TEST/configs/geom_*.csv     # 几何分类
ls /workdir/szx/NavForge_TEST/configs/wall_boxes_*.csv   # 墙盒
ls /workdir/szx/NavForge_TEST/configs/furniture_obst_*.csv # 家具障碍

# 步骤 2: UE 导入 + 构建 Level (spear-env)
conda activate spear-env
source /workdir/szx/NavForge_TEST/env.sh

# 2a. 从 debug_0000 模板复制 Level
python /workdir/szx/NavForge_TEST/code/tools/run_editor_script.py \
  --script /workdir/szx/NavForge_TEST/code/pipeline/dup_template.py

# 2b. 导入 Infinigen USD + 建墙/家具障碍/光照
python /workdir/szx/NavForge_TEST/code/tools/run_editor_script.py \
  --script /workdir/szx/NavForge_TEST/code/pipeline/build_level_infinigen.py \
  -- --usd /workdir/szx/infinigen/outputs/my_export/export_scene.blend/export_scene.usdc \
  --tag M1 --walls /workdir/szx/NavForge_TEST/configs/wall_boxes_M1.csv \
  --furniture /workdir/szx/NavForge_TEST/configs/furniture_obst_M1.csv \
  --lightlm 1200

# 步骤 3: NavMesh 构建 + 渲染验证 (game mode)
python /workdir/szx/NavForge_TEST/code/sim/navmesh_on_infinigen.py --tag M1
python /workdir/szx/NavForge_TEST/code/sim/render_topdown.py --tag M1
python /workdir/szx/NavForge_TEST/code/sim/embodied_rollout.py --tag M1

# 步骤 4: A* 路径规划 (infinigen env)
conda activate infinigen
python /workdir/szx/NavForge_TEST/code/pipeline/astar_navplan.py --tag M1
```

#### 3.2 科学数据采集

```bash
conda activate spear-env
source /workdir/szx/NavForge_TEST/env.sh
cd /workdir/szx/NavForge_TEST/code/sim

# 门洞检测 + 关门封堵配置
python find_doorways.py --tag M1
# 手动创建 blockers_M1.json（或用已有 configs/blockers_M1.json）

# 分支采样 (hard world, intent waypoints)
python build_branches.py --tag M1 --dps 12 --wpmode euclid \
  --blockers /workdir/szx/NavForge_TEST/configs/blockers_M1.json

# Look-ahead 观测采集
python capture_lookahead.py --tag M1 \
  --blockers /workdir/szx/NavForge_TEST/configs/blockers_M1.json

# 第 2 层的分析脚本即可运行
python predict_outcome.py --tag M1 --obs lookahead
python analyze_outcome.py --tag M1
```

#### 3.3 批量处理多场景

```bash
# 手动方式：对每个场景重复 3.1-3.2
# 自动化方式：（需要先修改 batch_remaining_scenes.sh 的 hash↔tag 映射）
bash /workdir/szx/NavForge_TEST/code/orchestrators/batch_remaining_scenes.sh
```

---

## 3. 跨场景 LOSO（10 场景混合训练）

**前提**: 所有 10 场景都有 `branches_<tag>.parquet` + look-ahead RGB 图像。

```bash
conda activate spear-env
source /workdir/szx/NavForge_TEST/env.sh
cd /workdir/szx/NavForge_TEST/code/sim

python pooled_loso_outcome.py
# 输出: results/branches/pooled_loso_report.json
#       results/branches/pooled_loso_predictions.csv
#       results/branches/pooled_loso_viz.png
```

---

## 4. H1' 检验（blindspot ↔ π 失败）

```bash
conda activate spear-env
source /workdir/szx/NavForge_TEST/env.sh
cd /workdir/szx/NavForge_TEST/code/sim

# 深度集成不确定度（推荐）
python pi_blindspot_h1.py --uncertainty deep_ensemble

# Ridge bootstrap（对照）
python pi_blindspot_h1.py --uncertainty ridge_boot

# 输出: results/branches/h1_report_*.json
#       results/branches/h1_decision_points_*.csv
#       results/branches/h1_viz_*.png
```

---

## 5. Phase 1 旋钮户型验证（纯 Python，无需 UE）

```bash
conda activate infinigen
source /workdir/szx/NavForge_TEST/env.sh

# 结构 QC 自检（检测器逻辑标定）
cd /workdir/szx/NavForge_TEST/code
python tools/phase1_structure_qc.py --selftest
# 预期: ALL PASS (C0)

# 户型生成器验证（45 户型）
python tools/phase1_structure_qc.py --validate-floorplans
# 预期: ALL PASS

# 工程指标回归
python tools/phase1_metrics.py --regress
```

---

## 6. 环境缺陷与 workaround 汇总

| 缺陷 | 严重度 | Workaround |
|------|:------:|-----------|
| 缺 `pxr` (USD Python) | 🔴 P0-新场景 | 已有 10 场景提取结果在 configs/；如需新场景：从源码编译 USD 或找预编译 wheel |
| 缺 look-ahead RGB 图像 | 🟡 P1 | 需 UE 生成（`capture_lookahead.py`），或从原机器拷贝 `results/branches/rgb/` |
| torch CUDA 不可用 | 🟢 P3 | DINOv2 CPU 推理 ~1-2min/96 图，与原机一致 |
| 驱动旧 (CUDA 12.8 < cu130) | 🟢 P3 | 不影响功能，仅 torch 回退 CPU |

---

## 7. 关键文件索引

| 用途 | 路径 |
|------|------|
| 环境变量 | `/workdir/szx/NavForge_TEST/env.sh` |
| UE 配置 | `/workdir/szx/NavForge_TEST/code/sim/user_config_editor.yaml` |
| 环境变量示例 | `/workdir/szx/NavForge_TEST/code/sim/user_config_editor.yaml.example` |
| 已有分析报告 (Multi) | `results/branches/analyze_report_Multi.json` |
| 已有 LOSO 报告 | `results/branches/pooled_loso_report.json` |
| 已有 H1' 报告 (deep_ensemble) | `results/branches/h1_report_deepens.json` |
| 全量 OOF 预测 | `results/branches/pooled_loso_predictions.csv` |
| 各场景提取结果 | `configs/wall_boxes_*.csv`, `configs/furniture_obst_*.csv` |
| 各场景门洞/封堵 | `configs/doorways_*.json`, `configs/blockers_*.json` |
