# H100 复现手册

> 本包直接从 A100 上**已经能跑的代码**拷贝而来，不需要打任何补丁。

---

## 1. 解包

```bash
tar xzf h100_package.tar.gz
cd h100_package
```

包内容：
```
navforge-pipeline/   # 训练/评测/归因脚本（setup.env 需重填路径）
SAGE/                # SAGE 源码（已含全部改动，直接可用）
code/                # stage_a 工具（eval_compare、sage_decisions 等）
envs/                # conda 环境导出
log_comparison/      # 参考训练 vs 失败训练的日志对比
```

---

## 2. 安装 conda 环境

```bash
conda env create -f envs/sagenav.yml      # habitat + 评测
conda env create -f envs/szxnzero.yml     # verl 训练 + vLLM
```

---

## 3. 下载模型权重

SAGE 需要两个预训练权重文件（本包不含，体积太大）：

```bash
cd SAGE
# SAM（1.2G）—— 场景理解用
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth -O sam_l.pt
# YOLO-World（142M）—— 目标检测用
# 来源：Ultralytics，具体 URL 见 SAGE README
```

---

## 4. 准备外部资源

### 4.1 HM3D 数据集
将 HM3D 场景数据放到某个目录，记住路径。

### 4.2 Qwen3-VL-2B-Instruct 权重
```bash
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct --local-dir <model_path>
```

### 4.3 credentials 文件
```bash
mkdir -p ~/.navforge
# 手动配置，格式参照 A100 上的同名文件
```

---

## 5. 配置 setup.env

```bash
cd navforge-pipeline
cp setup.env.example setup.env
```

编辑 `setup.env`，填入 H100 上的实际路径：
```
SAGE_SRC=<本包 SAGE/ 解压后的绝对路径>
HM3D_DIR=<HM3D 数据路径>
BASE_MODEL=<Qwen3-VL-2B-Instruct 路径>
PY_EVAL=<sagenav 环境 python 路径>
PY_TRAIN=<szxnzero 环境 python 路径>
GPU_EVAL=<评测 GPU>
GPU_VLLM=<vLLM GPU>
GPU_TRAIN=<训练 GPU，逗号分隔>
VLLM_PORT=31512
```

---

## 6. 运行

```bash
cd navforge-pipeline

# 训练
RUN=r1 ITER=1 MAX_STEPS=55 TARGET_EFF=6.0 SAVE_FREQ=5 bin/train.sh D

# 合并 checkpoint
RUN=r1 bin/merge_ckpt.sh D

# 评测
RUN=r1 bin/eval.sh piD heldout 1

# 归因
RUN=r1 FOCUS=recall bin/attrib.sh piD
```

---

## 7. 已知事项

- **SAGE 代码已包含全部改动**（包括 src/const.py 环境变量化、贪心解码等），无需打补丁
- `sam_l.pt` 和 `yolov8x-world.pt` 需要单独下载
- conda 环境在 H100 上可能需要根据 CUDA 版本调整 PyTorch
- `log_comparison/` 包含参考训练（784 步成功）和失败训练（7 步崩）的日志，供分析
