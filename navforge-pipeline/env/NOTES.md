# 环境配置注意事项

## Conda 环境

### sagenav（评测环境）

```bash
conda create -n sagenav python=3.9
conda activate sagenav
pip install torch torchvision
pip install transformers>=4.57.0
pip install habitat-sim
pip install omegaconf
pip install open_clip
pip install ultralytics
```

### szxnzero（训练环境）

```bash
conda create -n szxnzero python=3.9
conda activate szxnzero
pip install torch torchvision
pip install transformers>=4.57.0
pip install vllm
pip install verl  # 或使用 verl overlay
```

## 隐性依赖

### EGL 配置

```bash
# 必须 unset，否则 habitat 找不到 GPU
unset __EGL_VENDOR_LIBRARY_DIRS
```

原因：`__EGL_VENDOR_LIBRARY_DIRS` 会覆盖 EGL 的 vendor 库搜索路径，导致 habitat 无法找到正确的 GPU 驱动。

### HuggingFace 离线模式

```bash
export HF_HUB_OFFLINE=1
```

原因：A100 机器可能没有外网访问权限，需要离线模式避免下载失败。

### Habitat 版本

需要与 habitat-sim 0.3.x 兼容的版本。检查方法：

```python
import habitat_sim
print(habitat_sim.__version__)
```

### verl overlay 的 PYTHONPATH 顺序

```bash
export PYTHONPATH=/path/to/verl_patch/build:$PYTHONPATH
```

overlay 必须在 PYTHONPATH 最前面，才能覆盖原版 verl 的文件。

### Python 解释器路径

训练和评测使用不同的 conda 环境：

```bash
PY_TRAIN=/path/to/conda/envs/szxnzero/bin/python
PY_EVAL=/path/to/conda/envs/sagenav/bin/python
```

### GPU 配置

```bash
TRAIN_GPUS=2,3      # 训练用的 GPU
EVAL_GPUS=1,2,3     # 评测用的 GPU
```

注意：GPU 0 可能被其他进程占用，需要根据实际情况调整。

## 常见问题

### CUDA device not found

```bash
unset __EGL_VENDOR_LIBRARY_DIRS
export HF_HUB_OFFLINE=1
```

### Habitat 找不到场景

检查 `scene_data_path` 配置是否正确。

### vLLM 启动失败

检查 GPU 内存是否足够，可能需要调整 `gpu_memory_utilization`。

### 权重加载失败

检查权重路径是否正确，`model.safetensors` 是否存在。
