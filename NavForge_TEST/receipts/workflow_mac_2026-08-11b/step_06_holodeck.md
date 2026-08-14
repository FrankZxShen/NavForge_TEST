# Step 06 · 丙线 Holodeck on mac 复查

时间：2026-08-11 10:38–11:15 +08:00（未触及 2 小时 kill 线）

结论：**Python 仓库与隔离环境可以在这台 Apple Silicon Mac 装起来，但本轮在第 3 步 LLM API 初始化被缺失凭据阻断，未进入第 4 步物体放置。** 没有拿历史场景、示例场景或 ProcTHOR 场景冒充本轮生成结果。

## 1. 仓库与依赖

- 官方仓库：`/Users/zxshen/navforge_work/holodeck_mac/Holodeck`
- commit：`362b8ed948b867b69a72f1f9491f4caa88419bfc`
- 隔离环境：`/Users/zxshen/miniconda3/envs/holodeck-mac`，Python 3.10.20
- `ai2holodeck==0.0.2`，官方固定 `ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897`
- `torch==1.13.1` / `torchvision==0.14.1` 在 arm64 上可实际 import。

官方 `requirements.txt` 的若干依赖未锁版本，2026 年直接解析会先出现两条真实兼容性错误：

1. `transformers==5.15.0` 要求 PyTorch >=2.5，最终在 `tensor_parallel.py` 报 `NameError: name 'torch' is not defined`；
2. `moviepy==2.2.1` 已删除 `moviepy.editor`，Holodeck import 报 `ModuleNotFoundError: No module named 'moviepy.editor'`。

只在隔离环境内补了发布时期兼容 pin：`numpy==1.26.4`、`opencv-python==4.11.0.86`、`transformers==4.35.2`、`sentence-transformers==2.2.2`、`huggingface-hub==0.20.3`、`moviepy==1.0.3`；未修改 Holodeck 源码。修正后官方入口可通过模块导入和数据路径检查，抵达 API 初始化。`pip check` 仍把官方 `torch==1.13.1` 标记为当前平台不受支持，但实际 `import torch, torchvision` 成功；因此这里记为“入口可运行，有遗留 packaging 警告”，不伪装成完全无警告。

## 2. Objaverse 资产

从官方 R2 URL 做 HEAD 实测（不是文档估算）：

| 包 | 压缩下载 bytes | 本轮 |
|---|---:|---|
| `assets.tar` | 23,177,386,496（23.177 GB / 21.586 GiB） | **未下载** |
| `features.tar` | 388,221,440 | 已下载并解包 |
| `annotations.json.gz` | 9,740,343 | 已下载 |
| Holodeck base | 76,956,672 | 已下载并解包 |

支持数据在盘约 475,435,008 bytes（`du` 453 MiB）；`assets/` 是明确创建用于路径探测的空目录，真实 processed mesh 文件数为 0，故 **Objaverse 网格资产 = 0.0 GB**。

官方 `objathor.dataset.download_assets` 只接受 `--version/--path`，下载一个单体 `assets.tar`；上游 `upload_dataset.py` 也只发布 `annotations.json.gz`、`assets.tar`、`features.tar`，没有 per-UID processed asset 接口。因此官方路径不能只取子集。没有在未授权情况下下载 23.177 GB 整包。

## 3–4. LLM 与生成

当前进程环境里 `OPENAI_API_KEY`、`DEEPSEEK_API_KEY`、`ANTHROPIC_API_KEY`、`OPENROUTER_API_KEY` 均不存在。路径检查通过后，官方入口原始错误是：

```text
pydantic.error_wrappers.ValidationError: 1 validation error for OpenAIChat
__root__
  Did not find openai_api_key, please add an environment variable `OPENAI_API_KEY` which contains it, or pass `openai_api_key` as a named parameter. (type=value_error)
```

具体层级：**第 3 步，`ai2holodeck/generation/holodeck.py:70` 的 LLM API 初始化**。因此本轮未进入第 4 步 floor-plan/object placement，不能声称复现或否定卡 35 的 `object 0/7` 崩溃。

## 5–7. stock THOR、conformance、Undefined

- 新生成房屋：否；所以 stock THOR 加载按条件未运行。
- 本机 `thor-mac` 的 stock `ai2thor==5.0.0` 还存在一个独立先决问题：

```text
ModuleNotFoundError: No module named 'ai2thor.hooks'
```

  即 `from ai2thor.hooks.procedural_asset_hook import ProceduralAssetHookRunner` 失败；Holodeck 固定的旧 commit 包里该 hook 则存在。不能在没有新生成房屋时靠改包或历史样本跳过这点。
- conformance：未运行（0/11 仅表示没有执行，不是 0 条测试失败）。
- `objectType == Undefined`：**unknown / 未测量**。没有从旧回执或历史房屋外推。

## 卡尾模板

- 装起来了没 = **是（入口可达 API 初始化；有上述依赖兼容 pin 与 packaging 警告）** ｜ Objaverse 资产 **网格 0.0 GB；支持数据 0.475 GB；官方整包 23.177 GB**
- **崩在第几步 / 什么报错 = 第 3 步 LLM API 初始化；缺失 `OPENAI_API_KEY` 的 Pydantic ValidationError（原文见上）**
- 生成的房子 stock ai2thor 能加载 = **未生成，未测** ｜ conformance = **未运行 /11**
- **objectType 仍是 Undefined 吗 = unknown（未生成、未测）**

机器可读证据：`/Users/zxshen/navforge_work/c40_holodeck_probe.json`（4,636 bytes，JSON 校验通过）。

阻塞回执建议文本：

```text
丙 :: Holodeck mac 复查在第 3 步 LLM API 初始化被缺失 API credential 阻断；真实 Objaverse processed mesh 为 0 GB，官方 assets.tar 为 23,177,386,496 bytes 且 downloader 无子集参数；stock ai2thor 5.0.0 另缺 ai2thor.hooks.ProceduralAssetHookRunner :: 已装官方仓库 commit 362b8ed、独立 holodeck-mac 环境及 0.475 GB base/annotations/features；修正 unpinned transformers/moviepy/opencv/numpy 兼容性；用空 assets 目录只跨过路径检查并保留原始 ValidationError；未下载 23.177 GB 整包，未用历史/示例/ProcTHOR 房屋冒充生成。
```
