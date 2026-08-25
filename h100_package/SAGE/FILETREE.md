# SAGE 文件树结构

> 已排除 macOS 元数据文件 `._*`、`.DS_Store`、`__pycache__`、`*.pyc`，以及二进制权重/图片/pkl 文件的深层展开。

```
SAGE/
├── README.md
├── LICENSE
├── .gitignore
├── setup.env
│
├── sam_l.pt                        # SAM-L 权重
├── yolov8x-world.pt                # YOLOv8x-World 权重
│
├── batch_process_interiorgs.py     # InteriorGS 数据批处理
├── process_HM3D_data.py            # HM3D 数据处理
├── process_InteriorGS_data.py      # InteriorGS 数据处理
├── pipeline_trajectory_and_render.py  # 轨迹+渲染 pipeline
│
├── run_aeqa_evaluation.py          # AEQA 评测入口
├── run_aeqa_llm_match_evaluation.py   # AEQA LLM-match 评测
├── run_goatbench_evaluation.py     # GoatBench 评测入口
│
├── cfg/                            # 评测配置
│   ├── concept_graph_default.yaml
│   ├── eval_aeqa.yaml
│   ├── eval_aeqa_41_train.yaml
│   ├── eval_aeqa_184_train.yaml
│   ├── eval_goatbench.yaml
│   ├── eval_r1b_discovery.yaml
│   ├── eval_r1b_pi0.yaml
│   ├── eval_r1b_piD.yaml
│   └── eval_r1b_piR.yaml
│
├── scripts/                        # 辅助脚本
│   ├── detection_service.py        # 检测服务
│   └── eval_launcher.py            # 评测启动器
│
├── Scripts/
│   └── System_Prompt.py            # 系统提示词
│
├── src/                            # 核心源码
│   ├── __init__..py
│   ├── const.py                    # 常量定义
│   ├── geom.py                     # 几何工具
│   ├── utils.py                    # 通用工具
│   ├── habitat.py                  # Habitat 环境封装
│   ├── tsdf_base.py                # TSDF 基础
│   ├── tsdf_planner.py             # TSDF 规划器
│   ├── hierarchy_clustering.py     # 层次聚类
│   ├── goatbench_utils.py          # GoatBench 工具
│   ├── scene_aeqa.py               # AEQA 场景
│   ├── scene_goatbench.py          # GoatBench 场景
│   ├── scene_goatbench_remote.py   # GoatBench 远程场景
│   ├── query_vlm_aeqa.py           # AEQA VLM 查询
│   ├── query_vlm_goatbench.py      # GoatBench VLM 查询
│   ├── eval_utils_gpt_aeqa.py      # AEQA GPT 评测工具
│   ├── eval_utils_gpt_goatbench.py # GoatBench GPT 评测工具
│   ├── logger_aeqa.py              # AEQA 日志
│   ├── logger_goatbench.py         # GoatBench 日志
│   │
│   └── conceptgraph/               # ConceptGraph 模块
│       ├── __init__.py
│       ├── ram_classes_4500.txt    # RAM 4500 类别
│       ├── scannet200_classes.txt  # ScanNet200 类别
│       │
│       ├── slam/                   # SLAM 相关
│       │   ├── __init__.py
│       │   ├── cfslam_pipeline_batch.py
│       │   ├── mapping.py
│       │   ├── streamlined_mapping.py
│       │   ├── realtime_mapping.py
│       │   ├── rerun_realtime_mapping.py
│       │   ├── r3d_stream_rerun_realtime_mapping.py
│       │   ├── gui_realtime_mapping.py
│       │   ├── slam_classes.py
│       │   └── utils.py
│       │
│       └── utils/                  # ConceptGraph 工具
│           ├── __init__.py
│           ├── general_utils.py
│           ├── geometry.py
│           ├── image.py
│           ├── ious.py
│           ├── pointclouds.py
│           ├── projutils.py
│           ├── structutils.py
│           ├── vis.py
│           ├── vlm.py
│           ├── ai2thor.py
│           ├── eval.py
│           ├── logging_metrics.py
│           ├── model_utils.py
│           ├── record3d_utils.py
│           ├── optional_rerun_wrapper.py
│           └── optional_wandb_wrapper.py
│
├── Evolution/                      # verl RL 训练框架 (fork)
│   ├── LICENSE
│   ├── Makefile
│   ├── Dockerfile
│   ├── Dockerfile.legacy
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── setup.py
│   │
│   ├── assets/
│   │   └── baselines.md
│   │
│   ├── scripts/
│   │   └── model_merger.py
│   │
│   ├── tests/
│   │   ├── check_license.py
│   │   ├── test_checkpoint.py
│   │   ├── test_dataproto.py
│   │   ├── test_dataset.py
│   │   └── test_dynamic_batch.py
│   │
│   ├── examples/                   # 训练示例脚本
│   │   ├── config.yaml
│   │   ├── config_low_mem.yaml
│   │   ├── config_low_mem_mixed.yaml
│   │   ├── runtime_env.yaml
│   │   ├── format_prompt/
│   │   ├── reward_function/
│   │   ├── baselines/
│   │   ├── android_gui_cookbook/
│   │   ├── infer_qwen_vl_from_ckpt.py
│   │   ├── qwen2_5_7b_math_grpo.sh
│   │   ├── qwen2_5_vl_3b_*.sh          # 3B 系列
│   │   ├── qwen2_5_vl_7b_*.sh          # 7B 系列 (grpo/dapo/cispo/gspo/sapo/reinforce)
│   │   ├── qwen2_5_vl_32b_*.sh         # 32B 系列
│   │   ├── qwen3_4b_math_grpo.sh
│   │   ├── qwen3_14b_dapo17k_dapo.sh
│   │   ├── qwen3_vl_2b_nav_v3_grpo.sh
│   │   ├── qwen3_vl_2b_nav_v3_grpo_mixed.sh
│   │   ├── qwen3_vl_4b_geo3k_grpo.sh
│   │   └── qwen3_vl_30b_geo3k_grpo.sh
│   │
│   └── verl/                       # verl 核心库
│       ├── __init__.py
│       ├── protocol.py
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   ├── monkey_patch.py
│       │   └── transformers/
│       │       ├── __init__.py
│       │       ├── flash_attention_utils.py
│       │       ├── qwen2_vl.py
│       │       └── qwen3_vl.py
│       │
│       ├── single_controller/
│       │   ├── __init__.py
│       │   ├── base/
│       │   │   ├── __init__.py
│       │   │   ├── decorator.py
│       │   │   ├── worker.py
│       │   │   ├── worker_group.py
│       │   │   └── register_center/
│       │   │       ├── __init__.py
│       │   │       └── ray.py
│       │   └── ray/
│       │       ├── __init__.py
│       │       └── base.py
│       │
│       ├── trainer/
│       │   ├── __init__.py
│       │   ├── config.py
│       │   ├── config.py.bak-0018
│       │   ├── core_algos.py
│       │   ├── data_loader.py
│       │   ├── main.py
│       │   ├── metrics.py
│       │   ├── ray_trainer.py
│       │   ├── ray_trainer.py.bak-0018
│       │   └── semantic_step_evaluator.py
│       │
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── dataset.py
│       │   ├── nav_dataset.py
│       │   ├── model_utils.py
│       │   ├── tokenizer.py
│       │   ├── flops_counter.py
│       │   ├── fsdp_utils.py
│       │   ├── seqlen_balancing.py
│       │   ├── torch_functional.py
│       │   ├── torch_dtypes.py
│       │   ├── py_functional.py
│       │   ├── ulysses.py
│       │   ├── checkpoint/
│       │   │   ├── __init__.py
│       │   │   ├── checkpoint_manager.py
│       │   │   └── fsdp_checkpoint_manager.py
│       │   └── logger/
│       │       ├── __init__.py
│       │       ├── logger.py
│       │       └── gen_logger.py
│       │
│       └── workers/
│           ├── __init__.py
│           ├── config.py
│           ├── fsdp_workers.py
│           ├── actor/
│           │   ├── __init__.py
│           │   ├── base.py
│           │   ├── config.py
│           │   └── dp_actor.py
│           ├── critic/
│           │   ├── __init__.py
│           │   ├── base.py
│           │   ├── config.py
│           │   └── dp_critic.py
│           ├── reward/
│           │   ├── __init__.py
│           │   ├── config.py
│           │   └── function.py
│           ├── rollout/
│           │   ├── __init__.py
│           │   ├── base.py
│           │   ├── config.py
│           │   └── vllm_rollout_spmd.py
│           └── sharding_manager/
│               ├── __init__.py
│               ├── base.py
│               ├── fsdp_ulysses.py
│               └── fsdp_vllm.py
│
├── data/                           # 数据
│   ├── hm3d_annotated_basis.scene_dataset_config.json
│   ├── aeqa_questions-41.json
│   ├── aeqa_questions-184.json
│   ├── scannet200_classes.txt
│   ├── goat_bench/
│   │   └── val_unseen/content/     # 36 个场景 JSON
│   └── goat_bench_val_split/
│       ├── discovery/content/      # 18 个场景 JSON (discovery 集)
│       └── heldout/content/        # 18 个场景 JSON (heldout 集)
│
├── results/                        # 评测结果
│   ├── exp_eval_goatbench_discovery_pi0/
│   │   ├── eval_pi0_discovery.yaml
│   │   ├── log_*.log               # 3 个分片日志
│   │   ├── n_*.json                # frame/snapshot 统计 (×9)
│   │   ├── spl_by_*.pkl            # SPL 指标 (×9)
│   │   ├── success_by_*.pkl        # 成功率指标 (×9)
│   │   ├── <scene>_ep_*/           # frontier/ + snapshot/
│   │   └── <scene>_<idx>/          # object_observations/
│   ├── exp_eval_goatbench_discovery_piD/
│   │   └── (同上结构)
│   └── r1b_piD_discovery/
│       ├── eval_r1b_piD.yaml
│       ├── log_*.log
│       ├── <scene>_ep_*/
│       └── <scene>_<idx>/
│
└── logs/
    └── run_all.log
```

## 概要

| 目录 | 说明 |
|------|------|
| `cfg/` | 评测 YAML 配置（AEQA / GoatBench / R1B） |
| `src/` | 核心源码：场景管理、VLM 查询、TSDF 规划、评测工具 |
| `src/conceptgraph/` | ConceptGraph SLAM + 工具库（mapping、几何、可视化） |
| `scripts/` | 辅助脚本（检测服务、评测启动器） |
| `Scripts/` | 系统提示词 |
| `Evolution/` | verl RL 训练框架 fork（含 Qwen2.5/3 VL 训练脚本） |
| `Evolution/verl/` | verl 核心：actor/critic/rollout/reward workers + FSDP + vLLM |
| `data/` | HM3D 场景配置、AEQA 问题集、GoatBench 场景 JSON |
| `results/` | GoatBench / R1B 评测结果（SPL、成功率、快照） |
| `logs/` | 运行日志 |
