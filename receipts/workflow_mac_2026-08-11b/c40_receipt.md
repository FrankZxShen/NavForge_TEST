## mac 卡 40 · 回执

### 甲-1 切分
- 两目录拆好没 = **是** ｜ NavDataset train/val = **1100/222** ｜ 与索引一致 = **是**
- 60/15 episode，65/15 seed，Train/Val 共享 house = 0；参数分别为 `val_ratio=0` / `1.0`。

### 甲-2 ProcTHOR 入库
- 筛 **10,000** 栋 ｜ 可用 **6,066（60.66%）** ｜ **含 ≥2 卧室 200 栋 ｜ ≥2 卫生间 200 栋**
- 冻结入库 200 栋 `pt_scenes`；corpus verify = **PASS**。连同卡 40 的 100 个 grid base，最终 manifest 共 375 条、missing 0、corrupt 0。

### 甲-3 配对干预
- 编译了 **2** 条 spec ｜ 三臂各 **40** 组（S1/S2 各 20）｜ ignored_keys = **[]**
- 干预前后可测差异（reachable / semantic）= **40/40 / 40/40 个处理臂**
- 处理/安慰剂实际强度：spawn **240/240**，move **40/40**，40/40 组可比。
- **动作是“改房子”不是“挑房子” = 是**；每组显式 arm house_id 相同且全部来自 corpus manifest。
- S2 边界：ProcTHOR 无 `office`，20/20 组明确 shortfall；每臂实现卧室/厨房/客厅各 3 个、共 9 个 room-aware 家具，不用替代房型冒充完整实现。

### 甲-4 ★ 效率指标（项目首次）
- **SPL=0.200991 ｜ path_ratio=3.465365 ｜ backtrack_rate=0.321411 ｜ SR=0.388889**
- SoftSPL=0.226624 ｜ wasted_steps=11.166667；36 episode / 6 栋真实 ProcTHOR。
- 用的 π = **冻结 semantic_v3**
- **regret_m 是几何后悔 = 是** ｜ regret_positive=**2188** ｜ 取值数=**95**
- 2,226 条逐决策恒等式全部通过：`chosen frontier→target − min(candidate frontier→target)`；full-map oracle 只在事后评分使用。

### 乙线 ★★ 栅格 bake-off
- 四臂各跑了 **50** 个训练世界，并共享 50 个留出世界 ｜ 同预算 = **是**（每栋每臂 18 格 / 1.0368 m²）
- **path_ratio：随机 2.1604 ｜ 多样性 2.8782 ｜ regret 2.1604 ｜ 诊断 2.1604**
- 95% CI：随机 `[1.9644,2.3562]` ｜ 多样性 `[2.5012,3.2402]` ｜ regret `[1.9554,2.3618]` ｜ 诊断 `[1.9616,2.3586]`
- **诊断臂赢了没 = 否**；diagnosed−random 配对差 0，CI `[0,0]`，Wilcoxon p=1.0，0 胜/50 平/0 负；`diagnosed_beats_random=0` 原样交付。
- 几何 regret 明确不含 `agent→frontier`；7,712 条恒等式最大误差 0，正值 7,347、不同值 956。

### 丙线 Holodeck on mac
- 装起来了没 = **入口可达 API 初始化** ｜ Objaverse 资产 = **真实 mesh 0.0 GB；支持数据 0.475 GB；官方整包 23.177 GB**
- **崩在第几步 / 什么报错 = 第 3 步 LLM API 初始化；缺 `OPENAI_API_KEY` 的 Pydantic ValidationError**
- 生成的房子 stock ai2thor 能加载 = **未生成，未测** ｜ conformance = **未运行 /11**
- **objectType 仍是 Undefined 吗 = unknown（未生成、未测）**
- 独立先决问题：本机 stock `ai2thor==5.0.0` 缺 `ai2thor.hooks.ProceduralAssetHookRunner`；未下载 23.177 GB 整包，未用历史/示例房屋替代。

### 冻结与闸门
- `reference_body.py` 只读；SAGE 未修改；所有现有闸门参数保持原值。
- `intervene_api` 契约 11/11；`selftest_body` 43/43；`c40_grid_bakeoff` 7/7；`thor_efficiency` 6/6。
