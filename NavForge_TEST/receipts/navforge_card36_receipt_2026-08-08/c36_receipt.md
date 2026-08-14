## 执行卡 36 · 回执

### 语料
- ProcTHOR 数据集：完整（10,000 train + 1,000 val + 1,003 test = 12,003 栋）
- 筛查：扫 300 ｜ 可用 175（58.3%）｜ 剔除原因：房间<3 (124), 类别<8 (50)
- 房间类型分布：bedroom 307, bathroom 220, living room 217, kitchen 175
- 常见类别：painting, bed, dresser, diningtable, chair, garbagecan, toilet, houseplant, television
- **语料库入库 184 栋 ｜ verify = PASS**

### 渲染
- 起法 = Procedural+CreateHouse ｜ **metadata["fov"] = 120.0** ✅（要 120）
- 起动 11 s（vs Holodeck 的 91s）｜ ProcTHOR 资产快得多
- **Thor CreateHouse 失败**：ProcTHOR-10k 格式不兼容（materials 是 string，THOR 要 MaterialProperties）
- 数据闸门 N/A ｜ shared_house_id N/A

### ★ 训练
- **阻塞**：依赖 Thor 渲染产出 CG-DATA
- verl 目录存在（SAGE/Evolution/verl, NavForge_TEST/verl_patch/build/verl）

### 卡 37 的输入
- **阻塞**：依赖训练

### 关键发现
- FOV=120 确认传递到 Controller metadata ✅（卡 34 的 1.056 疑问结案：FOV 传到 THOR 了，seg 检测不受 FOV 影响才是原因）
- ProcTHOR 启动快 8×（11s vs 91s）
- **ProcTHOR-10k 格式需要转换层**：materials/proceduralParameters/colors 都是 string，THOR 要结构化对象

### 闸门
- corpus verify PASS ｜ check_receipt = PARTIAL（渲染/训练/卡37输入 blocked）｜ merge_guard 0
