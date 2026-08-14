# Step 01 · Holodeck 场景生成

- 10 条不同自然语言 query，每条执行 3 次；每栋由独立子进程生成并退出。
- 30 次尝试：22 栋成功，8 栋失败。
- 成功场景逐栋立即 `corpus add --tag c43_holodeck`；真哈希见 `$CORPUS/manifest.jsonl`。
- 成功场景房型组合共 12 种。单栋成功生成平均 182.2 秒（3.04 分钟）。
- 8 次失败均发生在 `floor_plan`：6 次 `Room polygons must not overlap.`，2 次 `No vertex of a room can be inside another room.`。
- 全部逐栋原始阶段、报错、query、耗时与模型记账在 `$WORK/c43_generation.jsonl`；不中断、不覆盖。
- corpus verify：404 条、missing=0、corrupt=0；`c43_holodeck` 为 22 栋。
