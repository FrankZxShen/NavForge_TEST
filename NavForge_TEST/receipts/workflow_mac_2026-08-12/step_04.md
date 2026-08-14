# Step 04 · 按失败原因定向生成

- 三类最终失败原因各执行 5 次独立 Holodeck 生成尝试，共 15 次；成功 7 栋、失败 8 栋。
- 类 1：成功 1/5，house `88b55f7797d1`；4 次 `floor_plan` 顶点包含失败。
- 类 2：成功 3/5，houses `182e0995398b`, `8174b4dd5b52`, `d41aec0bcf1b`；2 次分别为内角约束、房间不共享边。
- 类 3：成功 3/5，houses `3a8557347be4`, `ffdd8b1213bd`, `a4475029f463`；2 次 `floor_plan` 顶点包含失败。
- 成功场景逐栋立即 `corpus add --tag c43_targeted`，manifest 同时记录 failure_reason、原始 query 与 job id。
- 中间 14 条失败轨迹时形成的前两类 recipe 已直接用于生成；最终刷新到 18 条后新增第 3 类，再原样补做 5 次。没有中间转换器，也没有改写 recipe 来提高生成率。
- 所有成功与失败的逐次映射、原始报错均在 `$WORK/c43_generation.jsonl`。
