# Ubuntu Agent 接力卡：W4 之后做什么

> 给“小孩型”Agent：按顺序执行。每过一关再走下一关，不要跳步。  
> 当前终点：找清 W4 问题并准备 semantic v3；**不批量造房，不训练**。

## 1. 先记住 W4 结论

```text
工程实验：PASS
主要导航效果：没有改善
可靠小收益：每个 episode 少约 0.73 次决策
风险：semantic 卡停 max=108，FBE max=16
语义真正改变选点：只有 1.78%（约 4,495 次）
```

- SR：83.41% → 83.13%，少成功约 19 条，不显著。
- SPL：只增加 0.00135，置信区间跨 0。
- 结论：语义通道接通了，但当前策略太弱，也可能产生极端打转。

## 2. 两条路同步进行

W4 诊断和 Holodeck 下载互不依赖，可以同时做：

```text
路线 A：诊断 W4 → 设计 semantic v3
路线 B：下载 Holodeck/Objathor → 只准备环境
```

路线 B 允许：

- 创建独立的 `holodeck` Python 3.10 环境；
- 克隆 Holodeck 并记录 commit；
- 下载 ProcTHOR-10K、Holodeck base data、assets、annotations、features；
- 安装固定 AI2-THOR 和 Holodeck 依赖；
- 完成 ProcTHOR W3-a。

执行路线 B 前先检查磁盘空间，并把下载日志写入工作目录。完整命令见
[`UBUNTU_HOLODECK_PREBATCH_CHECKLIST.md`](UBUNTU_HOLODECK_PREBATCH_CHECKLIST.md)。

注意：所有 Holodeck 依赖必须装在独立环境，不能污染 `sagenav`。

## 3. 现在仍然禁止做

- 不批量调用 DeepSeek。
- W4/v3 闸门通过前，不调用 DeepSeek 生成场景。
- 不运行 `generate_multi_scenes` 或 `generate_variants`。
- 不训练。
- 不直接在 121 栋测试建筑上反复调 alpha。
- 不关闭全连通、alpha=0 或健康闸门来强行过关。

下载完成只代表“积木到货”，不代表允许开始造房。

## 4. 路线 A：只诊断，不改代码

输入 tag：

```text
baseline = _d8v2_fbe
treatment = _d8v2_sem
null = _d8v2_sem_a0
```

请读取原始 W4 产物，生成：

```text
out_stage_a/stage_a/w4_diagnosis.md
out_stage_a/stage_a/w4_diagnosis.json
```

必须检查：

1. 找出 semantic 卡停最高的 20 条 episode。
2. 统计 `stuck > 10`、`> 20`、`> 50` 的数量和建筑分布。
3. 找出 `max stuck=108` 的直接原因：
   - frontier 来回切换？
   - 选了不可达点？
   - 语义压过了明显更短的几何路径？
   - 数据或日志错误？
4. 找出至少改变过一次 FBE 选点的 episode。
5. 按改变次数分桶：
   - 0 次
   - 1 次
   - 2–3 次
   - 4–10 次
   - >10 次
6. 每桶比较：
   `reached / SPL / path_len / n_decisions / stuck / regret`。
7. 检查第一次语义分歧：
   FBE选择、semantic选择、几何成本、lift、已观察物体和后续结果。
8. 按建筑、目标类别和观察物体类别汇总正负效果。

统计必须以**建筑**为独立单位，不能把同一栋楼的 episode 当成很多栋楼。

## 5. Agent 的汇报格式

```markdown
## W4 诊断结果

- max stuck=108 根因：
- 受影响建筑/类别：
- 改变过选点的 episode 数：
- changed 条件下 semantic 更好/更差：
- 1.78% 改变率低的原因：
- 建议修复：
- 产物路径：
- 当前是否允许设计 v3：YES/NO
```

诊断完成后停下来汇报，不要同时修改策略。

路线 B 的下载可以继续，不需要因为路线 A 停止汇报而中断。

## 6. 第二任务：划分开发集和最终测试集

用户确认诊断后再做。

```text
原 60 栋：只构建语义先验
121 栋的一部分：policy-dev，可调 v3
剩余建筑：final-test，锁住不看
```

要求：

- 按建筑划分；
- 使用固定 hash/seed；
- 把建筑名单和算法写入 manifest；
- final-test 在 v3 冻结前禁止查看结果。

## 7. semantic v3 的最低要求

根据诊断选择，不要盲目增大 alpha。优先考虑：

- 只在几何代价接近时让语义打破平局；
- 语义证据不足时退回 FBE；
- 加防振荡/重复切换保护；
- 使用一段轨迹的累计语义记忆；
- 增加 `p99.9`、`stuck>10` 和 worst-20 尾部闸门。

v3 必须先在 `policy-dev` 调试，再冻结代码和参数，最后只跑一次 `final-test`。

## 8. 什么时候才能使用已经下载好的 Holodeck

必须同时满足：

- [ ] `max stuck=108` 已解释并修复；
- [ ] v3 工程闸门通过；
- [ ] final-test 的 SR/SPL 有可信改善；
- [ ] alpha=0 仍精确复现 FBE；
- [ ] ProcTHOR W3-a 通过。

满足后才能继续：

```text
Holodeck + DeepSeek 单场景 smoke
→ 单场景重新进入 NavForge
→ paired-intervention harness
→ 再讨论批量生成
→ 最后才训练
```

Holodeck 可以提前下载，但单场景生成必须等这些条件满足。

## 9. 同步下载汇报格式

```markdown
## Holodeck 同步下载

- 独立环境：PASS/FAIL
- Holodeck commit：
- ProcTHOR JSON 数量：
- base data：PASS/FAIL
- assets：PASS/FAIL
- annotations：PASS/FAIL
- features：PASS/FAIL
- W3-a：PASS/FAIL
- 日志路径：
- 是否调用过 DeepSeek：必须为 NO
```

## 10. 工作纪律

- 先读代码和产物，再执行。
- 修改前说明原因，修改后运行测试和 `git diff --check`。
- 不删除旧 W4 产物，不复用旧 tag。
- 不写入或打印 API key。
- 下载可以并行；代码修改、实验和生成不要并发混在一起。
- 不提交、不推送，除非用户明确要求。
