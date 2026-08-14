# Step 05 · 验收与打包

- 独立 JSON 复算：42/42 PASS；覆盖四臂各 100 行、SPL/SR、成功-only path_ratio/SoftSPL、失败 SPL=0、40 条干预预算、经验来源、house hash 和 split 不相交。
- 自测：bake-off 16/16、metric-fix PASS、intervene_api 11/11、agent_gate_cite PASS、pack_receipt PASS。
- 边界：`reference_body.py` 与 SAGE 的 `git diff --exit-code` 通过；本卡上层文件无 `ai2thor` import；`git diff --check` 通过。
- secret：本卡交付文件的字面 `sk-` 扫描 0 命中；全树实际 key 形态 `sk-[A-Za-z0-9_-]{20,}` 0 命中。
- 清单：打包前和打包时均 PASS；bakeoff 9/9、指标 3/3，2/2 段完成，0 blocked、0 missing；tar 内 check JSON `outcome=PASS`。
- tar：90 个成员；工作区与仓库副本 SHA-256 均为 `f0c02dda2223fe582ec93f05274b3ad9eb8595e650cd7c20dac4f0b814937695`。
- 首次完成但预算不等的正式结果未被解释；保留 `$WORK/c42_bakeoff_unequal_budget.json` 作为 blocker 审计，不纳入清单主结果。
