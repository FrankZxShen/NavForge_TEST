# 卡 39 · Step 06 · 最终回归与交付

- 时间：2026-08-11（Asia/Singapore）
- 状态：**PASS**
- 打包闸门：**PASS**（4/4 section，9/9 item，缺失 0，阻塞 0）
- tar 成员：**81**
- tar：`receipts/_tarballs/navforge_card39_receipt.tar.gz`
- SHA-256：`8d0d7b3f336789eeb997735907a0fda30de11d2ff6a1992b9fd4ad2cdd00b1db`

## 最终回归

- `intervene_api --selftest`：PASS（11/11）。
- `thor_render_poses --selftest`：PASS。
- `check_navdataset --selftest`：PASS（17/17）。
- 最终 `$WORK/CG-DATA-RT`：11/11 数据闸门 PASS；train 900 / val 422；共享 house 0。
- `derive_facts --selftest`：PASS；最终事实重新派生并覆盖 `$WORK/split_facts.json`。
- `pack_receipt --selftest`：PASS。
- 修改过的 Python 文件：`py_compile` PASS。
- 关键 JSON：可解析；`git diff --check` PASS。

第一次正式打包被闸门拒绝，因为调用时未导出 `$CORPUS`，清单的“语料”段无法展开。
补上真实 corpus 路径后重跑同一闸门通过；没有使用 `--allow-fail`，也没有修改清单或阈值。
