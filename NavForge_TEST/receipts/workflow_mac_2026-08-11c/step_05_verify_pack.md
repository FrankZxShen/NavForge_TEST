# Step 05 · 验收、脱敏与打包

- `intervene_api --selftest`：11/11，PASS；未改任何闸门。
- Card 41 bake-off 自测：7/7；credentials 自测：3/3；原引用闸门自测：PASS；pack 自测：PASS。
- 清单机器验收：4 段完成 / 0 阻塞 / 0 缺失，PASS。
- 冻结边界：`reference_body.py` 和 `SAGE/nav_dataset.py` 均零 diff；Card 41 上层工具无直接 `ai2thor` import。
- 凭据扫描：Card 41 新产物与本轮逐步回执中原始敏感前缀子串命中 0；全 `$WORK + receipts/` 的 credential-shape 候选命中 0。全目录朴素短子串扫描另有 131 行既存假阳性（如物体名 `desk-*` 与历史回执扫描说明），逐条按候选连续长度脱敏分类，最长不足凭据形状，未发现 key。
- tar：91 个文件；未含 `API_KEY`、`.navforge` 或 credentials 私密文件；内部 credential-shape 候选 0。
- tar SHA-256：`f1d7d6842bbc091942fd21b52e1acac59e076e2c4bb9aedd6fb071bbd06f6bbb`。
- `$WORK/navforge_card41_receipt.tar.gz` 与 `receipts/_tarballs/navforge_card41_receipt.tar.gz` 哈希一致。
