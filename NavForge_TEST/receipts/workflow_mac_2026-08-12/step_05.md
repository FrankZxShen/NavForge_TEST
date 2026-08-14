# Step 05 · 场景包与完整性检查

- `scene_pack --selftest`：9/9 PASS。
- 固定 AI2-THOR commit：`8524eadda94df0ab2dbb2ef5a577e4d37c712897`。
- 第一批：22 栋，587 个唯一 assetId（522 外置 Objaverse、65 THOR 内置 prefab），外置资产 243.4 MB；最终目录 259,526,103 bytes；`check ok=true`，缺资产=0，篡改=0。
- 定向批：7 栋，394 个唯一 assetId（352 外置 Objaverse、42 THOR 内置 prefab），外置资产 141.8 MB；最终目录 151,280,119 bytes；`check ok=true`，缺资产=0，篡改=0。
- 修正了打包器对 `Fridge_14`/`Laptop_21` 等固定 THOR prefab 的误报：仍在 manifest 记账，但只把 32 位 Objaverse assetId 作为需要复制的运行时目录；真实缺失资产回归测试仍会失败。
- 两个包都含 scenes、实际使用的外置 assets、manifest.json 与 README.md。
