# 卡 39 · Step 03 · A1 场景存根入语料库

- 时间：2026-08-11（Asia/Singapore）
- 状态：**PASS**
- corpus：`$WORK/corpus`
- tag：`rt_scenes`
- 存根：**75**（train 60 / val 15）
- 首次入库：**75**
- 重复跳过：**0**
- `corpus verify`：**PASS**（缺失 0 / 内容变化 0）

## house_id 校验

- `house_id` 来源：`corpus/manifest.jsonl` 的 `hash` 字段。
- 哈希口径：存根文件 SHA-256 的前 12 位，与 `corpus.py` 一致。
- 成功解析：**75/75**。
- 空 hash：**0**。
- 重复 scene：**0**。
- 场景到真实语料库哈希的映射写入 `$WORK/rt_scene_house_ids.json`，供 A2 使用。

抽样：`FloorPlan_Train10_1 -> 1e57e87a8493`。没有使用路径 MD5，也没有对空串求 hash。
