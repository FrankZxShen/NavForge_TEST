# Step 04 · Holodeck / Qwen 复查

- 状态：生成与加载成功；干预 conformance 负结果已原样记录。
- LLM：通过 OpenAI-compatible Chat 接口接入 `qwen3.7-flash`；探针 1/1 成功，完整生成 5 次调用、2,420 token，响应原文和凭据均未序列化。
- 资产：Objathor `2023_09_23` 官方包完整取得 23,177,386,496 bytes，并由官方 downloader 解包为 50,092 个资产目录（约 21 GiB）。首次流式下载在 14,529,265,664 bytes 处报 `requests.exceptions.ChunkedEncodingError: Connection broken: IncompleteRead(14529265664 bytes read, 8648120832 more expected)`；随后以逐块校验的 HTTP Range 续传完成，再交回官方工具解包。
- 生成：initialization、floor plan、walls、doors、windows、object selection、floor/wall/small-object placement、save scene 全部成功；保存 1 栋、14 个物体。
- 引擎：专用 Holodeck 环境使用项目固定的 AI2-THOR commit，`ProceduralAssetHookRunner` 可用；无需回退 stock `ai2thor 5.0.0`。
- 加载：生成场景经上层 `intervene_api` 成功加载；上层没有直接 import `ai2thor`。
- conformance：5/11。通过 load、reachable、geodesic、objects、category；失败为 spawn、spawn semantics、semantic growth、move、geodesic change、remove。
- 具体诊断：AI2-THOR metadata 中 29 个对象里，Holodeck 生成的 14/14 个对象 `objectType=Undefined`。生成没有崩溃；负结果发生在 `intervene_api_conformance`，因此不能把“能生成、能加载”解释成“可干预”。
- 三小时时限：未触发；`blocked=false`。
- 原始结构化产物：`$WORK/c41_holodeck.json`；场景：`$WORK/holodeck_mac/c41_generated/c41_holodeck_house.json`。
