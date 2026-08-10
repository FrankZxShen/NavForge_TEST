# Step 03 · 0.3 stub 上层链路回执

- 时间：2026-08-10
- 状态：**PASS**
- 解释器：`sagenav-mac` Python 3.9.23
- 源码修改：无

## 命令与结果

```text
python -m tools.stage_a.intervene_api --selftest
=> selftest PASS；内部契约验收 10/10

python -m tools.stage_a.intervene_api --backend stub --conformance
=> 10/10 —— 可当主力后端
```

## 决定性检查

| 检查 | 结果 |
|---|---|
| `spawned_in_semantics` | PASS |
| `intervention_changes_geodesic` | PASS；对照 6.86 m，处理 26.06 m |
| 出闭合词表的键被记入 `ignored_keys` | PASS；`make_it_cooler` 被拒绝并记账 |
| 同 seed 配对的对照测地一致 | PASS；6.865 m |

结论：上层 9 方法契约、配对语义与两条决定性闸门在纯 stub 上完整打通，
可以进入真实后端探测；本结果不能替代 THOR 或 SPEAR 的真实 conformance。

