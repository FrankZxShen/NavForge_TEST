# Step 01 · path_ratio / SoftSPL 口径修正

- 状态：完成；产物 `$WORK/c42_metric_fix.json`。
- 聚合口径：`path_ratio` 与 `SoftSPL` 仅对成功 episode 求均值；失败单独计数；SPL 对全部 episode 求均值且失败为 0，作为主判据。
- 回归：成功 episode ratio=2.0，追加一条提前失败且 raw ratio=0.1 的 episode 后，成功限定均值仍为 2.0；PASS。
- 卡 41 重算：random 1.317308（n=7）｜ diversity 1.384954（n=6）｜ regret 1.274954（n=6）｜ diagnosed 1.377082（n=6）；四项均与卡 42 参考表精确一致。
- 纠正解释：卡 41 全 episode 口径让 diagnosed 看似最低 0.950126；成功限定后为 1.377082，差于 random 1.317308，原“效率优势”不存在。
- 自测：Card 41/42 bake-off 16/16；指标专用回归 PASS；`intervene_api` 11/11。
