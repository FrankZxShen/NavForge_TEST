# Step 03 · qwen3.7-flash 失败归因

- 18 条失败轨迹全部送入 qwen3.7-flash；18/18 返回合法 JSON，原文逐条追加在 `$WORK/c43_failures.jsonl`。
- prompt 为英文，未给预设失败类别；失败归因后再由模型自行聚类。
- 最终聚成 3 类，完整结构化原文及成员 episode 在 `$WORK/c43_failure_clusters.json`：

1. `The agent oscillates at the threshold of a narrow, visually ambiguous, or occluded doorway, failing to commit to entry due to perceptual barriers or lack of distinct landmarks.`
   - recipe: `A house where the target room is accessible only through a narrow, visually occluded or ambiguous doorway from the current location, often blocked by furniture or lacking distinct visual cues, causing the agent to repeatedly select frontiers that lead back into the same area or dead ends without successfully transitioning rooms.`
2. `The agent gets trapped in a local loop within a large, open, or featureless space (such as a living room, hallway, or bedroom) due to identical-looking paths, lack of landmarks, or deceptive layouts that prevent progress toward the target.`
   - recipe: `A house layout featuring large open spaces, long featureless corridors, or multiple identical-looking doorways/exits that create perceptual ambiguity, causing the navigation policy to oscillate between similar frontiers or explore unproductive areas without recognizing the correct path continuity or distinct landmarks needed for transition.`
3. `The agent fails to discover the target because it is trapped in a loop within a suite or adjacent rooms, completely ignoring the specific path to the target room which is hidden behind a blind spot or requires a convoluted route not immediately apparent from the current position.`
   - recipe: `A house layout where the target room is located in a blind spot relative to the agent's current exploration zone, accessible only via a non-obvious route (such as a dead-end suite exit or a path obscured by walls/furniture), leading the agent to repeatedly explore visible but unproductive frontiers while missing the critical transition point.`
- 非法 JSON=0，API 最终失败=0。
