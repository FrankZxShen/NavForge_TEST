# Step 08 · Card 44 targeted generation and scene pack

- Excluded the three known Card 43 degenerates before packing: `1b973ba98375`, `70653f399e96` (one reachable position each), and `06509a064376` (`GetReachablePositions` bounds error). Exclusion ledger: `$WORK/c44_excluded_degenerate.json`.
- Used each visual cluster's verbatim short recipe for five independent Holodeck requests, immediately adding successes with corpus tag `c44_targeted`.
- Generated 14/15 scenes. The sole failure was a `floor_plan` `ValueError`: `No vertex of a room can be inside another room.` It is retained unchanged in `$WORK/c44_generation.jsonl`.
- Built `$WORK/c44_scene_pack`: 14 scenes, 488 unique asset IDs, 435 copied assets, 184.0 MB assets. `scene_pack check` passed: 0 missing scenes, 0 missing assets, 0 tampered assets.

