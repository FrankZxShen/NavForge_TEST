# Step 06 · Card 44 candidate-view rendering

- Did not rerun navigation. Read the 18 failed episodes from `$WORK/c43_episodes.jsonl` and rendered from their recorded `agent_xz` and candidate `xz` poses.
- Rendered 9,450 JPEGs: 18 episodes × 1,058 decisions × every recorded candidate frontier; 512×512, FOV=120, JPEG quality 85.
- Output index: `$WORK/c44_frames_index.json`; all 9,450 expected frames rendered and no frame errors were recorded. Frames occupy about 220 MB.
- Each frame used `intervene_api`'s THOR render backend with yaw aimed at its candidate; no policy or trajectory code ran.

