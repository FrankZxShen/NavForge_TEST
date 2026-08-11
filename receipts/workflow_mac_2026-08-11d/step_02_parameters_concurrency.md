# Step 02 · 参数化与 episode 级并发

- 新 CLI 默认值：`--n-train-houses 40`、`--n-holdout 100`、`--experience-limit 20`。
- `prepare_split` 与 `run_bakeoff` 不再把 active train=2、holdout=20、experience=4 写死；训练候选仍按预注册公式固定每房 2 条，随后 1 条 paired intervention。
- 并发：`ThreadPoolExecutor`，硬上限 24；只提交完整 `_load_run` episode，`FrontierBody.rollout` 内部决策不并发。
- Controller：每个 episode task 新建并独占 backend/THOR Controller，完成后关闭，无跨线程共享。
- Qwen：单请求 timeout 90 秒、最多 3 次、指数退避 `1.5 * 2**attempt`；遥测用 lock 聚合，不记录 key。
- 结果按提交序号还原，保证 holdout 逐 house 配对不受异步完成顺序影响。
- 本机 FIFO 启动压力下，多个 Controller 同时进入 `open()` 可无超时挂住；因此只对 `backend.load` 加窄锁，加载完成后的完整 episode 仍保持并发。每个 Controller 的 start/action receive timeout 都为 90 秒。
- 首次正式跑审计发现旧目标保留回退会把两条干预降成 `1 add + 0 move`，该结果判无效并保留审计副本。现改为同一 corpus house、同一 distractor、固定角度序列中的精确 1 米目标移动；目标实例与起点可达性均需验证，失败则硬失败，绝不换 house 或降预算。
- 已在已知失败 hash `8d16b2d24467` 上复现“原移动后目标消失”，新回退实测位移 0.9999999 m，realized=`1 add + 1 move`，目标仍可达。
