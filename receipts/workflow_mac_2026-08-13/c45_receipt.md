# 卡 45 · 场景农场 · 补档回执（2026-08-13）

> **这不是一张新卡，是补档。** 卡 43/44 之后跑的场景农场（`recipe_farm.py`）产出的
> 55 栋场景、以及卡 44 那 14 栋定向场景，**此前一份都没进 git**。
> 本 tar 把它们的 scene JSON 与账本收进仓库，补上科学产物的缺口。
>
> ⚠ **只有 JSON，没有资产 GLB。** 1073 个 Objaverse 资产（491.7 MB）在
> `navforge_upload_2026-08-13.tar.gz` 里，走 scp，不进 git。

---

## 一、这个 tar 里有什么

| 内容 | 数量 | 说明 |
|---|---|---|
| `farm_scenes/*.json` | **55** | 农场两轮跑批的产物，**已在上传包里** |
| `c44_targeted/*.json` | **14** | 卡 44 视觉归因短 recipe 的产物，**★ 不在上传包里**，见 §四 |
| `farm_ledger.jsonl` | 91 行 | 每个 job 的 query / failure_reason / 失败栈 / 耗时 |
| `farm_config.json` | — | 农场配置（路径、recipe 来源、并发、超时） |
| `upload_pack_manifest.json` | — | 上传包 manifest 副本，用于反查 77 栋与资产的对应 |

**密钥核查**：`farm_ledger.jsonl` 91 行 `key_serialized` **全为 False**；
`grep -cE 'sk-[A-Za-z0-9]{10,}'` 在 ledger 与 config 上均为 **0**。

---

## 二、农场跑批结果

```
job 总数 91   →  成功 55   失败 36   （成功率 60.4%）
recipe 数 6（来自卡 43 与卡 44 的失败聚类）
```

**分两轮，中间修了离线加载：**

| 轮次 | 成功/总数 | 成功率 | `FileNotFoundError` |
|---|---|---|---|
| 第一轮 | 33 / 60 | 55% | **21** |
| 第二轮（修完） | 22 / 31 | **71%** | **0** |

### 失败归类（36 次）

| 类型 | 次数 | 性质 |
|---|---|---|
| `FileNotFoundError` + `SSLError CERTIFICATE_VERIFY_FAILED` | **21** | ★ 环境问题，已修 |
| `floor_plan` `ValueError: No vertex of a room can be inside another room.` | 8 | Holodeck 布局求解器固有失败，重试即可 |
| `BrokenPipeError` @ `wall_object_placement` | 1 | 偶发 |
| 其余 | 6 | 见 ledger `raw_error` |

### ★ 那 21 次失败的根因与修法

**权重本来就在本地**（CLIP 1.6 GB、SBERT 都能离线加载）——
挂的是 HuggingFace 的**联网校验**，握手失败把已缓存的权重也一起判死。

```python
env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
```

改完重跑，同类失败 **21 → 0**。`run_farm.sh` 的 preflight 现在会先跑 `check_weights`，
**不过就不让开跑**。详见 `SETUP_EXTERNAL.md` §3。

> **一个被数据否掉的猜想，记在这里免得再猜一次：**
> 我一度认为"长 recipe 更容易失败"。数据不支持 —— 51 词的 recipe 拿到 7/10，
> 而 0/10 与 1/9 的两个 recipe，失败**全是** `FileNotFoundError` 且**集中在跑批末尾**
> （约 20:27 网络中断）。**没有据此丢弃任何长 recipe。**

### 另一处修的（我自己的 bug）

`done_jobs()` 找的是 `status == "ok"`，而 `c43_pipeline` 写的是 `"generated"`
⇒ **续跑完全失效，33 栋会被整个重新生成**。修后实测识别到 33 栋（此前为 0）。
`_DONE_STATUS = ("generated", "existing", "ok")`。

---

## 三、这 69 栋的房型分布

```
房间数 中位 6（3–11）   实际放置物体 中位 84（37–321）

living room 53 ｜ bathroom 33 ｜ study 31 ｜ hallway 30 ｜ master bedroom 28
kitchen 28 ｜ bedroom 1 ×20 ｜ bedroom 2 ×20 ｜ dining area 19
walk-in closet 15 ｜ ensuite bathroom 13 ｜ hallway main 11
```

> ⚠ **数物体的口径**：场景 JSON 有 5 个 object 键，`objects` 已是大件总表，
> 与 `floor_objects` / `wall_objects` **重叠**。**正确口径 = `objects` + `small_objects`**；
> 五个键全加会得到虚高值（77 栋上是 116 vs 正确的 77）。

**有走廊、有多卧多卫、有套间** —— ProcTHOR 只有 4 种房型且没有走廊，这是换 Holodeck 的理由。

---

## 四、★ 上传包缺了 21 栋 —— 明确记在这里

`navforge_upload_2026-08-13.tar.gz` 的 77 栋 = **22 栋 `initial_` + 55 栋 `farm_`**。

**没有进去的：**

| 场景族 | 数量 | JSON 在哪 |
|---|---|---|
| `target_*`（卡 43 长 recipe 定向） | 7 | `receipts/_tarballs/navforge_card43_receipt.tar.gz` |
| `c44_*`（卡 44 **视觉**归因短 recipe 定向） | **14** | **本 tar 的 `c44_targeted/`** |

`c44_*` 这 14 栋是**唯一一批由"看图归因"而非"看坐标归因"驱动生成的场景** ——
按卡 44 的结果，视觉输入是三类失败原因里唯一长出语义内容
（`wrong functional areas`）的那一次。**从科学价值上讲不该漏。**

要补上传，在 mac 上跑：

```bash
python -m tools.stage_a.scene_pack build \
  --scenes <把 c43_targeted 7 栋 + c44_targeted 14 栋放一个目录> \
  --asset-root "$WORK/holodeck_mac/objathor-assets/2023_09_23/assets" \
  --out "$WORK/navforge_upload_supplement" \
  --thor-commit 8524eadda94df0ab2dbb2ef5a577e4d37c712897
```

**未执行 —— 是否补传由 PI 定。** 现有 77 栋已足够开训，这 21 栋是增量。

---

## 五、复现这批场景需要什么

**JSON 不能单独加载**，必须配资产与特定 THOR 构建：

```
ai2thor       0+8524eadda94df0ab2dbb2ef5a577e4d37c712897   （不是 5.0.0）
资产          上传包的 assets/ ，或 23 GB objathor 2023_09_23 全库
挂载          ProceduralAssetHookRunner(asset_directory=...)
物体身份      ★ 读场景 JSON 的 object_name / roomId
              THOR metadata 的 objectType 全是 Undefined（实测 14/14）
```

完整版本表与装法见 `SETUP_EXTERNAL.md`。

---

## 六、诚实说明

- 本 tar **没有走 `pack_receipt`**（它会在打包时跑闸门，而这里是对既有产物的事后补档，
  不产生新的闸门数）。**校验方式是 tar 内文件的 sha256 清单**，见 `MANIFEST.sha256`。
- `farm_ledger.jsonl` 的 `traceback` 字段含 mac 上的绝对路径（`/Users/zxshen/...`）。
  保留是为了可调试；仓库若转公开需先清理。
- 55 栋农场场景**未做过导航 rollout**，没有 episode 数据 —— 它们是**待训练的素材**，
  不是已验证的结果。卡 43 的 57 条 episode 只覆盖那 22 栋 `initial_`。
