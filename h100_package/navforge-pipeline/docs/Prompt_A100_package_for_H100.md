# 给 A100 上执行 Agent 的任务 prompt

> 直接把下面「===== 任务开始 =====」到「===== 任务结束 =====」之间的内容
> 整段粘给 A100 上的 Agent。这份 prompt 是自包含的——它不知道你和我聊过什么，
> 所有背景、红线、验收标准都写在里面了。

---

===== 任务开始 =====

你现在要做一件事：**把这台机器（A100）上跑 NavForge 训练/评测所需的全部代码
打成一个包，让另一台机器（H100）拿到这个包之后，不用问任何人，就能重新跑通
从「解包数据」到「归因」的完整六步流程。**

这不是"整理代码"，是"做一个可搬家的复制品"。验收标准很具体：**在 H100 上，
只用这个包 + 三样外部资源（HM3D 数据集、Qwen3-VL-2B-Instruct 权重、GPU），
就能把下面【六步验收流程】从头跑到尾，一步都不用现场改代码。**

你会在这台机器上找到 `docs/RUNBOOK_A100_r2c.md` 这份文档——那是本流程的
操作手册，本任务打的包必须让那份手册里的每一条命令都能照着跑。

---

## 第 0 步：读懂边界（不许跳过，这是硬性纪律）

这个项目有几条不能碰的红线，你在打包过程中会用到：

1. **`~/.navforge/credentials` 或任何 API key、token 绝不许进包。**
   打包前必须显式 grep 一遍，见下面的检查清单。
2. **对 SAGE 源码的所有改动必须是 `patches/` 目录里具名的补丁文件**，
   不许把改过的 SAGE 源码直接原样打包糊弄过去——补丁链条断了，H100 那边
   复现不出来，且没人知道改了什么、为什么改。
3. **不确定的事情，如实报告"不确定"或"缺失"，不许猜、不许编。**
   你的判断力有限，这条比什么都重要。宁可让接收包的人多问一句，
   也不要交一个看起来完整、实际是错的包。
4. **不删除、不移动这台机器上的任何现有文件。** 你只新建一个输出目录，
   往里面拷贝东西。所有操作都在这个新目录里进行。

---

## 第 1 步：找到范围（探测，不要假设路径）

在动手之前，先执行这些命令，把结果都记下来（后面写清单要用）：

```bash
# 1a. 找 navforge-pipeline 仓库在哪
find / -maxdepth 6 -type d -name "navforge-pipeline" 2>/dev/null

# 1b. 找 SAGE 源码在哪（读 navforge-pipeline/setup.env 里的 SAGE_SRC）
cat <navforge-pipeline路径>/setup.env

# 1c. 找 conda 环境
conda env list

# 1d. 这台机器上有没有 RUNBOOK_A100_r2c.md，读一遍，理解六步流程
find / -maxdepth 8 -name "RUNBOOK_A100_r2c.md" 2>/dev/null
```

如果 `setup.env` 不存在、或者 `find` 找不到 SAGE 源码，**立刻停下，
在最终报告里写清楚"缺什么"，不要凭空猜一个路径继续往下走。**

---

## 第 2 步：打包 navforge-pipeline 本体

```bash
PKG=~/h100_package        # 输出目录，固定用这个名字
mkdir -p "$PKG"

# 整个仓库拷过去，除了这几类不许进包的东西：
rsync -a \
  --exclude 'runs/' \
  --exclude 'data/' \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  <navforge-pipeline路径>/ "$PKG/navforge-pipeline/"
```

**为什么排除 `runs/` 和 `data/`**：那是产物和训练数据，H100 会自己产生新的，
不该原样带过去（而且这两个目录通常很大，不该占打包体积）。

**⚠ `setup.env` 会被一起拷过去，这个文件必须手动检查**：

```bash
cat "$PKG/navforge-pipeline/setup.env"
```

如果里面除了路径（`SAGE_SRC=...` `HM3D_DIR=...` 这类）之外还有任何
看起来像密码、token、API key 的字符串，**立刻删掉那一行**，并在最终报告里
写清楚删了什么、为什么——路径本身不是秘密，但如果这个文件里混进过密钥，
必须报告，不许悄悄处理。

---

## 第 3 步：打包 SAGE（只打补丁，不打整个改过的源码树）

**先确认改动确实都被补丁覆盖了**——这是最容易出错的一步，之前这个项目
真的发生过"改了 SAGE 源码但没打补丁"的事故，导致换一台机器就复现不出来：

```bash
SAGE_SRC=<从 setup.env 里读到的路径>
cd "$SAGE_SRC"
git status                    # 有没有未提交的改动？
git diff --stat               # 改了哪些文件？
```

- **如果 `git status` 干净（没有改动）**：说明这台机器上的 SAGE 已经是
  「原版 + 打过补丁」的状态，直接进下一步。
- **如果 `git status` 有改动**：这些改动可能没有对应的具名补丁，
  是本项目明确禁止的情况。**不要自己判断能不能打包**，把
  `git diff` 的完整输出存进 `$PKG/UNCOMMITTED_SAGE_CHANGES.diff`，
  并在最终报告里用最显眼的方式标出来："SAGE 源码有未走补丁流程的改动，
  接收方必须先确认这些改动要不要保留"。

然后打包补丁本身（补丁体积很小，这样做比打包整个 SAGE 源码树省空间得多）：

```bash
mkdir -p "$PKG/sage_patches"
cp -r <navforge-pipeline路径>/patches/* "$PKG/sage_patches/"
# 记下打补丁前 SAGE 是什么版本，H100 那边要从同一个起点开始
cd "$SAGE_SRC" && git log -1 --format="%H %ai" > "$PKG/sage_patches/BASE_COMMIT.txt" \
  || echo "SAGE 目录不是 git 仓库，记不到 commit——如实写进最终报告" \
     > "$PKG/sage_patches/BASE_COMMIT.txt"
```

---

## 第 4 步：打包 conda 环境

先把第 1 步 `conda env list` 的结果拿出来，找到 `navforge-pipeline/setup.env`
里 `PY_EVAL` 和 `PY_TRAIN` 两个路径分别属于哪个 conda 环境名。

```bash
mkdir -p "$PKG/envs"

# 对每一个用到的环境（通常是两个：训练用的、评测用的），各导出一份
conda env export -n <环境名> --no-builds > "$PKG/envs/<环境名>.yml"
conda run -n <环境名> pip freeze > "$PKG/envs/<环境名>_pip_freeze.txt"
```

**两个环境都要做**，不要只做训练那个就停。如果只找到一个环境（比如
`PY_EVAL` 和 `PY_TRAIN` 指向同一个 conda 环境），在报告里写清楚
"只有一个环境，训练评测共用"，不要假装导出了两份。

---

## 第 5 步：写一份 REPRODUCE.md（H100 那边照着抄命令就行，不用动脑子）

在 `$PKG/REPRODUCE.md` 里写清楚这几件事（**用你在前面几步实际探测到的
真实路径和环境名去填，不要留占位符**）：

1. 需要从别处单独拿的三样东西，以及去哪拿：
   - HM3D 数据集（去哪下载/复制）
   - Qwen3-VL-2B-Instruct 权重（去哪下载/复制）
   - `~/.navforge/credentials`（**这个必须由人手动在 H100 上重新配置，
     绝不通过这个包传递**——写清楚这个文件长什么格式，让人照着填，
     但你自己不许填真实的 key 进去）
2. 环境怎么装：
   ```bash
   conda env create -f envs/<环境名>.yml
   ```
3. SAGE 怎么复原：
   ```bash
   git clone <SAGE 原始仓库地址，如果知道的话；不知道就写"需要人工提供"> SAGE
   cd SAGE && git checkout <BASE_COMMIT.txt 里的 commit>
   # 依次按文件名顺序打上 sage_patches/ 里所有 .patch 文件
   ```
4. `navforge-pipeline/setup.env` 里的四类路径，在 H100 上要重新填一遍
   （因为路径在新机器上会不一样）。
5. 把 RUNBOOK_A100_r2c.md 的第 0～6 步原样抄一份到这个包里
   （`cp <找到的路径>/RUNBOOK_A100_r2c.md "$PKG/"`），作为"装好之后照这个跑"
   的操作手册。

---

## 第 6 步：完整性自检（这一步必须做，做完再报告完成）

依次执行下面每一条，**把每一条的实际输出贴进最终报告**，不要只写"通过"：

```bash
# ① 有没有漏网的密钥
grep -rliE "api[_-]?key|secret|token|password|sk-[a-zA-Z0-9]" "$PKG" \
  --exclude-dir=envs 2>/dev/null
# 期望：这条命令**应该什么都不输出**。如果有输出，把命中的文件和行号
# 贴进报告，不要自己删了不说。

# ② 补丁数量对不对得上
ls "$PKG/sage_patches"/*.patch | wc -l
ls <navforge-pipeline路径>/patches/*.patch | wc -l
# 两个数字应该相等

# ③ 关键脚本都在
for f in bin/train.sh bin/eval.sh bin/merge_ckpt.sh bin/attrib.sh \
         bin/watch_train.sh bin/stop_train.sh lib/common.sh; do
  [ -f "$PKG/navforge-pipeline/$f" ] && echo "OK  $f" || echo "缺失 $f"
done

# ④ 包总大小，供参考
du -sh "$PKG"

# ⑤ 最终打包
tar czf ~/h100_package.tar.gz -C ~ h100_package
sha256sum ~/h100_package.tar.gz
```

---

## 最终报告格式（必须照这个结构写，不要写成散文）

```
## 打包完成报告

### 探测到的信息
- navforge-pipeline 路径：<实际路径>
- SAGE_SRC 路径：<实际路径>
- SAGE 的 git 状态：<干净 / 有未提交改动，见 UNCOMMITTED_SAGE_CHANGES.diff>
- 用到的 conda 环境：<环境名列表>

### 检查清单（逐条填 ✅ / ❌ / ⚠️，⚠️ 要写明原因）
- [ ] setup.env 已检查，无密钥泄露
- [ ] SAGE 未提交改动已如实记录（或确认无未提交改动）
- [ ] 补丁数量对齐：<A100 侧 N 条> vs <打包 N 条>
- [ ] 两个 conda 环境都已导出（或说明为什么只有一个）
- [ ] 关键脚本清单核对通过
- [ ] 密钥扫描（第 6 步①）无命中
- [ ] REPRODUCE.md 已写，路径/环境名是真实值不是占位符

### 不确定 / 需要人工确认的事项
<如实列出，没有就写"无"，不要为了让报告好看而省略>

### 产物
- 包路径：~/h100_package.tar.gz
- 大小：<第 6 步④ 的输出>
- sha256：<第 6 步⑤ 的输出>
```

===== 任务结束 =====
