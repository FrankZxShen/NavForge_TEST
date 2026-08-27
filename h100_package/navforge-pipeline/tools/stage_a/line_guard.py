#!/usr/bin/env python3
"""**产线隔离守卫** —— 让「做 UE 线时 Holodeck 线一行不动」变成机器判定，不靠自觉。

# 为什么要这个

两条产线共用 Layer 0/1（冻结语义层 + 干预契约），所以「不改 Holodeck」这件事
**不是把目录分开就能保证的**：`ue_scene_health` 会 import `corpus`，
`check_infinigen_corpus` 会 import `holodeck_export`，UE 的效率指标跑的是
`thor_efficiency --backend infinigen` —— 每一条都是真实存在的边。

⇒ 唯一可靠的办法是**算出**两条线各自的依赖闭包，取差集与交集，然后对
「不该动的那一份」做哈希冻结。**闭包是算的，不是手写清单**（GOALS 红线 4 的口径：
闸门读的数必须是算出来的）。

# 三分法

    A · Holodeck 独占   只在 Holodeck 闭包里  ⇒ **绝不许改**
    B · 共享            两条闭包的交集        ⇒ **绝不许改**（PI 2026-08-25 严格口径）
    C · UE 独占         只在 UE 闭包里        ⇒ 自由改

`tools/stage_a/` 之外还有两块，2026-08-25 一并纳入（严厉度不同，理由见下）：

    D · UE 外围         code/sim/*.py         ⇒ 自由改，但**变动要报出来**
    E · 外部 spear      vendored 的 python 端 ⇒ **绝不许直接改**（等同 SAGE 的口径）
    F · UE 关卡资产     InfinigenM1.umap 等   ⇒ 可以改，但**改了要响亮提示后果**
    G · stage_a 其余    A/B/C 都够不到的叶子  ⇒ 自由改，但**变动要报出来**

★ G 是数量最大的一组（约 70 个），**C1 闭环的主体在这里** ——
  归因（`decision_attribution` `evidence_pack` `agent_diagnose`）、
  编译（`knob_dsl_semantic`）、渲染（`thor_render_poses` `merge_rounds`）。
  它们是 Layer 3 的叶子，从两条线的种子都够不到，所以不在任何闭包里。
  加它的理由不是防谁，是**记账**：「谁在什么时候动了归因代码」以前完全没有记录。

★ 为什么 D 只报不禁：`tools/stage_a` **完全不 import `code/sim`**
  （实测：所有提及都只在注释里），且 `code/sim` 12/15 个文件 import `spear`/`ue_bridge`
  —— 那整块就是 UE 侧，改它碰不到 Holodeck。但它不在任何闭包里，
  没人盯就等于没账，所以纳入跟踪。

★ 为什么 E 冻死：`archive/ue5_era/spear/` 是**vendored 的外部依赖**，
  和 `SAGE/` 同一个性质。红线 7 的口径是「改可以，但必须具名、可见、可撤、带理由」
  —— 直接编辑源码树会让「换台机器复现」失效。改动请落成具名补丁。

★ 为什么 F 只提示不冻：给 codex 的路线里**明确建议过**「把关卡里的 RecastNavMesh
  设为 Static」来解 idle 闸门 —— 那是正当操作，会改 umap。但改了关卡就可能动摇
  `geom_M1.csv` 与 `InfinigenM1.umap` 的 221/221 对应关系，
  所以必须**响亮提示去重验那条对应**，而不是禁止。

★ **严格口径的由来**：PI 2026-08-25 定「做 UE 线时 Holodeck 线的所有代码不发生任何改动」，
  并明确共享层算在内。理由很实在 —— B 里的 `thor_efficiency` 2026-08-24 为了 UE 线
  被改过两处，其中「多来源语料库拒绝猜」那处**确实改变了 Holodeck 侧的行为**
  （以前混 tag 不给 --tag 会照跑，改后报错）。那次改动已按本口径撤回，
  需求改用**物理隔离**在 C 类里解决（`ue_scene_health` 拆成场景库 + 存证库），
  实测 UE 链路产出的 SPL 逐位不变 ⇒ **隔离没有功能代价**。

  `--allow-shared` 可放宽到「B 允许改但需复验」（退出码 3），**默认不开**。

⚠ **两处闭包算法的细节，改之前先读**：

1. **要算函数内的 import**，不能只算模块级。`ue_scene_health` 在第 690 行
   函数内 `from .corpus import add, verify` —— 只算模块级会把 `corpus`
   错判成 Holodeck 独占，而它其实是共享的。

2. **`intervene_api` 的后端派发要当接缝排除**。`get_backend()` 里那三个
   `intervene_{thor,infinigen,spear}` 是**多态入口**，要哪个才加载哪个；
   把它们当依赖边会让两条闭包互相污染，交集虚高到没有意义。

3. **有些边是运行时的，静态看不出来**。`thor_efficiency` 没有任何 UE 模块
   import 它，但 UE 线的效率指标就是 `thor_efficiency --backend infinigen`
   跑出来的。这类边写在 `RUNTIME_SHARED` 里，**是人工声明的，改了要说明理由**。

# 用法

    python -m tools.stage_a.line_guard --show            # 看三分法
    python -m tools.stage_a.line_guard --freeze          # 把 A 和 B 的哈希写进基线
    python -m tools.stage_a.line_guard --check           # 对基线核验（做 UE 前后各跑一次）
    python -m tools.stage_a.line_guard --selftest

退出码：0 = 干净；2 = A 或 B 被改（**违规**）；3 = 仅 B 被改且开了 `--allow-shared`。
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os

HERE = os.path.dirname(os.path.realpath(__file__))
BASELINE = os.path.join(HERE, "line_guard_baseline.json")

#: 两条线的**种子**。闭包由种子算出来，种子本身是人定的 —— 加新入口要改这里。
HOLODECK_SEEDS = ("holodeck_export", "holodeck_generation_pipeline", "holodeck_probe",
                  "holodeck_rollout", "recipe_farm", "repro_holodeck_category",
                  "scene_pack", "intervene_thor")
UE_SEEDS = ("check_infinigen_corpus", "infinigen_export", "intervene_infinigen",
            "parse_infinigen_timing", "ue_scene_health", "verify_infinigen_spec",
            "intervene_spear")            # 还不存在；存在了自动纳入

#: `intervene_api` 的多态派发，不算依赖边（见模块头 ②）
BACKEND_SEAM = ("intervene_thor", "intervene_infinigen", "intervene_spear")

#: `tools/stage_a/` 之外要跟踪的三块。路径都相对 `repo/`。
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SPEAR_TREE = os.path.join(REPO, "archive", "ue5_era", "spear")
if not os.path.isdir(SPEAR_TREE):                    # 仓库被搬走时的兜底
    SPEAR_TREE = os.path.join(os.path.dirname(REPO), "archive", "ue5_era", "spear")

EXTRA_GROUPS = {
    # 组名: (根目录, glob 列表, 严厉度)
    #   "frozen" = 改了算违规（退出码 2）
    #   "track"  = 改了只报，不算违规
    "D_ue_sim":       (os.path.join(REPO, "code", "sim"), ["*.py"], "track"),
    "E_vendor_spear": (SPEAR_TREE, ["python/spear/**/*.py",
                                    "python_ext/python/spear_ext/**/*.py"], "frozen"),
    "F_ue_level":     (SPEAR_TREE, ["cpp/unreal_projects/SpearSim/Content/Maps/*.umap"],
                       "track"),
}

#: `tools/stage_a/` 里既不在 A、也不在 B/C 的那些模块 —— **数量最多的一组**。
#: 它们是 Layer 3 的叶子（归因 / 编译 / 闸门 / 渲染），从两条线的种子都够不到，
#: 所以不在任何闭包里。C1 闭环的主体就在这儿：`decision_attribution`
#: `evidence_pack` `agent_diagnose` `derive_facts` `knob_dsl_semantic`
#: `merge_rounds` `thor_render_poses` ……
#:
#: **只跟踪不冻结**，理由：它们是**主线（Holodeck）的活**，UE 线不该碰；
#: 但主线自己要能自由改，所以不能冻死。折中是「改了必须看得见」——
#: 否则「谁在什么时候动了归因代码」这件事就没有账。
STAGE_A_REST = "G_stage_a_rest"

#: 静态看不出来的运行时共享边：模块名 -> 为什么
RUNTIME_SHARED = {
    "thor_efficiency": "UE 线的效率指标是 `thor_efficiency --backend infinigen` 跑的，"
                       "没有 UE 模块 import 它，但它确实被两条线共用",
}


# ---------------------------------------------------------------------------
def import_graph(pkg_dir=HERE):
    """模块 -> 它 import 的同包模块集合（**含函数内 import**，见模块头 ①）。"""
    g = {}
    for f in sorted(glob.glob(os.path.join(pkg_dir, "*.py"))):
        m = os.path.basename(f)[:-3]
        if m == "__init__":
            continue
        try:
            tree = ast.parse(open(f, encoding="utf-8").read())
        except SyntaxError:
            g[m] = set()
            continue
        deps = {n.module.split(".")[0] for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module}
        if m == "intervene_api":
            deps -= set(BACKEND_SEAM)                  # ② 接缝，不是边
        g[m] = deps
    return g


def closure(seeds, g):
    seen, stack = set(), [s for s in seeds if s in g]
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        stack.extend(d for d in g.get(m, ()) if d in g)
    return seen


def partition(pkg_dir=HERE):
    """-> (A_holodeck_only, B_shared, C_ue_only)，都是排序好的模块名列表。"""
    g = import_graph(pkg_dir)
    h = closure(HOLODECK_SEEDS, g)
    u = closure(UE_SEEDS, g)
    for m in RUNTIME_SHARED:                           # ③ 人工声明的运行时边
        if m in g:
            h.add(m)
            u.add(m)
    return sorted(h - u), sorted(h & u), sorted(u - h)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def scan_group(root, patterns):
    """-> {相对路径: sha256}。目录不存在就返回空表（**不报错**，见下）。

    ⚠ 目录缺失与「目录在但文件被删光」是两回事：前者多半是仓库被搬了位置，
    后者才是真的出事。`compare()` 靠「基线里有、现在没有」把后者抓出来；
    这里静默返回空表只是不让缺目录把整个守卫搞崩。
    """
    out = {}
    if not os.path.isdir(root):
        return out
    for pat in patterns:
        for f in glob.glob(os.path.join(root, pat), recursive=True):
            if os.path.isfile(f):
                out[os.path.relpath(f, root)] = _sha(f)
    return out


def snapshot(pkg_dir=HERE, extra=None):
    """`extra` 可注入，自测靠它把真实的 spear 树换成临时 fixture。"""
    extra = EXTRA_GROUPS if extra is None else extra
    a, b, c = partition(pkg_dir)
    snap = {"A_holodeck_only": {m: _sha(os.path.join(pkg_dir, m + ".py")) for m in a},
            "B_shared": {m: _sha(os.path.join(pkg_dir, m + ".py")) for m in b},
            "C_ue_only": sorted(c)}
    for name, (root, pats, _sev) in extra.items():
        snap[name] = scan_group(root, pats)
    # G 是**算出来的**（stage_a 全体 − A − B − C），不是手写清单。
    # 新增模块会自动落进来，不用维护名单。
    covered = set(a) | set(b) | set(c)
    rest = sorted(m for m in import_graph(pkg_dir) if m not in covered)
    snap[STAGE_A_REST] = {m + ".py": _sha(os.path.join(pkg_dir, m + ".py"))
                          for m in rest
                          if os.path.isfile(os.path.join(pkg_dir, m + ".py"))}
    return snap


def group_diff(base, now, key):
    """基线与现状之间，这一组里**内容变了 / 新增 / 消失**的条目。"""
    old, new = base.get(key, {}), now.get(key, {})
    if not isinstance(old, dict) or not isinstance(new, dict):
        return []
    changed = {m for m in set(old) & set(new) if old[m] != new[m]}
    return sorted(changed | (set(new) - set(old)) | (set(old) - set(new)))


def compare(base, now):
    """-> (A 变动, B 变动, 集合归属变动)。**只报事实，不判对错。**"""
    def diff(k):
        return group_diff(base, now, k)
    moved = []
    for k in ("A_holodeck_only", "B_shared"):
        o, n = set(base.get(k, {})), set(now.get(k, {}))
        for m in sorted(n - o):
            moved.append("%s 新进入 %s" % (m, k))
        for m in sorted(o - n):
            moved.append("%s 离开了 %s" % (m, k))
    oc, nc = set(base.get("C_ue_only", ())), set(now.get("C_ue_only", ()))
    for m in sorted(nc - oc):
        moved.append("%s 新进入 C_ue_only（新增 UE 模块，正常）" % m)
    return diff("A_holodeck_only"), diff("B_shared"), moved


# ---------------------------------------------------------------------------
def cmd_show(pkg_dir=HERE):
    a, b, c = partition(pkg_dir)
    frozen = {"reference_body", "semantic_prior", "semantic_task",
              "semantic_policy", "category_names"}          # 红线 5/6 已锁的

    def lines(m):
        p = os.path.join(pkg_dir, m + ".py")
        return sum(1 for _ in open(p, encoding="utf-8")) if os.path.isfile(p) else 0

    for title, group, note in (
            ("A · Holodeck 独占", a, "**绝不许改**（退出码 2）"),
            ("B · 共享", b, "**绝不许改**（严格口径；--allow-shared 可放宽）"),
            ("C · UE 独占", c, "自由改")):
        print("=" * 72)
        print("%s ── %d 个模块 / %d 行 ｜ %s" %
              (title, len(group), sum(lines(m) for m in group), note))
        print("-" * 72)
        for m in group:
            mark = "  [红线冻结]" if m in frozen else ""
            rt = "  [运行时共享]" if m in RUNTIME_SHARED else ""
            miss = "" if os.path.isfile(os.path.join(pkg_dir, m + ".py")) else "  [尚不存在]"
            print("  %-32s %5d%s%s%s" % (m, lines(m), mark, rt, miss))
    print("=" * 72)
    mutable_b = [m for m in b if m not in frozen]
    print("★ 真正可变的共享面 = B 里没被红线锁的那些：%d 个" % len(mutable_b))
    print("   %s" % ", ".join(mutable_b))
    print("   —— 严格口径下这几个也不许改；UE 的需求请在 C 类里做物理隔离。")


def cmd_freeze(pkg_dir=HERE, path=BASELINE, extra=None):
    extra = EXTRA_GROUPS if extra is None else extra
    snap = snapshot(pkg_dir, extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(snap, fh, ensure_ascii=False, indent=1, sort_keys=True)
    print("基线已写：%s" % path)
    print("  A · Holodeck 独占 %d 个（哈希已冻）" % len(snap["A_holodeck_only"]))
    print("  B · 共享         %d 个（哈希已冻）" % len(snap["B_shared"]))
    print("  C · UE 独占      %d 个（不冻，自由改）" % len(snap["C_ue_only"]))
    for name, sev in tracked_groups(extra):
        tag = "冻死" if sev == "frozen" else "只跟踪"
        n = len(snap.get(name, {}))
        hint = ""
        if n == 0 and name in extra:
            hint = "  ← 目录没找到：%s" % extra[name][0]
        print("  %-16s %d 项（%s）%s" % (name, n, tag, hint))


def tracked_groups(extra=None):
    """-> [(组名, 严厉度)]。**严厉度只在这一处定义**，别在别处再写一份。"""
    extra = EXTRA_GROUPS if extra is None else extra
    return [(name, sev) for name, (_r, _p, sev) in extra.items()] + \
           [(STAGE_A_REST, "track")]


def cmd_check(pkg_dir=HERE, path=BASELINE, verbose=True, allow_shared=False,
              extra=None):
    extra = EXTRA_GROUPS if extra is None else extra
    if not os.path.isfile(path):
        if verbose:
            print("没有基线。先跑 `--freeze`。")
        return 1
    base = json.load(open(path, encoding="utf-8"))
    now = snapshot(pkg_dir, extra)
    da, db, moved = compare(base, now)
    if verbose:
        print("=" * 72)
        if da:
            print("❌ **A · Holodeck 独占** 有 %d 个文件被改动：" % len(da))
            for m in da:
                print("     %s" % m)
            print("   这是「做 UE 不动 Holodeck」这条规矩明确禁止的。")
        else:
            print("✅ A · Holodeck 独占：%d 个文件逐位未变" % len(base.get("A_holodeck_only", {})))
        if db:
            head = "⚠ " if allow_shared else "❌"
            print("%s **B · 共享** 有 %d 个文件被改动：" % (head, len(db)))
            for m in db:
                print("     %s%s" % (m, "  ← 运行时共享" if m in RUNTIME_SHARED else ""))
            if allow_shared:
                print("   （--allow-shared）改共享面必须：① 跑 Holodeck 侧回归证明没坏；")
                print("   ② 提交信息写清为什么非改不可；③ 跑 `--freeze` 重新基线。")
            else:
                print("   严格口径下这同样是违规。UE 线的需求请在 **C 类**里解决 ——")
                print("   参照 `ue_scene_health` 拆场景库/存证库那次：物理隔离掉需求，")
                print("   共享层一行不用改，且实测产出逐位不变。")
        else:
            print("✅ B · 共享：%d 个文件逐位未变" % len(base.get("B_shared", {})))
        for line in moved:
            print("ℹ  归属变动：%s" % line)

    # —— tools/stage_a 之外的三组 ——
    extra_violation = False
    for name, sev in tracked_groups(extra):
        d = group_diff(base, now, name)
        if not d:
            if verbose:
                print("✅ %-16s %d 项逐位未变" % (name, len(base.get(name, {}))))
            continue
        if sev == "frozen":
            extra_violation = True
            if verbose:
                print("❌ **%s** 有 %d 项被改动（vendored，等同 SAGE 口径）：" % (name, len(d)))
                for m in d[:8]:
                    print("     %s" % m)
                if len(d) > 8:
                    print("     …… 另有 %d 项" % (len(d) - 8))
                print("   外部依赖不许直接改。改动请落成**具名补丁**（参照 patches/ 的做法），")
                print("   否则换台机器就复现不出来，也没人知道改了什么、为什么。")
        elif verbose:
            print("ℹ  %s 有 %d 项变动（允许，但记在账上）：" % (name, len(d)))
            for m in d[:8]:
                print("     %s" % m)
            if name == STAGE_A_REST:
                print("   这些是**主线（Holodeck）的活** —— 归因 / 编译 / 闸门 / 渲染。")
                print("   不算违规（主线要能自由改），但 UE 线的任务里不该出现它们。")
                print("   若这是 UE 线改的，请说明为什么。")
            if name == "F_ue_level":
                print("   ⚠ **关卡改了就要重验 geom↔umap 对应**——`geom_M1.csv` 的 221 个")
                print("     对象名此前与 `InfinigenM1.umap` 221/221 精确匹配，那是")
                print("     `NAVFORGE_OUT` 能用的前提。改完请重跑那条核验。")
    if verbose:
        print("=" * 72)
    if da:
        return 2
    if db:
        return 3 if allow_shared else 2
    return 2 if extra_violation else 0


# ---------------------------------------------------------------------------
def selftest():
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix="lg_")

    def w(name, src):
        open(os.path.join(d, name + ".py"), "w", encoding="utf-8").write(src)

    # 造一个微型包，形状照抄真实仓库的三个坑
    w("__init__", "")
    w("shared_core", "X = 1\n")
    w("holodeck_export", "from .shared_core import X\n")
    w("holodeck_probe", "from .holodeck_export import X\n")
    w("intervene_thor", "from .shared_core import X\n")
    w("infinigen_export", "from .shared_core import X\n")
    # ① 函数内 import —— 只算模块级会漏
    w("ue_scene_health", "def go():\n    from .corpus import add\n    return add\n")
    w("corpus", "Y = 2\n")
    # ② 后端派发接缝
    w("intervene_api", "def get_backend(n):\n"
                       "    from .intervene_thor import X\n"
                       "    from .intervene_infinigen import X as Y\n"
                       "    return X, Y\n")
    w("intervene_infinigen", "from .infinigen_export import X\n")
    w("check_infinigen_corpus", "from .holodeck_export import X\n")
    # Holodeck 侧也用 corpus —— 真仓库里 holodeck_generation_pipeline 就是这样，
    # 少了这条边，corpus 会被错判成 UE 独占，fixture 就测不出「共享」这一类了。
    w("recipe_farm", "from .shared_core import X\nfrom .corpus import Y\n")
    # 孤立叶子：谁都不 import 它，它也不 import 包内模块 —— 真实仓库里
    # decision_attribution / evidence_pack / derive_facts 就是这个形态
    w("derive_facts", "Z = 3\n")
    w("thor_efficiency", "from .shared_core import X\n")
    for extra in ("holodeck_generation_pipeline", "holodeck_rollout",
                  "repro_holodeck_category", "scene_pack", "parse_infinigen_timing",
                  "verify_infinigen_spec"):
        w(extra, "from .shared_core import X\n")

    # tools/stage_a 之外的三组：造临时 fixture，别去扫真的 spear 树
    ext_root = os.path.join(d, "_ext")
    os.makedirs(os.path.join(ext_root, "sim"), exist_ok=True)
    os.makedirs(os.path.join(ext_root, "vendor", "python", "spear"), exist_ok=True)
    os.makedirs(os.path.join(ext_root, "vendor", "maps"), exist_ok=True)
    open(os.path.join(ext_root, "sim", "ue_bridge.py"), "w").write("import spear\n")
    open(os.path.join(ext_root, "vendor", "python", "spear", "instance.py"),
         "w").write("VER = 1\n")
    open(os.path.join(ext_root, "vendor", "maps", "InfinigenM1.umap"),
         "wb").write(b"\x00fake-level")
    EXT = {"D_ue_sim": (os.path.join(ext_root, "sim"), ["*.py"], "track"),
           "E_vendor_spear": (os.path.join(ext_root, "vendor"),
                              ["python/spear/**/*.py"], "frozen"),
           "F_ue_level": (os.path.join(ext_root, "vendor"), ["maps/*.umap"], "track"),
           "G_missing": (os.path.join(ext_root, "nope"), ["*.py"], "track")}

    a, b, c = partition(d)
    g = import_graph(d)
    base_path = os.path.join(d, "baseline.json")
    cmd_freeze(d, base_path, extra=EXT)
    print()

    clean = cmd_check(d, base_path, verbose=False, extra=EXT)
    # 改一个 A 类文件
    w("holodeck_probe", "from .holodeck_export import X\n# touched\n")
    touched_a = cmd_check(d, base_path, verbose=False, extra=EXT)
    w("holodeck_probe", "from .holodeck_export import X\n")          # 还原
    # 改一个 B 类文件
    w("corpus", "Y = 2\n# touched\n")
    touched_b = cmd_check(d, base_path, verbose=False, extra=EXT)
    touched_b_lax = cmd_check(d, base_path, verbose=False, allow_shared=True, extra=EXT)
    w("corpus", "Y = 2\n")
    # 新增一个 C 类文件（应当无害）
    w("intervene_spear", "from .infinigen_export import X\n")
    added_c = cmd_check(d, base_path, verbose=False, extra=EXT)

    # —— tools/stage_a 之外的三组 ——
    snap0 = snapshot(d, EXT)
    # 改 vendored（冻死）
    open(os.path.join(ext_root, "vendor", "python", "spear", "instance.py"),
         "w").write("VER = 2\n")
    ext_frozen = cmd_check(d, base_path, verbose=False, extra=EXT)
    open(os.path.join(ext_root, "vendor", "python", "spear", "instance.py"),
         "w").write("VER = 1\n")
    # 改 code/sim（只跟踪）
    open(os.path.join(ext_root, "sim", "ue_bridge.py"), "w").write("import spear\n# x\n")
    ext_track = cmd_check(d, base_path, verbose=False, extra=EXT)
    ext_track_seen = group_diff(json.load(open(base_path, encoding="utf-8")),
                                snapshot(d, EXT), "D_ue_sim")
    open(os.path.join(ext_root, "sim", "ue_bridge.py"), "w").write("import spear\n")
    # 改关卡（只跟踪，但要报出来）
    open(os.path.join(ext_root, "vendor", "maps", "InfinigenM1.umap"),
         "wb").write(b"\x00changed")
    ext_level = cmd_check(d, base_path, verbose=False, extra=EXT)
    ext_level_seen = group_diff(json.load(open(base_path, encoding="utf-8")),
                                snapshot(d, EXT), "F_ue_level")
    open(os.path.join(ext_root, "vendor", "maps", "InfinigenM1.umap"),
         "wb").write(b"\x00fake-level")

    # G 组：改一个既不在 A/B/C 的模块
    open(os.path.join(d, "derive_facts.py"), "a").write("# g-touch\n")
    g_touch = cmd_check(d, base_path, verbose=False, extra=EXT)
    g_seen = group_diff(json.load(open(base_path, encoding="utf-8")),
                        snapshot(d, EXT), "G_stage_a_rest")
    open(os.path.join(d, "derive_facts.py"), "w").write("Z = 3\n")

    checks = [
        ("★ 函数内 import 被算进闭包（corpus 判为共享，不是 Holodeck 独占）",
         "corpus" in b and "corpus" not in a, ("corpus" in b, "corpus" in a)),
        ("★ 后端派发不算依赖边（intervene_infinigen 没被拉进 Holodeck 闭包）",
         "intervene_infinigen" not in a, sorted(g["intervene_api"])),
        ("★ 运行时共享边生效（thor_efficiency 判为共享）",
         "thor_efficiency" in b, "thor_efficiency" in b),
        ("UE 只读 Holodeck 时，被读的那个判为共享而非 UE 独占",
         "holodeck_export" in b and "holodeck_export" not in c, "holodeck_export" in b),
        ("Holodeck 独占的确实只在 A", "holodeck_probe" in a and "recipe_farm" in a,
         sorted(a)),
        ("UE 独占的确实只在 C", "ue_scene_health" in c and "infinigen_export" in c,
         sorted(c)),
        ("干净时退出码 0", clean == 0, clean),
        ("★★ 改 A 类 ⇒ 退出码 2（违规）", touched_a == 2, touched_a),
        ("★★ 严格口径：改 B 类 ⇒ 退出码 2（违规）", touched_b == 2, touched_b),
        ("★ --allow-shared 时改 B 类 ⇒ 退出码 3（需复验）",
         touched_b_lax == 3, touched_b_lax),
        ("★ 新增 C 类文件不报警（UE 线正常工作不该被误伤）", added_c == 0, added_c),
        ("三个集合互不重叠", not (set(a) & set(b)) and not (set(b) & set(c))
         and not (set(a) & set(c)), "ok"),

        # ---- tools/stage_a 之外的三组（2026-08-25 扩展）----
        ("★ code/sim 与 vendored spear 都被扫进快照",
         bool(snap0["D_ue_sim"]) and bool(snap0["E_vendor_spear"])
         and bool(snap0["F_ue_level"]),
         {k: len(snap0[k]) for k in ("D_ue_sim", "E_vendor_spear", "F_ue_level")}),
        ("★★ 改 vendored spear ⇒ 退出码 2（等同 SAGE，不许直接改）",
         ext_frozen == 2, ext_frozen),
        ("★★ 改 code/sim ⇒ 不算违规（UE 侧自由改）", ext_track == 0, ext_track),
        ("★ 但 code/sim 的变动**要被看见**，不是静默放过",
         ext_track_seen == ["ue_bridge.py"], ext_track_seen),
        ("★★ 改关卡 umap ⇒ 不算违规（路 A 要改它）", ext_level == 0, ext_level),
        ("★ 关卡变动同样要被看见（会动摇 geom↔umap 对应）",
         ext_level_seen == ["maps/InfinigenM1.umap"], ext_level_seen),
        ("★ 目录不存在时不炸，返回空表", snap0["G_missing"] == {}, snap0["G_missing"]),

        # ---- G · stage_a 其余（2026-08-25 加）----
        ("★ G 是算出来的：A/B/C 覆盖不到的模块自动落进来",
         "derive_facts.py" in snap0["G_stage_a_rest"],
         sorted(snap0["G_stage_a_rest"])),
        ("★ G 与 A/B/C 不重叠",
         not ({m[:-3] for m in snap0["G_stage_a_rest"]} & (set(a) | set(b) | set(c))),
         "ok"),
        ("★★ 改 G 类 ⇒ 不算违规（主线要能自由改）", g_touch == 0, g_touch),
        ("★ 但 G 的变动要被看见", g_seen == ["derive_facts.py"], g_seen),
    ]
    ok = True
    for lab, good, got in checks:
        print("[%s] %-58s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    shutil.rmtree(d, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--allow-shared", action="store_true",
                    help="放宽到「B 可改但需复验」（退出码 3）。默认严格：B 改动即违规")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.freeze:
        cmd_freeze(HERE, a.baseline)
        return 0
    if a.check:
        return cmd_check(HERE, a.baseline, allow_shared=a.allow_shared)
    cmd_show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
