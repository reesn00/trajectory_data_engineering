"""黄金集构建、标注、冻结与一致性服务。编排层通过 BuildOptions 调用。"""

from __future__ import annotations

from dataclasses import dataclass
import collections
import hashlib
import json
import pathlib
import random
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

#: rubric 版本与评估器指纹——每个冻结版本 / 每次 agreement 都要记下来，
#: 否则「这批数字是哪版尺子量的」答不出（方案 16 §1.2 / C-01）。
#: 只 import 纯常量模块；LLM 侧 prompt 在本模块函数内惰性加载。
from trajectory_pipeline.evaluation.scorers.rubric_version import (
    RUBRIC_VERSION,
    VERSION_UNRECORDED,
    code_part,
    code_scorer_version,
    evaluator_version,
    scorer_fingerprint,
)

#: 判定线**唯一真源**（方案 16 C-14；owner 2026-10-23 裁定 D-C6：
#: 阈值调整**不算** rubric 级变更 ⇒ 不升版本 / 不进 rubric 变更记录 /
#: 不设签名门，但阈值只此一份，各处不许再写字面量）。
from trajectory_pipeline.evaluation.scorers import thresholds

#: 三档切分的档名 / 文件名 / 头条档位——**只从 splits.py 取，不手抄字符串**
#: （方案 16 C-04 / C-17：头条分母认错档位不会报错，只会静默算成 0）。
from trajectory_pipeline.evaluation.golden.splits import (
    HEADLINE_SPLIT,
    REGRESSION_SEED,
    SPLIT_CALIBRATION,
    SPLIT_FILES,
    SPLIT_HOLDOUT,
    SPLIT_REGRESSION,
    SPLITS,
)

#: 三态判定与金标署名分类——**判定层与分类层各只有一份**（owner
#: 2026-10-30 裁定：上岗线绑「人工署名子集 × 三态口径」）。
#:
#: - ``alignment.hard_agreement``：把「没结论」从「不等价」里拆出来
#:   （``unresolved`` 这类 fail-closed 弃权不该被算成「判错」）；
#: - ``signatures.classify_signature``：**谁写的这一行**（human /
#:   automated / unknown 三分）——「人工署名子集」用它定义，**不另划一套**。
from trajectory_pipeline.evaluation.golden.alignment import (
    STATE_AGREE,
    STATE_DISAGREE,
    STATE_UNDETERMINED,
    hard_agreement,
)
from trajectory_pipeline.evaluation.golden.signatures import (
    KIND_HUMAN,
    classify_signature,
)

#: 采集面词表与判据（方案 20 §R2）：**这一行是在哪个面上看到的**。
#: 判定「两条读数能不能比」的唯一真源，评估侧（R3）也读这一份。
from trajectory_pipeline.evaluation import access_surface

#: **行形状**的唯一真源（方案 23）：站点级 ⇄ 轨迹级的展开与归并都在那里，
#: 这里不各写一套——两套并行的展开逻辑必然漂。
from trajectory_pipeline.evaluation.golden import rows as rows_mod

#: outcome 配对与**任务级结论**的唯一真源（方案 23）。
#: 顶层纯模块，import 边界与本模块不相干（executor / assembler / 评估侧
#: 三方都读同一份口径）。
from trajectory_pipeline import outcomerules

#: 软维度金标的写入规则（只动分数、不碰标签）。`annotate --dimensions-only`
#: 与 `freeze --refresh-gold` 两条路都走这一份，不各写一套合并逻辑。
from trajectory_pipeline.evaluation.golden.dim_scores import (
    DimScoreError,
    group_fills,
    merge_dimension_scores,
)

#: 管线产物根（负样本池 / P1 存档 / P2 样例）：相对本文件上溯到 trajectory_pipeline/，
#: 不依赖 cwd。output/ 整树在 .gitignore 内（日常产物不跟踪）。
PIPELINE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "output" / "pipeline"
#: 黄金集数据根：与日常 output/ 分离（D8 修订：黄金集随代码纳入版本控制）。
GOLDEN_ROOT = pathlib.Path(__file__).resolve().parent / "data"

CANDIDATES_FILE = "candidates.jsonl"
ANNOTATIONS_FILE = "annotations.jsonl"
VERSIONS_INDEX = "versions.jsonl"
#: **轨迹级**冻结档（方案 23）：一条轨迹一行，站点级明细收在
#: ``site_outcomes[]`` 里。它是**新增**的一层——三档切分文件
#: （``calibration.jsonl`` / ``regression.jsonl`` / ``holdout.jsonl``）
#: **一个字都不改**：它们是 D-10 的测量底座，测量单元是站点。
TRAJECTORIES_FILE = "trajectories.jsonl"
#: **id 迁移映射表**（v14 起）：旧 id → 新 id。
#:
#: 存在的理由：池行候选的 id 口径在 v14 换过一次（行号后缀 → 分支后缀），
#: 而**历史冻结档不可改写**（方案 11 §二）⇒ v3–v13 里的旧 id 仍在流通。
#: 这张表让「旧 id」与「新 id」指向同一次访问 ⇒ **迁移期双 id 并存**。
#:
#: ⚠️ 它是**迁移期**的脚手架，不是长期真源：新旧 id 都指同一次访问这件事
#: 由**注释**（谁在什么时候核过）担保，不由映射表担保。
ID_ALIAS_FILE = "id_alias.json"

#: **per-Run 迁移表**（方案 23）：旧 per-unit id → 新 per-Run id。
#:
#: ⚠️⚠️ **与 :data:`ID_ALIAS_FILE` 分开存，两张表语义不同、不能合**：
#:
#: - ``id_alias.json`` = **行 id 迁移**，**1:1**（旧池行 id → 新池行 id）
#:   ⇒ 代码拿它给**冻结行**换键（:func:`_rekey_rows`）。1:1 是它的硬要求：
#:   两行换到同一个 id ⇒ **同一个 id 出现两次** ⇒ 按 id 建索引时后出现的赢，
#:   前面那行**静默消失**（且 id 跨档重复时，一行会同时进两个分母）。
#: - 本表 = **标注 id 迁移**，**多对一**（per-unit 的几个旧 id 合并成一条
#:   轨迹级 id）⇒ **代码不拿它换键**：合并语义用在「按 id 挂标注」上会
#:   把两条标注判成撞键（:func:`_round1_annotations` 直接抛）。
#:
#: ⇒ 2026-11-01 实测踩过：两张表合成一张 ⇒ 冻结行被按**合并**语义换键 ⇒
#: v17 的 holdout 里 ``E001__57bbf995`` 出现 2 次、calibration 与 holdout
#: 里 ``E001__57bbf995__6a28d60d`` 各一次（**同一 id 跨了两档**）。
#: ⇒ **判据**：表里的映射是 1:1 还是多对一，决定它能不能给行换键。
ID_ALIAS_TRAJECTORY_FILE = "id_alias_trajectory.json"

#: 池行 id 后缀（分支）的合法形态。分支名进键 ⇒ 形态得管住：
#: 脏字符进键 = 两个不同的池行算出同一个 id（人核标签挂错行）。
#: 分支注册表里的名字全是 ``小写字母 + 下划线``，这里只放行这一族。
_BRANCH_IN_ID = re.compile(r"^[a-z][a-z0-9_]*$")
#: 采集侧账（方案 20 §R3）：落 ``--emit-disagreements`` 目录 ``v{N}/`` 下，
#: 与 ``disagreements.jsonl`` **分开两个文件**——拦截笔数要能直接数，
#: 混进卡里就只能靠过滤找（02 避坑 §3.7 要求拦截率分桶单列）。
COLLECTION_ACCOUNTS_FILE = "collection_accounts.jsonl"
SCHEMA_VERSION = "1"

#: 设计规格（总体方案 §5.2 / §5.3）
TARGET_SIZE = (100, 200)  # 黄金集起步规模
CALIBRATION_RANGE = (0.60, 0.70)  # 校准集占比
HOLDOUT_RANGE = (0.30, 0.40)  # 持有集占比
SPLIT_TARGET = 0.65  # 校准目标占比（65%，落在两区间的中点）
SPLIT_PP_TOLERANCE = 0.05  # 实际占比离目标 65% 的允许偏差（"差距 ≤5pp"）
RETEST_FRACTION = (0.20, 0.30)  # D9 重测子集占比
RETEST_INTERVAL_DAYS = 14  # D9 建议间隔 T（INC41 起 degrade 为纯建议：2026-10-15 owner 拍板解除法定间隔，实际间隔以 d9_retest_queue.jsonl / annotations.jsonl 的 interval_days 为准）
#: 代码层与黄金集一致率上岗线（口径 C = 语义等价类一致）。
#: **值不写在这里**——从阈值表取（方案 16 C-14）。改线请改
#: ``evaluation/scorers/thresholds.py`` 那张表，别动这一行（D-C6：
#: 改阈值不升 rubric 版本，所以这一行也不该成为「偷偷改线」的地方）。
D10_THRESHOLD = thresholds.value("d10_min_agreement")


def _three_state_reading(
    rows: Sequence[Mapping[str, Any]],
    *,
    gold_label_of,
    code_branch_of,
) -> dict[str, Any]:
    """一组冻结行的**三态一致率**（口径：``agree`` + ``disagree`` 进分母）。

    与口径 C 的差别只有一处，但那一处是全部：**「没结论」不算「一致」
    也不算「不一致」**——它不进分母，而是单独记成**弃权率**。

    ⚠️ **弃权率必须与一致率并排报**：只报一致率，会把「把弃权行从分母里
    拿掉」读成「质量提升」——那是把排除项当成绩。

    口径定义在 :mod:`trajectory_pipeline.evaluation.golden.alignment`
    （判定层，单一真源）——本函数只**用它**，不另写一份判定。
    """
    states = [
        hard_agreement(gold_label_of(r), code_branch_of(r)) for r in rows
    ]
    agree = sum(1 for s in states if s.state == STATE_AGREE)
    disagree = sum(1 for s in states if s.state == STATE_DISAGREE)
    undetermined = sum(1 for s in states if s.state == STATE_UNDETERMINED)
    denominator = agree + disagree
    n = len(rows)
    return {
        "n": n,
        "agree": agree,
        "disagree": disagree,
        "undetermined": undetermined,
        "denominator": denominator,
        # 分母为 0 ⇒ **不可判定**（None），不是 0.0、也不是 1.0
        # （``None ≠ 0``）。
        "ratio": (agree / denominator) if denominator else None,
        "abstention_rate": (undetermined / n) if n else None,
    }


def _split_by_signature_class(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """按 :func:`classify_signature` 把行分成（人工, 自动）两组。

    「人工署名子集」= ``golden.reviewed_by`` 分类为 ``human``
    （``HUMAN_SIGNATURES`` = ``manual-review`` / ``reesn``）。

    ⚠️ **AI 辅助不算人核**（``ai-assisted-inc33`` 归 ``automated``）：
    模型起草、人没逐条看——把它算进人工子集，上岗线读的就是**自证**
    （验证器从同一条 ``code.branch`` 派生标签，一致率接近 1 不是质量高）。

    分组只走 ``classify_signature`` 一个判据——「人工子集」和「自动子集」
    是**同一个划分的两面**，不许各自判一次（两处判法漂了就对不上账）。
    """
    human: list[Mapping[str, Any]] = []
    automated: list[Mapping[str, Any]] = []
    for r in rows:
        signature = str((r.get("golden") or {}).get("reviewed_by") or "")
        if classify_signature(signature) == KIND_HUMAN:
            human.append(r)
        else:
            automated.append(r)
    return human, automated

#: 标签宇宙版本：**冻结时注册表的合法 label 全集**。
#:
#: 版本号是**序列号**（不是类数）。类数会随注册表增长而变——同一个号
#: 先后指 15 类和 22 类，正是 2026-10-26 治的那个病：**标记声称的宇宙
#: 与实际注册表脱钩，而「跨版本对比前先核对」这条纪律是纯人工的、
#: 代码从不校验**。
#:
#: | 版本 | 类数 | 冻结于 | 覆盖的冻结档 |
#: |---|---|---|---|
#: | ``"1"`` | 11 | 2026-10-11 | v1（manifest 与索引层都**没有**这个字段） |
#: | ``"2"`` | 15 | 2026-10-12 | v2 – v12 |
#: | ``"3"`` | 22 | 2026-10-25 | v13 起，P15.4 前 |
#: | ``"4"`` | 23 | 2026-12-17 | P15.4 新增 wrong_content |
#:
#: ⚠️ **v13 是唯一的例外**：它冻结于 2026-10-25，那时注册表已是 21 key
#: （22 类），但 manifest 沿用了旧常量 ``"2"``。**数据本身没问题**——
#: 它实际只用了 12 类，逐档核过全部落在 15 类宇宙内——错的是**标记声称
#: 的宇宙**。冻结档不可变（方案 11 §二：改 label 走新版本，不改历史），
#: ⇒ **盘上现有的 v13 保持 ``"2"``，本条一个字节都不动它**；
#: 从 v14 起写 ``"3"``。
#: 强制重新冻结将使用当前标签版本，历史档案按其原 manifest 解读。
LABEL_SCHEMA_VERSION = "4"

#: 标签宇宙：**每个版本号冻结一份**当时的合法 label 全集。
#:
#: 为什么必须是**手抄的冻结副本**、不能从注册表现算：版本号的意义就是
#: 「这批数据的标签取自哪一份全集」。现算的话注册表一长，号不变、集合变，
#: 同一个号又指两种宇宙——**这就是本条要治的病本身**。
#:
#: ⇒ 加分支的动作因此变成三步：改注册表 → **新起一个版本号** → 在这里
#: 加一条冻结副本。漏了第三步，contract 测试
#: (``tests/contract/test_label_schema_version.py``) 当场红。
#:
#: 集合里用**字面量**而不引用 :data:`SUCCESS_LABEL`／注册表：这是快照，
#: 引用活对象等于让它跟着活对象变——那就不是快照了。
LABEL_UNIVERSES: dict[str, frozenset[str]] = {
    # "1" = 2026-10-11 的注册表（10 分支）+ success
    "1": frozenset({
        "not_play_site", "unreachable_hard", "login_wall_or_blocked",
        "no_play_control", "trailer_only", "trailer_suspect",
        "component_unverified", "player_unverified", "subscription_wall",
        "unresolved", "success",
    }),
    # "2" = 2026-10-12 的注册表（14 分支）+ success
    "2": frozenset({
        "not_play_site", "unreachable_hard", "login_wall_or_blocked",
        "no_play_control", "trailer_only", "trailer_suspect",
        "component_unverified", "player_unverified", "subscription_wall",
        "unresolved", "login_required", "blocked", "broken", "partial_free",
        "success",
    }),
    # "3" = 2026-10-25 的注册表（21 分支）+ success
    "3": frozenset({
        "not_play_site", "unreachable_hard", "login_wall_or_blocked",
        "no_play_control", "trailer_only", "trailer_suspect",
        "component_unverified", "player_unverified", "subscription_wall",
        "unresolved", "login_required", "blocked", "broken", "partial_free",
        "not_aggregator", "aggregator_no_entries", "not_article",
        "article_no_links", "no_site_search", "site_search_no_results",
        "site_search_routed", "success",
    }),
    "4": frozenset({
        "not_play_site", "unreachable_hard", "login_wall_or_blocked",
        "no_play_control", "trailer_only", "trailer_suspect",
        "component_unverified", "player_unverified", "subscription_wall",
        "unresolved", "login_required", "blocked", "broken", "partial_free",
        "not_aggregator", "aggregator_no_entries", "not_article",
        "article_no_links", "no_site_search", "site_search_no_results",
        "site_search_routed", "wrong_content", "success",
    }),
}
NEGATIVE_BRANCH_FIELDS = (  # 负样本池可直接透传的字段
    "task_id",
    "run_id",
    "persona_id",
    "url",
    "branch",
    "branch_label",
    "evidence",
    "question",
    "source",
    "fallback_used",
    "reached_play_page",
    "content_tier",
    "popularity",
    "genre",
)

#: 成功样本的黄金标签（代码 branch=None 与之对齐）
SUCCESS_LABEL = "success"

#: ``overlay-scout`` 负责回填的四个软维度。**键齐全是硬要求**：
#: 有样本时四维都要出现（弃权写 ``None``），没有样本才留空 dict——
#: 「弃权」与「没测」在快照里长得一样，正是 M-29 要修的那件事。
OVERLAY_DIMS: tuple[str, ...] = ("d2", "d4", "d5", "d6")

#: 每失败模式至少条数（总体方案 §5.2 锚点来源②：每个失败模式至少 3 条）
MIN_PER_BRANCH = 3


class GoldenError(Exception):
    """黄金集操作类错误：校验失败、版本冲突等，报错后回到错误码 2。"""


# --------------------------------------------------------------------------
# 通用 IO（原子写、默认不覆盖）
# --------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise GoldenError(
                    f"{path} 第 {len(rows) + 1} 行不是合法 JSON: {exc}"
                ) from exc
    return rows


def _dump_jsonl(
    path: pathlib.Path, rows: Iterable[Mapping[str, Any]], force: bool = False
) -> None:
    if path.exists() and not force:
        raise GoldenError(
            f"{path} 已存在；请显式 --force 覆盖，或换输出位置（黄金集不静默覆盖）"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def _load_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        raise GoldenError(f"{path} 不存在")
    return json.loads(path.read_text(encoding="utf-8"))


def _url_hash(url: str) -> str:
    return hashlib.md5(url.encode("utf-8")).hexdigest()[:8]


# --------------------------------------------------------------------------
# id 迁移映射表（v14）：旧 id → 新 id
# --------------------------------------------------------------------------
#
# 为什么需要这张表
# ----------------
# 池行候选的 id 口径换过一次（行号后缀 → 分支后缀，见
# :func:`_scan_negative_pool` 的 docstring / M-42）。而**历史冻结档不可
# 改写**（方案 11 §二）⇒ v3–v13 里的旧 id 仍在流通。
#
# ⇒ 迁移期必须**双 id 并存**：旧 id 照样能查到它指的那次访问，新 id 是
# 现役口径。这张表就是那两个口径之间的桥。
#
# ⚠️ **它只认表里有的**（:func:`_resolve_gid`）：不在表里的 id 原样返回，
# 不猜、不按 url 反推——反推会把「另一条不同的访问」当成同一条。


def _load_alias_map(golden_root: pathlib.Path | str) -> dict[str, str]:
    """读 id 迁移映射表（旧 id → 新 id）。**没有表 = 没有迁移**，返回空。

    表读不出来 ⇒ **抛**（不是空表）：映射表坏了还当没有，会让旧 id 静默
    失联——那正是这次要治的病。
    """
    path = pathlib.Path(golden_root) / ID_ALIAS_FILE
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GoldenError(f"{path} 读不出来：{exc}") from exc
    raw = data.get("map") if isinstance(data, Mapping) else None
    if not isinstance(raw, Mapping):
        raise GoldenError(
            f"{path} 的 `map` 字段不是对象 ⇒ 映射表坏了；"
            "宁可报错也不当没有（旧 id 会静默失联）"
        )
    return {str(k): str(v) for k, v in raw.items()}


def _resolve_gid(gid: str, alias: Mapping[str, str]) -> str:
    """顺着映射表把旧 id 换成新 id。

    **只认表里有的**；表里没有就原样返回（不猜）。
    映射表里有环 ⇒ 停在环上不转（fail-closed：环 = 表坏了，不是「转不动
    就用原 id」）。
    """
    if not alias:
        return gid
    seen: set[str] = set()
    cur = gid
    while cur in alias and cur not in seen:
        seen.add(cur)
        cur = alias[cur]
    return cur


def _rekey_rows(
    rows: Sequence[Mapping[str, Any]], alias: Mapping[str, str]
) -> tuple[list[dict[str, Any]], int]:
    """把一批冻结行的 ``golden_id`` 按映射表换成新口径。

    旧 id **留在行里**（``golden_id_legacy``）⇒ **双 id 并存**：旧引用
    （历史版本、外部工作表）仍能查到这行，新口径又是统一的那一套。

    返回 ``(新行, 换键行数)``。
    """
    if not alias:
        return [dict(r) for r in rows], 0
    out: list[dict[str, Any]] = []
    changed = 0
    for row in rows:
        old = str(row.get("golden_id") or "")
        new = _resolve_gid(old, alias)
        if new == old:
            out.append(dict(row))
            continue
        r = dict(row)
        r["golden_id"] = new
        r["golden_id_legacy"] = old
        changed += 1
        out.append(r)
    return out, changed


def _assert_unique_golden_ids(
    parts: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    """**冻结档的主键门禁**：一个 ``golden_id`` 在整个冻结档里只能出现一次。

    为什么这是硬要求
    ----------------
    三档切分文件是 D-10 的测量底座，而**按 id 建索引是所有读数的入口**
    （diff / LS 上传 / 聚合 / 标签重挂）。同一个 id 出现两次时：

    - **同一档里两次** ⇒ 按 id 建索引时**后出现的赢** ⇒ 前一行**静默消失**
      （报表上只是少了几条，**看不出异常**）；
    - **跨两档两次** ⇒ 一行同时进两个分母 ⇒ 读数偏高。

    ⇒ 一律拦下（fail-closed），并报出撞在一起的 id 与它们各自的档。

    ⚠️ **根因多半是多对一的 id 迁移表被拿去给行换键**：合并语义（几个旧 id
    合成一条新 id）用在 1:1 的换键上就会撞 id。判据见
    :data:`ID_ALIAS_FILE` 与 :data:`ID_ALIAS_TRAJECTORY_FILE` 的说明。
    """
    seen: dict[str, list[str]] = {}
    for split, rows in parts.items():
        for row in rows:
            gid = str(row.get("golden_id") or "")
            if not gid:
                continue
            seen.setdefault(gid, []).append(str(split))
    dup = {gid: splits for gid, splits in seen.items() if len(splits) > 1}
    if not dup:
        return
    detail = "；".join(
        f"{gid}（{len(splits)} 次：{' / '.join(splits)}）"
        for gid, splits in sorted(dup.items())
    )
    raise GoldenError(
        f"冻结档里同一个 golden_id 出现了多次：{detail}"
        "⇒ **不冻结**：按 id 建索引时后出现的赢 ⇒ 前一行静默消失；"
        "跨档重复时一行会同时进两个分母。"
        "根因多半是**多对一的 id 迁移表被拿去给行换键**"
        "（`id_alias.json` 是 1:1 的行键迁移表，per-Run 的合并表另存）"
    )


# --------------------------------------------------------------------------
# D10 / D9 需要的统计量（不引第三方依赖，纯标准库）
# --------------------------------------------------------------------------


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa。类别一致时 1.0；随机水平 0；完全不一致为负。

    返回 None 表示无法计算（空样本或同类别无方差）。"""
    n = len(a)
    if n == 0 or len(a) != len(b):
        return None
    cats = sorted(set(a) | set(b))
    if len(cats) < 2:
        return None
    idx = {c: i for i, c in enumerate(cats)}
    m = [[0] * len(cats) for _ in cats]
    for x, y in zip(a, b):
        m[idx[x]][idx[y]] += 1
    po = sum(m[i][i] for i in range(len(cats))) / n
    pe = 0.0
    for i in range(len(cats)):
        row = sum(m[i])
        col = sum(m[j][i] for j in range(len(cats)))
        pe += row * col
    pe /= n * n
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def linear_weighted_kappa(
    a: Sequence[float], b: Sequence[float], lo: float, hi: float
) -> float | None:
    """线性加权 kappa（软维度，如 rubric 1–5 分档）。

    a / b 为两轮打在同一尺度 [lo, hi] 上的分数序列，一一对应。"""
    n = len(a)
    if n == 0 or len(a) != len(b):
        return None
    scale = hi - lo
    if scale <= 0:
        return None
    cats = sorted(set(a) | set(b))
    if len(cats) < 2:
        return None
    idx = {c: i for i, c in enumerate(cats)}
    m = [[0] * len(cats) for _ in cats]
    for x, y in zip(a, b):
        m[idx[x]][idx[y]] += 1
    w = [[1.0 - abs(x - y) / scale for y in cats] for x in cats]
    po = sum(w[i][j] * m[i][j] for i in range(len(cats)) for j in range(len(cats))) / n
    pe = 0.0
    for i in range(len(cats)):
        row = sum(m[i])
        for j in range(len(cats)):
            col = sum(m[k][j] for k in range(len(cats)))
            pe += w[i][j] * row * col
    pe /= n * n
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def classification_report(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> dict[str, Any]:
    """按类别输出 precision / recall / F1（micro 汇总）。

    用于 D10 的下钻口径 D（分支路由准确率）——分支判定天然不平衡，
    必须配 F1 而不是只看准确率（总体方案 §5.3）。"""
    pairs = list(zip(y_true, y_pred))
    cats = sorted(set(y_true) | set(y_pred))
    per = {}
    tp_all = tn_all = fp_all = fn_all = 0
    for c in cats:
        tp = sum(1 for t, p in pairs if p == c and t == c)
        fp = sum(1 for t, p in pairs if p == c and t != c)
        fn = sum(1 for t, p in pairs if t == c and p != c)
        tn = sum(1 for t, p in pairs if t != c and p != c)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec and rec) else (prec or rec)
        per[c] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
        tp_all += tp
        fp_all += fp
        fn_all += fn
        tn_all += tn
    micro_prec = tp_all / (tp_all + fp_all) if (tp_all + fp_all) else None
    micro_rec = tp_all / (tp_all + fn_all) if (tp_all + fn_all) else None
    micro_f1 = (
        (2 * micro_prec * micro_rec / (micro_prec + micro_rec))
        if (micro_prec and micro_rec)
        else (micro_prec or micro_rec)
    )
    acc = sum(1 for t, p in pairs if t == p) / len(pairs) if pairs else None
    return {
        "n": len(pairs),
        "accuracy": acc,
        "micro": {"precision": micro_prec, "recall": micro_rec, "f1": micro_f1},
        "per_class": per,
    }


def _fmt_opt(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def _compute_soft_dim_agreement(
    site_rows: Sequence[Mapping[str, Any]],
    *,
    requested_dims: Sequence[str],
    tolerance: int,
) -> dict[str, dict[str, Any]]:
    """D10 软维度一致率（plan §三·第一步）的逐样单列计算。

    与硬分类一致率（``is_equivalent``）共用一组 ``site`` 行，但**只走
    calibration set**（plan contract 5「calibration 优先于 holdout」——
    holdout 留给最终评估，软维度对齐先在 calibration 上跑）。

    输入侧口径：
      - **gold 侧** = ``golden.dimension_scores``（黄金集人工 1-5 分档）；
      - **pred 侧** = 行级 ``dimension_scores``（overlay-scout 写回的
        d2/d4/d5/d6 scorer 输出——judge 上岗前的占位 pred，与 LLM score
        **不是同一物**，由 ``run_overlay_scout`` 落盘后保证）。

    维度名发现（``requested_dims`` 为空）：取 gold 侧出现过的 dim 与
    ``alignment.SOFT_DIM_NAMES`` 的交集；白名单外的 dim 静默抛弃，不参与计算。
    N=0 的 dim **不进 dict**（contract 3「空样本不参与」），输出报表里
    不会出现「0/0 = 0%」误导。
    """
    from trajectory_pipeline.evaluation.golden.alignment import (
        SOFT_DIM_NAMES,
        dim_agreement as _dim_agree,
    )

    # 只认同头条档（``HEADLINE_SPLIT``）：软维度与硬分类必须看同一个池子，
    # 否则「D-10 在调参池上算、软维度在别的档上算」这种错配看不出来。
    calib = [r for r in site_rows if r.get("__split__") == HEADLINE_SPLIT]

    gold_dims: set[str] = set()
    for r in calib:
        gd = (r.get("golden") or {}).get("dimension_scores")
        if isinstance(gd, Mapping):
            gold_dims |= set(gd.keys())

    if requested_dims:
        dims = list(requested_dims)
    else:
        dims = sorted(gold_dims & set(SOFT_DIM_NAMES))

    out: dict[str, dict[str, Any]] = {}
    for dim in dims:
        n = 0
        agreed = 0
        skipped_no_pred = 0
        skipped_no_gold = 0
        skipped_invalid = 0
        for r in calib:
            gd = (r.get("golden") or {}).get("dimension_scores") or {}
            pd = r.get("dimension_scores") or {}
            t = gd.get(dim)
            p = pd.get(dim)
            if t is None:
                skipped_no_gold += 1
                continue
            if p is None:
                skipped_no_pred += 1
                continue
            verdict = _dim_agree(t, p, tolerance=tolerance)
            if verdict is None:
                skipped_invalid += 1
                continue
            n += 1
            if verdict:
                agreed += 1
        if n == 0:
            continue
        out[dim] = {
            "n": n,
            "agreed": agreed,
            "agreement_ratio": agreed / n,
            "skipped_no_gold": skipped_no_gold,
            "skipped_no_pred": skipped_no_pred,
            "skipped_invalid": skipped_invalid,
            "tolerance": tolerance,
        }
    return out


# --------------------------------------------------------------------------
# 候选构建（candidates）
# --------------------------------------------------------------------------


def _code_block(o: Mapping[str, Any] | None) -> dict[str, Any]:
    """从一条 outcome 提炼 ``code`` 字典（站点级 pred 侧）。

    形状与 v1–v16 的候选行**逐字一致**——下游（D-10 的 pred 侧、
    分诊卡、URL 冲突读数）全按这七个键读，多一个少一个都要跟着改。
    """
    if o is None:
        return {
            "branch": outcomerules.UNRESOLVED,
            "branch_label": "",
            "question": "",
            "evidence": "",
            "source": "",
            "fallback_used": False,
            "reached_play_page": False,
        }
    return {
        "branch": o.get("branch"),
        "branch_label": o.get("branch_label") or "",
        "question": o.get("question") or "",
        "evidence": o.get("evidence") or "",
        "source": o.get("source") or "",
        "fallback_used": bool(o.get("fallback_used")),
        "reached_play_page": bool(o.get("reached_play_page")),
    }


def _site_entries(
    archive: Mapping[str, Any],
    *,
    task_id: str,
    run_id: str,
    surface: str,
    source_kind: str = "archive_outcome",
) -> list[dict[str, Any]]:
    """把一条存档摊成**站点级明细**（方案 23 的 ``site_outcomes[]``）。

    站点级 ``golden_id`` 沿用**旧键** ``{task}__{run}__{url_hash}``
    ⇒ **306 条人核标注的键一个字不用改**（改键 = 动人核数据 ⇒ 需人签）。

    口径（**C 口径**，见 :func:`trajectory_pipeline.outcomerules.site_entries`）
    ----------------------------------------------------------------
    每个 url 一行；行里的 outcome **优先取「被某个访问点配到过」的那条**，
    该 url 一条都没被访问点配到过时才取末条（孤儿记账）。

    为什么不是「同 url 一律取末条」
    ------------------------------
    P2 的访问点用**逐档配对**取自己的 outcome（候选 → 落地 → 播放页，
    每档匹 ``site_url`` 或 ``url``，同档取末条）。两套口径在
    **79/1386 个访问**上给出不同的 outcome ⇒ 候选行的 ``code`` 与
    P2 访问点的 outcome **对不上** ⇒ 「这个站点是轨迹里哪一段」就没法答，
    而 D-5/D-6 打分打的就是那一段的观察。

    ⇒ C 口径让**两边取到同一条 outcome**（判据：outcome 下标）。

    ⚠️ **url 键集合一个字不变**（实测：口径 C 与「同 url 取末条」的
    键集合**完全相同**，A−C = C−A = 0）⇒ 人核标注一条不丢；
    而只留「访问点配到过的」（口径 B）会少 **205** 个键 ⇒ 83 条标注挂不上。

    ⚠️ 键不变、**内容**变：同一个 url 的 pred 侧可能从「同 url 末条」
    换到「访问点配到的那条」。已冻结的版本**不受影响**（冻结档存的是
    冻结当时的行），只有**新建**的版本会带上新口径。
    """
    out: list[dict[str, Any]] = []
    for entry in outcomerules.site_entries(archive):
        o = entry.outcome or {}
        url = entry.url
        out.append(
            {
                "golden_id": f"{task_id}__{run_id}__{_url_hash(url)}",
                "source_kind": source_kind,
                "url": url,
                "site_url": o.get("site_url") or "",
                "play_page_url": o.get("play_page_url") or "",
                "access_surface": surface,
                "code": _code_block(entry.outcome),
                #: pred 侧软维度分数 / 明细 / 状态。**站点级**——由
                #: ``from-scout`` / ``overlay-scout`` 按站点写入。
                #: 默认留空而不是缺键：``_labeled_rows`` 会原样抄进冻结行，
                #: 缺键与「没评分」在冻结档里会变成两种形状。
                "dimension_scores": None,
                "scores_detail": [],
                "status": None,
                "scorer_version": None,
                "outcome_index": entry.outcome_index,
                # 配到它的访问点序号（0 = 孤儿记账，没有访问点）。
                # **它是「这个站点是轨迹里哪一段」的另一半答案**——
                # 另一半是 P2 的步区间。
                "visit_index": entry.visit_index,
                "golden": None,
                "split": "",
            }
        )
    return out


def _trajectory_row(
    *,
    task_id: str,
    run_id: str,
    surface: str,
    persona: Mapping[str, Any] | None,
    site_outcomes: Sequence[Mapping[str, Any]],
    archive: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """组装一行**轨迹级**候选（方案 23）。

    轨迹级结论按 owner 裁定 ② 取**末条** outcome
    （:func:`trajectory_pipeline.outcomerules.task_conclusion`），
    并把它的下标记进 ``code_index``——站点明细靠它认出「头部站点」
    （:func:`trajectory_pipeline.evaluation.golden.rows.headline_site`）。
    """
    concl = outcomerules.task_conclusion(archive or {})
    return {
        "golden_id": rows_mod.trajectory_id(task_id, run_id),
        "source_kind": rows_mod.SOURCE_TRAJECTORY,
        "task_id": task_id,
        "run_id": run_id,
        "trajectory_id": rows_mod.trajectory_id(task_id, run_id),
        # 预测侧采集面（方案 20 §R3）。候选行顶层——与
        # ``golden.access_surface``（金标侧）分居两处，因为它们是
        # **两个不同的面**，合成一格就没法判「跨面」了。
        "access_surface": surface,
        "code": _code_block(concl.outcome),
        "code_index": concl.index,
        "code_reason": concl.reason,
        "persona": dict(persona) if persona else None,
        "golden": None,
        "site_outcomes": [dict(s) for s in site_outcomes],
        "retest": None,
    }


def _report_candidates(candidates: Sequence[Mapping[str, Any]]) -> None:
    total = len(candidates)
    by_kind = collections.Counter(c["source_kind"] for c in candidates)
    sites = rows_mod.expand_site_rows(candidates)
    by_branch = collections.Counter(
        (c.get("code") or {}).get("branch") or SUCCESS_LABEL for c in sites
    )
    print(f"候选总数 {total}（**轨迹级**，一条 Run 一行）：来源 {dict(by_kind)}")
    print(f"站点级明细 {len(sites)} 条 · 分支分布（None = 成功）：")
    for branch, n in sorted(by_branch.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        flag = ""
        if branch not in (SUCCESS_LABEL, None) and n < MIN_PER_BRANCH:
            flag = f"  ⚠️ < {MIN_PER_BRANCH} 条/失败模式"
        print(f"  {str(branch):26s} {n:3d}{flag}")
    lo, hi = TARGET_SIZE
    if total < lo:
        print(
            f"⚠️ 黄金集起步规模为 {lo}–{hi} 条，当前 {total} 条，缺口 {lo - total} 条。"
            "候选只来自真实原料，缺口靠继续跑真实轨迹补齐，不虚构。"
        )
    elif total > hi:
        print(f"⚠️ 已超过目标上限 {hi} 条；可考虑按失败模式分层抽样或拆批次。")


# --------------------------------------------------------------------------
# 标注（annotate）
# --------------------------------------------------------------------------

_VALID_LABELS = None


def _load_branch_labels() -> dict[str, str]:
    """加载分支注册表；import 延后以免 builder 顶层依赖 executor。

    与负样本池/存档的 branch_label 同源，避免二次翻译走样。
    label 校验集由此自动派生：阶段 1 新增 4 分支 + deprecated 兼容在
    ``BRANCH_LABELS`` 注册即生效，无需维护第二份合法值常量（对齐方案 §5.2）。"""
    global _VALID_LABELS
    if _VALID_LABELS is None:
        from trajectory_pipeline.executor.branches import BRANCH_LABELS

        _VALID_LABELS = dict(BRANCH_LABELS)
        _VALID_LABELS[SUCCESS_LABEL] = "成功（可正常播放）"
    return _VALID_LABELS


def _label_of(row: Mapping[str, Any]) -> str:
    """取一行冻结数据的黄金标签。

    两种形状都认：v1 的 ``golden`` 是 dict（``{"label": ...}``），
    v2 起是字符串。认错形状会让「这一档用了哪些标签」读成空集，
    而空集**不越界**——于是漂移检查看起来永远是绿的。
    """
    golden = row.get("golden")
    if isinstance(golden, dict):
        return str(golden.get("label") or "")
    if isinstance(golden, str):
        return golden
    return ""


def _assert_labels_in_universe(
    rows: Sequence[Mapping[str, Any]], *, version: str
) -> set[str]:
    """冻结前核：这一批的标签必须全落在**当前版本**的宇宙内。

    这是「跨版本对比前先核对 ``label_schema_version``」从**人工纪律**
    变成**代码保证**的那一步：以前它只在文档里写着，代码从不校验，
    所以注册表长到 22 类、标记还写「15 类」这种事能一路走到 v13
    都没人看见。

    宇宙不在 :data:`LABEL_UNIVERSES` 里 ⇒ 直接抛——那是「加分支忘了
    新起版本号」，fail-closed，不猜。

    返回实际用到的标签集合（给调用方打印用）。
    """
    universe = LABEL_UNIVERSES.get(version)
    if universe is None:
        raise GoldenError(
            f"标签体系版本 {version!r} 没在 LABEL_UNIVERSES 里登记冻结副本——"
            "加分支要三步：改注册表 → 新起版本号 → 在 LABEL_UNIVERSES 加一条"
        )
    used = {lab for lab in (_label_of(r) for r in rows) if lab}
    out = sorted(used - universe)
    if out:
        raise GoldenError(
            f"标签 {out} 不在标签体系版本 {version!r} 的宇宙内"
            f"（{len(universe)} 类）——这批数据用了该版本之外的名字，"
            "冻结后『核对 label_schema_version』这条纪律就名存实亡了。"
            "要么改数据，要么新起一个版本号并登记它的冻结副本。"
        )
    return used


def _require_surface_fields(gid: str, row: Mapping[str, Any]) -> tuple[str, str]:
    """校验并返回 ``(access_surface, observed_at)``——**必填**（方案 20 §R2）。

    为什么写入口比读入口严：读的时候历史行本来就没这一栏（不回填，只能落
    ``unrecorded``）；而**写**的这一刻人正拿着证据——不趁这时问「在哪张面上、
    什么时候看的」，「人进得去 agent 被拦」这件事就永远只能归咎于模型。

    两个字段是一对：只知道面不知时刻，站点漂移后那条读数照样不可用（同一张
    面两周后可能就拦了）；所以**要么都给，要么这一行不该有 label**。
    """
    raw = row.get("access_surface")
    if not access_surface.is_declared(raw):
        raise GoldenError(
            f"{gid} 缺 access_surface（方案 20 §R2，O-d 必填）：断言一个标签就得说出"
            "**在哪张面上**看到的——自己开浏览器看填 "
            f"{access_surface.SURFACE_HUMAN!r}；看的是 P1 存档里的采集结果填 "
            f"{access_surface.SURFACE_CAMOFOX!r}（现行）/ "
            f"{access_surface.SURFACE_CAMOUFOX!r}（存量）/ "
            f"{access_surface.SURFACE_OBSCURA!r}。"
            "没开浏览器也没有存档证据 ⇒ 这一行不该有 label（fail-closed，不按默认面补）"
        )
    try:
        surface = access_surface.check_surface(raw)
    except ValueError as exc:
        raise GoldenError(f"{gid} {exc}") from None
    observed_raw = str(row.get("observed_at") or "").strip()
    if not observed_raw:
        raise GoldenError(
            f"{gid} 填了 access_surface={surface!r} 却没填 observed_at："
            "面与时刻是一对——站点会漂移，只知道面不知什么时候看的，"
            "那条读数在跨版本/跨面对比时照样不可用"
        )
    try:
        datetime.fromisoformat(observed_raw)
    except ValueError:
        raise GoldenError(
            f"{gid} observed_at={observed_raw!r} 不是 ISO-8601 时刻"
            "（例：2026-10-26T14:03:00+08:00）"
        ) from None
    return surface, observed_raw


@dataclass(frozen=True)
class BuildOptions:
    """Typed inputs for golden dataset services."""
    golden_root: pathlib.Path
    p2_root: pathlib.Path | None = None
    scout_dir: pathlib.Path | None = None
    input: pathlib.Path | None = None
    dimensions_only: bool = False
    dry_run: bool = False
    force: bool = False
    no_llm: bool = True
    version: int = 0
    from_version: int = 0
    seed: int = 42
    regression: int = 0
    regression_seed: int = REGRESSION_SEED
    refresh_scores: bool = False
    refresh_gold: bool = False
    refresh_label: bool = False
    refresh_code: bool = False
    refresh_surface: bool = False
    backfill_labeled_sites: bool = False
    json_out: pathlib.Path | None = None
    emit_disagreements: pathlib.Path | None = None
    emit_url_conflicts: str = ""
    dim_tolerance: int | None = None
    soft_dim: tuple[str, ...] = ()
    force_snapshot: bool = False

def run_annotate(args: BuildOptions) -> int:
    """合并人工标注到 annotations.jsonl。

    输入 JSONL，每行::

        {"golden_id": "...", "round": 1|2, "label": "not_play_site" | "success",
         "reviewed_by": "name", "reviewed_at": "ISO", "note": "...",
         "access_surface": "human-browser", "observed_at": "ISO",
         "dimension_scores": {"rationale_consistency": 4}, "interval_days": null}

    round=2 为 retest（D9），必须带 interval_days。同一 (golden_id, round)
    重复写入时校验 label 一致，不一致需 --force。``--force`` 是**批级**开关；
    输入行也可以带 ``{"force": true}`` **只给这一行**放行（reflow 的改判行走
    这条：它本来就是来改 label 的，而同一批里的确认行不该跟着绕过保护）。

    ``access_surface`` / ``observed_at`` **必填**（方案 20 §R2，owner 裁定 O-d）：
    断言一个标签就得说出**在哪张面上、什么时候**看到的——否则「人进得去、
    agent 被拦」这件事永远算不清是面还是模型。两种合法来源：

    - 自己开浏览器看的 ⇒ ``human-browser`` + 打开的**那一刻**；
    - 看的是 P1 存档里的采集结果 ⇒ 那张面的代号（``camofox-plain`` /
      ``obscura-plain`` / ``camoufox-plain``〔只读存量〕）+ 存档里的采集时刻。

    没开浏览器也没有存档证据 ⇒ **这一行不该有 label**（也就没有面可填）——
    这正是 fail-closed 想拦住的那种「凭印象标一行」。缺栏 / 面代号认不出 /
    时刻不是 ISO 一律退 2，**不按默认面补**（历史行不回填，`unrecorded`
    由冻结那一步自动写，不靠人手填）。

    ``--dimensions-only`` 是**另一条路**（方案 16 · 填软维度金标）：输入只带
    分数，``label`` 一字不碰。补 d2/d4/d5/d6 的人手里往往没有分支裁定，
    走整行模式就得抄一个标签——那等于伪造金标。"""
    golden_root = pathlib.Path(args.golden_root)
    if getattr(args, "dimensions_only", False):
        return _annotate_dimensions_only(args, golden_root)
    cand_path = golden_root / CANDIDATES_FILE
    if not cand_path.exists():
        raise GoldenError(f"{cand_path} 不存在；先跑 candidates")
    candidates = _load_jsonl(cand_path)
    # 可挂的 id：轨迹 id（轨迹级 scope）∪ 站点 id（站点级 scope）。
    # **scope 由候选集的结构判定**，不由 id 形状猜——老的 per-unit 轨迹 id
    # （``{task}__{run}__{unit}``）也是三段，按段数判会把它们误当成站点级。
    known: dict[str, dict[str, Any]] = {}
    scope_of: dict[str, str] = {}
    for c in candidates:
        gid = str(c.get("golden_id") or "")
        if rows_mod.is_trajectory_row(c):
            known[gid] = c
            scope_of[gid] = rows_mod.TRAJECTORY_SCOPE
            for sid in rows_mod.site_ids_of(c):
                known.setdefault(sid, c)
                scope_of.setdefault(sid, rows_mod.SITE_SCOPE)
        else:
            known[gid] = c
            scope_of[gid] = rows_mod.SITE_SCOPE
    labels = _load_branch_labels()
    # id 迁移映射表（v14）：人手里的工作表可能还带着**旧 id** ⇒ 按表换成
    # 新 id 再挂。表里没有的旧 id 不认（不猜）。
    alias = _load_alias_map(golden_root)
    # **双 id 并存**：旧 id 也能查到它指的那条候选（候选集重建前后都成立）
    for _old, _new in alias.items():
        if _new in known and _old not in known:
            known[_old] = known[_new]
            scope_of.setdefault(_old, scope_of.get(_new, rows_mod.SITE_SCOPE))

    ann_path = golden_root / ANNOTATIONS_FILE
    existing = _load_jsonl(ann_path)
    by_key = {
        (_resolve_gid(str(r["golden_id"]), alias), r.get("round", 1)): r
        for r in existing
    }

    inp = pathlib.Path(args.input)
    if not inp.exists():
        raise GoldenError(f"标注文件 {inp} 不存在")
    new_rows = _load_jsonl(inp)
    merged: dict[tuple[str, int], dict[str, Any]] = dict(by_key)
    accepted = 0
    migrated = 0
    for r in new_rows:
        raw_gid = str(r.get("golden_id") or "")
        gid = _resolve_gid(raw_gid, alias)
        if gid != raw_gid:
            migrated += 1
        if gid not in known:
            raise GoldenError(
                f"标注里 {raw_gid} 不在 {len(candidates)} 条候选中；先 candidates 或核对 id"
                + (f"（按映射表换成 {gid} 仍不在）" if gid != raw_gid else "")
            )
        rnd = int(r.get("round", 1))
        if rnd not in (1, 2):
            raise GoldenError(f"{gid} round={rnd} 非法，只支持 1（初测）/ 2（retest）")
        label = r.get("label")
        if label not in labels:
            raise GoldenError(f"{gid} label={label!r} 不在注册表 {sorted(labels)}")
        if rnd == 2 and not r.get("interval_days"):
            raise GoldenError(
                f"{gid} retest 必须带 interval_days（D9 边界②：固定并记录实际间隔）"
            )
        dims = r.get("dimension_scores")
        if dims is not None:
            if not isinstance(dims, dict) or not dims:
                raise GoldenError(f"{gid} dimension_scores 须为非空 dict {{dim: 1..5}}")
            bad = {
                k: v
                for k, v in dims.items()
                if not isinstance(v, (int, float)) or not (1 <= v <= 5)
            }
            if bad:
                raise GoldenError(f"{gid} dimension_scores 越界 {bad}，允许 1..5")
        surface, observed_at = _require_surface_fields(gid, r)
        prev = by_key.get((gid, rnd))
        # ⚠️ **逐行 force**（H-3）：输入行可以带 ``{"force": true}`` 只给
        # **这一行**放行。reflow 的改判行正是「来改 label 的」⇒ 必须绕过
        # 同键不一致保护；而确认行若与已有标注不一致，那是标签漂移，**要拦**。
        # 用批级 ``--force`` 会让一行改判替整批打开这个口子。
        # ``force`` 只作为输入开关读，不写进 annotations.jsonl。
        row_force = bool(r.get("force")) or bool(getattr(args, "force", False))
        if prev and prev.get("label") != label and not row_force:
            raise GoldenError(
                f"{gid} round={rnd} 已有 label={prev.get('label')!r}，"
                f"新标 {label!r} 不一致；确认后 --force"
            )
        merged[(gid, rnd)] = {
            # ⚠️ **先带旧的其余字段**：合并不是替换。软维度的
            # ``dimension_note`` / ``dimension_reviewed_by`` /
            # ``dimension_reviewed_at`` 是**另一笔账**（整行模式不该动它们，
            # 也不该把它们清掉——清掉不报错，只是那一行的理由悄悄没了）。
            **(prev or {}),
            "golden_id": gid,
            "round": rnd,
            "label": label,
            "label_label": labels[label],
            "reviewed_by": r.get("reviewed_by") or "",
            "reviewed_at": r.get("reviewed_at") or _now_iso(),
            "note": r.get("note") or "",
            "access_surface": surface,
            "observed_at": observed_at,
            "dimension_scores": dims,
            "interval_days": r.get("interval_days"),
        }
        # ``scope`` **只给轨迹级行写**：站点级的存量标注**一个字不动**
        # （人核数据不因格式升级被改写）。缺失即站点级——读的时候 scope 由
        # 候选集的结构判定，这个字段是给人看的，不是给代码读的。
        if scope_of.get(gid) == rows_mod.TRAJECTORY_SCOPE:
            merged[(gid, rnd)]["scope"] = rows_mod.TRAJECTORY_SCOPE
        accepted += 1

    # ⚠️ **行序按原文件来**：整表重排会把 306 行全动 ⇒ diff 里看不见真正
    # 改的那一行。新键（这次新标的）按 (golden_id, round) 排序追加在后面。
    order: list[tuple[str, int]] = []
    for r in existing:
        key = (_resolve_gid(str(r.get("golden_id") or ""), alias), int(r.get("round", 1)))
        if key not in order:
            order.append(key)
    for key in sorted(merged, key=lambda k: (k[0], k[1])):
        if key not in order:
            order.append(key)
    ordered = [merged[k] for k in order]
    _dump_jsonl(ann_path, ordered, force=True)
    r1 = sum(1 for x in ordered if x["round"] == 1)
    r2 = sum(1 for x in ordered if x["round"] == 2)
    print(
        f"→ 已写 {ann_path}：累计初测 {r1} 条、retest {r2} 条（本次合并 {accepted} 条）"
    )
    if migrated:
        print(
            f"  ↻ 其中 {migrated} 条按 id 迁移映射表换了键（旧 id → 新 id）；"
            "标签内容一个字没动"
        )
    if r2:
        intervals = sorted(
            x["interval_days"] for x in ordered if x.get("interval_days")
        )
        print(f"  实际重测间隔天数：{intervals}")
    return 0


def _annotate_dimensions_only(args: BuildOptions, golden_root: pathlib.Path) -> int:
    """``annotate --dimensions-only``：**只合并软维度分数**，标签一字不碰。

    输入接受两种形态（见 :func:`group_fills`）：工作表行
    ``{golden_id, dimension, gold_score}`` 或手写补丁
    ``{golden_id, dimension_scores: {d5: 4}}``。

    三条与整行模式**故意不同**的规矩：

    - **不要求 label**——补分数的人不该被迫抄一个分支裁定；
    - **只认已存在的 round=1 标注**——分数不能凭空造样本；
    - **默认不覆盖已填的分**（``--force`` 才覆盖）——同键同值幂等跳过。

    谁填的记在 ``dimension_reviewed_by`` / ``dimension_reviewed_at``，
    **不覆盖标签的原署名人**：那是两笔账。
    """
    ann_path = golden_root / ANNOTATIONS_FILE
    existing = _load_jsonl(ann_path)
    if not existing:
        raise GoldenError(
            f"{ann_path} 里还没有标注：软维度分数必须挂在一条已有标注上，"
            "先跑 `annotate`（整行模式）补标签"
        )
    inp = pathlib.Path(args.input)
    if not inp.exists():
        raise GoldenError(f"标注文件 {inp} 不存在")
    rows = _load_jsonl(inp)
    if not rows:
        raise GoldenError(f"{inp} 是空的")
    # 迁移期：工作表可能还带着**旧 id** ⇒ 先按映射表换成新 id 再合并
    # （换不了的不动 ⇒ merge 会明说「找不到对应标注」，不静默丢）。
    alias = _load_alias_map(golden_root)
    if alias:
        rows = [
            ({**r, "golden_id": _resolve_gid(str(r.get("golden_id") or ""), alias)}
             if r.get("golden_id") else r)
            for r in rows
        ]
    try:
        fills = group_fills(rows)
        if not fills:
            raise DimScoreError(
                "输入里没有一个填好的格子（gold_score 全是空）——"
                "**没填不是判不了**：判不了写 null，没看就留空"
            )
        merged, stats = merge_dimension_scores(
            existing, fills, allow_overwrite=bool(args.force)
        )
    except DimScoreError as exc:
        raise GoldenError(str(exc)) from exc
    if not stats["changed"]:
        print(
            f"→ 无变化：{stats['unchanged']} 条与现有分数相同（幂等跳过），未写盘"
        )
        return 0
    ordered = sorted(
        merged, key=lambda r: (str(r.get("golden_id") or ""), int(r.get("round", 1)))
    )
    _dump_jsonl(ann_path, ordered, force=True)
    per_dim = " · ".join(
        f"{dim} {n}" for dim, n in sorted(stats["per_dim"].items())
    )
    print(
        f"→ 已写 {ann_path}：合并 {stats['changed']} 条"
        f"（幂等跳过 {stats['unchanged']} 条 · 人判判不了 {stats['judged_na']} 格）"
    )
    print(f"  本次补的格子：{per_dim}")
    if stats["evidence_only"]:
        print(
            f"  只补凭据（**分数一格未动**）：{stats['evidence_only']} 条"
            "——分数早就在库里、判读理由不在 ⇒ 把理由补回"
        )
    if stats["overwritten"]:
        print(f"  ⚠ 覆盖已有分数 {stats['overwritten']} 格（--force）")
    print(
        "  下一步：`freeze --from-version <上一版> --refresh-gold`"
        " 把分数带进新版本——**金标变动 = 新基线**，与前版不可比"
    )
    return 0


# --------------------------------------------------------------------------
# 冻结（freeze）
# --------------------------------------------------------------------------


def _golden_of(a: Mapping[str, Any]) -> dict[str, Any]:
    """从一条标注里取出 ``golden`` 字典（站点级 / 轨迹级共用同一形状）。

    ``access_surface`` / ``observed_at``（方案 20 §R2）**一并抄进 ``golden``**：
    各行是在哪张面上、什么时候看到的。旧标注没有这两栏 ⇒ ``access_surface``
    落 :data:`access_surface.SURFACE_UNRECORDED`（面未声明），**不按默认面补**
    ——历史行不回填，跨面比较时它们本来就不可判定。
    """
    declared = access_surface.surface_of_annotation(a)
    golden = {
        "label": a["label"],
        "label_label": a["label_label"],
        "reviewed_by": a["reviewed_by"],
        "reviewed_at": a["reviewed_at"],
        "note": a["note"],
        "dimension_scores": a.get("dimension_scores"),
        "access_surface": declared,
    }
    if access_surface.is_declared(declared):
        golden["observed_at"] = str(a.get("observed_at") or "")
    return golden


def _round1_annotations(
    annotations: Sequence[Mapping[str, Any]],
    alias: Mapping[str, str] | None = None,
) -> dict[str, Mapping[str, Any]]:
    """round=1 标注按 id 归并（id 迁移表先过一遍）。

    **两条标注解析到同一个 id ⇒ 抛**：那说明有人把同一个访问核了两次且键
    不一致，不能挑一条当真的。
    """
    alias = alias or {}
    ann1: dict[str, Mapping[str, Any]] = {}
    origin: dict[str, str] = {}
    for r in annotations:
        if r.get("round") != 1:
            continue
        raw = str(r.get("golden_id") or "")
        gid = _resolve_gid(raw, alias)
        if gid in ann1 and origin.get(gid) != raw:
            raise GoldenError(
                f"两条 round=1 标注解析到同一个 id {gid!r}"
                f"（{origin.get(gid)!r} 与 {raw!r}）⇒ 迁移期撞键，"
                "不替人挑一条当真的"
            )
        ann1[gid] = r
        origin[gid] = raw
    return ann1


def _labeled_rows(
    candidates: Sequence[Mapping[str, Any]],
    annotations: Sequence[Mapping[str, Any]],
    alias: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """把 round=1 标注合并进候选，产出「可冻结」的**站点级**样本。

    ⚠️ **返回的仍是站点级行**（形状与 v1–v16 的冻结档逐字一致）：
    冻结档是 **D-10 的测量底座**，而 D-10 的测量单元是**站点**
    （人核的是站点，code 判的也是站点）。

    ⇒ 轨迹级化只改**数据集的交付粒度**（候选集 / ``trajectories.jsonl`` /
    LS 上传），**不改测量的口径** ⇒ 冻结档一个字节都不动 ⇒ D-10 的分母
    （当前 128）与历史读数保持逐字可比。

    轨迹级标注（人核整条轨迹）**不进**这里——它进
    :func:`_labeled_trajectories` 与 ``trajectories.jsonl``。两笔账，两处落盘。

    ``alias``（id 迁移映射表）：标注挂在**旧 id** 上时，按表换成新 id
    再挂 ⇒ 迁移期人核标签不丢。
    """
    ann1 = _round1_annotations(annotations, alias)
    out: list[dict[str, Any]] = []
    for c in candidates:
        if rows_mod.is_trajectory_row(c):
            # ⚠️ **顶层分数不许静默丢**（H-2 事实 5）：站点行只抄
            # ``site_outcomes[]`` 里的分数，轨迹行顶层的 ``dimension_scores``
            # 没有任何站点能认领。以前这里直接忽略 ⇒ 候选看着有分，
            # 冻结出来的站点行全空，直到 ``--refresh-scores`` 才退 2。
            # 现在在**冻结入口**就报，并指出正确的挂法。
            top_scores = c.get("dimension_scores")
            if isinstance(top_scores, Mapping) and top_scores:
                raise GoldenError(
                    f"轨迹级候选 {c.get('golden_id')!r} 顶层带 "
                    f"dimension_scores={dict(top_scores)!r}，但它不属于任何"
                    "站点——冻结只读 site_outcomes[].dimension_scores。"
                    "把分数写到对应站点的明细条目上（from-scout / "
                    "overlay-scout 会做），**不替它猜一个站点**"
                )
            persona = c.get("persona")
            for site in c.get("site_outcomes") or ():
                a = ann1.get(str(site.get("golden_id") or ""))
                if not a:
                    continue
                out.append(
                    {
                        "golden_id": str(site.get("golden_id") or ""),
                        "source_kind": str(site.get("source_kind") or ""),
                        "task_id": c.get("task_id"),
                        "run_id": c.get("run_id"),
                        "url": site.get("url") or "",
                        "site_url": site.get("site_url") or "",
                        "play_page_url": site.get("play_page_url") or "",
                        "access_surface": site.get("access_surface"),
                        "code": site.get("code"),
                        # pred 侧的软维度分数：**站点级**的，在明细条目上。
                        # ⚠️ 不抄的话，新冻结档的站点行**没有分数** ⇒
                        # D-10 的软维度一致性分母整个塌掉（而分母是绑定口径）。
                        "dimension_scores": site.get("dimension_scores") or {},
                        "scores_detail": site.get("scores_detail") or [],
                        "status": site.get("status"),
                        "scorer_version": site.get("scorer_version"),
                        "persona": persona,
                        "golden": _golden_of(a),
                        "retest": None,
                    }
                )
            continue
        # 旧形状的候选行本身就是站点级
        a = ann1.get(str(c.get("golden_id") or ""))
        if not a:
            continue
        row = dict(c)
        row["golden"] = _golden_of(a)
        out.append(row)
    return out


def _backfill_labeled_sites(
    parts: Mapping[str, Sequence[Mapping[str, Any]]],
    cand_path: pathlib.Path,
    ann_path: pathlib.Path,
    alias: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """继承式冻结的**单行回填**：把新补的人核站点补进源版本的对应档。

    为什么需要它：继承式冻结只搬源版本的三档行，**不读** candidates /
    annotations（回头重切会重洗，逐版可比就没了）。但人后来补标的站点
    （v17 的 3 条头部站点就是）不在源版本里 ⇒ 不加这一步，它们永远进不了
    任何版本（除非非继承式重切，那会把 D-10 分母整体换掉）。

    补行规则（**不猜**）：

    1. 只补**已冻结轨迹**的站点——该轨迹在源版本三档里至少有一条
       ``source_kind != "p2_sample"`` 的行；其它轨迹的标注不碰（它们要等
       下一版全量冻结自己进来）；
    2. 目标档 = 该轨迹**其余站点所在的唯一档**。跨档（同一轨迹的站点分在
       两档以上）⇒ **拒绝冻结**——按轨迹挑一档就是猜，而档位是 D-10 的
       分母口径；
    3. 行内容从 ``candidates + annotations`` **现算**（与全量冻结同一套
       :func:`_labeled_rows`，不手抄第二份形状）；
    4. 已在源版本三档里的 id 一律不碰（既有行逐字节不动）。

    返回 ``(parts, stats)``；``stats`` 里带 ``outcome_index_by_site``——
    补进来的站点在**源存档**里的 outcome 下标（模板快照只装已冻结站点，
    查不到新补站点的下标 ⇒ 由这里按 live 候选补上，否则 ``headline_site``
    永远认不出头部）。
    """
    if not cand_path.exists():
        raise GoldenError(
            f"--backfill-labeled-sites 需要 {cand_path}：新标注的站点行要从候选集现算"
        )
    if not ann_path.exists():
        raise GoldenError(
            f"--backfill-labeled-sites 需要 {ann_path}：没有标注就没有可补的行"
        )
    candidates = _load_jsonl(cand_path)
    annotations = _load_jsonl(ann_path)
    labeled = _labeled_rows(candidates, annotations, alias)

    new_parts: dict[str, list[dict[str, Any]]] = {
        split: list(rows) for split, rows in parts.items()
    }
    existing = {
        str(r.get("golden_id") or "")
        for rows in new_parts.values()
        for r in rows
    }
    # 已冻结轨迹 → 它出现在哪些档（p2_sample 占位行不算轨迹）
    traj_splits: dict[str, set[str]] = collections.defaultdict(set)
    for split, rows in new_parts.items():
        for r in rows:
            if str(r.get("source_kind") or "") == "p2_sample":
                continue
            tid = rows_mod.trajectory_id(
                str(r.get("task_id") or ""), str(r.get("run_id") or "")
            )
            traj_splits[tid].add(split)

    # 补进来的站点在源存档里的 outcome 下标（对齐 ``code_index`` 用）
    idx_map: dict[str, int] = {}
    for c in candidates:
        if not rows_mod.is_trajectory_row(c):
            continue
        for s in c.get("site_outcomes") or ():
            gid = str(s.get("golden_id") or "")
            idx = s.get("outcome_index")
            if gid and isinstance(idx, int):
                idx_map.setdefault(gid, idx)

    added: dict[str, list[str]] = {split: [] for split in new_parts}
    outcome_index_by_site: dict[str, int] = {}
    skipped_already_frozen = 0
    skipped_other: list[str] = []
    for row in sorted(labeled, key=lambda r: str(r.get("golden_id") or "")):
        gid = str(row.get("golden_id") or "")
        if not gid:
            continue
        if gid in existing:
            skipped_already_frozen += 1
            continue
        tid = rows_mod.trajectory_id(
            str(row.get("task_id") or ""), str(row.get("run_id") or "")
        )
        splits = traj_splits.get(tid)
        if not splits:
            # 不是已冻结轨迹的站点：不补（它得等下一次全量冻结）
            skipped_other.append(gid)
            continue
        if len(splits) > 1:
            raise GoldenError(
                f"--backfill-labeled-sites 不能补 {gid}：它所属轨迹 {tid} 在源版本"
                f"里跨着 {sorted(splits)} 档，**没有唯一目标档**。按轨迹挑一档就是"
                "猜，而档位是 D-10 的分母口径 ⇒ 不冻结；要么人工把这条轨迹的站点"
                "统一到一档，要么改用非继承式冻结（会重洗分档）"
            )
        split = next(iter(splits))
        new_parts[split].append(dict(row))
        existing.add(gid)
        added[split].append(gid)
        if gid in idx_map:
            outcome_index_by_site[gid] = idx_map[gid]

    stats: dict[str, Any] = {
        "enabled": True,
        "rule": "same-split-as-trajectory",
        "added": {split: ids for split, ids in added.items() if ids},
        "added_counts": {split: len(ids) for split, ids in added.items() if ids},
        "skipped_already_frozen": skipped_already_frozen,
        "skipped_other_trajectory": sorted(skipped_other),
        # 对齐键（不是冻结时的事实）：补进来的站点在源存档里的 outcome 下标
        "outcome_index_by_site": dict(sorted(outcome_index_by_site.items())),
        # 既有行的金标一个字没动 ⇒ 不是「换尺子」；但调参池行数变了，
        # 新行在旧版侧记 only_current（gate 报告里看得见）。
        "baseline_reset": False,
        "note": (
            "只补已冻结轨迹的新标注站点；目标档 = 该轨迹其余站点所在唯一档，"
            "跨档则拒冻结（不猜）。既有行逐字节不动。"
        ),
    }
    return new_parts, stats


def _build_trajectory_dataset(
    candidates: Sequence[Mapping[str, Any]],
    split_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    annotations: Sequence[Mapping[str, Any]],
    alias: Mapping[str, str] | None = None,
    *,
    templates: Sequence[Mapping[str, Any]] | None = None,
    source_headline_unresolved: Sequence[str] = (),
    outcome_index_fallback: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把「轨迹级候选」与「冻结的站点级行」合成**轨迹级数据集**。

    这是 ``v<N>/trajectories.jsonl`` 的内容：**一条轨迹一行**（方案 23）。
    站点级明细收在 ``site_outcomes[]`` 里，每条带自己的 ``split``——
    **分档仍是站点级的**（实测 33/50 条轨迹的站点跨着三档；按轨迹重切会把
    D-10 的分母整个换掉，而那个分母是绑定口径）。

    三处内容的分工：
    - **轨迹来源**：``templates``（继承式冻结读**源版本快照**）优先；
      没有快照时才用 ``candidates`` 里的**轨迹级**行；
    - **冻结行**：站点级金标 / 评分 / 档位（**冻结时的事实**，不重算）；
    - **标注**：**仅在没有模板时**用于挂轨迹级金标——有模板时行内容
      「继承不动」，轨迹级金标的改动只走 ``--refresh-label/gold``。

    ⚠️ **模板的 ``site_outcomes[]`` 只装已冻结的站点**（不是源存档的全部
    outcome）⇒ 快照里查不到 ``code_index`` **不代表它不存在**。那种情况
    以**源版本 manifest** 的 ``dataset.consistency.headline_unresolved``
    为准（``source_headline_unresolved``）——源版本自己冻结时已经按
    「来源里存在、只是没进冻结集」核过一遍，继承它的结论，而不是拿一份
    被过滤过的明细去重判。没记在源 manifest 里的仍按坏数据退 2。

    ⚠️ **``p2_sample`` 占位行不是站点**（H-5）：它没有 URL、没有 P1 存档，
    混进 ``site_outcomes[]`` 只会给交付层加一条空站点。整行跳过并计数。

    ⚠️ **候选缺失不猜**：返回的 ``missing_candidates`` 由调用方决定
    「整层不生成」还是「退 2」——**绝不**再像以前那样 `or {}` 静默产出一条
    ``code=None``、``code_index=None`` 的轨迹。

    Returns:
        ``(rows, stats)``。``stats`` 记来源、跳过量、缺失量与站点行数，
        由调用方写进 manifest（指纹见 :func:`_trajectory_source_info`）。
    """
    ann1 = _round1_annotations(annotations, alias)
    template_by_id = {
        str(t.get("golden_id") or ""): t for t in (templates or ())
    }
    # 源版本 manifest 记过的「头部未定」id（见 docstring：模板明细被过滤过，
    # 快照里查不到 ``code_index`` 不等于它不存在）。
    legit_unresolved = {str(x) for x in source_headline_unresolved}
    # ⚠️ 只认**轨迹级**候选。旧形状的站点级候选（``data_scout/candidates``）
    # 顶层没有 ``site_outcomes``，拿它造轨迹只会得到 code=None 的空壳。
    cand_by_id = {
        str(c.get("golden_id") or ""): c
        for c in candidates
        if rows_mod.is_trajectory_row(c)
    }
    sites_by_traj: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    skipped_placeholders = 0
    for split, rows in split_rows.items():
        for r in rows:
            if str(r.get("source_kind") or "") == "p2_sample":
                skipped_placeholders += 1
                continue
            tid = rows_mod.trajectory_id(
                str(r.get("task_id") or ""), str(r.get("run_id") or "")
            )
            site = dict(r)
            site["split"] = split
            sites_by_traj[tid].append(site)

    # 一条轨迹必须至少有一个来自 P1 的站点（``archive_outcome``）。
    # 纯 ``negative_pool`` / ``p2_sample`` 分组只是「同一 task+run 的记账」，
    # 不是一条跑过的轨迹——把它们写成轨迹行就是虚构交付层。
    kept: dict[str, list[dict[str, Any]]] = {}
    dropped_groups: list[str] = []
    for tid, sites in sites_by_traj.items():
        if any(str(s.get("source_kind") or "") == "archive_outcome" for s in sites):
            kept[tid] = sites
        else:
            dropped_groups.append(tid)

    out: list[dict[str, Any]] = []
    missing: list[str] = []
    #: ``code_index`` 指向的站点在**来源**里存在、但**没进三档冻结行**
    #: （没被人核过）。这在交付层里是合法的「头部定不出」——下游
    #: ``rows.headline_split`` 返回空 ⇒ 档闸 fail-closed 跳过。它**不是**
    #: 坏数据，不该把整层冻结挡死；但必须记进 manifest，不能静默。
    headline_outside_frozen: list[str] = []
    for tid in sorted(kept):
        sites = kept[tid]
        template = template_by_id.get(tid)
        cand = cand_by_id.get(tid)
        if template is None and cand is None:
            missing.append(tid)
            continue
        if cand is not None:
            top_scores = cand.get("dimension_scores")
            if isinstance(top_scores, Mapping) and top_scores:
                raise GoldenError(
                    f"轨迹级候选 {tid!r} 顶层带 dimension_scores，但它不属于"
                    "任何站点——交付层只读 site_outcomes[].dimension_scores。"
                    "**不替它挑一个站点**"
                )
        source = template if template is not None else cand
        assert source is not None
        head = sites[0]
        # ⚠️ **头部站点要认得出** ⇒ 明细条目得带 `outcome_index`
        # （`rows.headline_site` 按它对齐 `code_index`；`code_index` = 末条
        # outcome 的下标，两者**同一坐标系**）。
        # ⚠️ **冻结的站点行不带它**（实测 0/131 行有）⇒ 从**轨迹来源**的明细
        # 按 `golden_id` 回填。⚠️ **它不是「冻结时的事实」**，只是**对齐键**
        # ⇒ 回填**不动** `split` / `golden` / `code` 任何一个。
        idx_by_gid = {
            str(s.get("golden_id") or ""): s["outcome_index"]
            for s in (source.get("site_outcomes") or ())
            if s.get("golden_id") and "outcome_index" in s
        }
        # ⚠️ 单行回填（``--backfill-labeled-sites``）：新补的站点不在模板
        # 明细里 ⇒ 快照查不到它的 ``outcome_index``。模板优先，回填补缺。
        if outcome_index_fallback:
            for sid, idx in outcome_index_fallback.items():
                idx_by_gid.setdefault(str(sid), idx)
        for s in sites:
            if s.get("outcome_index") is None:
                got = idx_by_gid.get(str(s.get("golden_id") or ""))
                if got is not None:
                    s["outcome_index"] = got
        # ⚠️ **头部站点没进冻结集** = 结论指向的那条 outcome 在**来源**里
        # 真实存在，只是那个站点没被人核过 ⇒ 不在三档冻结行。交付层照写，
        # 头部记「未定」（`headline_site` 认不出是**合法状态**），由档闸
        # fail-closed 跳过——与 `code_index == -1` 同等处置。
        # 判据必须落在**来源**上：来源也找不到这个下标 ⇒ 明细与结论真的
        # 对不上，`_check_trajectory_layer` 照旧退 2。
        src_index = source.get("code_index")
        if isinstance(src_index, int) and src_index >= 0:
            src_indices = {
                s.get("outcome_index")
                for s in (source.get("site_outcomes") or ())
            }
            frozen_indices = {s.get("outcome_index") for s in sites}
            if src_index in src_indices and src_index not in frozen_indices:
                headline_outside_frozen.append(tid)
            elif (
                template is not None
                and src_index not in frozen_indices
                and tid in legit_unresolved
            ):
                # ⚠️ **继承式冻结**：模板的 ``site_outcomes[]`` 只装**已冻结**
                # 的站点 ⇒ 上面那条「来源里存在吗」在快照上必然查不到。
                # 源版本 manifest 已记过「这条的头部在冻结集外」⇒ 继承结论；
                # 没记过的（源版本认为头部正常/坏数据）仍由门禁退 2。
                headline_outside_frozen.append(tid)
        if template is not None:
            # **继承式：行内容不动**。只替换站点明细（冻结行是本次的事实）
            # 与派生的 splits；轨迹级字段、golden、tags 全部照抄源版本。
            row = dict(template)
            row["site_outcomes"] = sites
            row["splits"] = dict(collections.Counter(s["split"] for s in sites))
            row["golden_id"] = tid
            row["trajectory_id"] = tid
        else:
            assert cand is not None
            row = {
                "golden_id": tid,
                "source_kind": rows_mod.SOURCE_TRAJECTORY,
                "task_id": head.get("task_id"),
                "run_id": head.get("run_id"),
                "trajectory_id": tid,
                "access_surface": cand.get("access_surface") or head.get("access_surface"),
                "code": cand.get("code"),
                "code_index": cand.get("code_index"),
                "code_reason": cand.get("code_reason"),
                "persona": cand.get("persona") or head.get("persona"),
                "sample_id": cand.get("sample_id"),
                "source_archive": cand.get("source_archive"),
                "dimension_scores": cand.get("dimension_scores"),
                "scores_detail": cand.get("scores_detail"),
                "status": cand.get("status") or head.get("status"),
                "golden": None,
                "site_outcomes": sites,
                "splits": dict(collections.Counter(s["split"] for s in sites)),
                "retest": None,
            }
            a = ann1.get(tid)
            if a:
                row["golden"] = _golden_of(a)
        out.append(row)

    stats: dict[str, Any] = {
        "trajectories": len(out),
        "site_rows": sum(len(s) for s in kept.values()),
        "skipped_placeholders": skipped_placeholders,
        "skipped_groups_without_archive": sorted(dropped_groups),
        "missing_candidates": sorted(missing),
        "headline_outside_frozen": sorted(headline_outside_frozen),
        "sources": {
            "templates": len(template_by_id),
            "trajectory_candidates": len(cand_by_id),
        },
    }
    return out, stats


def _check_trajectory_layer(
    rows: Sequence[Mapping[str, Any]],
    split_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    headline_outside_frozen: Sequence[str] = (),
) -> dict[str, Any]:
    """轨迹交付层与三档冻结行的**一致性门禁**（H-5）。

    判据（任一不成立 ⇒ 调用方退 2，**不写一条坏交付层**）：

    1. 每条轨迹的站点 ``golden_id`` 与三档冻结行按 ``(task, run)`` 分组后
       **完全一致**（不多不少、不重复）；
    2. 每个站点明细的 ``split`` 与它在三档文件里的档位一致；
    3. ``code_index`` 必须存在（``_trajectory_row`` 恒写，哪怕是 -1）；
       非负却找不到对应站点的，说明明细与结论对不上。

    ``headline_unresolved`` 单独计数、**不阻断**，两种合法情形：
    ``code_index == -1``（这份存档一条结论都没有），以及
    ``code_index`` 指向的站点**没进冻结集**（``headline_outside_frozen``：
    它在候选来源里存在，只是没被人核过 ⇒ 不在三档冻结行）。后者的
    存在性已由 :func:`_build_trajectory_dataset` 在**来源**上核过；
    来源里也找不到该下标的仍由本函数判为坏数据。⚠️ 继承式冻结的「来源」
    是源版本快照，它的 ``site_outcomes[]`` **只装已冻结站点** ⇒ 这一类
    以源版本 manifest 的 ``headline_unresolved`` 为准（见该函数 docstring）。
    """
    expected: dict[str, set[str]] = collections.defaultdict(set)
    split_of: dict[str, str] = {}
    for split, rs in split_rows.items():
        for r in rs:
            if str(r.get("source_kind") or "") == "p2_sample":
                continue
            gid = str(r.get("golden_id") or "")
            tid = rows_mod.trajectory_id(
                str(r.get("task_id") or ""), str(r.get("run_id") or "")
            )
            expected[tid].add(gid)
            split_of[gid] = split

    problems: list[str] = []
    headline_unresolved: list[str] = []
    outside_frozen = set(headline_outside_frozen)
    for row in rows:
        tid = str(row.get("golden_id") or "")
        sites = list(row.get("site_outcomes") or ())
        ids = [str(s.get("golden_id") or "") for s in sites]
        if len(ids) != len(set(ids)):
            problems.append(f"{tid}: 明细里有重复 golden_id")
        want = expected.get(tid, set())
        if set(ids) != want:
            problems.append(
                f"{tid}: 明细站点与冻结行不一致"
                f"（多 {sorted(set(ids) - want)} / 少 {sorted(want - set(ids))}）"
            )
        for s in sites:
            gid = str(s.get("golden_id") or "")
            if split_of.get(gid) != str(s.get("split") or ""):
                problems.append(
                    f"{gid}: 明细 split={s.get('split')!r} 与冻结档 "
                    f"{split_of.get(gid)!r} 不一致"
                )
        if row.get("code_index") is None:
            problems.append(f"{tid}: code_index 是 None——不是合法的轨迹结论")
        elif rows_mod.headline_site(row) is None:
            if int(row["code_index"]) < 0:
                headline_unresolved.append(tid)
            elif tid in outside_frozen:
                # 来源里有这条站点、只是没进冻结集 ⇒ 合法的「头部定不出」
                headline_unresolved.append(tid)
            else:
                problems.append(
                    f"{tid}: code_index={row['code_index']} 找不到对应站点"
                )
    if problems:
        raise GoldenError(
            "轨迹交付层与冻结行不一致（**不写**）："
            + "；".join(problems[:10])
            + (" …" if len(problems) > 10 else "")
        )
    return {
        "trajectories": len(rows),
        "headline_unresolved": sorted(headline_unresolved),
        "ok": True,
    }


def _trajectory_source_info(
    *,
    mode: str,
    template_path: pathlib.Path | None,
    cand_path: pathlib.Path | None,
    ann_path: pathlib.Path | None,
) -> dict[str, Any]:
    """轨迹层的来源指纹（H-5：manifest 必须记「这层是从哪份文件来的」）。

    继承式冻结以前在 manifest 里**一个字都不记**，而它读的是 live
    ``candidates.jsonl`` / ``annotations.jsonl``——事后无法回答
    「v17 的轨迹层是 v16 快照，还是今天的候选集？」
    """
    def _fp(path: pathlib.Path | None) -> str:
        if path is None or not path.exists():
            return ""
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    return {
        "mode": mode,
        "source_trajectories": str(template_path) if template_path else "",
        "source_trajectories_sha256": _fp(template_path),
        "live_candidates": str(cand_path) if cand_path else "",
        "live_candidates_sha256": _fp(cand_path),
        "live_annotations": str(ann_path) if ann_path else "",
        "live_annotations_sha256": _fp(ann_path),
    }


def _labeled_trajectories(
    candidates: Sequence[Mapping[str, Any]],
    annotations: Sequence[Mapping[str, Any]],
    alias: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """把 round=1 标注合并进候选，产出**轨迹级**样本（一条轨迹一行）。

    与 :func:`_labeled_rows` 的差别只有一处：**挂的位置**。
    站点级标注挂进对应站点明细；**轨迹级标注**（人核整条轨迹）挂到行顶层
    的 ``golden``。

    ⚠️ **两笔账不许互相顶**：一条轨迹可能同时有站点级金标与轨迹级金标，
    它们是两次不同的判断（这个站点是不是播放站 / 这条轨迹最后落到哪）。
    顶层 ``golden`` 与 ``site_outcomes[i].golden`` 各存各的。
    """
    ann1 = _round1_annotations(annotations, alias)
    out: list[dict[str, Any]] = []
    for c in candidates:
        if not rows_mod.is_trajectory_row(c):
            continue
        row = dict(c)
        row["site_outcomes"] = [dict(s) for s in (c.get("site_outcomes") or ())]
        for site in row["site_outcomes"]:
            a = ann1.get(str(site.get("golden_id") or ""))
            if a:
                site["golden"] = _golden_of(a)
            else:
                site["golden"] = None
        a = ann1.get(str(c.get("golden_id") or ""))
        row["golden"] = _golden_of(a) if a else None
        if row["golden"] is None and not any(
            s.get("golden") for s in row["site_outcomes"]
        ):
            continue  # 一条标注都没有 ⇒ 不是样本
        out.append(row)
    return out


def _surface_tally(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """金标行的采集面分布（方案 20 §R2）——逐版落进 manifest。

    ``unrecorded`` = **面未声明**（旧行不回填），按行数如实记，不是错误；
    ``declared`` 是「有面可说的行数」。R3 的跨面比较读这一栏决定
    「这一版能不能跟那一版比」，所以它必须是 manifest 里的一行字，
    而不是靠人翻 annotations.jsonl 数。
    """
    counter: collections.Counter[str] = collections.Counter()
    for r in rows:
        counter[access_surface.surface_of_annotation(_as_gold(r))] += 1
    by = {k: int(v) for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))}
    unrecorded = int(by.get(access_surface.SURFACE_UNRECORDED, 0))
    return {
        "by_surface": by,
        "declared": sum(by.values()) - unrecorded,
        "unrecorded": unrecorded,
    }


def _stratified_split(
    rows: Sequence[Mapping[str, Any]], seed: int, target: float, lo: float, hi: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """按元标签分层切校准/持有。分层键 = golden.label（p2 轨迹无 label 用 'trajectory'）。

    返回 (calibration, holdout, used_seed)。在 seeds=seed..seed+99 里找第一个
    calib 占比落在 [lo, hi] 的切法；找不到返回最优（最接近 target）并附带警告，
    由调用方决定是否 --force。"""
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        g = (r.get("golden") or {}).get("label") or "trajectory"
        groups[g].append(dict(r))

    best: tuple[list[dict[str, Any]], list[dict[str, Any]], int, float] | None = None
    best_dist = float("inf")
    for s in range(seed, seed + 100):
        rng = random.Random(s)
        calib, hold = [], []
        for items in groups.values():
            items = list(items)
            rng.shuffle(items)
            n = max(0, min(len(items), int(round(len(items) * target))))
            calib += items[:n]
            hold += items[n:]
        frac = len(calib) / len(rows) if rows else 0.0
        dist = abs(frac - target)
        if lo <= frac <= hi:
            return calib, hold, s
        if dist < best_dist:
            best_dist = dist
            best = (calib, hold, s, frac)
    # 循环至少执行一次且 best_dist 初值 inf，best 必然非 None；此防御只防未来改动引入空输入
    assert best is not None, "stratified split 未产生任何切分"
    return best[0], best[1], best[2]


def _rows_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    """回归集的 12 位内容指纹（方案 16 C-17「金标冻结 + diff 守卫」）。

    对**整行规范 JSON**（``sort_keys`` + 按 ``golden_id`` 排序）取 sha256：
    只指纹 id 列表挡不住"标签被人改了"，而这正是回归集最需要防的一种改法
    ——把原本判对的标签改成与模型一致，`regressed` 就永远是 0。

    ``__`` 开头的键是读冻结档时**运行时加的标注**（``__split__``），不是内容，
    指纹前剔掉：否则同一批行「freeze 时算一次、agreement 读时算一次」永远对不上。
    """
    blob = "\n".join(
        json.dumps(
            {k: v for k, v in r.items() if not str(k).startswith("__")},
            ensure_ascii=False,
            sort_keys=True,
        )
        for r in sorted(rows, key=lambda r: str(r.get("golden_id") or ""))
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _regression_slice(
    rows: Sequence[Mapping[str, Any]], k: int, *, seed: int = REGRESSION_SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """从 calibration 里切固定 ``k`` 条**站点级**行作回归集（方案 16 C-17）。

    返回 ``(regression, rest)``。三条规矩：

    1. **只收站点级**（``source_kind != "p2_sample"`` 且有 ``golden``）。
       轨迹级行没有 D-10 标签，放进回归集等于往门禁里塞永远判不了的条目。
    2. **按 ``golden.label`` 分层**，配额按层大小比例 + 余数给最大的层。
       均匀抽样会让稀有分支（``subscription_wall`` 之类）在 60 条里落到个位数，
       那条分支出回归时读不出来。
    3. **确定性**：层内用 ``random.Random(f"{seed}:{label}")``，同一输入
       两次切出同一批行。回归集一旦冻结就不再重切——重切等于把"原本判对的"
       换成"这次判对的"，门禁自证为空。
    """
    if k <= 0:
        return [], [dict(r) for r in rows]
    site = [
        r for r in rows
        if r.get("source_kind") != "p2_sample" and r.get("golden")
    ]
    if k >= len(site):
        raise GoldenError(
            f"回归集要切 {k} 条，但 calibration 只有 {len(site)} 条站点级样本；"
            "调参池会剩不下——要么少切，要么先补标注"
        )

    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in site:
        groups[str((r.get("golden") or {}).get("label") or SUCCESS_LABEL)].append(r)

    total = len(site)
    quotas = {
        label: (k * len(items)) // total for label, items in groups.items()
    }
    remainder = k - sum(quotas.values())
    # 余数分配顺序显式写死（层大优先、同大同名），不依赖 dict 插入顺序
    for label in sorted(groups, key=lambda s: (-len(groups[s]), s)):
        if remainder <= 0:
            break
        if quotas[label] < len(groups[label]):
            quotas[label] += 1
            remainder -= 1

    picked: list[dict[str, Any]] = []
    for label in sorted(groups):
        items = sorted(groups[label], key=lambda r: str(r.get("golden_id") or ""))
        rng = random.Random(f"{seed}:{label}")
        for i in sorted(rng.sample(range(len(items)), quotas[label])):
            picked.append(items[i])

    picked_ids = {str(r.get("golden_id") or "") for r in picked}
    picked.sort(key=lambda r: str(r.get("golden_id") or ""))
    rest = [
        dict(r) for r in rows if str(r.get("golden_id") or "") not in picked_ids
    ]
    return [dict(r) for r in picked], rest


def _score_tally(
    rows: Sequence[Mapping[str, Any]], dim: str
) -> dict[str, int]:
    """一维的三态计数：``scored`` / ``abstain`` / ``no_sample``。

    判据是**行的 ``status``**，不是「键在不在 dict 里」：
    ``status`` 是 overlay-scout 落盘时写死的三态（scored / missing_sample /
    negative_pool_no_sample），比键的形状稳。
    """
    out = {"scored": 0, "abstain": 0, "no_sample": 0}
    for row in rows:
        status = str(row.get("status") or "")
        if status != "scored":
            out["no_sample"] += 1
            continue
        value = (row.get("dimension_scores") or {}).get(dim)
        if value is None:
            out["abstain"] += 1
        else:
            out["scored"] += 1
    return out


def _dim_dist(rows: Sequence[Mapping[str, Any]], dim: str) -> dict[str, int]:
    """一维的取值分布，落盘用（键统一成字符串，``None`` → ``"null"``）。

    JSON 对象的键本来就是字符串。不提前统一的话，内存里是 ``{5: 15}``、
    落盘读回来是 ``{"5": 15}``——同一份东西两种长相，审计时对不上。
    """
    counter: collections.Counter = collections.Counter()
    for row in rows:
        counter[(row.get("dimension_scores") or {}).get(dim)] += 1
    return {
        ("null" if k is None else str(k)): v
        for k, v in _sorted_score_dist(counter).items()
    }


def _gold_dim_dist(rows: Sequence[Mapping[str, Any]], dim: str) -> dict[str, int]:
    """**gold 侧**一维的取值分布（**只算非空**；空值不进分布）。

    ⚠️ **不能用 :func:`_dim_dist`**：那个读的是行**顶层**的 ``dimension_scores``
    （**pred 侧**），而 gold 侧的分住在 ``golden.dimension_scores`` 里 ⇒ 用错口径
    ⇒ ``before``/``after`` **恒为空**（2026-10-30 发现：v16 的
    ``gold_refresh.per_dim`` 四个维度全是 ``{}``，审计那一栏等于没写）。

    「只算非空」与打印口径一致（``d5（金标非空）``）：判不了的格子（``null``）
    不是分数，不进分布。
    """
    counter: collections.Counter = collections.Counter()
    for row in rows:
        golden = row.get("golden")
        golden = golden if isinstance(golden, Mapping) else {}
        value = (golden.get("dimension_scores") or {}).get(dim)
        if value is None:
            continue
        counter[value] += 1
    return {
        ("null" if k is None else str(k)): v
        for k, v in _sorted_score_dist(counter).items()
    }


def _refresh_scores(
    parts: Mapping[str, Sequence[Mapping[str, Any]]],
    cand_path: pathlib.Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """继承式冻结时把 pred 侧的评分按 ``golden_id`` 从 candidates 重挂。

    为什么需要它（M-29）
    ------------------
    继承式冻结的设计是「**行内容不动**」——v7 冻结时写进行里的分数是
    **当时**评分器的输出。评分器换了之后那批分数就过期了：v7 的 d5 pred
    全是 5，因为那时 D-5 还「恒真」（四条检查全从自己的账本里取输入）。
    快照与评分器于是不再是同一个东西，而这件事**一个字都不报**。

    换哪三个字段
    ------------
    只换 ``dimension_scores`` / ``scores_detail`` / ``status``；
    **``golden`` 与 ``code`` 一个字不动**——金标与分支结论不归这条路管，
    这条路上没有任何东西被重算（d10 的 pred 仍是冻结行的 ``code.branch``）。

    fail-closed
    -----------
    - ``golden_id`` 在 candidates 里找不到 ⇒ 退 2 并**列出全部缺失 id**，
      绝不「找不到就留着旧分数」（那等于把过期分数继续盖着，看起来像刷过了）。
    - candidates 行缺 ``status`` ⇒ 退 2：那份文件没经 ``overlay-scout``
      回填，拿它覆盖只会把行里的分数抹成空。

    审计口径
    --------
    ``per_dim`` 的 before/after 分布取**有样本的行**（与快照里该维的条目
    同口径）；``tally`` 取**全部站点级行**，按**刷新后**的状态分三态。
    """
    if not cand_path.exists():
        raise GoldenError(
            f"{cand_path} 不存在；--refresh-scores 要从 candidates 重挂评分"
        )
    # ⚠️ **站点级 id 不在候选集顶层了**（方案 23：候选集改成轨迹级，
    # 站点明细在 ``site_outcomes[]`` 里）⇒ 按顶层查会**一条都查不到**，
    # 每条站点行都会落进「缺失」⇒ 冻结 fail-closed。
    # ⇒ 索引收**两层**：顶层轨迹行 + 站点明细条目
    # （见 :func:`trajectory_pipeline.evaluation.golden.rows.index_site_entries`）。
    candidates = rows_mod.index_site_entries(_load_jsonl(cand_path))
    missing: list[str] = []
    new_parts: dict[str, list[dict[str, Any]]] = {}
    for split, rows in parts.items():
        refreshed: list[dict[str, Any]] = []
        for row in rows:
            gid = str(row.get("golden_id") or "")
            cand = candidates.get(gid)
            if cand is None:
                missing.append(gid)
                continue
            if not cand.get("status"):
                raise GoldenError(
                    f"candidates 里的 {gid} 没有 status；这份 candidates 没经 "
                    "overlay-scout 回填，先跑 overlay-scout 再刷新评分"
                )
            new = dict(row)
            new["dimension_scores"] = cand.get("dimension_scores") or {}
            new["scores_detail"] = cand.get("scores_detail") or []
            new["status"] = cand.get("status")
            refreshed.append(new)
        new_parts[split] = refreshed
    if missing:
        raise GoldenError(
            "candidates.jsonl 里找不到这些 golden_id（"
            f"{len(missing)} 个）：{' / '.join(missing)}；"
            "**不刷新**（留着过期分数比刷一半更糟），先补齐候选"
        )

    before_rows = [r for rows in parts.values() for r in rows]
    after_rows = [r for rows in new_parts.values() for r in rows]

    def _site(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        return [r for r in rows if r.get("source_kind") != "p2_sample"]

    before_site = _site(before_rows)
    after_site = _site(after_rows)
    per_dim: dict[str, Any] = {}
    tally: dict[str, Any] = {}
    for dim in OVERLAY_DIMS:
        per_dim[dim] = {
            "before": _dim_dist(
                [r for r in before_site if r.get("status") == "scored"], dim
            ),
            "after": _dim_dist(
                [r for r in after_site if r.get("status") == "scored"], dim
            ),
        }
        tally[dim] = _score_tally(after_site, dim)
    info = {
        "enabled": True,
        "source": cand_path.name,
        "rows_matched": len(after_rows),
        "rows_missing": 0,
        "population": "site_rows",
        "per_dim": per_dim,
        "tally": tally,
        "note": (
            "per_dim 的 before/after 取有样本的行（与快照该维条目同口径）；"
            "tally 取全部站点级行，按刷新后的状态分三态"
        ),
    }
    return new_parts, info


def _refresh_gold(
    parts: Mapping[str, Sequence[Mapping[str, Any]]],
    ann_path: pathlib.Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """继承式冻结时把 **gold 侧的软维度分数**按 ``golden_id`` 从标注重挂。

    为什么需要它（填软维度金标的最后一段）
    ------------------------------------
    软维度金标住在 ``annotations.jsonl`` 的 ``dimension_scores`` 里，冻结时由
    :func:`_labeled_rows` 抄进 ``golden.dimension_scores``。而**继承式冻结是
    「行内容不动」**——今天填的分数，走 ``--from-version`` 永远进不了新版本。
    不补这条路，「填金标」这件事在冻结链上**没有出口**。

    换哪一栏
    --------
    **只换** ``golden.dimension_scores``。``golden.label`` / ``note`` /
    ``reviewed_by`` / ``code`` / ``dimension_scores``（pred 侧）一个字不动
    ——标签金标的改动是另一件事（Q-11 裁定：不重标），这条路上没有东西被重判。

    ⚠️ **金标变动 = 新基线**：两版之间的分数变动**不能**算进「净改善」——
    修好/弄坏只有在同一份金标上才可比（§10「改金标要新版本 + 人裁」）。
    所以 manifest 落 ``baseline_reset: true``，``gate`` 读到它就退 2
    （与前版不可比），下一对可比是**本版与它的后继**。

    fail-closed：标注里一条软维度分都没有 ⇒ 退 2（刷空等于什么都没做，
    却消耗掉一个版本号）；``golden_id`` 找不到 round=1 标注 ⇒ 退 2 并列出全部。
    """
    annotations = {
        str(r.get("golden_id") or ""): r
        for r in _load_jsonl(ann_path)
        if int(r.get("round", 1)) == 1
    }
    if not annotations:
        raise GoldenError(f"{ann_path} 里没有 round=1 标注；先 annotate 再 --refresh-gold")
    filled = [
        r for r in annotations.values()
        if isinstance(r.get("dimension_scores"), Mapping) and r.get("dimension_scores")
    ]
    if not filled:
        raise GoldenError(
            f"{ann_path} 里一条软维度分数都没有：先填（`annotate --dimensions-only`）"
            "再 --refresh-gold——刷空等于什么都没做，却把版本号用掉了"
        )

    missing: list[str] = []
    new_parts: dict[str, list[dict[str, Any]]] = {}
    before_rows: list[Mapping[str, Any]] = []
    after_rows: list[Mapping[str, Any]] = []
    changed_rows = 0
    for split, rows in parts.items():
        refreshed: list[dict[str, Any]] = []
        for row in rows:
            gid = str(row.get("golden_id") or "")
            ann = annotations.get(gid)
            if ann is None:
                missing.append(gid)
                continue
            dims = ann.get("dimension_scores")
            # ⚠️ **逐行守卫**（H-8）：这一行的标注没给分数 ⇒ **行内容不动**。
            # 以前无条件写 ``dims``（可能就是 ``None``）⇒ 只给 3 个站点填分、
            # 其余 291 行的软维度金标被**静默清空**，还宣告「新基线」。
            if not isinstance(dims, Mapping) or not dims:
                refreshed.append(dict(row))
                continue
            dims = dict(dims)
            new = dict(row)
            golden = dict(row.get("golden") or {})
            old_dims = golden.get("dimension_scores")
            golden["dimension_scores"] = dims
            new["golden"] = golden
            before_rows.append(row)
            after_rows.append(new)
            if (old_dims or {}) != dims:
                changed_rows += 1
            refreshed.append(new)
        new_parts[split] = refreshed
    if missing:
        raise GoldenError(
            "annotations.jsonl 里找不到这些 golden_id 的 round=1 标注（"
            f"{len(missing)} 个）：{' / '.join(missing)}；不刷新"
        )

    per_dim: dict[str, Any] = {}
    for dim in OVERLAY_DIMS:
        per_dim[dim] = {
            "before": _gold_dim_dist(before_rows, dim),
            "after": _gold_dim_dist(after_rows, dim),
        }
    info = {
        "enabled": True,
        "source": ann_path.name,
        "rows_matched": sum(len(v) for v in new_parts.values()),
        "rows_missing": 0,
        "changed_rows": changed_rows,
        "per_dim": per_dim,
        # ⚠ 金标变了 = 新基线：gate 读到它就拒绝跟上一版比（退 2）。
        # **只有真变了才是新基线**——一行都没变由调用方退 2（不耗版本号）。
        "baseline_reset": changed_rows > 0,
        "note": (
            "只重挂 golden.dimension_scores；**没给分数的行原样不动**；"
            "label / code / pred 侧未动。"
            "金标变动 ⇒ 与前版不可比（新基线），下一对可比是本版与它的后继"
        ),
    }
    return new_parts, info


def _as_gold(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """取 ``golden`` 子字典（只读视图）；没有就空 dict。"""
    golden = row.get("golden")
    return golden if isinstance(golden, Mapping) else {}


def _apply_label_fields(
    row: Mapping[str, Any], ann: Mapping[str, Any]
) -> dict[str, Any]:
    """把一条 round=1 标注的 **label 侧字段**写进一行（站点行 / 轨迹行共用）。

    ⚠️ 只动与「一次人判」绑定的那几个字段；``golden.dimension_scores`` 与
    pred 侧一个字不碰（各走各的出口）。
    """
    new = dict(row)
    golden = dict(row.get("golden") or {})
    golden["label"] = ann.get("label")
    golden["label_label"] = ann.get("label_label")
    golden["reviewed_by"] = ann.get("reviewed_by")
    golden["reviewed_at"] = ann.get("reviewed_at")
    golden["note"] = ann.get("note")
    # 面与时刻**跟 label 同一次人判**（方案 20 §R2）：新裁了面就一起换。
    # **只在标注真声明了面时才写**：标注里没声明（含手写补丁文件）
    # 就把继承来的值原样留着——写一个 `unrecorded` 进去会让这一行
    # 与源版本**逐字节不同**，而 C-17 的回归集指纹正是拿「内容没变」
    # 当「没被改过」的证据（新增 44 条靠它挡）。没声明 = 没新信息，
    # 不改行内容，读数侧照样读成「面未声明」。
    declared = access_surface.surface_of_annotation(ann)
    if access_surface.is_declared(declared):
        golden["access_surface"] = declared
        observed = str(ann.get("observed_at") or "").strip()
        if observed:
            golden["observed_at"] = observed
    new["golden"] = golden
    return new


def _refresh_label(
    parts: Mapping[str, Sequence[Mapping[str, Any]]],
    ann_path: pathlib.Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """继承式冻结时把 **gold 侧的 D-10 label** 按 ``golden_id`` 从标注重挂。

    为什么需要它（修正 gold_defect 金标错的最后一段）
    ------------------------------------------------
    D-10 金标 label 住在 ``annotations.jsonl`` 的 ``label`` 里，冻结时由
    :func:`_labeled_rows` 抄进 ``golden.label``。而**继承式冻结是「行内容不动」**——
    今天修正的 label，走 ``--from-version`` 永远进不了新版本。软维度有
    ``--refresh-gold``、评分有 ``--refresh-scores``，唯独 D-10 label 没有出口，
    这是 Q-11「改标签 = 新版本 + 人裁」在冻结链上断掉的那一截。

    换哪一栏
    --------
    **只换** ``golden.label`` / ``label_label`` / ``reviewed_by`` /
    ``reviewed_at`` / ``note`` / ``access_surface`` / ``observed_at``（与一次
    人判绑定的那几个字段——面与时刻是同一次裁定的另一半，方案 20 §R2；
    后两个**只在标注声明了面时才写**，没声明就不动行内容，否则 C-17 的
    回归集指纹会因「多了一个 `unrecorded` 键」而变红）。
    ``golden.dimension_scores`` / ``code`` / pred 侧（``dimension_scores`` /
    ``scores_detail`` / ``status``）**一个字不动**——软维度金标归
    ``--refresh-gold``、评分归 ``--refresh-scores`` 管，各走各的出口。

    ⚠️ **label 变动 = 新基线**：与 ``--refresh-gold`` 同理，label 改动**不能**
    算进「净改善」——所以 manifest 落 ``baseline_reset: true``，``gate`` 读到它
    就退 2（与前版不可比），下一对可比是**本版与它的后继**。

    fail-closed：``golden_id`` 找不到 round=1 标注 ⇒ 退 2 并列出全部；本次要
    重挂的 label 与冻结行里的旧 label 完全相同 ⇒ 退 2（刷空等于什么都没做，
    却消耗掉一个版本号）。
    """
    annotations = {
        str(r.get("golden_id") or ""): r
        for r in _load_jsonl(ann_path)
        if int(r.get("round", 1)) == 1
    }
    if not annotations:
        raise GoldenError(f"{ann_path} 里没有 round=1 标注；先 annotate 再 --refresh-label")

    missing: list[str] = []
    new_parts: dict[str, list[dict[str, Any]]] = {}
    before_by_label: dict[str, int] = collections.Counter()
    after_by_label: dict[str, int] = collections.Counter()
    changed_rows = 0
    rows_matched = 0
    for split, rows in parts.items():
        refreshed: list[dict[str, Any]] = []
        for row in rows:
            gid = str(row.get("golden_id") or "")
            ann = annotations.get(gid)
            if ann is None:
                missing.append(gid)
                continue
            new = _apply_label_fields(row, ann)
            old_label = _as_gold(row).get("label")
            new_label = ann.get("label")
            before_by_label[old_label or ""] += 1
            after_by_label[new_label or ""] += 1
            rows_matched += 1
            if old_label != new_label:
                changed_rows += 1
            refreshed.append(new)
        new_parts[split] = refreshed
    if missing:
        raise GoldenError(
            "annotations.jsonl 里找不到这些 golden_id 的 round=1 标注（"
            f"{len(missing)} 个）：{' / '.join(missing)}；不刷新"
        )
    info = {
        "enabled": True,
        "source": ann_path.name,
        # ⚠ **行数**，不是 label 种数（H-7：以前记的是 ``len(after_by_label)``
        # ≈ 12，读起来像「只重挂了 12 行」，而实际是 294 行）。
        "rows_matched": rows_matched,
        "rows_missing": 0,
        "changed_rows": changed_rows,
        # 轨迹级重挂由 :func:`_refresh_trajectory_labels` 在调用方补上并合并。
        "trajectory_rows_matched": 0,
        "trajectory_changed_rows": 0,
        "label_shift": {
            "before": dict(sorted(before_by_label.items(), key=lambda kv: (-kv[1], str(kv[0])))),
            "after": dict(sorted(after_by_label.items(), key=lambda kv: (-kv[1], str(kv[0])))),
        },
        # ⚠ label 变了 = 新基线：gate 读到它就拒绝跟上一版比（退 2）。
        # 一行都没变（站点 + 轨迹合计）由调用方退 2——不耗版本号。
        "baseline_reset": changed_rows > 0,
        "note": (
            "只重挂 golden.label / label_label / reviewed_by / reviewed_at / note；"
            "dimension_scores / code / pred 侧未动。label 变动 ⇒ 与前版不可比（新基线），"
            "下一对可比是本版与它的后继。**站点行与轨迹行都刷**"
        ),
    }
    return new_parts, info


def _refresh_trajectory_labels(
    trajectories: Sequence[Mapping[str, Any]],
    ann_path: pathlib.Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把轨迹级 D-10 label 按 ``golden_id`` 从标注重挂（H-7）。

    为什么单独一条
    --------------
    ``_refresh_label`` 只收三档文件（**站点行**）；而 per-Run 之后人核主要
    落在**轨迹级**标注上（reflow 的 relabel 目标就是轨迹行）⇒ 只刷站点行
    等于「轨迹级改判永远不生效」，而 ``changed_rows==0`` 还会先退 2，
    把「轨迹其实变了」这件事盖住。

    口径与站点行一致（:func:`_apply_label_fields`），另加一条：
    **轨迹行没有 round=1 标注 ⇒ 跳过**（不是每一整条轨迹都被人核过，
    这与站点行「每一行都必须有标注」不同）。
    """
    annotations = {
        str(r.get("golden_id") or ""): r
        for r in _load_jsonl(ann_path)
        if int(r.get("round", 1)) == 1
    }
    out: list[dict[str, Any]] = []
    matched = changed = 0
    for row in trajectories:
        gid = str(row.get("golden_id") or "")
        ann = annotations.get(gid)
        if ann is None:
            out.append(dict(row))
            continue
        matched += 1
        new = _apply_label_fields(row, ann)
        if _as_gold(row).get("label") != ann.get("label"):
            changed += 1
        out.append(new)
    return out, {"rows_matched": matched, "changed_rows": changed}


def _refresh_trajectory_gold(
    trajectories: Sequence[Mapping[str, Any]],
    ann_path: pathlib.Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把轨迹级 ``golden.dimension_scores`` 按 ``golden_id`` 从标注重挂。

    ``--refresh-gold`` 的轨迹侧出口（H-8 事实 4）：以前 ``filled`` 把轨迹级
    标注也算进来，循环却只改站点行 ⇒ 「只有轨迹级分数」时会通过全局守卫、
    再把站点行的分数全部清空。现在两边各刷各的，且**没给分数的条目原样不动**。
    """
    annotations = {
        str(r.get("golden_id") or ""): r
        for r in _load_jsonl(ann_path)
        if int(r.get("round", 1)) == 1
    }
    out: list[dict[str, Any]] = []
    matched = changed = 0
    for row in trajectories:
        gid = str(row.get("golden_id") or "")
        ann = annotations.get(gid)
        if ann is None:
            out.append(dict(row))
            continue
        dims = ann.get("dimension_scores")
        if not isinstance(dims, Mapping) or not dims:
            out.append(dict(row))
            continue
        matched += 1
        new = dict(row)
        golden = dict(row.get("golden") or {})
        old_dims = golden.get("dimension_scores")
        golden["dimension_scores"] = dict(dims)
        new["golden"] = golden
        if (old_dims or {}) != dict(dims):
            changed += 1
        out.append(new)
    return out, {"rows_matched": matched, "changed_rows": changed}


def _refresh_surface(
    parts: Mapping[str, Sequence[Mapping[str, Any]]],
    ann_path: pathlib.Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """继承式冻结时把 **gold 侧的观测面与观测时刻**按 ``golden_id`` 从标注重挂。

    为什么需要它（方案 20 §R2 断掉的那一截）
    ----------------------------------------
    「金标加 ``access_surface`` / ``observed_at``」是方案 20 §R2 写下的要求，
    写入口（``annotate``）从 2026-10-26 起**强制**这两栏；但**继承式冻结是
    「行内容不动」** ⇒ 今天声明的面走 ``--from-version`` 永远进不了新版本。
    ``--refresh-label`` 虽能带上这两栏，却**只在 label 变了的时候**才跑
    （label 没变 ⇒ 退 2「刷空等于什么都没做」）——于是「人复核了一遍、标签
    一个字没改、只补记了在哪张面上看到的」这件事在冻结链上**没有出口**。

    v13 / v14 的 294 行**一个都没声明**（manifest 里 ``declared: 0``）⇒ 这条
    出口补上之前，「金标是在哪张面上看到的」永远是 ``unrecorded``。

    换哪一栏
    --------
    **只换** ``golden.access_surface`` + ``golden.observed_at``。
    ``golden.label`` / ``label_label`` / ``reviewed_by`` / ``reviewed_at`` /
    ``note`` / ``golden.dimension_scores`` / ``code`` / pred 侧**一个字不动**。

    ⚠️ **面与时刻只在标注真声明了面时才写**（与 :func:`_refresh_label` 同一条
    规矩）：没声明 = 没新信息 ⇒ 行内容与源版本逐字节相同 ⇒ C-17 的回归集
    指纹不因「多了一个 ``unrecorded`` 键」而变红。

    ⚠️ **不换尺子 ⇒ 不是新基线**：label 一个字没动 ⇒ D-10 的尺子没换 ⇒ 本版
    与上一版**仍逐行可比** ⇒ manifest 落 ``baseline_reset: false``（与
    ``--refresh-gold`` / ``--refresh-label`` 相反）。

    fail-closed：
    * 标注里的 label 与冻结行**不一致** ⇒ 退 2（那条要改标签 ⇒ 走
      ``--refresh-label``；两条出口各管各的，不互相顶）；
    * 声明了面却没给时刻 ⇒ 退 2（面与时刻是一对）；
    * 回归集里的行要改 ⇒ 退 2（C-17：回归集一经冻结，其**内容**不得改动）；
    * 一条都没变 ⇒ 退 2（刷空等于什么都没做，却把版本号用掉了）。

    ⚠️ **没有标注的行不是错误**：这条出口只补「声明了面」的行——没有标注
    = 没有新信息 ⇒ 行内容原样带过（**行集合不变**）。这与 ``--refresh-label``
    不同：它要**整表**重挂 label ⇒ 缺一行都算「这一版重挂不了」。
    （真实数据正是这样：``annotations.jsonl`` 只有 2 条，而冻结档有 294 行。）
    """
    annotations = {
        str(r.get("golden_id") or ""): r
        for r in _load_jsonl(ann_path)
        if int(r.get("round", 1)) == 1
    }
    if not annotations:
        raise GoldenError(
            f"{ann_path} 里没有 round=1 标注；先 annotate 再 --refresh-surface"
        )

    missing: list[str] = []
    conflicts: list[str] = []
    new_parts: dict[str, list[dict[str, Any]]] = {}
    changed_rows = 0
    declared_rows = 0
    reg_changed: list[str] = []
    for split, rows in parts.items():
        refreshed: list[dict[str, Any]] = []
        for row in rows:
            gid = str(row.get("golden_id") or "")
            ann = annotations.get(gid)
            if ann is None:
                # ⚠️ **没有标注 ≠ 出错**：这条出口只补「声明了面」的行。
                # 没有标注 = 没有新信息 ⇒ 行内容原样带过（**行集合不变**）。
                # （``--refresh-label`` 是另一回事：它要整表重挂 label ⇒
                # 缺一行都算「这一版重挂不了」。）
                missing.append(gid)
                refreshed.append(row)
                continue
            new = dict(row)
            golden = dict(row.get("golden") or {})
            old_label = golden.get("label")
            if str(ann.get("label") or "") != str(old_label or ""):
                conflicts.append(
                    f"{gid}（冻结 {old_label!r} / 标注 {ann.get('label')!r}）"
                )
            else:
                try:
                    declared = access_surface.surface_of_annotation(ann)
                except ValueError as exc:
                    raise GoldenError(f"{gid} {exc}") from None
                if access_surface.is_declared(declared):
                    observed = str(ann.get("observed_at") or "").strip()
                    if not observed:
                        raise GoldenError(
                            f"{gid} 声明了 access_surface={declared!r} 却没给 observed_at："
                            "面与时刻是一对——站点会漂移，只知道面不知什么时候看的，"
                            "那条读数在跨版本/跨面对比时照样不可用"
                        )
                    old_surface = str(golden.get("access_surface") or "")
                    old_observed = str(golden.get("observed_at") or "")
                    golden["access_surface"] = declared
                    golden["observed_at"] = observed
                    declared_rows += 1
                    if old_surface != declared or old_observed != observed:
                        changed_rows += 1
                        if split == SPLIT_REGRESSION:
                            reg_changed.append(gid)
            new["golden"] = golden
            refreshed.append(new)
        new_parts[split] = refreshed
    if conflicts:
        raise GoldenError(
            "这些行的标注 label 与冻结行不一致（"
            f"{len(conflicts)} 个）：{' / '.join(conflicts)}；"
            "改标签走 --refresh-label（那是新基线），--refresh-surface 只补面与时刻"
        )
    if reg_changed:
        raise GoldenError(
            "回归集里的行要改观测面（C-17：回归集一经冻结，其**内容**不得改动）："
            f"{' / '.join(reg_changed)}；要改就先把这一行挪出回归集"
        )
    if changed_rows == 0:
        raise GoldenError(
            "annotations.jsonl 里的面/时刻与冻结行完全一致：没有需要重挂的观测面"
            "（刷空等于什么都没做，却把版本号用掉了）；"
            "先 annotate 补 access_surface + observed_at 再 --refresh-surface"
        )
    info = {
        "enabled": True,
        "source": ann_path.name,
        "rows_matched": sum(len(v) for v in new_parts.values()),
        "rows_missing": len(missing),
        "declared_rows": declared_rows,
        "changed_rows": changed_rows,
        # ⚠ label 一个字没动 ⇒ 尺子没换 ⇒ 本版与上一版仍逐行可比。
        "baseline_reset": False,
        "note": (
            "只重挂 golden.access_surface / golden.observed_at；"
            "label / reviewed_by / note / dimension_scores / code / pred 侧未动。"
            "**观测面变了不等于金标变了** ⇒ 不换尺子，本版与上一版仍逐行可比"
        ),
    }
    return new_parts, info


def _branch_of(code: Any) -> str:
    """取 ``code.branch``（只读视图）；没有就空串。"""
    if isinstance(code, Mapping):
        return str(code.get("branch") or "")
    return ""


def _refresh_code(
    parts: Mapping[str, Sequence[Mapping[str, Any]]],
    cand_path: pathlib.Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """继承式冻结时把 pred 侧的 ``code`` 按 ``golden_id`` 从 candidates 重挂。

    为什么需要它（重采新分支转正的出口）
    ------------------------------------
    D-10 的 pred 唯一来源是冻结行的 ``code.branch``（``agreement`` 只读它、
    不重算）。而**继承式冻结是「行内容不动」**——重采/重判得到的新 ``code``
    走 ``--from-version`` 永远进不了新版本。软维度金标有 ``--refresh-gold``、
    评分有 ``--refresh-scores``、D-10 label 有 ``--refresh-label``，唯独 pred
    侧的 ``code`` 没有出口，这是重采结论转正在冻结链上断掉的那一截。

    换哪一栏
    --------
    **只换** ``code``（整个子字典：``branch`` / ``branch_label`` / ``evidence``
    / ``source`` 等）。``golden`` / ``dimension_scores`` / ``scores_detail`` /
    ``status`` **一个字不动**——金标归 ``--refresh-gold`` / ``--refresh-label``、
    评分归 ``--refresh-scores`` 管，各走各的出口。

    ⚠️ ``code`` 是**被测的 pred**，不是金标：重挂它**不是**新基线
    （manifest 落 ``baseline_reset: false``），本版与上一版仍逐行可比——
    这与 ``--refresh-gold`` / ``--refresh-label``（金标变动 = 新基线）相反。

    fail-closed
    -----------
    - ``golden_id`` 在 candidates 里找不到 ⇒ 退 2 并**列出全部缺失 id**，
      绝不「找不到就留着旧 code」（那等于把过期分支结论继续盖着）。
    - candidates 行缺 ``code`` 而冻结行有 ``code`` ⇒ 退 2：拿空覆盖只会把
      分支结论抹掉，看起来像刷过了。

    审计口径
    --------
    ``branch_shift`` 的 before/after 取**站点级行**（与 D-10 分母同口径）；
    ``changed_rows`` 取**全部行**（含轨迹级）里 ``code.branch`` 变了的条数。
    """
    if not cand_path.exists():
        raise GoldenError(
            f"{cand_path} 不存在；--refresh-code 要从 candidates 重挂 code"
        )
    # ⚠️ **站点级 id 在候选集顶层找不到了**（方案 23：候选集是轨迹级，
    # 站点明细在 ``site_outcomes[]`` 里）⇒ 索引收两层，否则每条站点行
    # 都会落进「缺失」⇒ fail-closed。
    candidates = rows_mod.index_site_entries(_load_jsonl(cand_path))
    missing: list[str] = []
    new_parts: dict[str, list[dict[str, Any]]] = {}
    before_rows: list[Mapping[str, Any]] = []
    after_rows: list[Mapping[str, Any]] = []
    changed_rows = 0
    for split, rows in parts.items():
        refreshed: list[dict[str, Any]] = []
        for row in rows:
            gid = str(row.get("golden_id") or "")
            cand = candidates.get(gid)
            if cand is None:
                missing.append(gid)
                continue
            new_code = cand.get("code")
            if new_code is None and row.get("code") is not None:
                raise GoldenError(
                    f"candidates 里的 {gid} 没有 code，但冻结行有；"
                    "拿空覆盖只会把分支结论抹掉，先补齐候选的 code 再刷新"
                )
            old_code = row.get("code")
            new = dict(row)
            new["code"] = new_code
            before_rows.append(row)
            after_rows.append(new)
            if _branch_of(old_code) != _branch_of(new_code):
                changed_rows += 1
            refreshed.append(new)
        new_parts[split] = refreshed
    if missing:
        raise GoldenError(
            "candidates.jsonl 里找不到这些 golden_id（"
            f"{len(missing)} 个）：{' / '.join(missing)}；"
            "**不刷新**（留着旧 code 比刷一半更糟），先补齐候选"
        )

    def _site(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        return [r for r in rows if r.get("source_kind") != "p2_sample"]

    before_site = _site(before_rows)
    after_site = _site(after_rows)
    before_shift = collections.Counter(_branch_of(r.get("code")) for r in before_site)
    after_shift = collections.Counter(_branch_of(r.get("code")) for r in after_site)
    info = {
        "enabled": True,
        "source": cand_path.name,
        "rows_matched": len(after_rows),
        "rows_missing": 0,
        "changed_rows": changed_rows,
        "population": "site_rows",
        "branch_shift": {
            "before": dict(
                sorted(before_shift.items(), key=lambda kv: (-kv[1], str(kv[0])))
            ),
            "after": dict(
                sorted(after_shift.items(), key=lambda kv: (-kv[1], str(kv[0])))
            ),
        },
        # code 是被测的 pred，不是金标：重挂它不换尺子，本版与前版仍逐行可比。
        "baseline_reset": False,
        "note": (
            "只重挂 code（pred 侧分支结论）；golden / dimension_scores / "
            "scores_detail / status 未动。code 是 pred 不是金标 ⇒ 不是新基线，"
            "与前版逐行可比"
        ),
    }
    return new_parts, info


def run_freeze(args: BuildOptions) -> int:
    golden_dir = pathlib.Path(args.golden_root)
    cand_path = golden_dir / CANDIDATES_FILE
    ann_path = golden_dir / ANNOTATIONS_FILE
    # `--from-version` 是**继承式重冻结**：切分从上一版原样带过来，不再回头读
    # candidates/annotations。回头重切会重新洗牌，"v7 与 v6 逐行可比"就没了。
    carrying = bool(getattr(args, "from_version", 0))
    refresh_scores = bool(getattr(args, "refresh_scores", False))
    refresh_gold = bool(getattr(args, "refresh_gold", False))
    refresh_label = bool(getattr(args, "refresh_label", False))
    refresh_code = bool(getattr(args, "refresh_code", False))
    refresh_surface = bool(getattr(args, "refresh_surface", False))
    backfill_labeled = bool(getattr(args, "backfill_labeled_sites", False))
    if backfill_labeled and not carrying:
        raise GoldenError(
            "--backfill-labeled-sites 只能配 --from-version 用：不继承的冻结本来"
            "就从 candidates/annotations 全量切分，没有「源版本缺哪几行」这回事"
        )
    if refresh_scores and not carrying:
        raise GoldenError(
            "--refresh-scores 只能配 --from-version 用：不继承的冻结本来就"
            "直接读 candidates 的评分字段，没有「带过来的旧分数」这回事"
        )
    if refresh_gold and not carrying:
        raise GoldenError(
            "--refresh-gold 只能配 --from-version 用：不继承的冻结本来就"
            "从 annotations 直接抄金标，没有「带过来的旧金标」这回事"
        )
    if refresh_label and not carrying:
        raise GoldenError(
            "--refresh-label 只能配 --from-version 用：不继承的冻结本来就"
            "从 annotations 直接抄 label，没有「带过来的旧 label」这回事"
        )
    if refresh_code and not carrying:
        raise GoldenError(
            "--refresh-code 只能配 --from-version 用：不继承的冻结本来就"
            "直接读 candidates 的 code，没有「带过来的旧 code」这回事"
        )
    if refresh_surface and not carrying:
        raise GoldenError(
            "--refresh-surface 只能配 --from-version 用：不继承的冻结本来就"
            "从 annotations 直接抄金标，没有「带过来的旧观测面」这回事"
        )
    if refresh_surface and refresh_label:
        raise GoldenError(
            "--refresh-surface 与 --refresh-label 互斥：前者只补观测面"
            "（label 一字不动 ⇒ 不换尺子），后者改 label（换尺子 ⇒ 新基线）；"
            "一行只走一条路"
        )
    src_manifest: dict[str, Any] = {}
    derived_from: dict[str, Any] = {}
    score_refresh: dict[str, Any] = {"enabled": False}
    gold_refresh: dict[str, Any] = {"enabled": False}
    label_refresh: dict[str, Any] = {"enabled": False}
    code_refresh: dict[str, Any] = {"enabled": False}
    surface_refresh: dict[str, Any] = {"enabled": False}
    backfill: dict[str, Any] = {"enabled": False}
    id_migration: dict[str, Any] = {"enabled": False}
    alias = _load_alias_map(golden_dir)
    if carrying:
        src_vdir = golden_dir / f"v{args.from_version}"
        if not src_vdir.exists():
            raise GoldenError(f"{src_vdir} 不存在；--from-version 只能继承已冻结的版本")
        src_manifest = _load_manifest(src_vdir)
        parts: dict[str, list[dict[str, Any]]] = {}
        for split, fname in SPLIT_FILES.items():
            p = src_vdir / fname
            if p.exists():
                parts[split] = _load_jsonl(p)
        if not parts:
            expected = " / ".join(SPLIT_FILES.values())
            raise GoldenError(
                f"{src_vdir} 下没有 {expected} 任何一个；没有可继承的切分"
            )
        # id 迁移（v14 起）：池行候选的 id 口径换过一次（行号后缀 → 分支
        # 后缀）⇒ 历史冻结档里的旧 id 按映射表换成新 id。
        # ⚠️ **历史档本身不动**（改的是新版本里的行）；旧 id 留在行里
        # （``golden_id_legacy``）⇒ **迁移期双 id 并存**。
        if alias:
            total_changed = 0
            migrated_parts: dict[str, list[dict[str, Any]]] = {}
            for split, rows in parts.items():
                new_rows, changed = _rekey_rows(rows, alias)
                migrated_parts[split] = new_rows
                total_changed += changed
            parts = migrated_parts
            id_migration = {
                "enabled": True,
                "source": ID_ALIAS_FILE,
                "rows_rekeyed": total_changed,
                "note": (
                    "按 id 迁移映射表把旧 id 换成新 id（旧 id 留在 "
                    "`golden_id_legacy` 字段）⇒ 迁移期双 id 并存。"
                    "**键变了，行内容没变**（金标 / code / 分数一个字没动）"
                ),
            }
            if total_changed:
                print(
                    f"⚠️ id 迁移：{total_changed} 行的 golden_id 按 {ID_ALIAS_FILE} "
                    "换了键（旧 id 留在 golden_id_legacy）⇒ **与上一版逐行配对会少"
                    f"这 {total_changed} 行**（与重采集同性质）；换来的是键不再随池"
                    "增删漂移（M-42）",
                    file=sys.stderr,
                )
        if refresh_gold:
            parts, gold_refresh = _refresh_gold(parts, ann_path)
        if refresh_label:
            parts, label_refresh = _refresh_label(parts, ann_path)
        if refresh_surface:
            parts, surface_refresh = _refresh_surface(parts, ann_path)
        if refresh_code:
            parts, code_refresh = _refresh_code(parts, cand_path)
        if refresh_scores:
            parts, score_refresh = _refresh_scores(parts, cand_path)
        else:
            # S3：M-29 之所以存在，是因为「带过来的分数已经过期」这件事
            # **一个字都不报**。继承式冻结默认就带着上一版的分数走，
            # 不喊一声的话，下一版快照的 pred 会被当成当前评分器的输出。
            print(
                f"⚠️ 本次继承式冻结未刷新评分：快照 pred 将是 v{args.from_version} "
                "冻结时的分数，不是当前评分器的输出（要刷新加 --refresh-scores）",
                file=sys.stderr,
            )
        if backfill_labeled:
            parts, backfill = _backfill_labeled_sites(
                parts, cand_path, ann_path, alias
            )
            if backfill.get("added"):
                print(
                    "单行回填："
                    + " · ".join(
                        f"{split} +{len(ids)}"
                        for split, ids in sorted(backfill["added"].items())
                    )
                    + "（既有行未动）",
                    file=sys.stderr,
                )
        labeled = [r for split in SPLITS for r in parts.get(split, [])]
        derived_from = {
            "version": int(args.from_version),
            "counts": dict(src_manifest.get("counts") or {}),
            "holdout_runs": int(src_manifest.get("holdout_runs") or 0),
        }
    else:
        if not cand_path.exists():
            raise GoldenError(f"{cand_path} 不存在；先跑 candidates")
        if not ann_path.exists():
            raise GoldenError(f"{ann_path} 不存在；先 annotate（冻结只含已人工标注样本）")
        candidates = _load_jsonl(cand_path)
        annotations = _load_jsonl(ann_path)
        labeled = _labeled_rows(candidates, annotations, alias)
        parts = {}

    # ── 轨迹级数据集（方案 23）：**新增**的一层，三档文件一个字不改 ──
    # ⚠️ **继承式冻结优先读源版本快照**（H-5）：``v<from>/trajectories.jsonl``
    # 已存在时，轨迹层与站点层一样「行内容继承不动」；**不再**拿 live
    # candidates/annotations 去重建（那会让 v17 的交付层悄悄变成「今天的
    # 候选集」，而 manifest 上一个字都不记）。源版本没有这一层时才退回
    # live 候选，并把指纹记进 manifest。
    src_traj_path: pathlib.Path | None = None
    templates: list[dict[str, Any]] = []
    if carrying:
        src_traj_path = src_vdir / TRAJECTORIES_FILE
        if src_traj_path.exists():
            templates = _load_jsonl(src_traj_path)
    if templates:
        _cand_for_traj: list[dict[str, Any]] = []
        _ann_for_traj: list[dict[str, Any]] = []
        trajectory_mode = "source_version"
    elif carrying:
        _cand_for_traj = (
            _load_jsonl(cand_path) if cand_path.exists() else []
        )
        _ann_for_traj = (
            _load_jsonl(ann_path) if ann_path.exists() else []
        )
        trajectory_mode = "live_candidates"
    else:
        _cand_for_traj = candidates
        _ann_for_traj = annotations
        trajectory_mode = "live_candidates"

    site = [r for r in labeled if r["source_kind"] != "p2_sample"]
    if not labeled:
        raise GoldenError("没有任何已标注候选；先 annotate 至少 1 条")
    # 标签宇宙核对（2026-10-26 起）：冻结前先核这批标签全在当前版本的
    # 宇宙内。旧档继承来的标签也走这里——旧宇宙是当前宇宙的子集，
    # 所以继承式重冻结不会因为「上一版就这么标的」而失败。
    _used_labels = _assert_labels_in_universe(
        labeled, version=LABEL_SCHEMA_VERSION
    )
    if not site:
        print(
            "⚠️ 站点级（可支撑 D10）标注为 0；仅轨迹级样本时 D10 不可算", file=sys.stderr
        )

    # 版本号
    versions_path = golden_dir / VERSIONS_INDEX
    versions = _load_jsonl(versions_path)
    if args.version:
        version = args.version
        if any(int(v["version"]) == version for v in versions):
            raise GoldenError(
                f"版本 v{version} 已冻结；换版本号（golden 不覆盖历史版本）"
            )
    else:
        version = max([int(v["version"]) for v in versions], default=0) + 1
    vdir = golden_dir / f"v{version}"
    if vdir.exists():
        raise GoldenError(f"{vdir} 已存在；换版本号或人工核对（不静默覆盖）")

    if carrying:
        calib = parts.get(SPLIT_CALIBRATION, [])
        hold = parts.get(SPLIT_HOLDOUT, [])
        reg = parts.get(SPLIT_REGRESSION, [])
        seed = int(src_manifest.get("seed") or 0)
        if reg and args.regression:
            raise GoldenError(
                f"v{args.from_version} 已有 {SPLIT_FILES[SPLIT_REGRESSION]}"
                f"（{len(reg)} 条）；**回归集一经冻结不得重切**（方案 16 C-17）——"
                "重切等于把「原本判对的」换成「这次判对的」，门禁自证为空"
            )
        if args.regression and not reg:
            reg, calib = _regression_slice(
                calib, args.regression, seed=args.regression_seed
            )
    else:
        calib, hold, seed = _stratified_split(
            labeled, args.seed, SPLIT_TARGET, CALIBRATION_RANGE[0], CALIBRATION_RANGE[1]
        )
        reg = []
        if args.regression:
            reg, calib = _regression_slice(
                calib, args.regression, seed=args.regression_seed
            )
    # **主键门禁**（2026-11-01 加）：一个 ``golden_id`` 在整个冻结档里只能出现
    # 一次。**排在比例门禁之前**——数据坏了就别先报「切分比例不对」，那会把
    # 真正的原因盖住。撞了就**不冻结**，而不是冻出一份「按 id 查会少行」的档
    #（那种档**报表上看不出异常**）。
    _assert_unique_golden_ids(
        {
            SPLIT_CALIBRATION: calib,
            SPLIT_REGRESSION: reg,
            SPLIT_HOLDOUT: hold,
        }
    )
    total_rows = len(calib) + len(reg) + len(hold)
    frac = len(calib) / total_rows if total_rows else 0.0
    # 范围判的是「调参池 + 回归集」合计占比：回归集是从调参池里切出去的，
    # 切完再看单档 calibration 必然低于 60%——那不是切坏了，是口径变了。
    pool_frac = (len(calib) + len(reg)) / total_rows if total_rows else 0.0
    out_of_range = not (CALIBRATION_RANGE[0] <= pool_frac <= CALIBRATION_RANGE[1])
    if out_of_range and not args.force:
        raise GoldenError(
            f"当前切分校准占比 {pool_frac:.1%} 不在 [{CALIBRATION_RANGE[0]:.0%}, "
            f"{CALIBRATION_RANGE[1]:.0%}]，且与目标 {SPLIT_TARGET:.0%} 差 "
            f"{abs(pool_frac - SPLIT_TARGET):.1%}pp 超过 5pp；要么补样本到能分层，要么 --force "
            "（强制冻结并如实记录偏差，回调时按偏差重新切）"
        )
    if abs(pool_frac - SPLIT_TARGET) > SPLIT_PP_TOLERANCE and not carrying:
        print(
            f"⚠️ 校准占比 {pool_frac:.1%} 与目标 {SPLIT_TARGET:.0%} 偏差超过 5pp，"
            "已在 manifest 记录；下次回调建议补样本重新切",
            file=sys.stderr,
        )

    # **轨迹级数据集**（方案 23）：一条轨迹一行。
    # ⚠️ **这是新增的一层**：三档切分文件（D-10 的测量底座）一个字都不改。
    frozen_parts = {
        SPLIT_CALIBRATION: calib,
        SPLIT_REGRESSION: reg,
        SPLIT_HOLDOUT: hold,
    }
    trajectories, traj_stats = _build_trajectory_dataset(
        _cand_for_traj,
        frozen_parts,
        _ann_for_traj,
        alias,
        templates=templates or None,
        # 源版本快照的明细只装已冻结站点 ⇒ 「头部在冻结集外」的存在性由源
        # 版本 manifest 继承（它冻结时在**来源**上核过）。只有继承式有源 manifest。
        source_headline_unresolved=(
            (src_manifest.get("dataset") or {}).get("consistency", {}).get(
                "headline_unresolved"
            )
            or ()
        ),
        # 单行回填的新站点不在模板明细里 ⇒ 下标从 live 候选补（模板优先）。
        outcome_index_fallback=backfill.get("outcome_index_by_site") or None,
    )
    # ⚠️ **缺候选/缺模板不许静默过**（H-5）。只有一种情况允许「没有轨迹层」：
    # 来源里**一条轨迹级数据都没有**（v1–v16 全部如此——它们没有
    # trajectories.jsonl，live candidates 也只有站点行）。那时如实记
    # ``enabled=false`` 并告警；**站点级冻结照常完成**（不能因为交付层
    # 不存在就把测量底座也堵死）。
    if trajectory_mode == "source_version":
        if traj_stats["missing_candidates"]:
            raise GoldenError(
                f"源版本 v{args.from_version} 的 {TRAJECTORIES_FILE} 对不上"
                f"本次冻结行：{len(traj_stats['missing_candidates'])} 条轨迹"
                f"找不到源行：{' / '.join(traj_stats['missing_candidates'][:10])}"
                "；**不写半份交付层**，先核对源版本"
            )
    elif trajectory_mode == "live_candidates":
        has_traj_source = bool(traj_stats["sources"]["trajectory_candidates"])
        if has_traj_source and traj_stats["missing_candidates"]:
            raise GoldenError(
                "候选集里的轨迹级行覆盖不全："
                f"{len(traj_stats['missing_candidates'])} 条冻结轨迹找不到轨迹级"
                f"候选：{' / '.join(traj_stats['missing_candidates'][:10])}"
                "；**不写 code=None 的空壳交付层**，先补候选"
            )

    # ⚠️ **轨迹级重挂**（H-7 / H-8）：三档文件只装站点行；轨迹层是另一份
    # 文件、另一层标注。只刷站点行 ⇒ 轨迹级改判/填分**永远不生效**，而
    # ``changed_rows==0`` 还会先把「轨迹其实变了」盖成「什么都没做」。
    # 「刷空」的守卫因此必须**合计**站点行与轨迹行后再判。
    if refresh_label:
        if trajectories:
            trajectories, traj_label = _refresh_trajectory_labels(
                trajectories, ann_path
            )
            label_refresh["trajectory_rows_matched"] = traj_label["rows_matched"]
            label_refresh["trajectory_changed_rows"] = traj_label["changed_rows"]
            label_refresh["rows_matched"] += traj_label["rows_matched"]
            label_refresh["changed_rows"] += traj_label["changed_rows"]
            label_refresh["baseline_reset"] = label_refresh["changed_rows"] > 0
        if not label_refresh.get("changed_rows"):
            raise GoldenError(
                "annotations.jsonl 里站点行与轨迹行的 label 都与冻结行一致："
                "没有需要重挂的 label（刷空等于什么都没做，却把版本号用掉了）；"
                "先 annotate 改 label 再 --refresh-label"
            )
    if refresh_gold:
        if trajectories:
            trajectories, traj_gold = _refresh_trajectory_gold(
                trajectories, ann_path
            )
            gold_refresh["trajectory_rows_matched"] = traj_gold["rows_matched"]
            gold_refresh["trajectory_changed_rows"] = traj_gold["changed_rows"]
            gold_refresh["rows_matched"] += traj_gold["rows_matched"]
            gold_refresh["changed_rows"] += traj_gold["changed_rows"]
            gold_refresh["baseline_reset"] = gold_refresh["changed_rows"] > 0
        if not gold_refresh.get("changed_rows"):
            raise GoldenError(
                "annotations.jsonl 里的软维度分数与冻结行完全一致："
                "没有需要重挂的金标（刷空等于什么都没做，却把版本号用掉了）"
            )
    trajectory_enabled = bool(trajectories)
    if trajectory_enabled:
        traj_consistency = _check_trajectory_layer(
            trajectories,
            frozen_parts,
            headline_outside_frozen=traj_stats.get("headline_outside_frozen", ()),
        )
    else:
        traj_consistency = {"ok": False, "reason": "没有轨迹级数据来源"}
    traj_source_info = _trajectory_source_info(
        mode=trajectory_mode,
        template_path=src_traj_path if templates else None,
        cand_path=cand_path if trajectory_mode == "live_candidates" else None,
        ann_path=ann_path if trajectory_mode == "live_candidates" else None,
    )
    if not trajectory_enabled:
        traj_source_info["reason"] = (
            "源版本没有 trajectories.jsonl，且 live candidates 里没有"
            "轨迹级行（只有站点行）⇒ 不生成轨迹交付层；站点级冻结不受影响"
        )
        if carrying:
            print(
                "⚠️ 本次继承式冻结**不生成** trajectories.jsonl："
                f"v{args.from_version} 没有这一层，live candidates 里也没有"
                "轨迹级行。站点级三档文件照常写出；交付层缺失已记入 manifest",
                file=sys.stderr,
            )
    if traj_consistency.get("headline_unresolved"):
        print(
            f"⚠️ 轨迹交付层里有 {len(traj_consistency['headline_unresolved'])} 条"
            "定不出头部站点（该 Run 没有任何站点结论，或头部站点未被标注、"
            "不在冻结集内）——已记入 manifest，不阻断站点级冻结",
            file=sys.stderr,
        )
    # 「轨迹级已标注行」= 有人核过**整条轨迹**的那些行（顶层有 golden）。
    #
    # ⚠️ **口径换了**：v1–v16 的 ``counts.trajectory`` 数的是「站点行里标成
    # ``p2_sample`` 的行」——那是 per-unit 时代的**占位**轨迹行（没有 url、
    # 没有现场，label 恒为 unresolved）。per-Run 之后那种行**不存在了**
    # （轨迹级行有站点明细，不是占位行）⇒ 继续按 ``source_kind == "p2_sample"``
    # 数会**恒为 0**，manifest 上读成「一条轨迹都没标」——而实际有。
    # ⇒ 改成数「顶层挂了 golden 的轨迹级行」，也就是**人核过整条轨迹**的条数。
    traj = [r for r in trajectories if r.get("golden")]

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "label_schema_version": LABEL_SCHEMA_VERSION,
        # 尺子编号（方案 16 §1.2 / C-01）：没有这两行，D10 数字无法回答
        # 「是哪版 rubric、哪版 judge prompt 量出来的」，跨版本对比会读成
        # 「质量变好了」而其实换了尺子。
        "rubric_version": RUBRIC_VERSION,
        "evaluator_version": evaluator_version(),
        # **整张评分面**的指纹（代码面 + prompt 面；方案 16 C-11）。
        # 存量 v1–v8 没有这一栏（那时还不写），补不回来——只能靠档外的
        # 版本级台账重算取证。新版从 v9 起**逐版带上**：
        # 「这版的分数是哪版评分器打的」从此是 manifest 里的一行字。
        "scorer_fingerprint": scorer_fingerprint(),
        # holdout 已被消费的次数。冻结时恒 0；**解封一次记一次**。
        # 继承式重冻结**不许归零**——归零等于把封存计数抹掉。
        "holdout_runs": (
            int(src_manifest.get("holdout_runs") or 0) if carrying else 0
        ),
        "version": version,
        "frozen_at": _now_iso(),
        "seed": seed,
        "counts": {
            "candidates": len(candidates) if not carrying else
            int((src_manifest.get("counts") or {}).get("candidates") or 0),
            "annotated": len(labeled),
            "site": len(site),
            # **人核过整条轨迹**的行数（方案 23 改口径：不再是 per-unit
            # 时代的 ``source_kind == "p2_sample"`` 占位行——那种行不存在了）。
            "trajectory": len(traj),
            "calibration": len(calib),
            "regression": len(reg),
            "holdout": len(hold),
            # **轨迹级数据集**的条数（方案 23）。与上面的 ``trajectory``
            # 不是一回事：那个数的是「人核过整条轨迹的行数」，
            # 这个数的是「trajectories.jsonl 里的轨迹条数」（含没人核的）。
            "trajectories": len(trajectories),
        },
        # 数据集粒度与测量粒度**分开记**（方案 23）：交付是轨迹级，
        # 测量是站点级。两者的分母不是同一个数，别混着读。
        "dataset": {
            "unit": "trajectory",
            "file": TRAJECTORIES_FILE,
            "measurement_unit": "site",
            # ⚠️ H-5：**有没有交付层、它是从哪来的**必须能在 manifest 里答出来。
            # 以前继承式冻结读 live 文件却一个字不记 ⇒ 事后无法审计。
            "enabled": trajectory_enabled,
            "source": traj_source_info,
            "build": traj_stats,
            "consistency": traj_consistency,
            "note": (
                "一条轨迹一行；站点级明细在 site_outcomes[] 里，每条带自己的 "
                "split。三档切分文件仍是**站点级**——D-10 的测量单元是站点，"
                "分母不变（实测 33/50 条轨迹的站点跨着三档，按轨迹重切会把"
                "分母整个换掉，而那是绑定口径）。"
                "enabled=false = 没有任何轨迹级来源，本次不写该文件。"
            ),
        },
        "split": {
            "target_calibration": SPLIT_TARGET,
            # ``calibration_ratio`` 是调参池单独占比；``pool_ratio`` 是
            # 「调参池 + 回归集」合计——设计目标是后者（切出回归集之后单看
            # 前者必然掉到 45%，拿它跟 65% 比会说"切坏了"，其实是口径变了）。
            "calibration_ratio": round(frac, 4),
            "pool_ratio": round(pool_frac, 4),
            "regression_ratio": (
                round(len(reg) / total_rows, 4) if total_rows else 0.0
            ),
            "holdout_ratio": round(len(hold) / total_rows, 4) if total_rows else 0.0,
            "pp_diff_from_target": round(abs(pool_frac - SPLIT_TARGET), 4),
            # 三档口径（C-04 / C-17）：头条只用 calibration，回归集按内容指纹
            # 冻住——指纹只盖 id 挡不住"标签被改成与模型一致"，所以盖整行。
            "headline_split": HEADLINE_SPLIT,
            "regression_size": len(reg),
            "regression_seed": int(args.regression_seed),
            "regression_fingerprint": _rows_fingerprint(reg) if reg else "",
        },
        "derived_from": derived_from,
        # 评分是否重挂过（M-29）。``enabled=false`` 时 pred 侧是**上一版冻结时**
        # 的分数——不是当前评分器的输出，读数时必须知道这件事。
        "score_refresh": score_refresh,
        # 金标是否重挂过（填软维度金标）。``baseline_reset=true`` 时本版是
        # **新基线**：``gate`` 拒绝拿它与上一版比（退 2），因为修好/弄坏
        # 只有在同一份金标上才可比。
        "gold_refresh": gold_refresh,
        # D-10 label 是否重挂过（修正 gold_defect 金标错）。与 gold_refresh 同理，
        # ``baseline_reset=true`` 时本版是新基线（label 变了 = 与前版不可比）。
        "label_refresh": label_refresh,
        # 观测面（方案 20 §R2）是否重挂过。**不是金标变动**：label 一字未动
        # ⇒ 尺子没换 ⇒ 本版与上一版仍逐行可比（baseline_reset=false）。
        "surface_refresh": surface_refresh,
        # pred 侧 code 是否按 candidates 重挂过（重采新分支转正）。
        # ``baseline_reset=false``：code 是被测的 pred 不是金标，重挂它不换
        # 尺子，本版与上一版仍逐行可比（与 gold/label 刷新相反）。
        "code_refresh": code_refresh,
        # id 是否按迁移映射表换过键（M-42 的键口径迁移，v14 起）。
        # **不是金标变动**：金标 / code / 分数一个字没动，只是键换了
        # ⇒ 但「与上一版逐行配对」会少这几行（与重采集同性质）。
        "id_migration": id_migration,
        # 单行回填（继承式冻结的补行入口）：把新补的人核站点补进源版本的
        # 对应档。**既有行一个字没动**（不是换尺子），但调参池行数变了 ⇒
        # 新行在旧版侧记 ``only_current``。补了哪些、按什么规则，全记在这里。
        "label_backfill": backfill,
        # 采集面分布（方案 20 §R2）：**这一版的金标是在哪张面上看到的**。
        # ``unrecorded`` 是「面未声明」——旧行不回填，如实记成数，不是错误。
        # 跨面比较（R3 的 D-10）读它决定「能不能比」，所以它必须逐版落档：
        # 只看代码里的词表读不出「v8 里绝大多数行其实是人面看的」。
        "access_surface": _surface_tally(labeled),
        "thresholds": {
            "d10_min_agreement": D10_THRESHOLD,
            "retest_interval_days": RETEST_INTERVAL_DAYS,
            "retest_fraction": list(RETEST_FRACTION),
        },
        "source_files": {
            "candidates": f"{cand_path.name}",
            "annotations": f"{ann_path.name}",
        },
    }
    by_label = collections.Counter(
        (r.get("golden") or {}).get("label") or "trajectory" for r in labeled
    )
    manifest["by_label"] = dict(
        sorted(by_label.items(), key=lambda kv: (-kv[1], str(kv[0])))
    )

    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=1))
        print(f"[dry-run] 将写 {vdir}/ 与 {versions_path}")
        return 0

    # M-22：**先写暂存目录，全部写完再原子改名成 vN**。旧写法先 mkdir(vdir)
    # 再逐文件落盘；中途失败（磁盘满 / 序列化异常 / 进程被硬杀）会留下只有
    # manifest 的半截 vN/，而上面对 vdir.exists() 的检查会让同版本**永久**
    # 冻不了——只能人工删目录。暂存目录以点开头，不匹配 ``v{N}`` 的占用检查，
    # 失败路径自己清理；即便硬杀留下残骸，也只挡不住磁盘空间，不挡重冻。
    golden_dir.mkdir(parents=True, exist_ok=True)
    staging = pathlib.Path(
        tempfile.mkdtemp(prefix=f".v{version}.staging-", dir=str(golden_dir))
    )
    try:
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
        _dump_jsonl(staging / SPLIT_FILES[SPLIT_CALIBRATION], calib, force=True)
        _dump_jsonl(staging / SPLIT_FILES[SPLIT_HOLDOUT], hold, force=True)
        # 回归集只在真切出来时才落文件：写一个空的 regression.jsonl 会让
        # 「这一版有没有回归门」变成看文件存在与否之外的第二个判据。
        if reg:
            _dump_jsonl(staging / SPLIT_FILES[SPLIT_REGRESSION], reg, force=True)
        # ⚠️ 没有来源时**不写空文件**：文件存在与否本身就是「这一版有没有
        # 轨迹交付层」的判据（写空文件会让它读成「有，只是 0 条」）。
        if trajectory_enabled:
            _dump_jsonl(staging / TRAJECTORIES_FILE, trajectories, force=True)
        # 同一文件系统内 rename 是原子的：这一步成功之前，vN 不存在。
        staging.rename(vdir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    versions.append(
        {
            "version": version,
            "label_schema_version": LABEL_SCHEMA_VERSION,
            # 索引层也记一份：翻 versions.jsonl 就能看出哪版换了尺子，
            # 不必逐版打开 manifest。
            "rubric_version": RUBRIC_VERSION,
            "frozen_at": manifest["frozen_at"],
            "annotated": len(labeled),
            "calibration": len(calib),
            "regression": len(reg),
            "holdout": len(hold),
            "derived_from": int(derived_from.get("version") or 0),
        }
    )
    try:
        _dump_jsonl(versions_path, versions, force=True)
    except BaseException:
        # 索引写不进去 = 这一版没有冻成。把刚落成的 vN 一并撤掉，别留下
        # 「索引里没有、目录里有」的孤版挡住同版本重冻（M-22）。
        shutil.rmtree(vdir, ignore_errors=True)
        raise
    print(f"→ 已冻结 v{version} 到 {vdir}/")
    print(
        f"  标签宇宙：{LABEL_SCHEMA_VERSION}"
        f"（{len(LABEL_UNIVERSES[LABEL_SCHEMA_VERSION])} 类合法标签，"
        f"本批用到 {len(_used_labels)} 种）"
    )
    if carrying:
        print(
            f"  继承自 v{derived_from['version']}（切分原样带过来，行内容未改）"
        )
        if gold_refresh.get("enabled"):
            print(
                "  ⚠ 金标已按 annotations 重挂："
                f"变动 {gold_refresh.get('changed_rows')} 行"
                "（**金标变动 = 新基线**，与前版不可比；下一对可比是本版与它的后继）"
            )
            for dim in OVERLAY_DIMS:
                dist = (gold_refresh.get("per_dim") or {}).get(dim) or {}
                print(
                    f"    {dim}（金标非空）: "
                    f"{json.dumps(dist.get('before'), ensure_ascii=False)}"
                    f" → {json.dumps(dist.get('after'), ensure_ascii=False)}"
                )
        if label_refresh.get("enabled"):
            shift = label_refresh.get("label_shift") or {}
            print(
                "  ⚠ D-10 label 已按 annotations 重挂："
                f"变动 {label_refresh.get('changed_rows')} 行"
                "（**label 变动 = 新基线**，与前版不可比；下一对可比是本版与它的后继）"
            )
            print(
                "    label 分布: "
                f"{json.dumps(shift.get('before'), ensure_ascii=False)}"
                f" → {json.dumps(shift.get('after'), ensure_ascii=False)}"
            )
        if surface_refresh.get("enabled"):
            print(
                "  ℹ 观测面已按 annotations 重挂（**label 一个字没动**）: "
                f"声明面 {surface_refresh.get('declared_rows')} 行 / "
                f"变动 {surface_refresh.get('changed_rows')} 行"
                "（**观测面变了不等于金标变了** ⇒ 尺子没换，本版与上一版仍逐行可比）"
            )
        if code_refresh.get("enabled"):
            if not code_refresh.get("changed_rows"):
                print(
                    "⚠️ --refresh-code 没重挂到任何变化："
                    "candidates 的 code 与冻结行一致",
                    file=sys.stderr,
                )
            code_shift = code_refresh.get("branch_shift") or {}
            print(
                "  code 已按 candidates 重挂（pred 侧分支结论；golden / 评分未动）: "
                f"变动 {code_refresh.get('changed_rows')} 行"
                "（**code 是 pred 不是金标 ⇒ 仍与前版逐行可比**）"
            )
            print(
                "    branch 分布（站点级）: "
                f"{json.dumps(code_shift.get('before'), ensure_ascii=False)}"
                f" → {json.dumps(code_shift.get('after'), ensure_ascii=False)}"
            )
        if score_refresh.get("enabled"):
            print(
                "  评分已按当前评分器重挂（golden / code 未动）："
                f"匹配 {score_refresh.get('rows_matched')} 行"
            )
            for dim in OVERLAY_DIMS:
                t = (score_refresh.get("tally") or {}).get(dim) or {}
                print(
                    f"    {dim}: before={json.dumps((score_refresh['per_dim'][dim])['before'], ensure_ascii=False)}"
                    f" → after={json.dumps((score_refresh['per_dim'][dim])['after'], ensure_ascii=False)}"
                    f"（scored {t.get('scored')} / 弃权 {t.get('abstain')} / 无样本 {t.get('no_sample')}）"
                )
        else:
            print("  评分未刷新：pred 侧仍是源版本冻结时的分数（不是当前评分器的输出）")
    hold_frac = f"{len(hold) / total_rows:.1%}" if total_rows else "0.0%"
    reg_note = f" / 回归集 {len(reg)} 条" if reg else ""
    print(
        f"  调参池 {len(calib)} 条（{frac:.1%}）{reg_note}"
        f" / 持有 {len(hold)} 条（{hold_frac}），seed={seed}"
    )
    if reg:
        print(
            f"  回归集指纹 {manifest['split']['regression_fingerprint']}"
            f"（种子 {args.regression_seed}）；一经冻结不得重切（C-17）"
        )
    print(f"  分布：{json.dumps(manifest['by_label'], ensure_ascii=False)}")
    surf = manifest["access_surface"]
    surf_line = f"  采集面：{json.dumps(surf['by_surface'], ensure_ascii=False)}"
    print(surf_line)
    if surf["unrecorded"]:
        # 不是错误：旧行不回填。但必须喊一声——R3 跨面比较读的就是这一栏，
        # 静默的「大面积未声明」会让「能不能跟上一版比」变成靠猜。
        print(
            f"    ⚠ 其中 {surf['unrecorded']} 行**面未声明**（方案 20 §R2：旧行不回填）"
            "——跨面比较时这些行不可判定，不猜",
            file=sys.stderr,
        )
    print(
        f"  D10 上岗线 ≥{D10_THRESHOLD:.0%}；头条分母档 = {HEADLINE_SPLIT}"
        f"（回归集 / 持有集旁置，均不进头条）"
    )
    print(
        f"  D9 建议间隔 {RETEST_INTERVAL_DAYS} 天、"
        f"重测 {RETEST_FRACTION[0]:.0%}–{RETEST_FRACTION[1]:.0%}"
    )
    print(f"  若 v{version} 需要人工复核，请先核对项目记录，再分别预演 golden_ls_init_project 和 golden_ls_upload。")
    return 0


# --------------------------------------------------------------------------
# D9 一致性（consistency）
# --------------------------------------------------------------------------


def run_consistency(args: BuildOptions) -> int:
    """D9 单人 test-retest 自我一致性。

    读 annotations.jsonl 中 round1/round2 配对：
    - 硬维度：站点级 label —— Cohen's kappa（上岗线见阈值表 ``t2_hard_kappa``）；
    - 软维度：dimension_scores（1–5）—— 线性加权 kappa（``t2_soft_kappa``）；
    总闸门：加权后按硬维度线（由汇报方综合）。

    上岗线**不在本模块写字面量**——取自 ``evaluation/scorers/thresholds.py``
    （阈值唯一真源，方案 16 C-14 / D-C6）。
    """
    golden_root = pathlib.Path(args.golden_root)
    ann_path = golden_root / ANNOTATIONS_FILE
    if not ann_path.exists():
        raise GoldenError(
            f"{ann_path} 不存在；先 annotate 两轮（round=1 初测、round=2 retest）"
        )
    ann = _load_jsonl(ann_path)
    r1 = {r["golden_id"]: r for r in ann if r.get("round") == 1}
    r2 = {r["golden_id"]: r for r in ann if r.get("round") == 2}
    paired_ids = sorted(set(r1) & set(r2))
    if not paired_ids:
        print(
            "⚠️ 没有 (golden_id, round=1 & round=2) 配对样本。D9 需要间隔重测：",
            file=sys.stderr,
        )
        print(
            "  建议：先 annotate round=1，隔 T=14 天后对 20%–30% 子集 annotate round=2。",
            file=sys.stderr,
        )
        return 0

    # 硬维度：label 一致
    hard_a = [r1[i]["label"] for i in paired_ids]
    hard_b = [r2[i]["label"] for i in paired_ids]
    hard_k = cohen_kappa(hard_a, hard_b)
    hard_agree = sum(1 for x, y in zip(hard_a, hard_b) if x == y) / len(paired_ids)

    # 软维度：dimension_scores 逐维度
    dims: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for i in paired_ids:
        d1 = r1[i].get("dimension_scores") or {}
        d2 = r2[i].get("dimension_scores") or {}
        for k in set(d1) & set(d2):
            dims[k].append((float(d1[k]), float(d2[k])))
    soft = {}
    for k, pairs in sorted(dims.items()):
        aa = [p[0] for p in pairs]
        bb = [p[1] for p in pairs]
        soft[k] = {
            "n": len(pairs),
            "weighted_kappa": linear_weighted_kappa(aa, bb, 1.0, 5.0),
        }

    intervals: list[int] = sorted(
        int(d)
        for i in paired_ids
        if isinstance((d := r2[i].get("interval_days")), (int, float))
    )

    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(dict(
            paired=len(paired_ids), agreement=hard_agree, kappa=hard_k,
            soft=soft, intervals=intervals), allow_nan=False), encoding="utf-8")
    print(f"D9 test-retest 一致性（配对 {len(paired_ids)} 条）")
    print(
        f"  硬维度 label 一致率: {hard_agree:.1%}  Cohen's kappa: {_fmt_opt(hard_k)}  "
        f"(上岗线 ≥{thresholds.value('t2_hard_kappa'):g})"
    )
    if soft:
        print(
            "  软维度（1–5 线性加权 kappa，"
            f"上岗线 ≥{thresholds.value('t2_soft_kappa'):.2f}）："
        )
        for k, v in soft.items():
            print(f"    {k:28s} n={v['n']:3d}  kappa={_fmt_opt(v['weighted_kappa'])}")
    else:
        print("  软维度：无 dimension_scores 配对，未测")
    if intervals:
        print(
            f"  实际重测间隔天数：{intervals}（建议 {RETEST_INTERVAL_DAYS} 天；"
            "间隔记录是 D9 边界②）"
        )
    print(
        "  边界提醒：① 这是 test-retest 自相关，不是评分者间一致性；"
        "② 间隔 T 已按上记录；③ 单人的系统性偏差测不出，只能测稳不稳。"
    )
    return 0


# --------------------------------------------------------------------------
# 评分面出处台账（provenance）——方案 16 C-11 补齐
# --------------------------------------------------------------------------
#
# 存量冻结档 v1–v8 的行里**没有** ``scorer_version``，而冻结档**一字不许改**
# ⇒ 逐行版本补不回来。这条命令走**档外**的路：重算当前代码面、逐行比对存档里
# 的读数，把结论落进**版本级台账** ``golden/data/scorer_provenance.jsonl``。
#
# ⚠️ **它不改任何数**：冻结档不写、``candidates.jsonl`` 不写、P1 存档不写。
# 唯一的写目标是台账（可重算的旁路账）。
#
# 重算取证的效力边界：「当前代码面逐行复现了本版读数」证明的是**读数层面
# 的一致**，不是「当时跑的就是这份源码」。可比性要的正是前者。


def _recompute_code_face(
    rows: Sequence[Mapping[str, Any]],
    *,
    p2_root: pathlib.Path,
) -> dict[str, Any]:
    """用**当前**代码面重跑某版的软维度评分，逐行比对存档里的读数。

    返回取证字典（不抛）：

    - ``rows_compared``：至少有一维可比对的行数；
    - ``rows_matched``：比对的维全部一致的行数；
    - ``rows_diverged``：有任一维不一致的行数；
    - ``diverged``：不一致行的明细（``golden_id`` + 逐维 before/after）；
    - ``per_dim``：逐维计数；
    - ``no_sample``：存档里有读数但**样本已取不到**的行数（**不计为一致**，
      也不计为不一致——它是「比不了」）。

    比不了的行**不进分母**：把「取不到样本」算成「一致」会让「没量到」看起来
    像「量过且一致」。
    """
    from trajectory_pipeline.evaluation.scout.io import _score_one  # 延后 import

    per_dim: dict[str, dict[str, int]] = {
        dim: {"compared": 0, "matched": 0, "diverged": 0}
        for dim in OVERLAY_DIMS
    }
    rows_compared = 0
    rows_matched = 0
    diverged: list[dict[str, Any]] = []
    no_sample = 0

    for row in rows:
        stored = row.get("dimension_scores")
        if not isinstance(stored, Mapping) or not stored:
            continue
        sample = _resolve_sample_for_candidate(dict(row), p2_root)
        if sample is None:
            no_sample += 1
            continue
        scores = _score_one(sample)
        recomputed = {
            str(s.get("dimension")): s.get("score") for s in scores
        }
        diffs: dict[str, Any] = {}
        for dim in OVERLAY_DIMS:
            if dim not in stored:
                continue
            before = stored.get(dim)
            after = recomputed.get(dim)
            if before == after:
                per_dim[dim]["compared"] += 1
                per_dim[dim]["matched"] += 1
                continue
            per_dim[dim]["compared"] += 1
            per_dim[dim]["diverged"] += 1
            diffs[dim] = {"stored": before, "recomputed": after}
        if not diffs:
            rows_compared += 1
            rows_matched += 1
            continue
        rows_compared += 1
        diverged.append({
            "golden_id": str(row.get("golden_id") or ""),
            "diffs": diffs,
        })

    return {
        "rows_compared": rows_compared,
        "rows_matched": rows_matched,
        "rows_diverged": len(diverged),
        "no_sample": no_sample,
        "diverged": diverged,
        "per_dim": per_dim,
        "population": "site_rows_with_stored_scores",
    }


def run_provenance(args: BuildOptions) -> int:
    """核验并登记**版本级评分面出处**（方案 16 C-11 补齐）。

    对每个版本产出三条**面**的记录：

    - ``code``：代码面（D-2/D-4/D-5/D-6）。行里记了指纹 ⇒ 直接读；没记 ⇒
      **重算**当前代码面、逐行比对 ⇒ ``reproduced``（可比）或 ``diverged``
      （**已知不可比**）；
    - ``llm``：prompt 面（D-3/D-9）。从 manifest 的 ``evaluator_version`` 读；
      但**归档里没有 LLM 产的 pred**（overlay 只回填 d2/d4/d5/d6）⇒ 该面与
      本版 pred **无关**（``not_applicable``）；
    - ``collection``：采集侧（D-10 的 ``code.branch``）。判定侧版本**从未
      记录** ⇒ ``unrecorded``（**不猜**）。

    退出码：``0`` 成功；``2`` 测不成（版本不存在 / 台账读不了）。
    """
    from trajectory_pipeline.evaluation.calibration.provenance import (
        FACE_CODE,
        FACE_COLLECTION,
        FACE_LLM,
        STATUS_DIVERGED,
        STATUS_NOT_APPLICABLE,
        STATUS_RECORDED,
        STATUS_REPRODUCED,
        STATUS_UNRECORDED,
        face_record,
        provenance_path,
        read_provenance,
        write_provenance,
    )

    golden_root = pathlib.Path(args.golden_root)
    p2_root = (
        pathlib.Path(args.p2_root) if getattr(args, "p2_root", None)
        else PIPELINE_ROOT
    )
    reg_path = provenance_path(golden_root)
    registry = read_provenance(reg_path)

    versions: list[int] = []
    if getattr(args, "version", 0):
        versions = [int(args.version)]
    else:
        versions = sorted(
            int(p.name[1:])
            for p in golden_root.glob("v[0-9]*")
            if p.is_dir() and p.name[1:].isdigit()
        )
    if not versions:
        print(f"❌ {golden_root} 下没有冻结版本目录（v{N}/）——无从登记", file=sys.stderr)
        return 2

    out_rows: list[dict[str, Any]] = []
    for version in versions:
        vdir = golden_root / f"v{version}"
        if not vdir.is_dir():
            print(f"❌ {vdir} 不存在；--version 只能指向已冻结的版本", file=sys.stderr)
            return 2
        rows: list[dict[str, Any]] = []
        for split in SPLITS:
            f = vdir / SPLIT_FILES[split]
            if f.exists():
                rows.extend(_load_jsonl(f))
        manifest = _load_manifest(vdir)

        # ── code 面 ──────────────────────────────────────────────────
        recorded = {
            str(r.get("scorer_version"))
            for r in rows
            if r.get("scorer_version")
        }
        if recorded:
            # **行数**与**指纹数**是两件事——v9 起行里真会记版本，
            # 两个字段填同一个数的话，「rows_with_scorer_version」会
            # 把「500 行记了同一个版本」读成「只有 1 行记了」。
            rows_recorded = sum(1 for r in rows if r.get("scorer_version"))
            code_parts = {
                code_part(fp) for fp in recorded
            }
            if len(code_parts) > 1:
                print(
                    f"❌ v{version} 的行里记了 {len(code_parts)} 个不同的代码面"
                    f"（{sorted(code_parts)}）——同一版里混着两版评分器，"
                    "出处登记不出来，停下。",
                    file=sys.stderr,
                )
                return 2
            code_face = {
                "version": code_parts.pop(),
                "status": STATUS_RECORDED,
                "comparable": True,
                "evidence": {
                    "rows_with_scorer_version": rows_recorded,
                    "distinct_fingerprints": len(recorded),
                },
                "note": "行里记了 scorer_version（内容指纹）⇒ 直接读",
            }
        else:
            evidence = _recompute_code_face(rows, p2_root=p2_root)
            if evidence["rows_compared"] == 0:
                code_face = {
                    "version": VERSION_UNRECORDED,
                    "status": STATUS_UNRECORDED,
                    "comparable": None,
                    "evidence": evidence,
                    "note": (
                        "本版没有可比对的软维度读数"
                        f"（行里没记 scorer_version；存档里的读数 {evidence['no_sample']} "
                        "行取不到样本）⇒ 该面版本不可知"
                    ),
                }
            elif evidence["rows_diverged"] == 0:
                code_face = {
                    "version": code_scorer_version(),
                    "status": STATUS_REPRODUCED,
                    "comparable": True,
                    "evidence": evidence,
                    "note": (
                        "当前代码面**逐行复现**了本版的软维度读数 ⇒ "
                        "这批读数与当前代码面可比"
                    ),
                }
            else:
                code_face = {
                    "version": VERSION_UNRECORDED,
                    "status": STATUS_DIVERGED,
                    "comparable": False,
                    "evidence": evidence,
                    "note": (
                        f"当前代码面**复现不出**本版的软维度读数"
                        f"（{evidence['rows_diverged']} / {evidence['rows_compared']} "
                        "行不一致）⇒ **已知不可比**（当时跑的是哪份源码没记，"
                        "但「不是同一版」是确定的）"
                    ),
                }

        # ── llm 面 ───────────────────────────────────────────────────
        llm_version = str(manifest.get("evaluator_version") or "")
        llm_face = {
            "version": llm_version or VERSION_UNRECORDED,
            "status": STATUS_RECORDED if llm_version else STATUS_UNRECORDED,
            "comparable": None,
            "evidence": {},
            "note": (
                "本版 manifest 记的 prompt 面；**归档里没有 LLM 面产出的 pred**"
                "（overlay 只回填 d2/d4/d5/d6）⇒ 该面与本版 pred 无关"
                if llm_version else
                "本版 manifest 没记 prompt 面（v6 及更早）⇒ 不可知"
            ),
        }

        # ── collection 面 ────────────────────────────────────────────
        collection_face = {
            "version": None,
            "status": STATUS_UNRECORDED,
            "comparable": None,
            "evidence": {},
            "note": (
                "branch 由**采集时**判定（``code.source`` 可能是 ``llm``——"
                "感知层也是 LLM 判的），判定侧版本从未被指纹化 ⇒ 不可判定；"
                "且重采会换 run_id，不是同一总体，不能拿新判的来比"
            ),
        }

        out_rows.append({
            "version": version,
            "method": "recompute" if not recorded else "recorded",
            "faces": {
                FACE_CODE: code_face,
                FACE_LLM: llm_face,
                FACE_COLLECTION: collection_face,
            },
            "verified_at": _now_iso(),
            "note": (
                "版本级出处台账（方案 16 C-11 补齐）：冻结档一字未改，"
                "结论由重算取证"
            ),
        })

    merged = {int(r["version"]): r for r in registry.values() if "version" in r}
    for r in out_rows:
        merged[int(r["version"])] = r
    if getattr(args, "dry_run", False):
        for r in out_rows:
            print(json.dumps(r, ensure_ascii=False, indent=1))
        print(f"[dry-run] 将写 {reg_path}")
        return 0
    write_provenance(reg_path, merged.values())
    print(f"→ 已写出处台账 {reg_path}（{len(out_rows)} 版）")
    for r in out_rows:
        code = r["faces"][FACE_CODE]
        print(
            f"  v{r['version']}: code 面 {code['status']}"
            f"（版本 {code['version']}，可比={code['comparable']}）"
        )
    return 0


# --------------------------------------------------------------------------
# D10 一致率（agreement）
# --------------------------------------------------------------------------


def _load_manifest(vdir: pathlib.Path) -> dict[str, Any]:
    """读冻结版 manifest；缺失 / 损坏都返回 ``{}``，**不抛**。

    v6 及更早的冻结档没有 ``rubric_version`` / ``evaluator_version`` /
    ``holdout_runs`` 三个字段。测量这类历史版本时应当如实报「未记录」，
    而不是拿当前值顶上去——顶上去等于把新尺子的编号贴在旧数字旁边。
    """
    path = vdir / "manifest.json"
    if not path.exists():
        return {}
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return meta if isinstance(meta, dict) else {}


def _read_provenance_registry(
    golden_root: pathlib.Path,
) -> dict[int, dict[str, Any]]:
    """读**版本级出处台账**（方案 16 C-11 补齐）；读不到 → 空字典。

    台账**读坏了**（行不是合法 JSON）→ **大声报出来并按「没有台账」处理**，
    **不静默吞掉**：台账是旁路账，读坏了不影响测量本身（出处栏如实写
    ``unrecorded``），但读的人必须知道「台账此刻不可信」。
    """
    from trajectory_pipeline.evaluation.calibration.provenance import (
        provenance_path,
        read_provenance,
    )

    path = provenance_path(golden_root)
    try:
        return read_provenance(path)
    except ValueError as exc:
        print(
            f"⚠️ 出处台账 {path} 读坏了（{exc}）——本次测量按「没有台账」处理，"
            "出处栏一律记 unrecorded。修好台账再跑一次 `provenance` 即可。",
            file=sys.stderr,
        )
        return {}


def _sample_on_disk_map(
    rows: Sequence[Mapping[str, Any]],
    root: pathlib.Path | None = None,
) -> dict[str, bool]:
    """``golden_id → 该行对应的样本现在还能不能从盘上取到``。

    判据（两种来源分开判）：

    - ``archive_outcome``：P1 存档文件在盘上**且**能从里面切出同 url 的站点
      Sample——存档在但样本已被裁掉，也算取不到；
    - ``negative_pool``：负样本池文件里有这一行。

    这一项**真的查了**，所以取不到就是 ``False``（明确），不是 ``None``
    （未检查）——两者混成同一个值，读的人会把「查了没有」当成「查了，没有」。
    """
    by_id = {str(r.get("golden_id") or ""): r for r in rows}
    need: dict[str, list[str]] = collections.defaultdict(list)
    want_urls: dict[str, set[str]] = collections.defaultdict(set)
    neg_ids: list[str] = []
    for row in rows:
        gid = str(row.get("golden_id") or "")
        kind = str(row.get("source_kind") or "")
        if kind == "archive_outcome":
            key = f"{row.get('task_id') or ''}__{row.get('run_id') or ''}"
            need[key].append(gid)
            want_urls[key].add(str(row.get("url") or ""))
        elif kind == "negative_pool":
            neg_ids.append(gid)

    out: dict[str, bool] = {}
    for key, gids in need.items():
        path = (root or PIPELINE_ROOT) / f"{key}.json"
        present: set[str] = set()
        if path.exists():
            try:
                from trajectory_pipeline.assembler.schema import split_archive

                for s in split_archive(path):
                    outcome = getattr(s, "outcome", None)
                    if outcome is not None:
                        present.add(str(getattr(outcome, "url", "") or ""))
            except Exception:  # noqa: BLE001 - 存档读不出来 = 取不到，不炸
                present = set()
        for gid in gids:
            url = str((by_id.get(gid) or {}).get("url") or "")
            out[gid] = bool(present) and url in present

    if neg_ids:
        neg_urls: set[str] = set()
        neg_path = (root or PIPELINE_ROOT) / "negative.jsonl"
        if neg_path.exists():
            for line in neg_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    neg_urls.add(str(json.loads(line).get("url") or ""))
                except json.JSONDecodeError:
                    continue
        for gid in neg_ids:
            url = str((by_id.get(gid) or {}).get("url") or "")
            out[gid] = bool(url) and url in neg_urls
    return out


def _emit_url_conflicts_markdown(
    *,
    path: str,
    conflicts: Mapping[str, Mapping[str, Any]],
    leakage: Mapping[str, Any],
    generated_by: str,
) -> pathlib.Path:
    """落 URL 级金标冲突清单（机器事实块 + 人填的两列结论）。

    **机器重跑不抹掉人的结论**：先回读旧文件里的「定性」「裁定依据」两列，
    再连同刷新后的事实块一起写回；旧文件认不出的节按新事实重起一节，
    结论列留空等人填（fail-closed：没人裁过的东西不许机器替他裁）。
    """
    from trajectory_pipeline.evaluation.calibration.urlconflict import (
        parse_verdicts_markdown,
        render_conflicts_markdown,
    )

    p = pathlib.Path(path)
    verdicts: dict[str, dict[str, str]] = {}
    if p.exists():
        verdicts = parse_verdicts_markdown(p.read_text(encoding="utf-8"))
    text = render_conflicts_markdown(
        conflicts,
        leakage=leakage,
        verdicts=verdicts,
        generated_by=generated_by,
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    multi = {u for u, b in conflicts.items() if len(b.get("labels") or {}) > 1}
    filled = sum(1 for u in multi if (verdicts.get(u) or {}).get("定性"))
    try:
        shown: Any = p.relative_to(pathlib.Path.cwd())
    except ValueError:
        shown = p
    print(
        f"→ 已写 {shown}（{len(multi)} 个多头 URL；"
        f"已填定性 {filled} 个 / 待填 {len(multi) - filled} 个）"
    )
    return p


def _emit_calibration_artifacts(
    *,
    rows: Sequence[Mapping[str, Any]],
    version: int,
    rubric_version: str,
    tolerance: int,
    target_dir: str,
    snapshot: Mapping[str, Any] | None = None,
    cards: Sequence[Mapping[str, Any]] | None = None,
    accounts: Sequence[Mapping[str, Any]] | None = None,
    force_snapshot: bool = False,
    provenance: Mapping[int, Mapping[str, Any]] | None = None,
    p2_root: pathlib.Path | str | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """落「全量快照 + 分歧卡 + 采集侧账 + 批次级断言」四份派生数据。

    第四份（``batch_asserts.json``，L-23）与 ``snapshot.json`` **同目录、
    同版本号绑定**：一批 = 一个 run，B-1/B-2/B-4 回读 P1 存档
    （``p2_root``），B-5 只读调参池的金标行。读数结构见
    :mod:`trajectory_pipeline.evaluation.batch.report`。

    前三份（方案 16 C-15 / C-02）一起出的理由：

    为什么一起出：回归判定问「上一轮对、这一轮错」，那一行在上一轮的
    分歧卡里不存在 ⇒ 只存卡判不了回归，必须先有全量快照（见
    ``evaluation/calibration/snapshot.py`` 模块 docstring）。三者由同一次
    计算派生，口径不会分叉。

    **采集侧账为什么单独一个文件**（方案 20 §R3）：``access_surface`` 两侧
    不等、且 pred 侧落在「采集面被拦」上的行，**不是分歧**——那是「agent
    被拦在门外，A 面本来就没走到」，出分歧卡会把它记成「代码判错了」。它
    也不该跟卡混在一个文件里：报表要能只数拦截笔数（见 02 避坑 §3.7，拦截
    率**必须分桶**），混进卡里就只能靠过滤找。落 ``collection_accounts.jsonl``。

    **没传 ``accounts`` 也不会静默当成 0 笔**：它跟 ``cards`` 一样从同一份
    快照派生，缺省就地算——少写一笔账比多出一张假卡更难发现。

    **只读派生**：不回写 ``v{N}/*.jsonl``，产物落 ``output/``（gitignore 内）。

    ``snapshot`` / ``cards`` 可由调用方**预计算后传入**（``run_agreement``
    要拿同一份快照算 URL 级读数，同一份东西算两遍只会多一次漂移的机会）。

    ``provenance`` 是**版本级出处台账**（方案 16 C-11 补齐）：给存量冻结档
    （行里没记 ``scorer_version``）补「那一面的版本是哪版」。台账没有的
    ⇒ ``unrecorded``，**不拿当前指纹顶替**。

    **快照已存在时不静默覆盖**（M-29 S3′）：重跑一次 ``agreement --version N``
    就会把历史那份快照重新盖章成今天的 ``evaluator_version``——那份文件是
    「上一轮判了什么」的唯一凭据，盖掉等于把回归判定的地基抽了。
    要重算得显式 ``--force-snapshot``。
    """
    from trajectory_pipeline.evaluation.calibration.disagreement import (
        cards_and_accounts_from_snapshot,
        summarize_cards,
        write_accounts,
        write_cards,
    )
    from trajectory_pipeline.evaluation.calibration.snapshot import (
        build_snapshot,
        summarize_snapshot,
        write_snapshot,
    )

    if not version:
        raise GoldenError(
            "--emit-disagreements 需要 --version：快照必须绑定冻结版本，"
            "否则「上一轮这一行判了什么」无从对齐（方案 16 C-15）"
        )
    if snapshot is None:
        snapshot = build_snapshot(
            rows,
            golden_version=version,
            success_label=SUCCESS_LABEL,
            rubric_version=rubric_version,
            evaluator_version=evaluator_version(),
            tolerance=tolerance,
            provenance=provenance,
            code_version=code_scorer_version(),
        )
    outdir = pathlib.Path(target_dir) / f"v{version}"
    snap_path = outdir / "snapshot.json"
    if snap_path.exists() and not force_snapshot:
        raise GoldenError(
            f"{snap_path} 已存在；**不静默覆盖**（重盖章等于把「上一轮判了什么」"
            "的凭据改掉）。要重算加 --force-snapshot，或换个 --emit-disagreements 目录"
        )
    # ── 批次级断言（L-23）──
    # **先算、后落盘**：它的输入（金标行里的 task_id / run_id）不成立时整条
    # emit 直接退 2——不能先把 snapshot / 卡 / 账写出去、留下半份产物，再
    # 因为批次断言出不来而失败（那份快照会挡住重跑，见 M-29 S3′）。
    #
    # 与快照**同一条不静默覆盖纪律**：这份读数回答「这一版的 run 结构
    # 合不合规」，重盖章等于改历史。快照存在时上面已经拦过；这里兜的是
    # 「快照被删了但批次读数还在」的残局。
    from trajectory_pipeline.evaluation.batch.report import (
        BATCH_ASSERTS_FILE,
        BatchReportError,
        build_batch_asserts,
        summary_line as _batch_summary_line,
        write_batch_asserts,
    )

    batch_path = outdir / BATCH_ASSERTS_FILE
    batch: Mapping[str, Any] | None = None
    if batch_path.exists() and not force_snapshot:
        batch_note = f"批次级断言 {batch_path} 已存在，未覆盖（要重算加 --force-snapshot）"
    else:
        try:
            batch = build_batch_asserts(
                rows, version=version, p2_root=p2_root or PIPELINE_ROOT,
            )
        except BatchReportError as exc:
            raise GoldenError(f"批次级断言出不了：{exc}") from exc
        batch_note = f"批次级断言 {batch_path}（{_batch_summary_line(batch)}）"

    snap_path = write_snapshot(snap_path, snapshot)
    if cards is None or accounts is None:
        derived_cards, derived_accounts = cards_and_accounts_from_snapshot(snapshot)
        if cards is None:
            cards = derived_cards
        if accounts is None:
            accounts = derived_accounts
    cards_path = write_cards(outdir / "disagreements.jsonl", cards)
    accounts_path = write_accounts(outdir / COLLECTION_ACCOUNTS_FILE, accounts)
    if batch is not None:
        write_batch_asserts(batch_path, batch)

    stats = summarize_snapshot(snapshot)
    cstats = summarize_cards(cards)
    verdict_str = " / ".join(
        f"{k}={v}" for k, v in stats["by_verdict"].items() if v
    )
    delta_str = " / ".join(f"{k}={v}" for k, v in cstats["by_delta_kind"].items())
    print(
        f"→ 已写快照 {snap_path}（{stats['entries']} 条：{verdict_str}）"
        f" · 分歧卡 {cards_path}（{cstats['n']} 张：{delta_str or '无'}）"
        f" · 采集侧账 {accounts_path}（{len(accounts)} 笔）"
        f" · {batch_note}"
    )
    return snap_path, cards_path


def _fmt_surface_counts(counts: Mapping[str, int]) -> str:
    return " · ".join(f"{k} {v}" for k, v in counts.items()) or "无"


def _report_collection_accounts(
    accounts: Sequence[Mapping[str, Any]],
    surfaces: Mapping[str, Any],
) -> None:
    """打印「采集侧账」块（方案 20 §R3）。

    **这一段必须排在 D10 头条与分支路由之前**（02 避坑 §3.7）：拦截率是用来
    决定「换不换执行层」的数，排在一致率后面会被读成「代码判错了、要改判据」。
    分桶也是同一条纪律——这里只数采集侧，登录墙（内容侧访问控制）不并进来，
    合并口径会在这批数据上把结论读反。

    三态读数（``comparable``）要一起出：``none`` 大 = 这一版**判不出跨面**
    （旧行没记面，R2 不回填），而不是「没有跨面问题」。
    """
    unrec = access_surface.SURFACE_UNRECORDED
    n = len(accounts)
    pairs = collections.Counter(
        f"pred={a.get('pred_access_surface') or unrec}"
        f" / gold={a.get('gold_access_surface') or unrec}"
        for a in accounts
    )
    print("反爬拦截率（采集侧账，方案 20 §R3；按面分桶，**不进 D10 分母**）")
    if not n:
        print(
            "  拦截笔数：0  —— 0 有两种来源，别读成同一种（看下面 comparable=none）："
            "① 真没有采集面被拦；② 这一版判不出跨面"
        )
    else:
        print(f"  拦截笔数：{n} 笔（每笔 = 一次访问因采集面被拦而未进分歧桌）")
        for pair, cnt in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"    {pair}  {cnt}")
        print(
            "  处置指向**换面重采**，不是改 rubric / 改 prompt——"
            "这些读数说的是我们这张面，不是站点"
        )
    comp = surfaces.get("comparable") or {}
    print(
        f"  采集面读数（{surfaces.get('rows', 0)} 行硬维度）："
        f"gold [{_fmt_surface_counts(surfaces.get('gold_by_surface') or {})}]"
        f" · pred [{_fmt_surface_counts(surfaces.get('pred_by_surface') or {})}]"
    )
    print(
        f"  跨面可判定性：可比 {comp.get('true', 0)} · 跨面 {comp.get('false', 0)}"
        f" · 不可判定 {comp.get('none', 0)}"
        + (
            "   ⚠️ 不可判定 >0：任一侧没记面 ⇒ 判不出跨面（旧行不回填，不猜）"
            if comp.get("none")
            else ""
        )
    )


def run_agreement(args: BuildOptions) -> int:
    """D10 = 口径 C：代码判定 == 黄金集人工标签 / **调参池**样本数（≥90%）。

    站点级样本才有 code，轨迹级样本不计入。另出下钻口径 D（分支路由准确率，
    micro precision/recall/F1）。

    **分母口径（方案 16 C-04）**：头条只用 ``calibration`` 档；``regression``
    与 ``holdout`` 旁置、只报条数。同时打印"旧口径（三档合计）"——分母一换，
    历史数字必须还能对齐，否则跨版本对比会读成"质量暴跌"。老冻结档
    （v6 及更早）没有 regression.jsonl，这一行就是它原来的头条。"""
    golden_root = pathlib.Path(args.golden_root)
    manifest_meta: dict[str, Any] = {}
    split_rows: dict[str, list[dict[str, Any]]] = {}
    if args.version:
        vdir = golden_root / f"v{args.version}"
        rows = []
        for split in SPLITS:
            f = vdir / SPLIT_FILES[split]
            if not f.exists():
                continue
            loaded = _load_jsonl(f)
            split_rows[split] = loaded
            for row in loaded:
                # 标注 ``__split__``：软维度只走 calibration（plan §三
                # 第一步 contract 5「calibration 优先于 holdout」）、头条
                # 只认 calibration（C-04）、快照与分歧卡按档打标。
                row["__split__"] = split
                rows.append(row)
        if not rows:
            raise GoldenError(f"{vdir} 下没有样本；先 freeze")
        manifest_meta = _load_manifest(vdir)
        label_note = f"冻结版本 v{args.version}"
        # 回归集 diff 守卫（C-17）：冻结时记了整行指纹，读的时候重算一遍。
        # 标签被改成"与模型一致"是最省力的作弊，也是 `regressed == 0` 唯一
        # 测不出来的那种；指纹对不上就当场炸，不静默放过。
        want = str((manifest_meta.get("split") or {}).get("regression_fingerprint") or "")
        if want:
            got = _rows_fingerprint(split_rows.get(SPLIT_REGRESSION, []))
            if got != want:
                raise GoldenError(
                    f"v{args.version} 的回归集内容与冻结时不一致（manifest "
                    f"{want} / 实际 {got}）：{SPLIT_FILES[SPLIT_REGRESSION]} "
                    "不是在 freeze 之后改的吧？回归集不得改动（C-17）"
                )
    else:
        cand_path = golden_root / CANDIDATES_FILE
        ann_path = golden_root / ANNOTATIONS_FILE
        if not cand_path.exists():
            raise GoldenError(f"{cand_path} 不存在；先 candidates")
        candidates = _load_jsonl(cand_path)
        annotations = _load_jsonl(ann_path) if ann_path.exists() else []
        rows = _labeled_rows(candidates, annotations)
        label_note = "未冻结的已标注候选"

    site = [r for r in rows if r["source_kind"] != "p2_sample" and r.get("golden")]
    if not site:
        print(f"⚠️ {label_note} 中站点级已标注样本为 0，D10 不可算", file=sys.stderr)
        return 0

    code_branch_of = lambda r: (r.get("code") or {}).get("branch") or SUCCESS_LABEL
    gold_label_of = lambda r: (r.get("golden") or {}).get("label") or SUCCESS_LABEL
    # 对齐方案 §4.3：口径 C 升级为「语义等价类一致」——新细分分支与
    # 历史合并态（如 blocked vs login_wall_or_blocked）判一致，避免
    # 标签域扩展当天 D10 假性暴跌。映射只有 alignment.EQUIV_CLASS 一份。
    from trajectory_pipeline.evaluation.golden.alignment import (
        equiv_class,
        is_equivalent,
        validate_merge_notes,
        validate_soft_dim_name,
        validate_split_guards,
    )

    # ⚠️ **等价类表的两道护栏必须先过**（fail-closed，与本模块既有的
    # ``GoldenError`` 用法同型）：本函数算的是 **D-10 头条一致率**——
    # **上岗线判定对象**（H-02）。等价类表若被悄悄合并过，这个数会
    # **凭空变高** ⇒ 直接把上岗线读成"过了"，而真相比更差。
    # ⇒ 表不合法 ⇒ **这个数不算**，当场炸，不出一致率。
    _guard_problems = [*validate_merge_notes(), *validate_split_guards()]
    if _guard_problems:
        raise GoldenError(
            "等价类表护栏未过（合并记账 / 语义分离），D-10 一致率不可信——"
            "先修表再读数：" + "；".join(_guard_problems)
        )

    def _score(subset: Sequence[Mapping[str, Any]]) -> tuple[int, float]:
        t = [gold_label_of(r) for r in subset]
        p = [code_branch_of(r) for r in subset]
        n_ok = sum(1 for a, b in zip(t, p) if is_equivalent(a, b))
        return n_ok, (n_ok / len(subset) if subset else 0.0)

    # 头条 = 调参池（C-04）。未冻结口径没有 ``__split__``，退化为全量算——
    # 那是"还没切档"，不是"调参池为空"，两者不能混成同一个 0。
    has_split = any(r.get("__split__") for r in site)
    headline = (
        [r for r in site if r.get("__split__") == HEADLINE_SPLIT]
        if has_split
        else list(site)
    )
    if has_split and not headline:
        raise GoldenError(
            f"{label_note} 的 {HEADLINE_SPLIT} 档站点级样本为 0；头条分母为空——"
            "先核对切分文件，不要用旁置档顶替头条"
        )
    agree, ratio = _score(headline)
    # 旧口径（三档合计）：分母口径变更（C-04）之后必须同时出，否则跨版本
    # 对比会从 289 掉到 188 而被读成"质量暴跌"。
    legacy_agree, legacy_ratio = _score(site)
    # 下钻口径 D 的分支路由 P/R/F1 也基于等价类标签算，与口径 C 同一把尺；
    # 细分 err 仍可从原始标签（y_true / y_pred）下钻查看。
    report = classification_report(
        [equiv_class(gold_label_of(r)) for r in headline],
        [equiv_class(code_branch_of(r)) for r in headline],
    )

    # ── 软维度一致率（plan §三·第一步） ─────────────────────────
    # 软维度只走 calibration set；holdout 留给最终评估（contract 5）。
    # ``--soft-dim`` 为空 → 自动从 gold 侧 ``golden.dimension_scores``
    # 出现的 dim 里挑白名单内的（contract 1）；显式指定 → 白名单校验
    # （contract 1 fail-closed）。
    _t = getattr(args, "dim_tolerance", None)
    tolerance = (
        int(_t)
        if _t is not None
        else int(thresholds.value("soft_dim_tolerance"))
    )
    requested_dims = list(getattr(args, "soft_dim", []) or [])
    for d in requested_dims:
        try:
            validate_soft_dim_name(d)
        except ValueError as exc:
            # 白名单外 → fail-closed 转 GoldenError，exit code 2
            raise GoldenError(str(exc)) from exc
    soft = _compute_soft_dim_agreement(
        site, requested_dims=requested_dims, tolerance=tolerance,
    )

    # ── 快照 / 分歧卡 / 采集侧账（一次算，三处用）─────────────────
    # 提到头条之前算，是为了让「采集侧账」块排在一致率前面（方案 20 §R3 +
    # 02 避坑 §3.7）。同一份快照后面 URL 级读数与落盘都复用它——算两遍只会
    # 多一次漂移的机会。
    from trajectory_pipeline.evaluation.calibration.disagreement import (
        cards_and_accounts_from_snapshot,
    )
    from trajectory_pipeline.evaluation.calibration.snapshot import (
        HARD_DIM,
        build_snapshot,
        summarize_surfaces,
    )

    ruler_rubric = str(manifest_meta.get("rubric_version") or "")
    snapshot = build_snapshot(
        rows,
        golden_version=int(args.version or 0),
        success_label=SUCCESS_LABEL,
        rubric_version=ruler_rubric,
        evaluator_version=evaluator_version(),
        tolerance=tolerance,
        provenance=_read_provenance_registry(golden_root),
        code_version=code_scorer_version(),
    )
    cards, accounts = cards_and_accounts_from_snapshot(snapshot)
    _report_collection_accounts(accounts, summarize_surfaces(snapshot))

    print(
        f"D10 与黄金集标签一致率（{label_note}，口径 C = 语义等价类一致）"
    )
    # ── 上岗线判定对象：调参池 × 人工署名子集 × 三态口径 ─────────
    # owner 2026-10-30 裁定：上岗线的**判定对象**改成「调参池 × 人工署名
    # 子集 × 三态口径」，**阈值数值仍是 0.80**（没裁新数值）。
    #
    # 为什么绑人工子集：自动署名行（``auto-validator-*``）的标签是
    # **验证器从同一条 code.branch 派生**的⇒ 它的一致率接近**自证**，
    # 拿它当上岗线的读数，读的是「验证器同意验证器」。人署名的行
    # （``manual-review`` / ``reesn``）才是独立裁定。
    #
    # 为什么**只读调参池**：上岗线是**调参依据**（它决定这条管线能不能
    # 上岗）⇒ 只能读调参池。C-04 已定「头条 = 调参池」；持有集
    # （D-C5「每个 rubric 版本只跑一次，平时只报条数」）与回归集
    # （D-C8「冻结、永不作调参依据」）是**封存面**——读它们 = 拿封存面
    # 调参 = 看一眼就回不去。
    #
    # ⚠️ **旧口径读数一并留着**（不删不改）：跨版本对比要用它，而且
    # 「口径 C 头条」是历史报表里印过的数——删了就读不成「质量变了」。
    human_headline, automated_headline = _split_by_signature_class(headline)
    ts_headline = _three_state_reading(
        headline, gold_label_of=gold_label_of, code_branch_of=code_branch_of
    )
    ts_human = _three_state_reading(
        human_headline, gold_label_of=gold_label_of, code_branch_of=code_branch_of
    )
    ts_automated = _three_state_reading(
        automated_headline, gold_label_of=gold_label_of, code_branch_of=code_branch_of
    )
    # 同一批行上的**旧口径**读数——用来对照「记账口径的差 ≠ 质量的差」。
    legacy_human_agree, legacy_human_ratio = _score(human_headline)
    # 弃权行的**代码侧分支**：证明这些行是「代码判不出来」，而不是
    # 「金标与代码打架」——这句话要由产物自己支撑，不能只写在文档里。
    abstained_branches: dict[str, int] = {}
    for r in human_headline:
        state = hard_agreement(gold_label_of(r), code_branch_of(r))
        if state.state != STATE_UNDETERMINED:
            continue
        branch = str(code_branch_of(r) or "")
        abstained_branches[branch] = abstained_branches.get(branch, 0) + 1

    def _fmt_ratio(value: float | None) -> str:
        return "—" if value is None else f"{value:.1%}"

    print(
        f"  口径 C（头条，分母 = {HEADLINE_SPLIT if has_split else '全部站点级'} "
        f"{len(headline)} 条）：{agree}/{len(headline)} = {ratio:.1%}"
        "   ← 旧读数，保留（跨版本对比用；不再是上岗线的判定对象）"
    )
    if has_split:
        print(
            f"  口径 C（旧口径，三档合计 {len(site)} 条）："
            f"{legacy_agree}/{len(site)} = {legacy_ratio:.1%}"
            "   ← 与 v6 及更早的报表对齐用（C-04 换分母，不是质量变了）"
        )
    print(
        f"  三态口径（调参池全体 {ts_headline['n']} 条，分母 = 双方都有结论 "
        f"{ts_headline['denominator']} 条）："
        f"{ts_headline['agree']}/{ts_headline['denominator']} = "
        f"{_fmt_ratio(ts_headline['ratio'])}"
        f"   弃权 {ts_headline['undetermined']} 条"
        f"（{_fmt_ratio(ts_headline['abstention_rate'])}）"
    )
    print(
        f"  三态口径（调参池 · 人工署名子集 {ts_human['n']} 条，分母 = 双方都有结论 "
        f"{ts_human['denominator']} 条）："
        f"{ts_human['agree']}/{ts_human['denominator']} = {_fmt_ratio(ts_human['ratio'])}"
        f"   弃权 {ts_human['undetermined']} 条"
        f"（{_fmt_ratio(ts_human['abstention_rate'])}）"
        "   ← 上岗线判定对象"
    )
    # 上岗线判定：**调参池 × 人工署名子集 × 三态口径**。
    # 分母为 0 ⇒ 不可判定，**不判过线**（``None ≠ 0``）。
    if ts_human["ratio"] is None:
        d10_on_duty = "⚠ 不可判定（分母为 0：人工署名子集里没有双方都有结论的行）"
    elif ts_human["ratio"] >= D10_THRESHOLD:
        d10_on_duty = f"✅ ≥{D10_THRESHOLD:.0%} 上岗"
    else:
        d10_on_duty = f"❌ 未达 {D10_THRESHOLD:.0%} 上岗线"
    print(f"  上岗线判定：≥{D10_THRESHOLD:.0%}　{d10_on_duty}")
    # 绑定对象**从阈值表取**（不在这儿再写一遍）——表是唯一真源，写两处
    # 就会漂（而且漂的是「线到底读什么」这一句，最要命）。
    print(
        "  上岗线绑定对象（阈值表 scope）："
        f"{thresholds.scope('d10_min_agreement')}"
    )
    print(
        "  上岗线绑定对象（读法）："
        f"{thresholds.scope_text('d10_min_agreement')}"
    )
    # ⓘ 理由**写在输出里**（不只写在代码注释里）——「88.9% 过线」这句话
    # 必须自带「它读的是哪一档、为什么不读别的档」的答案。
    print(
        "  ⓘ 为什么只读调参池：上岗线是**调参依据**（它决定这条管线能不能"
        "上岗）⇒ 只能读调参池。C-04 定「头条 = 调参池」；持有集（D-C5「每个 "
        "rubric 版本只跑一次，平时只报条数」）与回归集（D-C8「冻结、永不作"
        "调参依据」）是**封存面**——读它们 = 拿封存面调参 = 看一眼就回不去。"
    )
    if ts_human["denominator"]:
        print(
            f"  ⚠ 分母薄：这条线的结论只有 {ts_human['denominator']} 行"
            f"（人工 {ts_human['n']} 行里 {ts_human['undetermined']} 行被代码弃权）"
            "⇒ 抽样波动大。"
            + (
                "　└ 弃权行的代码侧分支："
                + " · ".join(f"{k} {v}" for k, v in sorted(
                    abstained_branches.items(), key=lambda kv: (-kv[1], kv[0])
                ))
                + " ⇒ 全是「代码判不出来」⇒ 指向 **H-01**（unresolved 剩余桶"
                "重新归因）——**下一步是让分母变厚，不是调线**"
                if abstained_branches
                else ""
            )
        )
    if human_headline:
        print(
            f"  ⇢ 口径对照：旧口径 C 在同一批 {len(human_headline)} 行上读 "
            f"{legacy_human_agree}/{len(human_headline)} = {legacy_human_ratio:.1%}"
            f"（{ts_human['undetermined']} 条弃权被算成「不一致」）；三态口径读 "
            f"{ts_human['agree']}/{ts_human['denominator']} = "
            f"{_fmt_ratio(ts_human['ratio'])} ⇒ 差在**记账口径**"
            "（弃权算不算不一致），不是代码质量的差。"
        )
    print(
        "  下钻口径 D（分支路由，micro P/R/F1）："
        f"P={_fmt_opt(report['micro']['precision'])}  "
        f"R={_fmt_opt(report['micro']['recall'])}  "
        f"F1={_fmt_opt(report['micro']['f1'])}"
    )

    # ── 尺子编号与分母构成（方案 16 §1.2 / C-01） ───────────────
    # 三件事必须和数字一起出现，否则「这批数是谁量的」答不出：
    #   ① rubric 版本（人写，来自 manifest；老冻结档没有就如实报"未记录"）；
    #   ② judge 指纹（机器算，当前代码的 D-3/D-9 prompt 状态）；
    #   ③ D10 的 pred 侧来源——**不是当前评分器**，是冻结行里采集时写下的
    #      code.branch。把 (2) 当成 D10 的来源是这类报表最常见的误读。
    ruler_at_freeze = str(manifest_meta.get("evaluator_version") or "")
    holdout_runs = int(manifest_meta.get("holdout_runs") or 0)
    rows_by_split = {
        split: sum(1 for r in rows if r.get("__split__") == split) for split in SPLITS
    }
    site_by_split = {
        split: sum(1 for r in site if r.get("__split__") == split) for split in SPLITS
    }
    hold_site_n = site_by_split[SPLIT_HOLDOUT]
    regression_site_n = site_by_split[SPLIT_REGRESSION]

    if ruler_rubric:
        ruler_desc = f"rubric v{ruler_rubric}"
    elif args.version:
        ruler_desc = "rubric 版本未记录（v6 及更早冻结档无此字段）"
    else:
        ruler_desc = "rubric 版本未记录（未冻结口径，无 manifest）"
    print(
        f"  尺子：{ruler_desc} · judge 指纹 {evaluator_version()}"
        f" · 冻结时指纹 {ruler_at_freeze or '未记录'} · holdout_runs={holdout_runs}"
    )
    print("  D10 pred 侧 = 冻结行 code.branch（采集时写下，**不由当前评分器重算**）")
    if has_split:
        aside = " · ".join(
            f"{s} {site_by_split[s]} 条" for s in SPLITS if s != HEADLINE_SPLIT
        )
        print(f"  旁置（不进头条）：{aside or '无'}")
    if hold_site_n:
        print(
            f"  🔒 持有集 {hold_site_n} 条只报条数、不报一致率——封存纪律（D-C5）；"
            "最终验收才跑一次，跑一次 holdout_runs +1"
        )
    if regression_site_n:
        print(
            f"  🛡 回归集 {regression_site_n} 条不进头条：「原本判对的现在判错」由"
            " verify 判（C-08），这里不解读"
        )

    # 软维度打印：N=0 的 dim **不报**（plan §三·第一步 contract 3「空样本
    # 不参与」）——输出 "0/0 = 0%" 是误导，dim 还没上场就别预占位。
    print(
        f"\n  软维度一致率（calibration；容忍档差 ±{tolerance}；"
        "N=0 的 dim 不报——黄金集还没填这个维度的就别刻）"
    )
    if not soft:
        print("    ⚠ 无任何软维度可算——黄金集 dimension_scores 全为空或全在 holdout。"
              "  本次不发阈值（plan §三·第一步风险「首次跑只发 README 不准出数字」）")
    else:
        for dim, st in soft.items():
            n = st["n"]
            ratio_dim = st["agreement_ratio"]
            tol_str = f"|t-p|≤{tolerance}"
            mark = "  ⚠ 阈值未设（plan §三·第一步：先跑分布再定）"
            print(
                f"    {dim}: {st['agreed']}/{n} = {ratio_dim:.1%}  "
                f"({tol_str}){mark}"
            )

    # ── URL 级金标读数（M-30）──────────────────────────────────────
    # 两件已裁定的事都会让「按 URL 读」与「按行读」对不上，这里把差在哪摆
    # 出来，**只摆事实，不判缺陷**：
    #   ① 同一 URL 上的 d10 金标可能多头 —— 金标粒度按访问（Q-11）时那是
    #      **正常事实**（站点漂移 / 地区 / 登录态），不是标注缺陷；
    #   ② 切档按行（Q-12）⇒ 持有集可能有行与调参池/回归集同 URL ⇒ 持有集
    #      不独立，「持有集 N 条」不能读成「N 条独立证据」。
    from trajectory_pipeline.evaluation.calibration.urlconflict import (
        URL_UNKNOWN,
        project_d10_rows,
        split_leakage,
        summarize_conflicts,
        url_gold_conflicts,
    )

    rows_by_id = {str(r.get("golden_id") or ""): r for r in rows}
    url_of = {gid: str(r.get("url") or "") for gid, r in rows_by_id.items()}
    projected = project_d10_rows(
        [e for e in snapshot.get("entries", []) if e.get("dimension") == HARD_DIM],
        rows_by_id,
        on_disk=_sample_on_disk_map(rows, pathlib.Path(args.p2_root) if args.p2_root else None),
    )
    conflicts = url_gold_conflicts(projected, url_of)
    csum = summarize_conflicts(conflicts)
    leak = split_leakage(projected, url_of)
    multi_urls = {
        u for u, b in conflicts.items() if len(b.get("labels") or {}) > 1
    }
    on_conflict = sum(
        1
        for c in cards
        if url_of.get(str(c.get("golden_id") or ""), URL_UNKNOWN) in multi_urls
    )
    print("\n  URL 级金标读数")
    # 分母为 0 时不写 "0/0"——那个比值是误导（与「N=0 的软维度不报」同款）。
    card_part = (
        f"本轮分歧卡 {on_conflict}/{len(cards)} 张落其上"
        if cards
        else "本轮无分歧卡"
    )
    if csum["urls_with_gold"]:
        print(
            f"    同 URL 多头金标：{csum['urls_multi_label']}/"
            f"{csum['urls_with_gold']} 个 URL（跨档 "
            f"{leak['cross_split_urls']} 个；{card_part}）"
        )
    else:
        print("    同 URL 多头金标：无带 d10 金标的 URL，无可统计项")
    if leak["holdout_rows"]:
        print(
            f"    切档按行 ⇒ 持有集 {leak['holdout_rows_on_cross_split_urls']}/"
            f"{leak['holdout_rows']} 行与调参池/回归集同 URL"
            "（持有集不独立，所有持有集读数须带此附注）"
        )
    else:
        print("    切档按行 ⇒ 未切档（无持有集可算泄漏）")
    print(
        "    金标粒度按访问（Q-11）⇒ 同一 URL 多头标签是正常事实，"
        "此处只标注不判缺陷；逐 URL 的定性见 golden/data/url_gold_conflicts.md"
    )

    if args.emit_disagreements is not None:
        _emit_calibration_artifacts(
            rows=rows,
            version=args.version,
            rubric_version=ruler_rubric,
            tolerance=tolerance,
            target_dir=args.emit_disagreements,
            snapshot=snapshot,
            cards=cards,
            accounts=accounts,
            force_snapshot=bool(getattr(args, "force_snapshot", False)),
            provenance=_read_provenance_registry(golden_root),
            # 批次级断言要回读 P1 存档（B-1/B-2/B-4）；缺省与
            # ``_read_archive`` 的其他调用处同根。闸门进程内调用时
            # namespace 里没有这个键 ⇒ getattr 取 None，回落默认根。
            p2_root=getattr(args, "p2_root", None),
        )

    if getattr(args, "emit_url_conflicts", ""):
        _uc_path = pathlib.Path(args.emit_url_conflicts)
        try:
            _uc_shown = str(_uc_path.relative_to(pathlib.Path.cwd()))
        except ValueError:
            _uc_shown = str(_uc_path)
        _emit_url_conflicts_markdown(
            path=args.emit_url_conflicts,
            conflicts=conflicts,
            leakage=leak,
            generated_by=f"golden.agreement v{args.version or 0} → {_uc_shown}",
        )

    if args.json_out:
        out = {
            "label_note": label_note,
            # ``n`` / ``agreed`` / ``agreement_ratio`` = **头条**（调参池，C-04）。
            "n": len(headline),
            "agreed": agree,
            "agreement_ratio": ratio,
            "threshold": D10_THRESHOLD,
            "criterion": "equiv_class",  # 口径 C：语义等价类一致（§4.3）
            # 标签宇宙版本（2026-10-26 改口径）：**取自该冻结档的
            # manifest**，不取当前常量——与下一行 ``rubric_version`` 同款
            # 纪律：老档缺字段给空串，**不拿当前值顶替**（顶替等于把新
            # 尺子的编号贴在旧数字旁边）。
            # ⚠️ 改口径前这里用的是常量，于是「v6 的 agreement 报 22 类」
            # 这类事一直在发生而没人看见——只因为当时常量恰好也是旧值。
            "label_schema_version": str(manifest_meta.get("label_schema_version") or ""),
            # 尺子编号（方案 16 C-01）。老冻结档缺字段时给空串，不拿当前值顶替
            # ——顶替等于把新尺子的编号贴在旧数字旁边。
            "rubric_version": ruler_rubric,
            "evaluator_version": evaluator_version(),  # 当前代码的 D-3/D-9 prompt 指纹
            "evaluator_version_at_freeze": ruler_at_freeze,
            "code_branch_provenance": "frozen_row",  # D10 pred 侧来源
            "holdout_runs": holdout_runs,
            "rows_by_split": rows_by_split,
            "site_rows_by_split": site_by_split,
            "d10_denominator": {
                "n": len(headline),
                "split": HEADLINE_SPLIT if has_split else "all",
                "excluded_site_rows": {
                    s: site_by_split[s]
                    for s in SPLITS
                    if s != HEADLINE_SPLIT and site_by_split[s]
                },
            },
            # 旧口径（三档合计）：换分母之前头条就是它。留着做跨版本对齐，
            # 不是为了"两个数取好看的哪个"——两个数都在，谁降谁升一目了然。
            "legacy_denominator": {
                "n": len(site),
                "agreed": legacy_agree,
                "agreement_ratio": legacy_ratio,
                "criterion": "all_splits",
            },
            "report": report,
            # ── 三态口径读数（owner 2026-10-30）────────────────────
            # **机器侧也要看得见**：上岗线绑的判定对象不是「口径 C 头条」，
            # 只在 stdout print 的话，``--json-out`` 的消费方拿到的仍是旧
            # 口径——那才是真正被下游读的东西。
            #
            # 每个 reading 的字段：``n`` / ``agree`` / ``disagree`` /
            # ``undetermined`` / ``denominator`` / ``ratio`` /
            # ``abstention_rate``。⚠️ **``ratio`` 分母为 0 时是 ``null``**
            #（JSON 的 ``null``），**不许写 0.0**——``None ≠ 0``。
            #
            # ⚠️ **载荷里只有调参池**：持有集（D-C5）与回归集（D-C8）是
            # **封存面**，它们的**三态**读数是**新信息**（会顺带把封存面
            # 的量读出来）⇒ 不进载荷。封存面的**条数**在
            # ``site_rows_by_split`` 里（只报条数，既有纪律）。
            "three_state": {
                "criterion": (
                    "三态口径：agree + disagree 进分母；未判定行进弃权率，"
                    "不进分母（None ≠ 0）"
                ),
                "headline": ts_headline,
                "split": HEADLINE_SPLIT if has_split else "all",
                "headline_human": ts_human,
                "headline_automated": ts_automated,
                # 同一批行上的**旧口径**读数——差在记账口径，不是质量。
                "legacy_headline_human": {
                    "n": len(human_headline),
                    "agreed": legacy_human_agree,
                    "ratio": legacy_human_ratio,
                },
            },
            # 上岗线判定：**判定对象 + 结论**一起给机器。
            "on_duty": {
                "threshold": D10_THRESHOLD,
                "ratio": ts_human["ratio"],
                # ``determinable`` = 分母非 0（读得出数）；``passed`` = 读过线。
                # 分母为 0 时 ``passed`` 是 ``null``——**不判过线**。
                "determinable": ts_human["ratio"] is not None,
                "passed": (
                    None
                    if ts_human["ratio"] is None
                    else bool(ts_human["ratio"] >= D10_THRESHOLD)
                ),
                "scope": thresholds.scope("d10_min_agreement"),
                "scope_text": thresholds.scope_text("d10_min_agreement"),
            },
            # plan §三·第一步 contract 7「输出 JSON 含 soft_dims 键」——
            # 不出数字的 dim 不进 dict（N=0 不计入，contract 3）。
            # contract 6「manifest_schema_version 不破」——上层的
            # ``label_schema_version`` 字段不动；soft dim 接口扩在
            # ``soft_dims`` 子字典，跨字段不影响。
            "soft_dims": soft,
            "soft_dim_tolerance": tolerance,
            "soft_dim_criterion": (
                f"|t-p| <= {tolerance} (rubric 软维度 1-5)"
            ),
            # URL 级金标读数（M-30）。两件裁定过的事在这里摆事实：
            # 金标按访问 ⇒ 同一 URL 多头标签是正常事实；切档按行 ⇒ 持有集
            # 有跨档泄漏。**都只是读数，不判缺陷**（定性由人做）。
            "url_gold_conflicts": {
                "summary": csum,
                "leakage": leak,
                "conflicts": conflicts,
            },
        }
        p = pathlib.Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"→ 已写 {p}")
    return 0

# --------------------------------------------------------------------------
# scout 帮手：把 candidates / scout 三件套回溯到 Sample / OutcomeRef
# --------------------------------------------------------------------------
#
# run_from_scout 依赖以下事实：
# candidates.jsonl 里的 code 字典要么直接来自 P1 的 outcome（站点级），
# 要么来自 P2 样本的 Sample.outcome（轨迹级）。前者已经在
# _scan_archives 里做完，后者必须先把 scout row 的 sample_id
# （<task>__<run>__<unit>）还原成 Sample 对象再从 outcome 提炼。
# 这两个 helper 就是为这条「P2 → Sample → OutcomeRef → code」链路服务的，
# 不存第二份映射关系。
def _read_archive(p2_root: pathlib.Path, task_id: str, run_id: str) -> dict[str, Any] | None:
    """读一份 P1 存档（找不到 / 坏了都返回 ``None``，由调用方决定兜底）。"""
    if not task_id or not run_id:
        return None
    p = p2_root / f"{task_id}__{run_id}.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return data if isinstance(data, dict) else None


def _resolve_sample_for_scout_record(
    sample_id: str, p2_root: pathlib.Path
) -> "Sample | None":
    """把 scout 三件套里的 sample_id 还原成 Sample。

    sample_id 形态：per-Run 之后是 ``<task>__<run>``（P2 命名空间）；
    **老数据**是 ``<task>__<run>__<unit>``——两种都认（前两段定位存档）。
    通过 ``<task>__<run>.json`` 找 P1 存档，借 split_archive 切样本列表，
    再按 sample_id 精确匹配。找不到返回 None，由调用方决定走 quarantine
    还是兜底空 code。
    """
    if "__" not in sample_id:
        return None
    parts = sample_id.split("__")
    if len(parts) < 2:
        return None
    archive_name = f"{parts[0]}__{parts[1]}.json"
    archive_path = p2_root / archive_name
    if not archive_path.exists():
        return None
    from trajectory_pipeline.assembler.schema import split_archive  # 延后 import
    try:
        samples = split_archive(archive_path)
    except Exception:
        return None
    for s in samples:
        if s.sample_id == sample_id:
            return s
    return None


def _code_from_sample(sample: "Sample | None") -> dict[str, Any] | None:
    """从 Sample.outcome 提炼 code 字典。

    与 _scan_archives 给出的 code 字典同构（共享下游对 branch 字段的依赖）。
    Sample.outcome 不含 branch_label / evidence / question ——那是 P1 outcome
    的字段，archive_outcome 的 code 已经直接来自 P1，不必经 Sample；这里
    只服务 from-scd 的 P2 路径。
    """
    if sample is None or getattr(sample, "outcome", None) is None:
        return None
    o = sample.outcome
    return {
        "branch": o.branch,
        "source": o.source,
        "fallback_used": o.fallback_used,
        "succeeded": o.succeeded,
        "reached_play_page": o.reached_play_page,
    }


def _resolve_sample_for_candidate(
    c: dict[str, Any], p2_root: pathlib.Path
) -> "Sample | None":
    """把 candidates.jsonl 的任一行还原成 Sample。

    **轨迹级**（方案 23）：一行 = 一条轨迹 ⇒ 按**轨迹 id**（``{task}__{run}``）
    找 P2 样例（P2 样例本身就是一条轨迹）。

    ⚠️ **不按行里的 ``sample_id`` 找**：那栏可能是**旧的 per-unit id**
    （``{task}__{run}__site-2``）——per-Run 之后那种样本**不存在了**，
    按它找永远配不上 ⇒ 每条轨迹行都会落进 ``missing_sample``。
    ⇒ 轨迹 id 从 ``task_id`` + ``run_id`` 拼（两栏都在），拼不出来才退回
    ``golden_id``。

    旧形状（站点级行）仍按 ``source_kind`` 分支走，**存量候选集照样读得懂**。

    与 run_overlay_scout 配套使用。
    """
    if rows_mod.is_trajectory_row(c):
        task_id = str(c.get("task_id") or "")
        rid = str(c.get("run_id") or "")
        tid = rows_mod.trajectory_id(task_id, rid) if (task_id and rid) else ""
        if not tid:
            tid = str(c.get("golden_id") or "")
        return _resolve_sample_for_scout_record(tid, p2_root)
    kind = c.get("source_kind")
    if kind == "p2_sample":
        return _resolve_sample_for_scout_record(
            str(c.get("sample_id") or ""), p2_root
        )
    if kind == "archive_outcome":
        return _resolve_site_sample(c, p2_root)
    return None


def _resolve_site_sample(
    site: Mapping[str, Any], p2_root: pathlib.Path
) -> "Sample | None":
    """把一个**站点级**明细还原成 **SiteView**（按 outcome 下标配对）。

    轨迹级化之后站点明细住在 ``site_outcomes[]`` 里，但**站点级的评分口径
    不变**：站点行挂的分数仍然是**那个站点的**分数（v1–v16 就是这样）。
    ⇒ 这条路要留着，但**切法换了**：per-Run 之后没有 per-unit 样本了，
    ⇒ 切出 :class:`~trajectory_pipeline.assembler.schema.SiteView`
    （动作步与观察按站点的步区间切片，结论用该站点自己的那条）。

    配对判据：**outcome 在 ``outcomes[]`` 里的下标**（两边共有的事实）。
    配不上再退回 url 三层匹配（见 :func:`_match_site_view`）。

    ⚠️ **返回 ``None`` 不猜**：配不上就是「这一条切不出站点视图」，
    由调用方记 ``missing_sample``。
    """
    task_id = str(site.get("task_id") or "")
    rid = str(site.get("run_id") or "")
    if not task_id or not rid:
        return None
    archive_path = p2_root / f"{task_id}__{rid}.json"
    if not archive_path.exists():
        return None
    from trajectory_pipeline.assembler.schema import split_archive
    try:
        samples = split_archive(archive_path)
    except Exception:
        return None
    for s in samples:
        view = _match_site_view(s, site)
        if view is not None:
            return view
    return None


def _match_site_view(sample: "Sample", site: Mapping[str, Any]) -> "SiteView | None":
    """在一条轨迹里找出**这个站点**对应的站点视图。

    三层判据，依次放宽：

    1. **outcome 下标相等**（首选）——候选行与访问点**共有**的事实；
    2. 视图自己的结论 ``outcome.url`` 等于站点的 ``url``；
    3. 视图的候选 / 落地地址等于站点的 ``url``。

    第 3 层是**兜底**（候选阶段记账没有访问点）——它按 url 配，
    两个站点跳到同一地址时会撞 ⇒ 所以**取末个**（与「同 url 末条」一致）。

    ⚠️ **找不到就返回 ``None``**：不猜。
    """
    views = sample.site_views()
    want_idx = site.get("outcome_index")
    if want_idx is not None:
        for v in views:
            if v.outcome_index == want_idx:
                return v
    url = str(site.get("url") or "")
    if not url:
        return None
    hit = None
    for v in views:
        if v.outcome is not None and v.outcome.url == url:
            hit = v
    if hit is not None:
        return hit
    for v in views:
        if url in (v.url, v.landed_url):
            hit = v
    return hit


def _sorted_score_dist(counter: "collections.Counter") -> dict[Any, int]:
    """评分分布的落定序：条数降序，``None``（弃权）排在最后。

    顺序写死是为了**每次跑出来的读数能直接 diff**——分布对不上时，
    顺序不固定就分不清是真变了还是只是打印顺序变了。
    """
    return {
        k: counter[k]
        for k in sorted(counter, key=lambda x: (x is None, -counter[x]))
    }


def _report_overlay(
    rows: Sequence[Mapping[str, Any]],
    before_by_kind: Mapping[str, int],
    counters: Mapping[str, int],
) -> None:
    """回填报表：保留原 code.branch 分布 + 评分分布，便于审计。
    """
    print(f"回填前候选来源 {dict(before_by_kind)}；总计 {len(rows)} 条")
    print(
        f"  scored={counters['scored']} missing={counters['missing']} "
        f"skipped={counters['skipped']}"
    )
    branch_counts: collections.Counter = collections.Counter()
    score_dists: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    for c in rows:
        if rows_mod.is_trajectory_row(c):
            # 轨迹级行：分支与分数都是**站点级**的 ⇒ 统计站点明细，
            # 不统计轨迹顶层（顶层的软维度恒为空，分支是轨迹级结论——
            # 混在一起统计会把两件不同的量加成一张表）。
            for site in c.get("site_outcomes") or ():
                if site.get("source_kind") == "negative_pool":
                    continue
                branch = (site.get("code") or {}).get("branch")
                branch_counts[branch] += 1
                for dim, score in (site.get("dimension_scores") or {}).items():
                    score_dists[dim][score] += 1
            continue
        if c.get("source_kind") == "negative_pool":
            continue
        branch = (c.get("code") or {}).get("branch")
        branch_counts[branch] += 1
        for dim, score in (c.get("dimension_scores") or {}).items():
            score_dists[dim][score] += 1
    print("分支分布（overlay 不重写 code.branch，仅回填评分）：")
    print("  —— 站点级（轨迹行的 site_outcomes[] 摊平 + 旧形状站点行）")
    for branch, n in sorted(
                branch_counts.items(), key=lambda kv: (-kv[1], str(kv[0]))
            ):
        print(f"  {str(branch):26s} {n:3d}")
    print("评分分布（仅已 scored 的样本；None = 该维评分器弃权，不计入分母）：")
    for dim in OVERLAY_DIMS:
        if dim in score_dists:
            print(f"  {dim}: {_sorted_score_dist(score_dists[dim])}")


# --------------------------------------------------------------------------
# overlay：把 rubric 四维评分回填到现有 candidates.jsonl
# --------------------------------------------------------------------------
#
# 为什么单独开 subcommand 而不是塞进 from-scd：
#   from-scd 是「从 scout 三件套 → 全量重生成 candidates」，会丢人工标注
#   与历史 freeze 链路；overlay 只挂评分不动 code.branch，保留现有 D10
#   校准过的分支结论。两条命令职责分离：
#     from-scd    → 候选重生成（清老/P2 重切 / scout 改判时用）
#     overlay-scout → 评分回填（保留 code，仅补 dimension_scores）
def _overlay_scores(
    scores: Sequence[Mapping[str, Any]],
) -> dict[str, int | None]:
    """把评分器的 verdict 列表压成 ``{dim: 分数}``。

    弃权维度写 ``null``，**不删键**。
    删键时「评分器判不可判定」与「压根没测」在快照里**长得一模一样**
    （都是条目消失）——M-29 审计的正是这个：弃权行无声消失，读数对不上
    也看不出异常。键齐全 = 有样本；值为 ``None`` = 该维不可判定
    （下游 ``dim_agreement`` 遇 None 不计入分母，与「0 分」不是一回事）。
    """
    dim_scores: dict[str, int | None] = {dim: None for dim in OVERLAY_DIMS}
    for s in scores:
        dim = s.get("dimension")
        if dim not in dim_scores:
            continue
        raw = s.get("score")
        dim_scores[dim] = int(raw) if raw is not None else None
    return dim_scores


def _overlay_trajectory_row(
    row: dict[str, Any],
    p2_root: pathlib.Path,
    counters: collections.Counter,
    *,
    score_one: Any,
) -> dict[str, Any]:
    """给一条**轨迹级**候选行回填**站点级**评分。

    逐条站点明细切出站点视图（动作步与观察按该站点的步区间切片，
    结论用该站点自己的那条）⇒ 打出来的分**是这个站点的分**，
    与 v1–v16 的 per-unit 打分口径逐字一致。

    分数挂在**明细条目**上（``site_outcomes[i].dimension_scores``），
    轨迹行顶层写 ``None``：

    - 顶层写空 dict ⇒ 读的人以为「这条轨迹打过分，得分是空」；
    - 顶层聚合各站点的分 ⇒ **禁止投票/集成**：实测 28/50 条轨迹的站点
      标签互相冲突，聚成一个数就是**把分歧平均掉**——而分歧正是要暴露
      给人的东西。

    ⚠️ **孤儿明细（候选阶段的记账）没有现场**：它压根没被访问过 ⇒
    ``status='negative_pool_no_sample'`` 之外的另一种缺件，记
    ``missing_site_sample``——**它不是「这个站点失败了」，是「没访问过」**。
    """
    sample = _resolve_sample_for_candidate(row, p2_root)
    sites: list[dict[str, Any]] = []
    for site in row.get("site_outcomes") or ():
        s = dict(site)
        view = _match_site_view(sample, site) if sample is not None else None
        if view is None:
            s["dimension_scores"] = {}
            s["scores_detail"] = []
            s["status"] = "missing_site_sample"
            s["scorer_version"] = None
            counters["missing"] += 1
            sites.append(s)
            continue
        scores = score_one(view)
        s["dimension_scores"] = _overlay_scores(scores)
        s["scores_detail"] = list(scores)
        s["status"] = "scored"
        # C-11：分数是**哪版评分器**打的，逐条记（见 :func:`_overlay_scores`）。
        s["scorer_version"] = scorer_fingerprint()
        counters["scored"] += 1
        sites.append(s)
    row["site_outcomes"] = sites
    # 轨迹行顶层：软维度是**站点级**的测量，轨迹级没有这一项。
    row["dimension_scores"] = None
    row["scores_detail"] = []
    row["status"] = "scored" if any(s.get("status") == "scored" for s in sites) else "missing_sample"
    row["scorer_version"] = None
    return row


def run_overlay_scout(args: BuildOptions) -> int:
    """把 d2 / d4 / d5 / d6 评分回填进 candidates.jsonl。

    写回策略（方案 23 · per-Run）
    ----------------------------
    **分数是站点级的**——D-2/D-4/D-5/D-6 核的对象是「一次访问」，
    不是「一条轨迹」。所以：

      - **轨迹级行**：逐条**站点明细**切出站点视图
        （:class:`~trajectory_pipeline.assembler.schema.SiteView`）打分，
        分数挂在**该明细条目**上（``site_outcomes[i].dimension_scores``）。
        轨迹行**顶层不挂**软维度分数——那需要把各站点的分聚成一个数，
        而实测 **28/50 条轨迹的站点标签互相冲突**（那是**要暴露给人看**
        的分歧，不是要平均掉的噪声）。
      - **旧形状的站点级行**（存量候选集）：照旧按 url 切站点视图打分。
      - **negative_pool**：只有 outcome 行，没有可访问的现场 ⇒
        ``status='negative_pool_no_sample'``，不阻塞流程。

    写回使用 force=True（合规回填操作，不是覆盖新数据）；保留所有
    现有 code.branch、golden、retest 字段值不变。

    ⚠️ **D-2 自 rubric v1.4 起需要 LLM**（代码筛 + LLM 判语义）。本命令按
    ``TRAJECTORY_LLM_*`` 自动建客户端（与 ``evaluation.service`` / scout 同一条
    接线，见 :func:`evaluation.judge_backend.judge_client_from_env`）：
    配了半份 ⇒ 抛 :class:`GoldenError`；一个键都没配 ⇒ stderr
    说明后继续，D-2 全部 ``undetermined``；``--no-llm`` 显式关闭。
    """
    from trajectory_pipeline.evaluation.judge_backend import judge_client_from_env
    from trajectory_pipeline.evaluation.scout.io import _score_one  # type: ignore
    from trajectory_pipeline.llm.client import LLMUnavailable, dump_for_debug

    # ── 裁判后端（本轮一个客户端，贯穿所有站点）─────────────────
    llm_client = None
    if not getattr(args, "no_llm", False):
        try:
            llm_client = judge_client_from_env()
        except LLMUnavailable as exc:
            # 配了键但缺件/非法 = 配置错误。**抛**，不静默
            # 降级成「没配」——那会让半份配置看起来像一次正常的空跑。
            raise GoldenError(f"LLM 配置错误：{exc}") from None
        if llm_client is None:
            print("⚠ 未配置 TRAJECTORY_LLM_*：D-2（rubric v1.4「代码筛 + "
                  "LLM 判语义」）缺少裁判后端，本轮 D-2 全部落 "
                  "undetermined（不中断，其余维度照跑）。"
                  "离线回填可加 --no-llm 明确关闭。", file=sys.stderr)
    else:
        print("⚠ --no-llm：D-2 全部落 undetermined（显式关闭，不中断）。",
              file=sys.stderr)
    if llm_client is not None:
        # 只报 model / base_url / timeout——**永不含 key**（红线）。
        print(f"LLM 裁判后端：{dump_for_debug(llm_client.cfg)}", file=sys.stderr)

    def _score_unit(unit: Any) -> list[dict[str, Any]]:
        """把客户端绑进评分入口，``_overlay_trajectory_row`` 只收单参 callable。

        没有客户端时按原样单参调用——测试桩（``lambda sample: ...``）与
        ``_score_one`` 的默认值都吃这一形态。
        """
        if llm_client is not None:
            return _score_one(unit, llm_client=llm_client)
        return _score_one(unit)

    golden_root = pathlib.Path(args.golden_root)
    p2_root = (
        pathlib.Path(args.p2_root) if getattr(args, "p2_root", None)
        else PIPELINE_ROOT
    )
    src = golden_root / CANDIDATES_FILE
    if not src.exists():
        raise GoldenError(f"{src} 不存在；先跑 candidates / from-scd 生成候选")
    rows = _load_jsonl(src)
    if not rows:
        raise GoldenError(f"{src} 为空；驳回；先跑 candidates / from-scd")
    before_by_kind: collections.Counter = collections.Counter(
        c.get("source_kind") for c in rows
    )
    out_rows: list[dict[str, Any]] = []
    counters: collections.Counter = collections.Counter(
        scored=0, missing=0, skipped=0
    )
    for c in rows:
        row = dict(c)  # 浅拷：保留原 code / golden / retest
        if rows_mod.is_trajectory_row(row):
            out_rows.append(
                _overlay_trajectory_row(
                    row, p2_root, counters, score_one=_score_unit
                )
            )
            continue
        sample = _resolve_sample_for_candidate(row, p2_root)
        if sample is None:
            # 显式写空，**不用 setdefault**：上一轮留下的旧分数若留在行里，
            # 「这行现在没样本」这件事就看不见了（与 S1 要修的是同一类病）。
            if row.get("source_kind") == "negative_pool":
                row["dimension_scores"] = {}
                row["scores_detail"] = []
                row["status"] = "negative_pool_no_sample"
                counters["skipped"] += 1
            else:
                row["dimension_scores"] = {}
                row["scores_detail"] = []
                row["status"] = "missing_sample"
                counters["missing"] += 1
            # 没有分数 ⇒ 没有「哪版评分器打的」可言。**显式写空**，
            # 别让上一轮留下的 ``scorer_version`` 留在行里——那会把
            # 「这行现在没分数」伪装成「这行有分数且版本是 X」。
            row["scorer_version"] = None
            out_rows.append(row)
            continue
        scores = _score_unit(sample)
        row["dimension_scores"] = _overlay_scores(scores)
        row["scores_detail"] = list(scores)
        row["status"] = "scored"
        # C-11：这批分数是**哪版评分器**打的，写进行里。少了这一栏，
        # 「旧 prompt 还是新 prompt 判的」在分歧卡上就答不出来——
        # 而答不出来这件事本身会藏在「看起来一样」的分数里。
        row["scorer_version"] = scorer_fingerprint()
        counters["scored"] += 1
        out_rows.append(row)
    if args.dry_run:
        _report_overlay(out_rows, before_by_kind, counters)
        return 0
    _dump_jsonl(src, out_rows, force=True)
    _report_overlay(out_rows, before_by_kind, counters)
    print(
        f"→ 已回填 {src}（{len(out_rows)} 条：scored={counters['scored']} "
        f"missing={counters['missing']} skipped={counters['skipped']}）"
    )
    return 0

def _site_index_of_scout_record(record: Mapping[str, Any]) -> int | None:
    """scout 记录指向哪个访问点（1 起）。认不出返回 ``None``。

    三条来源，按可靠性排序：

    1. 新 scout 产物直接写 ``site_index``（:func:`run_scout` 逐站点打分时落）；
    2. 旧 per-unit 产物把访问序号写在 ``sample_id`` 尾巴上
       （``<task>__<run>__site-N``）——这是**命名约定**，不是猜；
    3. 都没有 ⇒ ``None``，由调用方按 URL 兜底；再兜不上就 fail-closed。
    """
    raw = record.get("site_index")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    sample_id = str(record.get("sample_id") or "")
    m = re.search(r"__site-(\d+)$", sample_id)
    if m:
        return int(m.group(1))
    return None


def _scout_scores_of(record: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """scout 记录 ⇒ ``(维度→分数, 逐维明细)``。

    ⚠️ **``None`` 原样保留**（H-2 事实 1）：``None`` 是「这一维没判出来」，
    写成 0 就是判了零分——负样本池会因此凭空多出一条，且报告上看不出。
    """
    detail: list[dict[str, Any]] = []
    dims: dict[str, Any] = {}
    for s in record.get("scores") or ():
        dim = str(s.get("dimension") or "")
        if dim not in ("d2", "d4", "d5", "d6"):
            continue
        detail.append(dict(s))
        dims[dim] = s.get("score")       # None 不转 0
    return dims, detail


def run_from_scout(args: BuildOptions) -> int:
    scout_dir = pathlib.Path(args.scout_dir)
    if not scout_dir.is_dir():
        raise GoldenError(f"{scout_dir} 不是目录;先跑 scout")
    p2_root = (
        pathlib.Path(args.p2_root) if getattr(args, "p2_root", None)
        else PIPELINE_ROOT
    )
    pos_path = scout_dir / "positive_candidates.jsonl"
    neg_path = scout_dir / "negative_candidates.jsonl"
    if not pos_path.exists() and not neg_path.exists():
        raise GoldenError(f"{scout_dir} 下没有 positive/negative_candidates.jsonl;先 scout 跑出三件套")
    pos_rows = _load_jsonl(pos_path) if pos_path.exists() else []
    neg_rows = _load_jsonl(neg_path) if neg_path.exists() else []

    # ⚠️ **按 ``(task_id, run_id)`` 分组**（H-2 事实 2）：per-unit 时代的
    # scout 目录一条 run 有多条记录（r51：122 条 / 51 runs / 单 run 最多 16 条），
    # 逐条 append 会写出多行**同一个** ``golden_id`` ⇒ 冻结时按 id 建索引
    # 后出现的赢，前面的静默消失（或跨档重复计数）。
    groups: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
    for src_kind, rows in (("positive_scored", pos_rows), ("negative_scored", neg_rows)):
        for r in rows:
            sample_id = str(r.get("sample_id") or "")
            parts = sample_id.split("__")
            task_id = str(r.get("task_id") or (parts[0] if parts else ""))
            run_id = str(r.get("run_id") or (parts[1] if len(parts) >= 2 else ""))
            if not task_id or not run_id:
                raise GoldenError(
                    f"scout 记录 {sample_id!r} 取不出 (task_id, run_id)；"
                    "没有这两个键就没法归到一条轨迹，**不猜**"
                )
            groups.setdefault(
                rows_mod.trajectory_id(task_id, run_id), []
            ).append((src_kind, r))

    candidates: list[dict[str, Any]] = []
    for tid in sorted(groups):
        members = groups[tid]
        task_id = str(members[0][1].get("task_id") or tid.split("__")[0])
        run_id = str(members[0][1].get("run_id") or tid.split("__")[1])
        sample_id = str(members[0][1].get("sample_id") or tid)
        sample_obj = _resolve_sample_for_scout_record(sample_id, p2_root)
        code = _code_from_sample(sample_obj) if sample_obj else None
        if code is None:
            # 没有 P1 存档就老老实实写空 —— D-10 会把这批的 code.branch
            # 兜成 SUCCESS_LABEL，与 fallback 一致；不静默填错分支。
            code = {"branch": None}
        archive = _read_archive(p2_root, task_id, run_id)
        surface = access_surface.surface_of_driver(
            (archive or {}).get("driver")
        )
        entries = _site_entries(
            archive or {},
            task_id=task_id,
            run_id=run_id,
            surface=surface,
        )
        by_visit = {
            int(e["visit_index"]): e
            for e in entries if int(e.get("visit_index") or 0) > 0
        }
        by_url = {str(e.get("url") or ""): e for e in entries if e.get("url")}
        attached: dict[str, Mapping[str, Any]] = {}
        for _src_kind, r in members:
            site_index = _site_index_of_scout_record(r)
            url = str(r.get("url") or "")
            entry = by_visit.get(site_index) if site_index is not None else None
            if entry is None and url:
                entry = by_url.get(url)
            if entry is None:
                raise GoldenError(
                    f"scout 记录（sample_id={r.get('sample_id')!r}，"
                    f"site_index={site_index!r}，url={url!r}）对不上 "
                    f"{tid} 的任何站点——分数挂不到站点上。"
                    "**不平摊、不丢**：重新跑 scout（会写 site_index/url）"
                )
            gid = str(entry.get("golden_id") or "")
            if gid in attached:
                raise GoldenError(
                    f"{tid} 里两条 scout 记录指向同一个站点 {gid}；"
                    "同一站点只能有一个评分单元"
                )
            dims, detail = _scout_scores_of(r)
            entry["dimension_scores"] = dims
            entry["scores_detail"] = detail
            entry["status"] = str(r.get("status") or "") or None
            entry["scorer_version"] = r.get("scorer_version")
            attached[gid] = entry

        row = _trajectory_row(
            task_id=task_id,
            run_id=run_id,
            surface=surface,
            persona=None,
            site_outcomes=entries,
            archive=archive,
        )
        # ⚠️ **pred 侧以 P2 样例的结论为准**（scout 打分的就是它），
        # 而不是存档末条结论——裁定 ② 的「最后一个结论」是**任务级标签**
        # 的口径，scout 这一路量的是**样例级**结论。两者不同不是矛盾，
        # 是两个量；把它们混成一个键，读数就说不清在量什么了。
        row["code"] = code
        kinds = {k for k, _ in members}
        # 一条 run 的站点可以一半正例一半负例（A 站成功、B 站失败）——
        # 混合时必须如实写「这不是单一来源」，不能挑一个桶名盖住另一半。
        row["source_kind"] = (
            next(iter(kinds)) if len(kinds) == 1 else "scout_scored"
        )
        row["sample_id"] = sample_id
        row["source_archive"] = str(
            (sample_obj.source_archive if sample_obj is not None else "")
            or (archive and _archive_name(archive)) or ""
        )
        # 轨迹级不写分数：分数是**站点级**的，挂在 site_outcomes[] 上。
        # 顶层写一份会被 `_labeled_rows` 判成归属不明的分数并退 2。
        row["dimension_scores"] = None
        row["scores_detail"] = []
        row["status"] = (
            "scored"
            if any(e.get("status") == "scored" for e in entries)
            else None
        )
        row["scorer_version"] = None
        tags: list[str] = []
        for _src_kind, r in members:
            for tag in r.get("tags") or ():
                if str(tag) not in tags:
                    tags.append(str(tag))
        row["tags"] = tags
        merged: dict[str, Any] = {}
        for _src_kind, r in members:
            for key, val in (r.get("evidence_supplement") or {}).items():
                if key not in merged or not merged[key]:
                    merged[key] = val
        row["evidence_supplement"] = merged
        candidates.append(row)

    # 主键门禁：一条轨迹一行，id 不许撞（分组已保证；这里把不变量钉住）。
    ids = [str(c.get("golden_id") or "") for c in candidates]
    if len(ids) != len(set(ids)):
        dup = sorted({gid for gid in ids if ids.count(gid) > 1})
        raise GoldenError(f"from-scout 产出了重复的轨迹级 golden_id：{dup}")

    if not candidates:
        print("WARNING: scout 三件套均为空,候选为 0 条", file=sys.stderr)
    dst = pathlib.Path(args.golden_root) / CANDIDATES_FILE
    if args.dry_run:
        _report_candidates(candidates)
        return 0

    # ⚠️ **孤儿门禁**（H-2 事实 3）：重写 candidates.jsonl 前先确认现有
    # 人核标注仍能挂上——挂不上就**不写**，绝不让人核数据悄悄掉线。
    ann_path = pathlib.Path(args.golden_root) / ANNOTATIONS_FILE
    if ann_path.exists():
        alias = _load_alias_map(pathlib.Path(args.golden_root))
        new_ids: set[str] = set()
        for c in candidates:
            new_ids.add(str(c.get("golden_id") or ""))
            new_ids |= rows_mod.site_ids_of(c)
        ann_ids = {str(r.get("golden_id") or "") for r in _load_jsonl(ann_path)}
        orphan = sorted(
            gid for gid in ann_ids
            if gid not in new_ids and _resolve_gid(gid, alias) not in new_ids
        )
        if orphan:
            raise GoldenError(
                f"from-scout 重写候选集会让 {len(orphan)} 条人核标注挂不上"
                f"（**不写**）：{' / '.join(orphan[:10])}"
                + (" …" if len(orphan) > 10 else "")
            )

    _dump_jsonl(dst, candidates, force=args.force)
    print(
        f"-> 已写 {dst}（{len(candidates)} 条轨迹级候选 / "
        f"{len(pos_rows) + len(neg_rows)} 条 scout 记录，"
        f"pos={len(pos_rows)} neg={len(neg_rows)}）"
    )
    _report_candidates(candidates)
    return 0


def _archive_name(archive: Mapping[str, Any]) -> str:
    """存档自己的文件名（存盘时记的 ``source_archive`` 用）。"""
    for key in ("archive_name", "source_archive", "file"):
        v = archive.get(key)
        if isinstance(v, str) and v:
            return v
    return ""
