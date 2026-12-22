"""P1 字段级契约——**文档与代码必须同步**，不同步就红。

为什么需要这条
--------------

2026-10-09 那轮的教训：``run_config`` / ``elements_total`` / ``links_total`` /
``site_url`` / ``play_page_url`` 五个字段落地时，全部门禁是绿的
（``TestDegradedMarkersMatchSplit`` 只盯**缺件标记**，而新增字段
压根不产生缺件标记），而 ``docs/01-架构总览.md`` 还是空的。

**没有测试盯着的文档就是没有**——它给出的「已覆盖」的假象比没有文档更坏：
读的人会以为契约已被核对过。

所以这里做三件事：
1. **字段集** 与 ``RunRecord.to_json()`` / ``_obs_json()`` /
   ``SiteOutcome.to_json()`` 的实际返回键**逐个相等**（不多不少）。
2. **文档里提到的每个字段名都真存在**——防「文档写了但代码没有」。
3. **真实存档逐份核对**（有则跑，无则跳过并点名缺什么）。

多一条口径：字段名出现次数 > 1 的必须能被 grep 定位，
所以这里也用 AST 读源码而不是 import 出来的 dict——
**import 会把契约测试绑死在当前实现上**，而这里要守的恰恰是
「实现改了文档没改」。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from trajectory_pipeline.assembler import observation_view, schema
from trajectory_pipeline.executor import branches, orchestrator

REPO = Path(__file__).resolve().parents[3]
ORCH_SRC = REPO / "trajectory_pipeline" / "executor" / "orchestrator.py"
BRANCH_SRC = REPO / "trajectory_pipeline" / "executor" / "branches.py"
DOC = REPO / "trajectory_pipeline" / "docs" / "01-架构总览.md"


def _keys_of(path: Path, func_name: str) -> set[str]:
    """取某个 ``to_json`` 里 ``return {…}`` 的键集。**AST 读，不执行**。

    执行 ``to_json()`` 要构造全套值对象，而这里要守的恰恰是
    「实现改了而文档没改」——import 出来的 dict 是**当前实现**，
    构造它需要的东西比这份契约测试该有的依赖多得多。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            for stmt in ast.walk(node):
                if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Dict):
                    out: set[str] = set()
                    for k in stmt.value.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            out.add(k.value)
                    if out:
                        return out
    raise AssertionError(f"{path.name} 里读不到 {func_name} 的返回字典")


# ── 字段集：以实现为准 ────────────────────────────────────────────


class Test字段集一致:
    def test_顶层字段与文档一致(self):
        """顶层键集合。**不多不少**——多一个没写进文档的字段，
        读的人就会漏看它；少一个则说明文档写了不存在的东西。"""
        actual = _keys_of(ORCH_SRC, "to_json")
        expected = {
            "schema_version",
            "task_id", "title", "query", "query_origin", "user_prompt", "search_url",
            "perceptor", "candidate_source", "result_titles", "search_blocked",
            # 2026-10-16 方案 12 阶段 G：Gatekeeper 事件账本（D-A3 最小
            # 账本）。与 search_blocked 并存不替代——后者是冻结口径的
            # 运行级字段，这里是统一事件账本（A2 起 agent 每步拦截都记）。
            "gatekeeper_events",
            # 2026-11-11 H-31：判分可信度。false = LLM 熔断导致
            # 判断点全程 fail-closed ⇒ 分支不是站点性质 ⇒ 不进池、
            # 不进训练集。**缺键 ≠ false**（老存档没有，不回填）。
            "judgement_trustworthy",
            "candidate_filter", "run_config", "provenance", "elapsed_ms",
            "warnings", "search_observation", "steps", "candidates",
            "visits", "ledger", "outcomes",
            # INC46：搜索单元的终局反思（与 steps 平级，不进 outcomes——
            # 那是采集事实层）。站点单元的那份在 visits[] 里。
            "reflection",
            # 2026-10-16 路径 B/C：发现路径（批次归因轴）与中间页单元
            # （聚合站页 / 文章页，独立决策单元）。
            "discovery_path", "intermediates",
            # 2026-10-17 方案 13 §6.1（A2a）：执行器模式。**A/B 两批
            # 存档在磁盘上唯一能区分这两者的字段**——两批的 steps
            # 同形（六值动作空间）、visits 同形，没了它只能靠文件名猜。
            "executor_mode",
            # 2026-10-20 方案 15 §7 R1：执行层（驱动实现）。与
            # executor_mode 正交的第二个归因轴，还是**工具面**的唯一
            # 来源——目标编码（{tag,label} vs {role,name}）由它决定。
            "driver",
            # 2026-10-22 P6：执行层指纹读数（os/screen/window/humanize/
            # geoip/…）。**launch 时测的，事后补不回来**——所以必须
            # 跟 driver 一起进存档。空 dict = 没记（obscura 是远端 MCP，
            # 看不见），与「记了但是空」在下游是两回事。
            "fingerprint",
            # 2026-10-17 方案 13 §3.6（A2a-4）：LLM 调用账本（agent
            # 循环每次问模型一行）。与 gatekeeper_events 同款可选字段
            # 纪律；scripted 批恒空 list 照落。
            "llm_calls",
            # 2026-10-19 增量六十一:run_id / batch_id 下沉到 RunRecord
            # 字段(默认空串),writer 边界「空串视为缺」自动补齐——
            # 见 :class:`~.executor.archive.P1Archive.write` 的注入逻辑。
            # 之前是 dict 注入不在 to_json 里,现在 to_json 落两键,
            # test_真实存档字段与契约一致 的 _NEW_OPTIONAL 不再含它们。
            "run_id", "batch_id",
            # agent 执行前生成的 system prompt 全文（含运行环境块）。
            # 轨迹组装逐字回放此串；空串 = scripted / 历史存档，回落旧常量。
            "system_prompt",
        }
        assert actual == expected, (
            f"顶层字段漂移：多 {actual - expected} / 少 {expected - actual}。"
            f"改动请同步 docs/01-架构总览.md"
        )

    def test_观察字段与文档一致(self):
        actual = _keys_of(ORCH_SRC, "_obs_json")
        expected = {
            "url", "page_title", "body_text", "body_len", "body_source",
            "truncated", "raw_len", "stripped_ratio", "degraded",
            "video_tag_count", "iframe_count", "elements_total",
            "links_total", "interactive_elements", "links",
            # 2026-10-21 增量七十：跨面可比的元素账目（设计方案 04 §4.9.6）。
            # **新增的一列，不改 elements_total**。值恒为 dict 或 None
            # （None = 这一批没开 --element-basis，与「页面上没有元素」不同义）。
            "element_basis",
            # 2026-10-21：共享口径**没测到的原因**。⚠️ **与 degraded 分开**——
            # degraded 是内容块的降级通道（下游只判它非空），把测量失败
            # 混进去，一把坏尺子就能作废整批数据。
            "element_basis_error",
            # 2026-11-02 方案 23 R4-1：读标记。空串 = 整页观察（执行器
            # 推的回执）；`snapshot`/`interactive`/`links` = 模型主动读的
            # 那一块。**其余字段为空/0 表示「这次没读」，不是「页面上没有」**
            # ——这两种「没有」必须分开读，所以标记得跟着观察一起落盘。
            "read",
        }
        assert actual == expected, (
            f"观察字段漂移：多 {actual - expected} / 少 {expected - actual}"
        )

    def test_Outcome字段与文档一致(self):
        actual = _keys_of(BRANCH_SRC, "to_json")
        expected = {
            "url", "site_url", "play_page_url", "branch", "branch_label",
            "evidence", "question", "source", "fallback_used",
            # 2026-10-12 增量二十：LLM 单独回传的"页面原文短语"列表。
            # 落 P1 是关键——见 ``questions.py::Q.IS_REACHABLE.prompt``
            # 的 page_quotes 必填说明，以及增量二十。
            "page_quotes",
            "reached_play_page", "is_negative_sample",
            # 2026-11-23 出口诊断四列：unresolved 没有 Decision，光凭
            # question 为空分不出「没找到控件 / 没换页 / 预算耗尽」。
            # exit_question 是**没走到的判断点**，只作诊断，不参与
            # D-5 的题-分支配对（配对仍只认 question）。
            "exit_stage", "exit_signal", "exit_question", "downgraded_from",
            # 2026-11-25 P1-1：模型的终局自报**原文**。此前 ``reached``
            # 形态把它整段丢掉，P1 上只剩一个布尔值 ⇒ P2 的终局验收只好
            # 读代码合成的收尾文本，而那份文本对成功样本恒过。
            # ``None`` = 没有这份自报（scripted / 历史存档）。
            "report",
        }
        assert actual == expected, (
            f"outcome 字段漂移：多 {actual - expected} / 少 {expected - actual}"
        )

    def test_Visit字段与文档一致(self):
        """``visits[]`` 的元素是 orchestrator 里就地构造的字面量，
        不是独立的 ``to_json``——所以按源码里那个 dict 的键来核。"""
        actual = set(_keys_of(ORCH_SRC, "to_json"))
        # visits 的键嵌在 to_json 的返回值里，取它的子 dict
        tree = ast.parse(ORCH_SRC.read_text(encoding="utf-8"))
        visit_keys: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                keys = {k.value for k in node.keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                if {"url", "landed_url", "success", "site_obs"} <= keys:
                    visit_keys = keys
                    break
        assert visit_keys, "读不到 visits[] 的字典字面量"
        expected = {"url", "landed_url", "success", "notes", "steps",
                    "site_obs", "player_obs",
                    # INC46：站点单元的终局反思，与 steps 平级
                    "reflection",
                    # 2026-10-16 路径 B/C：站内搜索结果。None = 没走
                    # 站内搜索（direct / 深层候选），与「走了但
                    # fail-closed」不同物。
                    "search"}
        assert visit_keys == expected, (
            f"visit 字段漂移：多 {visit_keys - expected} / 少 {expected - visit_keys}"
        )


# ── 文档提到的东西必须真存在 ──────────────────────────────────────


class Test文档不是摆设:
    """文档里**提到**的每个字段名都必须在源码里真的出现。

    方向与上一组相反：那一组抓「代码有文档没有」，这一组抓
    「文档写了代码没有」——**文档债的两种形态都要能被发现**。
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def doc_text():
        assert DOC.exists(), f"{DOC} 不存在——P1 契约文档是本模块存在的理由"
        return DOC.read_text(encoding="utf-8").split("### P1 采集存档\n", 1)[1].split("\n### ", 1)[0].split("\n## ", 1)[0]

    @staticmethod
    @pytest.fixture(scope="class")
    def code_text():
        return (ORCH_SRC.read_text(encoding="utf-8")
                + BRANCH_SRC.read_text(encoding="utf-8")
                + (REPO / "trajectory_pipeline" / "executor" / "archive.py")
                .read_text(encoding="utf-8"))

    def test_文档非空且不是占位(self, doc_text):
        assert len(doc_text) > 2000, "契约文档短得不像话——多半是占位"
        assert "待写" not in doc_text.replace("P2 契约 / P3 契约 —— 待写", ""), \
            "P1 契约里还留着「待写」占位"

    #: 文档正文里点名的顶层与嵌套字段。逐个在源码里核。
    NAMED = (
        "task_id", "title", "query", "query_origin", "user_prompt", "search_url",
        "perceptor", "candidate_source", "result_titles", "search_blocked",
        "candidate_filter", "run_config", "provenance", "elapsed_ms",
        "warnings", "search_observation", "steps", "candidates", "visits",
        "ledger", "outcomes", "executor_mode", "llm_calls",
        "url", "page_title", "body_text", "body_len", "body_source",
        "truncated", "raw_len", "stripped_ratio", "degraded",
        "video_tag_count", "iframe_count", "elements_total", "links_total",
        "interactive_elements", "links", "read",
        "landed_url", "success", "notes", "site_obs", "player_obs",
        "site_url", "play_page_url", "branch", "branch_label", "evidence",
        "question", "source", "fallback_used", "reached_play_page",
        "is_negative_sample",
        "exit_stage", "exit_signal", "exit_question", "downgraded_from",
    )

    @pytest.mark.parametrize("name", NAMED, ids=lambda n: n)
    def test_文档点名的字段在源码里存在(self, name, doc_text, code_text):
        assert f"`{name}`" in doc_text, f"字段 {name} 不在文档里"
        assert f'"{name}"' in code_text, (
            f"文档写了 {name}，但源码里找不到它——文档已过期")

    def test_九条分支都在文档里点名(self, doc_text):
        """漏一条分支比字段漂移更贵：它会让人以为「那几支没出现
        是因为它们不存在」。"""
        for name in branches.NON_SAMPLE_BRANCHES:
            assert f"`{name}`" in doc_text, f"非样本分支 {name} 没写进契约"

    def test_门禁三档码都在文档里(self, doc_text):
        """P1 契约要告诉读的人「缺什么字段判什么档」，
        而 DEGRADED 码是与 assembler 的 ``degraded_from`` 共享的
        ——漏写一个，两张表就分叉了。"""
        from trajectory_pipeline.executor.integrity import degraded_marker_map
        for code, marker in degraded_marker_map().items():
            assert f"`{marker}`" in doc_text, (
                f"降级标记 {marker}（门禁码 {code}）没写进契约")

    def test_批次边界警告在文档里(self, doc_text):
        """``player_unverified`` 不回填历史，跨批次不可比——
        这条忘了写，半年后就会有人把 ``unresolved`` 骤降读成质量变好。"""
        assert "player_unverified" in doc_text
        assert "不回填" in doc_text

    def test_动作枚举文档覆盖代码TOOLS(self, doc_text):
        """A2a-0（INC49）收口的守卫：P1 ``action.tool`` 行必须覆盖
        ``executor/actions.py`` ``TOOLS`` 的**全部**原语。

        漂移史：契约文字停在 direct 路径旧三值（goto/click/new_tab），
        而代码六值——``fill``/``press`` 自路径 B/C 站内搜索链、
        ``close_tab`` 随外链校验获得真实产地，P2/P3 早已渲染——
        只有文档没跟上。代码 ↔ 训练声明的同步由
        ``test_p2_contract.TestToolSpaceDrift`` 负责；本测试管
        文档这一侧，两个方向各查各的。
        """
        src = (REPO / "trajectory_pipeline" / "executor" / "actions.py") \
            .read_text(encoding="utf-8")
        native: set[str] = set()
        for node in ast.walk(ast.parse(src)):
            if (isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and node.target.id == "TOOLS"
                    and isinstance(node.value, ast.Tuple)):
                native = {e.value for e in node.value.elts
                          if isinstance(e, ast.Constant)
                          and isinstance(e.value, str)}
        assert native, "读不到 executor.actions.TOOLS 的字面量（模块改名了？）"
        row = next((line for line in doc_text.splitlines()
                    if line.startswith("| `action.tool`")), "")
        assert row, "P1 契约里找不到 action.tool 行"
        for tool in sorted(native):
            assert f"`{tool}`" in row, (
                f"P1 契约的 action.tool 行少了 `{tool}`——代码在发、契约没写")


# ── 真实存档逐份核对 ──────────────────────────────────────────────


def _real_archives() -> list[Path]:
    """批次里真实跑出来的 P1 存档。**取不到就跳过**，不拿 fixture 冒充。

    ⚠️ **必须递归**（2026-10-22 补记）：这里原先是 ``glob("*.json")``
    ——只扫 ``output/pipeline/`` **顶层**，而批次落子目录是常态
    （``dualrun/`` 是双跑、``camoufox_prod1/`` 是 2026-10-22 的第一批
    camoufox 生产批、``camoufox_smoke/`` 是接线冒烟）。

    ⇒ 新批次落进子目录后，P1 契约**一条都核不到**：顶层 66 条全是
    obscura 面的老档，而契约要守的恰恰是「新批次也别写歪」。
    **覆盖缺口不报错**——它只是让这一整类测试对新数据失明。
    与 ``test_element_dialect._run_records`` 是同一个漏（同一个根、
    同一个「改递归」的动作，增量七十一只改了 ``tool_catalog`` 那侧）。

    按**形状**筛而不是按文件名：顶层有 ``run_config`` 且有
    ``steps``/``visits`` 才是存档（探针产物 ``probe_*.json``、
    计划文件 ``plan_*.json``、工作表 ``inc73_*.json`` 都不满足），
    且按 ``run_id`` 去重（``_backup_pre_motivation/`` 有副本）。
    """
    root = REPO / "trajectory_pipeline" / "output" / "pipeline"
    found: list[Path] = []
    seen: set[str] = set()
    for p in sorted(root.rglob("*.json")):
        if p.name.endswith(".reviewed.json"):
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (isinstance(doc, dict) and "run_config" in doc
                and ("steps" in doc or "visits" in doc)):
            continue
        run_id = str(doc.get("run_id") or "").strip()
        if run_id:
            if run_id in seen:
                continue
            seen.add(run_id)
        found.append(p)
    if not found:
        pytest.skip("没有真实 P1 存档（output/pipeline/ 是产物目录，未入库）")
    return found


class TestOnRealArchives:
    """对着**真实存档**核，而不是对着自造的 fixture。

    fixture 是我们自己造的，于是规则和 fixture 一起错、测试照样绿
    （CLAUDE.md 明写的那条）。真存档里有 fixture 造不出来的东西：
    http→https 跳转、缺键的老存档、`is_negative_sample` 与
    ``success`` 对不上的组合。
    """

    def test_真实存档字段与契约一致(self):
        """每份存档的顶层键都落在契约声明的集合内（老存档可能缺新增
        字段，但**不能有契约之外的多余字段**——那是另一条漂移）。"""
        # 老存档**必然没有**的新增可选字段。**这条清单是容差的一部分**：
        # 可选字段纪律（不动 ``schema_version``）的代价就是老批次没有它，
        # 于是每加一个，老档的覆盖数就少一个。把它写成常数 3 的话，
        # 每次加字段都要有人想起来 +1，而那一天多半是想不起来——
        # 于是红的是这条测试，它却指向了错的地方。
        # 条件展开的字段不会被 _keys_of 读取，仅在对应的 Hermes 存档中出现。
        conditional = {"event_manifest", "retrieval"}
        _NEW_OPTIONAL = frozenset({"executor_mode", "llm_calls", "system_prompt"}) | conditional
        expected = _keys_of(ORCH_SRC, "to_json") | conditional
        seen: set[str] = set()
        for p in _real_archives():
            doc = json.loads(p.read_text(encoding="utf-8"))
            extra = set(doc) - expected
            if "retrieval" in doc:
                assert doc["retrieval"]["flow"] == doc["event_manifest"]["flow"] == "hermes-retrieval-1"
            assert not extra, f"{p.name} 出现契约之外的顶层字段：{extra}"
            seen |= set(doc)
        # 至少覆盖到契约里的一大半字段，否则这条断言在残档上也是空的
        assert len(seen) >= len(expected) - 3 - len(_NEW_OPTIONAL), (
            f"真实存档只覆盖了 {len(seen)}/{len(expected)} 个顶层字段，"
            f"契约里这批数据没验证到的部分：{expected - seen}"
            f"（已登记的新增可选字段：{sorted(_NEW_OPTIONAL)}）")

    def test_真实存档切得出的样本形状与契约一致(self):
        """跑一遍真的 ``split_archive``——契约说的六件套与
        ``assembler.schema.Sample.to_json`` 说的要一致。"""
        six = None
        for p in _real_archives():
            for s in schema.split_archive(p):
                six = s.to_json()["six"]
                break
            if six:
                break
        assert six is not None, "一份样本都切不出来——档全坏了？"
        assert set(six) == {
            "system_prompt", "tools", "user_prompt", "provenance",
            "actions", "observations", "rationales",
        }, f"六件套形状与契约不符：{sorted(six)}"

    def test_真实存档的观察能过训练态渲染(self):
        """训练态渲染器要能吃下真存档里的观察——
        而真观察里带 ``ref``（P1 有、P2 没有），是渲染器要剥掉的那一半。"""
        from trajectory_pipeline.assembler.builder import _sample_to_json
        from trajectory_pipeline.assembler.schema import split_archive

        checked = 0
        for p in _real_archives():
            samples = split_archive(p)
            if not samples:
                continue
            blob = json.dumps(_sample_to_json(samples[0]), ensure_ascii=False)
            assert '"ref"' not in blob, (
                f"{p.name} 的 P2 里漏了 ref——会话句柄不能进训练数据")
            checked += 1
            if checked >= 5:
                break
        assert checked, "一份样本都切不出来"
