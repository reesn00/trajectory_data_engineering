"""模块 5 的**契约测试**——P2 必须满足什么，与谁来读它无关。

与 ``tests/unit/test_assembler.py`` 的分工：
    unit/        测某个函数在这个输入下返回什么
    contract/    测**任何**存档、任何一版 schema 都必须满足的性质

最有分量的一条是 A1（不 import executor）。它不是风格约束而是一条
**可执行的架构断言**：assembler 一旦 import executor，「重建 P2 独立于
执行端当前版本」就破了——executor 改一个字段，半年前的 P2 就重建不出来。
所以这里不是检查代码风格，是检查模块图。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from trajectory_pipeline import toolcatalog
from trajectory_pipeline.assembler import observation_view, schema

PKG = Path(schema.__file__).parent


def _sources() -> list[Path]:
    return sorted(p for p in PKG.glob("*.py"))


def _imports_of(path: Path) -> list[str]:
    """这个文件 import 了哪些模块（相对 import 也算跨层）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:                    # 相对导入也算跨层
                mod = f"{'.' * node.level}{mod}"
            out.append(mod)
    return out


# ── A1：依赖方向 ────────────────────────────────────────────────────

class TestNoExecutorImport:
    """P2 读 P1 按**文件格式**，不 import executor。

    理由：P1 贵、P2 便宜。重建一批 P2 必须独立于 executor 的当前版本——
    一旦 import 过去，executor 改 dataclass 就可能让老 P1 切不出样本，
    而那批样本是永久损失。交接面是格式，不是 import
    （与 ``executor/plan.py`` 不 import taskgen 同一条纪律）。
    """

    def _imports(self, path: Path) -> list[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        out: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                out += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level:                    # 相对导入也算跨层
                    mod = f"{'.' * node.level}{mod}"
                out.append(mod)
        return out

    @pytest.mark.parametrize("path", _sources(), ids=lambda p: p.name)
    def test_不import_executor(self, path):
        for name in self._imports(path):
            assert "trajectory_pipeline.executor" not in name, (
                f"{path.name} import 了 {name}：重建 P2 会绑死在执行端当前版本上")

    def test_不读仓库根output(self):
        """产物隔离（D8）。读了根 output/ 就继承存量那套隐性耦合。"""
        for path in _sources():
            text = path.read_text(encoding="utf-8")
            assert '"output/' not in text and "'output/" not in text, (
                f"{path.name} 里出现了根 output/ 字面量")


# ── A2：六件套齐整 ──────────────────────────────────────────────────

class TestSixPieceShape:
    SIX = ("system_prompt", "tools", "user_prompt", "provenance",
           "actions", "observations", "rationales")

    @pytest.fixture
    def sample(self, tmp_path):
        return _split(tmp_path)[0]

    def test_七件都在(self, sample):
        js = sample.to_json()["six"]
        assert set(self.SIX) == set(js), "六件套缺件或多件"

    def test_可序列化(self, sample):
        json.dumps(sample.to_json(), ensure_ascii=False)

    def test_系统提示词随样本冻结(self, sample):
        """常量改一次，历史样本之间的可比性就没了。"""
        assert sample.system_prompt == schema.SYSTEM_PROMPT
        assert sample.to_json()["six"]["system_prompt"] == schema.SYSTEM_PROMPT

    def test_系统提示词逐字回放P1落盘串(self, tmp_path):
        """执行前生成的 system prompt 与轨迹串 byte 一致（含运行环境块）。"""
        prompt = (
            "执行前生成的 system prompt\n"
            "运行环境：\n- 系统：Linux 6.1\n- 平台：linux (x86_64)\n"
            "- 终端：bash\n- 时间：2026-12-21T00:00:00+00:00\n"
        )
        p = tmp_path / "T002__def456.json"
        p.write_text(
            json.dumps(_archive(system_prompt=prompt), ensure_ascii=False),
            encoding="utf-8",
        )
        sample = schema.split_archive(p)[0]
        assert sample.system_prompt == prompt
        assert sample.to_json()["six"]["system_prompt"] == prompt

    def test_闸门不是passed(self, sample):
        """夹具是**老存档**（跑在模块 4 接线之前），闸门必然是 ``not_run``。

        渲染成 ``passed`` 会让批次上线时看起来像过了闸，而它根本没被检查过。
        新存档走的是真闸门——那是 :func:`schema.gate_of` 的职责，
        这里只钉住「没有 rationale 时不得渲染成通过」。
        """
        assert sample.gate.status == "not_run"
        assert sample.gate.reasons, "not_run 必须带理由，否则与「通过」无法区分"

    def test_rationale缺失有独立标记(self, sample):
        """空元组与「模型这轮没说话」同形，所以另有标记。

        2026-10-10 起第 ⑥ 件是**与动作对齐的元组**（原为单条 ``Rationale | None``）：
        逐步生成的东西不该压成一条——压了就对不上动作，
        时序核查也拿不到 ``step_index``。
        """
        assert sample.rationales == ()
        assert sample.rationale_missing is True
        assert sample.to_json()["six"]["rationales"] == []


# ── A3：动作里没有会话句柄 ──────────────────────────────────────────

class TestNoRefInActions:
    def test_渲染后无ref(self, tmp_path):
        s = _split(tmp_path)[0]
        blob = json.dumps(s.to_json(), ensure_ascii=False)
        assert '"ref"' not in blob, "会话句柄漏进训练数据：换个 session 就失效"

    def test_点击目标是语义化的(self, tmp_path):
        # ⚠️ **2026-10-30 · 方案 23**：一个 Run 一条轨迹，**没有单元之分**——
        # 点击动作直接在这条轨迹里找。
        s = _split(tmp_path)[0]
        click = [a for a in s.actions if a.tool == "click"]
        assert click, "夹具里就该有一个点击"
        assert set(click[0].target or {}) == {"tag", "label"}

    def test_观察视图也剥掉ref(self):
        """P1 的 ``interactive_elements`` 带 ``ref``。渲染时必须剥——
        模型看到两套编号（观察里 e5、动作里「立即播放」）会学着去对齐
        一个它无法复现的东西。"""
        out = observation_view.render({
            "url": "u", "body_text": "b",
            "interactive_elements": [{"ref": "e5", "tag": "button", "label": "播放"}],
        })
        assert out["interactive_elements"] == [{"tag": "button", "label": "播放"}]


# ── A4：训练动作空间不漂移 ──────────────────────────────────────────

class TestToolSpaceDrift:
    """``TOOL_SPECS`` 自己声明（不能 import executor），漂移由测试抓。

    漂移有两个方向，各查各的：

    - **漏了**：控制流发得出、训练空间里没有 → 模型见到一种不被允许的动作；
    - **多列了**：训练空间列了执行流从未产生过的动作 → 那类样本永远不会被
      真实运行验证过，而离线评测是绿的。
      这条**由 :mod:`trajectory_pipeline.executor.actions` 自己的注释负责**
      （收窄是刻意的，理由写在那里），这里反向查代价大而收益低。
    """

    def test_盖住执行器声明的原语表(self):
        """对着 ``executor/actions.py`` 的 ``TOOLS`` 查。

        **AST 解析而不是 import**——import 会把 assembler 与执行端焊死
        （A1 禁的就是这个），而这里要的就是「读它的字面量」这件事本身。
        顺带这条测试**不会空跑**：``TOOLS`` 是常量，任何时候都读得到。

        ⚠️ **比的是生产面，不是默认面**（2026-11-02 · R4-1）：三条读原语
        只在 aria 面声明，而 ``schema.TOOL_SPECS`` 是 **obscura 面**（没记
        driver 的历史存档按它渲染）。拿默认面去比会把「读原语只在 pull
        模式的面里」读成漂移。新存档由 P1 ``driver="camofox"`` 折算出
        ``camofox-1``，它必须**声明全部**执行端原语。
        """
        declared = {
            t.name for t in
            schema.TOOL_SPECS_BY_SURFACE[toolcatalog.SURFACE_CAMOFOX]
        }
        src = (PKG.parent / "executor" / "actions.py").read_text(encoding="utf-8")
        native = _literal_tuple(_find_assign(src, "TOOLS"))
        assert native, "读不到 executor.actions.TOOLS 的字面量（模块改名了？）"
        assert native <= declared, f"执行器会发但生产面没声明: {native - declared}"

    def test_存档里出现过的动作都在声明内(self):
        """控制流真发过的动作，训练空间里必须都有。

        ⚠️ **按存档自己的面核**（2026-11-05）：读原语只在 aria 面声明，
        拿默认面（obscura）去核 camofox 存档会把三条读原语读成漂移。
        ``driver`` 缺省（历史存档）按默认面，与 P2 渲染同一条口径。

        ⚠️ ``seen`` 为空时**跳过并点名缺什么**，而不是安静通过——
        空跑的断言给的是「已覆盖」的假象。
        """
        seen_by_surface: dict[str, set[str]] = {}
        for p in _real_archives():
            doc = json.loads(p.read_text(encoding="utf-8"))
            tools = {
                st["action"]["tool"]
                for st in _walk_steps(doc)
                if isinstance(st.get("action"), dict) and st["action"].get("tool")
            }
            if not tools:
                continue
            surface = toolcatalog.surface_of_driver(doc.get("driver"))
            seen_by_surface.setdefault(surface, set()).update(tools)
        if not seen_by_surface:
            pytest.skip("现有真实存档都跑在 actions 落地之前，steps[] 为空——"
                        "重新跑一批 run --plan 之后这条才会真正生效")
        declared_by_surface = {
            s: {t.name for t in specs}
            for s, specs in schema.TOOL_SPECS_BY_SURFACE.items()
        }
        drift = {
            s: tools - declared_by_surface.get(s, set())
            for s, tools in seen_by_surface.items()
        }
        drift = {s: t for s, t in drift.items() if t}
        assert not drift, f"存档里出现过但训练空间没声明（按面）: {drift}"

    def test_执行器自己做的动作对模型不可见(self):
        """``new_tab`` / ``close_tab`` 是会话管理的实现细节。模型永远
        不该输出它们——但它们仍要留在 P1 里（删掉就无法回放），
        所以靠可见性区分。"""
        invisible = {t.name for t in schema.TOOL_SPECS if not t.visible_to_model()}
        assert invisible == {"new_tab", "close_tab"}

    def test_声明的每个动作都有说明(self):
        for t in schema.TOOL_SPECS:
            assert t.instruction.strip(), f"{t.name} 没有说明，模型无从选它"


# ── A4.5：收尾处置词表不漂移 ───────────────────────────────────────

class TestClosingDispositionDrift:
    """``views._CLOSING_DISPOSITION`` 自己声明（views 不能 import
    executor，与 A1 同一条纪律），与 ``executor.branches.BRANCH_LABELS``
    键集的同步由这条测试盯。

    词表漏一个分支不会炸——收尾总结走「不予记录（分支：…）」兜底，
    而兜底话术是给**还没进词表的新分支**的；已在词表里的分支落进
    兜底说明两张表漂移了。与 :class:`TestToolSpaceDrift` 同一形态：
    交接面是格式，漂移是测试的事。
    """

    def test_盖住分支词表(self):
        from trajectory_pipeline.assembler import views
        from trajectory_pipeline.executor import branches

        missing = set(branches.BRANCH_LABELS) - set(views._CLOSING_DISPOSITION)
        assert not missing, f"执行器有分支而收尾处置词表没有: {missing}"


# ── A5：训练观察全文保真 ──────────────────────────────────────────────

class TestTruncationIsVisible:
    """``full`` 档：全文保真、本层不裁剪。

⚠️ **显式传 ``full``**：默认档 2026-12-07 起是 ``semantic``（模型选行
    重建，缺旁挂回退完整原文），``window`` 档**会**裁剪并置
    ``truncated.view``。窗口档的契约在 ``tests/unit/test_window_view.py``。
    """

    def test_本层不裁剪也不写裁剪limits(self):
        out = observation_view.render({
            "url": "u", "body_text": "字" * 5000,
            "interactive_elements": [], "links": [],
        }, mode=observation_view.VIEW_MODE_FULL)
        assert out["limits"]["body_chars"] is None
        assert out["limits"]["cropped"] is False
        assert out["truncated"] == {"source": False, "view": False}
        assert out["body_text"] == "字" * 5000

    def test_动作目标全文原样保留(self):
        target = "动作目标" * 100
        body = target + "\n无关的一行"
        out = observation_view.render({
            "url": "u", "body_text": body,
            "interactive_elements": [], "links": [],
        }, keep=(target,), mode=observation_view.VIEW_MODE_FULL)
        assert out["body_text"] == body
        assert out["limits"]["cropped"] is False
        assert out["truncated"]["view"] is False

    def test_没裁剪时不谎报(self):
        out = observation_view.render({"url": "u", "body_text": "短"},
                                       mode=observation_view.VIEW_MODE_FULL)
        assert out["limits"] == {
            "body_chars": None, "elements": None, "links": None,
            "body_lines_dropped": None, "elements_dropped": None,
            "links_dropped": None, "cropped": False,
        }
        assert out["truncated"] == {"source": False, "view": False}

    def test_上游截断透传且与本层分列(self):
        out = observation_view.render({"url": "u", "body_text": "字" * 5000,
                                       "truncated": True},
                                      mode=observation_view.VIEW_MODE_FULL)
        assert out["truncated"] == {"source": True, "view": False}

    def test_降级项原样透传(self):
        out = observation_view.render({"url": "u", "body_text": "b",
                                       "degraded": ["links_empty"]},
                                      mode=observation_view.VIEW_MODE_FULL)
        assert out["degraded"] == ["links_empty"]

    def test_老存档的预览正文被点名(self):
        out = observation_view.render({"url": "u", "body_preview": "只有前四百字"},
                                      mode=observation_view.VIEW_MODE_FULL)
        assert out["body_source"] == "body_preview_only"
        assert out["body_chars"] == 6

    def test_缺观察时不编内容(self):
        assert observation_view.render(
            None, mode=observation_view.VIEW_MODE_FULL,
        )["body_text"] == ""
        assert "observation_missing" in observation_view.render(
            None, mode=observation_view.VIEW_MODE_FULL,
        )["degraded"]


# ── A6：精炼分支（方案 25）────────────────────────────────────────────

class Test精炼分支:
    """正文可以是**模型选行**裁出来的（方案 25：让模型挑行，文本仍从
    P1 原文重建 ⇒ 只可能漏、不可能造）。

    本类盯的是**契约面**的四条：

    1. **留痕不混账**——``limits`` 是 7 键、``truncated`` 是 2 键，两笔账
       都不许往里塞精炼的账。往 ``truncated`` 加第三个键就破了
       ``rationale/gates.py::_truncated_flag`` 的判读（上游截断 vs
       本层触顶）；往 ``limits`` 加第八个键就破了
       ``TestTruncationIsVisible`` 与下游按固定形状读它的消费方。
    2. **回退逐字一致**——精炼不可用 ⇒ 输出与**没精炼时逐字一致**。
       零回归是本方案能不能上线的前提。
    3. **保真不放宽**——「下一步动作目标无条件保留」在精炼分支里同样成立。
    4. **装配层仍是纯代码**——``assembler/`` 里没有一处 import LLM 客户端
       或精炼实现：重建一批 P2 必须能脱离后端当前版本独立完成。
    """

    BODY = "\n".join([
        "《让子弹飞》高清在线观看",
        "主演：姜文 周润发",
        "无关第一行内容",
        "无关第二行内容",
    ])

    def _obs(self, **kw) -> dict:
        base = {"url": "u", "body_text": self.BODY,
                "interactive_elements": [], "links": []}
        base.update(kw)
        return base

    def _refined(self, kept: list[str]) -> dict:
        """按候选集哈希索引的语义精炼旁挂。"""
        from trajectory_pipeline.common import refine_sidecar
        key = refine_sidecar.selection_key(self.BODY)
        return {key: {
            "selection_key": key, "kept": list(kept), "elements": [], "links": [],
            "source": "llm", "protocol": refine_sidecar.ENTRY_PROTOCOL,
        }}

    def _semantic(self, **kw):
        return observation_view.render(
            self._obs(**kw.pop("obs_kw", {})),
            mode=observation_view.VIEW_MODE_SEMANTIC,
            **kw,
        )

    def test_三个留痕字段都在(self):
        """**没说破的精简就是在训练侧教出来的幻觉**——
        模型会把精简过的正文当成「页面就这么多内容」。"""
        out = observation_view.render(self._obs())
        assert out["body_refined"] is False
        assert out["body_refined_lines"] == 0
        assert out["body_refined_dropped"] == 0

    def test_精炼后如实报(self):
        out = self._semantic(
            refined=self._refined(["主演：姜文 周润发"]),
        )
        assert out["body_refined"] is True
        assert out["body_refined_lines"] == 1
        assert out["body_refined_dropped"] == 3

    def test_limits还是七个键(self):
        out = self._semantic(
            refined=self._refined(["主演：姜文 周润发"]),
        )
        assert set(out["limits"]) == {
            "body_chars", "elements", "links",
            "body_lines_dropped", "elements_dropped", "links_dropped",
            "cropped",
        }

    def test_truncated还是两个键(self):
        out = self._semantic(
            refined=self._refined(["主演：姜文 周润发"]),
        )
        assert set(out["truncated"]) == {"source", "view"}

    def test_对不上就回退且逐字一致(self):
        """旁挂与正文不同源（改了 P1？换了正文？）⇒ **整条**作废，
        完整保留原文——不「差不多地」用一半。"""
        plain = observation_view.render(self._obs())
        out = self._semantic(
            refined=self._refined(["原文里没有的这一行"]),
        )
        assert out["body_text"] == plain["body_text"]
        assert out["body_refined"] is False

    def test_动作目标照旧无条件保留(self):
        """换了裁法不等于放松保真口径：目标行必须留下。"""
        out = self._semantic(
            keep=("主演：姜文 周润发",),
            refined=self._refined(["无关第一行内容"]),
        )
        assert "主演：姜文 周润发" in out["body_text"]

    def test_每一行都逐字来自原文(self):
        """**只可能漏，不可能造**——模型加不了一个原文没有的词。"""
        out = self._semantic(
            refined=self._refined(["无关第二行内容"]),
        )
        for line in out["body_text"].splitlines():
            assert line in self.BODY.splitlines()

    def test_装配层不import_llm客户端(self):
        """装配层是**纯代码**：重建一批 P2 必须能脱离 LLM 后端的当前版本
        独立完成（历史 P1 永久可重建是硬要求）。"""
        for path in _sources():
            for name in _imports_of(path):
                assert "trajectory_pipeline.llm" not in name, (
                    f"{path.name} import 了 {name}：装配层绑死在 LLM 后端上")
                assert "trajectory_pipeline.refine" not in name, (
                    f"{path.name} import 了 {name}：装配层只把旁挂当**数据**读，"
                    f"不该知道精炼实现")

    def test_旁挂目录落在产物根下(self):
        """``parents[2]`` 会落到**仓库根**的 ``output/pipeline/``——存量产物
        目录（D8），而且**不报错**：只是读不到旁挂，精炼静默失效
        （训练视图看起来跟没精炼一样）。"""
        from trajectory_pipeline.storage import (
            DEFAULT_REFINED_DIRNAME,
            DEFAULT_SAMPLES_PARENT,
            refined_dir,
        )
        resolved = refined_dir().resolve()
        assert resolved.name == DEFAULT_REFINED_DIRNAME
        assert resolved.parent.name == DEFAULT_SAMPLES_PARENT
        assert resolved.parent.parent.name == "output"
        assert resolved.parent.parent.parent.name == "trajectory_pipeline", (
            f"旁挂落到了 {resolved}——storage 的 parents[1] 写成 parents[2] 了？"
        )

    def test_旁挂不会被当成P1存档收走(self):
        """**实测踩过的坑**（2026-11-13，真实批次一跑就红）。

        旁挂落在产物根的子目录里，而扫存档的扫描器是**递归**的
        （``rglob``）。它按**形状**认存档——所以旁挂必须**认不出来**：

        - 顶层不能有 ``run_config``；
        - 顶层不能有 ``steps``/``visits``（**列表**才算 P1，旁挂的
          ``entries`` 是**映射**）；
        - 文件名不能顶着 ``<task>__<run>.json``（P1 的形状约定）。

        不卡住的话，扫描器把旁挂当存档收走 → ``_walk_steps`` 把映射的
        **键**当 step 迭代 → ``st.get("action")`` 炸掉
        （``'str' object has no attribute 'get'``）。
        """
        from trajectory_pipeline.common import refine_sidecar

        payload = refine_sidecar.make_payload("T001__abc12345.json", {})
        looks_like_archive = (
            "run_config" in payload
            or isinstance(payload.get("steps"), list)
            or isinstance(payload.get("visits"), list)
        )
        assert not looks_like_archive, (
            "旁挂长得像 P1 存档：按形状筛存档的扫描器会把它收走"
        )
        name = refine_sidecar.sidecar_path("X", "T001__abc12345.json").name
        assert name.endswith(refine_sidecar.SIDECAR_SUFFIX)
        assert name != "T001__abc12345.json", (
            "旁挂顶着 P1 的文件名：按名扫存档的消费者会把它当存档"
        )


# ── A6'：语义渲染分支（H-41 阶段 2 · 方案 26 §6）─────────────────────

class Test语义渲染分支:
    """``mode="semantic"`` = **模型选、渲染层逐字重建**，**没有字符硬顶**。

    这是方案 26 §0 的六条判据在 P2 这一层的落点，盯的是**契约面**：

    1. **A1 不造**——正文 / 元素 / 链接都逐字来自 P1 原文；
    2. **A2 不截**——语义模式下正文**一个字都没截**（渲染层不砍模型
       选中的行）；
    3. **A3 可回退**——精炼不可用 ⇒ 输出与**没精炼时逐字一致**；
    4. **记账**——``truncated.view`` 恒 False（回退时强制 True）、
       ``limits`` 仍 7 键、``truncated`` 仍 2 键。
    """

    BODY = "\n".join([
        "《让子弹飞》高清在线观看",
        "主演：姜文 周润发",
        "无关第一行内容",
        "首页",
    ])

    def _obs(self, **kw) -> dict:
        base = {
            "url": "u", "page_title": "T", "body_text": self.BODY,
            "degraded": [], "video_tag_count": 0, "iframe_count": 0,
            "interactive_elements": [
                {"role": "button", "name": "立即播放"},
                {"role": "link", "name": "相关推荐"},
            ],
            "links": [{"text": "正片", "href": "https://x.test/play"}],
        }
        base.update(kw)
        return base

    def _sel_key(self, obs: dict, body: str | None = None) -> str:
        """这份观察的**候选集键**（H-41 阶段 3）。

        ⚠️ **不是正文哈希**：三段协议选的是正文 + 元素 + 链接 ⇒ 键必须
        覆盖那三样。同一份正文在不同步上的元素 / 链接集合可以不同 ⇒
        只按正文定位 = 把 A 步的选择贴到 B 步上（实测 13 条回退里 12 条
        是这一条）。
        """
        from trajectory_pipeline.common import refine_sidecar, view_candidates

        body = body if body is not None else str(obs.get("body_text") or "")
        raw_el = list(obs.get("interactive_elements") or ())
        raw_lk = list(obs.get("links") or ())
        _hb, has_el, has_lk = view_candidates.read_blocks(obs.get("read"))
        el = [
            (c.role, c.name) for c in view_candidates.element_candidates(
                raw_el, filter_noise=False, deduplicate=False, drop_short=False,
            )
        ] if has_el else []
        lk = [
            (c.text, c.href) for c in view_candidates.link_candidates(
                raw_lk, filter_noise=False, deduplicate=False,
            )
        ] if has_lk else []
        return refine_sidecar.selection_key(body, elements=el, links=lk)

    def _index(self, *, kept=None, elements=None, links=None,
               source="llm", protocol=None, obs=None) -> dict:
        """三段齐全的精炼索引（``refine.v5`` 旁挂的形状）。"""
        from trajectory_pipeline.common import refine_sidecar
        observation = obs if obs is not None else self._obs()
        key = self._sel_key(observation)
        return {
            key: {
                "selection_key": key,
                "body_key": refine_sidecar.body_key(self.BODY),
                "kept": list(kept or []),
                "elements": list(elements or []),
                "links": list(links or []),
                "source": source,
                "protocol": (
                    refine_sidecar.ENTRY_PROTOCOL if protocol is None
                    else protocol
                ),
            }
        }

    def _render(self, index=None, **kw):
        return observation_view.render(
            self._obs(), refined=index,
            mode=observation_view.VIEW_MODE_SEMANTIC, **kw,
        )

    # ── A1 不造 ──────────────────────────────────────────────────

    def test_正文每一行都逐字来自原文(self):
        out = self._render(self._index(kept=["主演：姜文 周润发"]))
        for line in out["body_text"].splitlines():
            assert line in self.BODY.splitlines()

    def test_元素与链接都逐字来自原文(self):
        out = self._render(self._index(
            kept=["主演：姜文 周润发"],
            elements=[{"role": "button", "name": "立即播放"}],
            links=[{"text": "正片", "href": "https://x.test/play"}],
        ))
        assert out["interactive_elements"] == [
            {"role": "button", "name": "立即播放"},
        ]
        assert out["links"] == [{"text": "正片", "href": "https://x.test/play"}]

    def test_模型编的东西进不来(self):
        """模型报了一个原文没有的元素名 ⇒ **整条作废**（不是「挑能用
        的」——那会造出一份半真半假的观察）。"""
        plain = observation_view.render(self._obs())
        out = self._render(self._index(
            kept=["主演：姜文 周润发"],
            elements=[{"role": "button", "name": "模型编出来的按钮"}],
        ))
        assert out["interactive_elements"] == plain["interactive_elements"]
        assert out["semantic_fallback"] is True

    # ── A2 不截 ──────────────────────────────────────────────────

    def test_正文长度等于选中行拼接长度(self):
        kept = ["《让子弹飞》高清在线观看", "主演：姜文 周润发"]
        out = self._render(self._index(kept=kept))
        assert out["body_text"] == "\n".join(kept)
        assert len(out["body_text"]) == sum(len(x) for x in kept) + len(kept) - 1

    def test_没有字符硬顶(self):
        long_body = "\n".join(f"第 {i} 行内容" * 10 for i in range(200))
        from trajectory_pipeline.common import refine_sidecar
        obs = self._obs(body_text=long_body)
        key = self._sel_key(obs, long_body)
        index = {
            key: {
                "selection_key": key,
                "body_key": refine_sidecar.body_key(long_body),
                "kept": long_body.splitlines(),
                "elements": [], "links": [],
                "source": "llm",
                "protocol": refine_sidecar.ENTRY_PROTOCOL,
            }
        }
        out = observation_view.render(
            obs, refined=index,
            mode=observation_view.VIEW_MODE_SEMANTIC,
        )
        assert len(out["body_text"]) > 320
        assert out["body_text"] == long_body

    # ── A3 可回退 ────────────────────────────────────────────────

    def test_没有旁挂时逐字等于没精炼(self):
        plain = observation_view.render(self._obs())
        out = self._render(None)
        assert out["body_text"] == plain["body_text"]
        assert out["interactive_elements"] == plain["interactive_elements"]
        assert out["links"] == plain["links"]

    def test_旧协议整条回退(self):
        """老协议只选了正文 ⇒ 元素 / 链接**没被选过** ⇒ 语义渲染不能用它
        ⇒ **整条**回退（不搞「正文用模型的、元素用规则的」混口径）。"""
        from trajectory_pipeline.common import refine_sidecar
        plain = observation_view.render(self._obs())
        out = self._render(self._index(
            kept=["主演：姜文 周润发"],
            protocol=refine_sidecar.ENTRY_PROTOCOL_LEGACY,
        ))
        assert out["body_text"] == plain["body_text"]
        assert out["semantic_fallback"] is True

    # ── 记账 ────────────────────────────────────────────────────

    def test_limits还是七个键(self):
        out = self._render(self._index(kept=["主演：姜文 周润发"]))
        assert set(out["limits"]) == {
            "body_chars", "elements", "links",
            "body_lines_dropped", "elements_dropped", "links_dropped",
            "cropped",
        }

    def test_truncated还是两个键(self):
        out = self._render(self._index(kept=["主演：姜文 周润发"]))
        assert set(out["truncated"]) == {"source", "view"}

    def test_语义模式truncated_view恒假(self):
        """本层**一个字都没截**——下游（D-3 / D-9 / D-10）看到
        ``truncated`` 判真就把整批判成「不可判定」，而语义模式的正文
        **本来就是模型挑过的**，不是「被截的」。"""
        out = self._render(self._index(kept=["主演：姜文 周润发"]))
        assert out["truncated"]["view"] is False

    def test_回退时truncated_view仍为假(self):
        out = self._render(None)
        assert out["truncated"]["view"] is False
        assert out["semantic_fallback"] is True
        assert out["view_mode"] == observation_view.VIEW_MODE_FULL

    def test_模式留痕(self):
        out = self._render(self._index(kept=["主演：姜文 周润发"]))
        assert out["view_mode"] == observation_view.VIEW_MODE_SEMANTIC
        assert out["semantic_fallback"] is False

    # ── 保真口径 ────────────────────────────────────────────────

    def test_动作目标无条件补回(self):
        """换了裁法不等于放松保真口径。"""
        out = self._render(
            self._index(kept=["无关第一行内容"]),
            keep=("主演：姜文 周润发",),
        )
        assert "主演：姜文 周润发" in out["body_text"]

    # ── full 路径全文保真 ─────────────────────────────────────────
    # 默认档 2026-12-07 起是 ``semantic``，这里显式传 ``full``。

    def test_full路径不受字数限制(self):
        plain = observation_view.render(
            self._obs(), mode=observation_view.VIEW_MODE_FULL,
        )
        assert plain["view_mode"] == observation_view.VIEW_MODE_FULL
        assert plain["semantic_fallback"] is False
        assert plain["body_text"] == self.BODY
        assert plain["truncated"]["view"] is False

    def test_full路径超长正文也不裁剪(self):
        long_body = "\n".join(f"第 {i} 行内容内容内容" for i in range(100))
        out = observation_view.render(
            self._obs(body_text=long_body), mode=observation_view.VIEW_MODE_FULL,
        )
        assert out["body_text"] == long_body
        assert out["truncated"]["view"] is False
        assert out["limits"]["cropped"] is False


# ── 夹具 ────────────────────────────────────────────────────────────

def _obs(url: str, **kw) -> dict:
    base = {"url": url, "page_title": "T", "body_text": "正文",
            "body_len": 2, "body_source": "inner_text", "truncated": False,
            "raw_len": 2, "stripped_ratio": 1.0, "degraded": [],
            "video_tag_count": 0, "iframe_count": 0,
            "interactive_elements": [], "links": []}
    base.update(kw)
    return base


def _split(tmp_path) -> list[schema.Sample]:
    p = tmp_path / "T001__abc123.json"
    p.write_text(json.dumps(_archive(), ensure_ascii=False), encoding="utf-8")
    return schema.split_archive(p)


def _archive(**over) -> dict:
    steps = [{"action": {"tool": "goto", "params": {"url": "https://s.test/?q=1"},
                         "origin": "model", "target": None},
              "observation": _obs("https://s.test/?q=1"), "error": ""}]
    vsteps = [{"action": {"tool": "click", "params": {},
                          "origin": "model",
                          "target": {"tag": "button", "label": "立即播放"}},
               "observation": _obs("https://x.test/play", video_tag_count=1),
               "error": ""}]
    base = {
        "task_id": "T001", "title": "功夫", "query": "功夫 在线观看",
        "user_prompt": "有没有能看正片的 给个链接呗",
        "search_url": "https://s.test/?q=1", "perceptor": "rule",
        "candidate_source": "heuristic", "search_blocked": "",
        "candidate_filter": {}, "provenance": {"genre": "喜剧"},
        "elapsed_ms": 1, "warnings": [],
        "search_observation": _obs("https://s.test/?q=1"),
        "steps": steps,
        "candidates": [{"url": "https://x.test/movie", "text": "x",
                        "rank": 1, "host": "x.test"}],
        "visits": [{"url": "http://x.test/movie", "landed_url": "https://x.test/movie",
                    "success": True, "notes": [], "steps": vsteps,
                    "site_obs": _obs("https://x.test/movie"),
                    "player_obs": _obs("https://x.test/play", video_tag_count=1)}],
        "ledger": {"task_id": "T001", "total_sites": 1, "succeeded": 1,
                   "negative_samples": 0, "by_branch": {},
                   "missing_branches": [], "heuristic_candidates": 0},
        "outcomes": [{"url": "https://x.test/movie", "branch": None,
                      "branch_label": "", "evidence": "e", "question": "player.ok",
                      "source": "rule", "fallback_used": True,
                      "reached_play_page": True, "is_negative_sample": False}],
    }
    base.update(over)
    return base


def _walk_steps(archive: dict):
    yield from archive.get("steps") or ()
    for v in archive.get("visits") or ():
        yield from v.get("steps") or ()


def _find_assign(src: str, name: str):
    """找 ``<name> = (...)`` 的赋值节点。找不到返回 ``None``。

    带注解的 ``TOOLS: tuple[str, ...] = (...)`` 是 :class:`ast.AnnAssign`
    而不是 :class:`ast.Assign`——两种都得认，否则「读不到」会被误当成
    「模块改名了」。
    """
    for node in ast.parse(src).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == name:
            return node.value
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return node.value
    return None


def _literal_tuple(node) -> set[str]:
    """解出元组字面量里的字符串元素。**不解引用、不执行**——只认字面量。"""
    if not isinstance(node, (ast.Tuple, ast.List)):
        return set()
    return {e.value for e in node.elts
            if isinstance(e, ast.Constant) and isinstance(e.value, str)}


def _real_archives() -> list[Path]:
    """批次里真实跑出来的存档。**取不到就跳过**，不拿 fixture 冒充。

    ⚠️ **必须递归**（2026-10-22 补记）：这里原先是 ``glob("*.json")``
    ——只扫顶层，子目录下的批次（``dualrun/`` / ``camoufox_prod1/``）
    一条都核不到。与 ``test_p1_contract._real_archives`` 与
    ``test_element_dialect._run_records`` 是同一个漏的三个副本。

    这里要的形状比 P1 那处**宽**：P2 契约核的是
    ``split_archive`` 的输入，所以判据是「顶层有 ``run_config``
    **或** 有 ``steps``/``visits``」——老存档两种布局都见过。
    仍然按 ``run_id`` 去重。

    ⚠️ **2026-11-13 补记：``steps``/``visits`` 必须是「列表」**。
    派生产品（P1 精炼旁挂）也躺在 ``output/pipeline/`` 的子目录里，
    顶层同样有 ``steps`` 键——但它是**映射**（正文键 → 记录），
    不是 P1 的「一步一个 dict」的列表。不按形状卡住的话，
    ``_walk_steps`` 会把映射的**键**当 step 迭代，
    然后在 ``st.get("action")`` 上炸掉（``'str' object has no
    attribute 'get'``）。

    这不是假想：真实批次一跑，旁挂落盘，这条测试立刻红了。
    按**形状**筛（不按文件名）——本仓库的老规矩。
    """
    root = Path(__file__).resolve().parents[2] / "output" / "pipeline"
    found: list[Path] = []
    seen: set[str] = set()
    for p in sorted(root.rglob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict) or "__" not in p.stem:
            continue
        has_run_config = "run_config" in doc
        has_steps = isinstance(doc.get("steps"), list)
        has_visits = isinstance(doc.get("visits"), list)
        if not has_run_config and not has_steps and not has_visits:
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


# ── P2 契约文档 ↔ 代码 双向核对 ───────────────────────────────────


DOC = PKG.parent / "docs" / "01-架构总览.md"


class Test契约文档不是摆设:
    """与 ``test_p1_contract.py`` 的同名类同款：**两个方向都要能被发现**。

    - 方向一（代码有文档没有）：文档漏字段 ⇒ 读文档的人以为没这回事；
    - 方向二（文档写了代码没有）：文档写了实现没有 ⇒ 读文档的人按错的
      形状写消费代码，而样本本身完全正常、**没有任何报错**。

    ⚠️ 2026-10-10 之前 P2 **没有字段级契约文档**，而 `six` 的第 ⑥ 件
    在那天从单值 ``rationale`` 改成了 ``rationales`` 元组——那次变更
    如果没有文档兜底，就是「改了一处、文档与消费方各自漂移」。
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def doc_text():
        assert DOC.exists(), f"{DOC} 不存在——P2 字段级契约是模块 5 的交付物之一"
        return DOC.read_text(encoding="utf-8").split("### P2 样本\n", 1)[1].split("\n### ", 1)[0].split("\n## ", 1)[0]

    @staticmethod
    @pytest.fixture(scope="class")
    def code_text():
        return "\n".join(p.read_text(encoding="utf-8") for p in _sources())

    def test_文档非空且不是占位(self, doc_text):
        assert len(doc_text) > 1500, "契约文档短得不像话——多半是占位"
        assert "待写" not in doc_text

    @pytest.mark.parametrize("field", [
        "sample_id", "task_id", "unit", "title", "source_archive",
        "six", "gate", "rationale_missing", "outcome", "degraded_from",
        # INC46：unit 级终局反思。它是**新键**，最容易漏的就是它——
        # 消费方按没有它写的代码不会报错，只是收尾话术悄悄退回旧形态。
        "reflection",
        # 2026-10-20 方案 15 §7 R1：工具面（方言轴）。同名工具在两个面里
        # 参数不同，面错了 = 声明与调用对不上，而**没有任何报错**。
        "tool_surface",
        # 2026-10-25 INC46 分代：同批里混着「动作前动机」与「事后反思」
        # 两种口径的文本，不标出来读样本的人分不出，闸门也没法按代判。
        "rationale_era",
        # 2026-11-13 方案 25：正文可以是**模型选行**裁出来的。三个留痕
        # 字段漏写的话，读样本的人以为「页面前 N 字」就是全部——而模型
        # 会把精简过的正文当成「页面就这么多内容」。
        "body_refined",
        "body_refined_lines",
        "body_refined_dropped",
        # 2026-11-18 方案 26 §6.4 / H-41 阶段 3：缺件负样本线的两个键。
        # 它们是「这条是**故意缺件**造出来的、缺在哪、缺的是什么」的
        # 留痕——漏写 ⇒ 读样本的人以为它是真实跑出来的 fail-closed 样本。
        "failclosed_cut_mode",
        "failclosed_cut_step",
    ])
    def test_代码有字段文档没写(self, doc_text, field):
        """方向一：代码产出的字段必须在文档里点名。"""
        assert f"`{field}`" in doc_text, f"P2 字段 {field!r} 没写进契约"

    @pytest.mark.parametrize("key", [
        "system_prompt", "tools", "user_prompt", "provenance",
        "actions", "observations", "rationales",
    ])
    def test_七件套每件都在文档里(self, doc_text, key):
        assert f"`{key}`" in doc_text, f"六件套第 {key!r} 件没写进契约"

    def test_第六件写的是与动作对齐(self, doc_text):
        """这条最容易被漏：文档若仍写「一条 rationale」，
        消费方会按单值去读，而代码给的是元组——**读到 None 且不报错**。"""
        assert "rationales" in doc_text
        assert "对齐" in doc_text
        assert "step_index" in doc_text


    def test_闸门三档都在文档里(self, doc_text):
        for s in ("passed", "failed", "not_run"):
            assert f"`{s}`" in doc_text, f"闸门状态 {s} 没写进契约"
        assert "not_run" in doc_text and "不是「通过」" in doc_text

    def test_代码里的字段名都在文档里(self, code_text, doc_text):
        """方向二：文档提到的字段必须在源码里真的存在。"""
        import re
        for name in set(re.findall(r"`([a-z_]{4,})`", doc_text)):
            if name.startswith(("sample_", "p1_")):
                continue
            assert name in code_text, (
                f"P2 契约文档提到 {name!r}，但 assembler 源码里找不到它——"
                f"文档写了实现没有的东西")


class Test中间页不进样本契约:
    """P0-5（2026-11-25）：**``intermediates[]`` 不进 P2 是契约，不是遗漏**。

    它没有字段级痕迹（不进样本就没有键可查），所以靠**两个方向各一条**盯：
    代码真的不收它（行为），契约文档真的写了它（口径）。缺任何一边，
    「有意不接」都会被下一个人读成「漏了」——然后被顺手补上，
    而补的那一下要动 P2/P3/T + rationale 窗口四处。
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def doc_text():
        assert DOC.exists(), f"{DOC} 不存在"
        return DOC.read_text(encoding="utf-8").split("### P2 样本\n", 1)[1].split("\n### ", 1)[0].split("\n## ", 1)[0]

    def test_代码确实不收中间页(self):
        from trajectory_pipeline.assembler.schema import _units_of

        archive = {
            "steps": [{"action": {"tool": "goto", "origin": "model"}}],
            "search_observation": {"url": "https://s.test/", "body_text": "x"},
            "intermediates": [
                {"role": "aggregator", "url": "https://agg.test/",
                 "steps": [{"action": {"tool": "goto"}},
                           {"action": {"tool": "click", "target": {"name": "入口"}}}]},
            ],
            "visits": [{"url": "https://site.test/", "steps": []}],
        }
        names = [u.name for u in _units_of(archive)]
        assert names == ["search", "site-1"], (
            f"中间页进了单元表：{names}。**若这是有意的接法**，"
            f"先把 docs/contracts/P2-sample.md 那条契约改掉，再改这条测试"
        )

    def test_契约文档写了这条(self, doc_text):
        """方向二：代码不收它，文档必须说清「为什么不收」。

        ⚠️ **判据要看那句话本身，不能只看有没有这个词**：``intermediates``
        在文档里还会出现在别处（P1 字段说明），只查它的存在时**删掉整节
        契约也照样绿**——实测过，这条一开始就是这么写弱的。
        """
        assert "`intermediates[]` 不进样本" in doc_text, (
            "中间页不进样本这件事没写进契约（要的是那一节标题，"
            "不是这个词出现在别处）")
        assert "不占 `step_index`" in doc_text, (
            "契约必须说清它**缺什么**——只写「不进」不写缺哪几样，"
            "读的人没法判断丢了什么")
        assert "_rationale_history" in doc_text, (
            "契约必须点名它与 _rationale_history 的不一致是有意保留的——"
            "不写，下一个人只会看到其中一半")
