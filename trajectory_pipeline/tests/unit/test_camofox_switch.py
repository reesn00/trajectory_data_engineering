from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from trajectory_pipeline.executor.browser.driver_factory import (
    DEFAULT_KIND,
    SUPPORTED_KINDS,
)
from trajectory_pipeline.executor.orchestrator import RunConfig
from trajectory_pipeline.toolcatalog import (
    DRIVER_SURFACE,
    LEGACY_DRIVER_SURFACE,
    SURFACE_CAMOFOX,
    SURFACE_CAMOUFOX,
    surface_of_driver,
)


# ─────────────── 替身 ───────────────


class _FakeSession:
    """假 camofox 会话。记 launch/close 次数。

    ⚠️ **只实现被用到的两个口子**（``fingerprint`` / ``close``）——
    驱动本身不在这里造（``make_driver`` 造的是真 ``CamofoxDriver``，
    它只存引用不调 tool），所以这两个够了。
    """

    def __init__(self) -> None:
        self.closed = 0
        #: camofox 面的指纹形状：**九项实测** + ``engine`` + ``base_url``。
        #: ⚠️ **没有** ``humanize`` / ``geoip`` / ``locale`` / ``headless``——
        #: 那几项**由上游决定，本仓库配不了**，写成读数就是撒谎。
        self.fingerprint = {
            "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:156.0) "
                          "Gecko/20100101 Firefox/156.0",
            "platform": "Win32",
            "language": "zh-CN",
            "languages": ["zh-CN", "zh"],
            "timezone": "Asia/Shanghai",
            "screen": [1920, 1080],
            "window": [1920, 947],
            "dpr": 1.0,
            "webdriver": False,
            "engine": "camoufox",
            "base_url": "http://localhost:9377",
        }

    async def close(self) -> None:
        self.closed += 1


# ─────────────── 默认值 ───────────────


class Test默认实现:
    def test_默认实现是camofox(self):
        assert DEFAULT_KIND == "camofox"

    def test_默认实现在白名单里(self):
        assert DEFAULT_KIND in SUPPORTED_KINDS

    def test_两个实现都还留着(self):
        """obscura **没被删掉**——它是存量产物的方言与口径回溯参照系。
        「不再比对」≠「删掉实现」。"""
        assert set(SUPPORTED_KINDS) == {"obscura", "camofox"}

    def test_camoufox_不在白名单里(self):
        """**A1 的另一半：camoufox 那一支不许接回来。**

        owner 原话：「禁止把原有的 camoufox 接回来」。

        ⚠️ 名字留在白名单里 ⇒ ``--driver camoufox`` **不报错**，
        而是被**别的**实现接过去（``make_driver`` 认名字不认实现）⇒
        存档里记 ``driver="camoufox"``、真实调用却是 camofox——
        **声明与真实调用对不上**，而报告上看不出任何异常。
        """
        assert "camoufox" not in SUPPORTED_KINDS


# ─────────────── 工具面（A1）───────────────


class Test工具面:
    def test_新批次落在camofox面(self):
        """``driver="camofox"`` ⇒ ``camofox-1`` 面（**一对一**，不是回落）。"""
        assert DRIVER_SURFACE["camofox"] == SURFACE_CAMOFOX
        assert surface_of_driver("camofox") == SURFACE_CAMOFOX

    def test_camoufox_不再产出(self):
        """**A1：「不再产出」**——新存档落不出 ``camoufox-1`` 这个面。

        ``DRIVER_SURFACE`` 里没有 ``camoufox`` 键 ⇒ 装配期折算不到旧面。
        """
        assert "camoufox" not in DRIVER_SURFACE
        assert surface_of_driver("camofox") != SURFACE_CAMOUFOX

    def test_camoufox_仍然读得懂(self):
        """**「不再产出」不等于「读不出来」**——**退役不等于失忆**。

        盘上有 430 份 P2 样本带 ``tool_surface="camoufox-1"``、
        14 份 P1 存档记 ``driver="camoufox"``。面删了它们就读不出来，
        复核链当场断掉——**删的是实现，不是证据**。

        ⇒ 旧名走 :data:`LEGACY_DRIVER_SURFACE` 折算回旧面，
        而**新存档永远落不到旧面上**。
        """
        assert LEGACY_DRIVER_SURFACE["camoufox"] == SURFACE_CAMOUFOX
        assert surface_of_driver("camoufox") == SURFACE_CAMOUFOX

    def test_认不出的驱动名照样抛(self):
        """旧名认得、**别的**名字不认 ⇒ 旧名不是「回落表」。"""
        with pytest.raises(ValueError):
            surface_of_driver("camoufox-browser")


# ─────────────── 指纹进 P1（P6）───────────────


class Test指纹进存档:
    def test_驱动有指纹就落进存档(self):
        """指纹**必须**跟着 driver 一起进存档。

        它只在 launch 那一刻确定——事后再去问浏览器，已经没有这一批
        的读数了。不记它，批次分布的变化会被读成「站点变了」。
        """
        from trajectory_pipeline.executor.orchestrator import RunRecord

        rec = RunRecord(task_id="T001", title="x", query="q", search_url="u")
        rec.fingerprint = dict(_FakeSession().fingerprint)
        js = rec.to_json()
        assert js["fingerprint"]["engine"] == "camoufox"
        assert js["fingerprint"]["window"] == [1920, 947]
        assert js["fingerprint"]["base_url"] == "http://localhost:9377"

    def test_空指纹是空对象而非缺字段(self):
        """**缺字段与空 dict 在切片脚本里长得一样**——缺字段会被读成
        「未知」。obscura 批次就是「没记」（远端 MCP 看不见），
        但它仍然是**一个记好的空对象**。"""
        from trajectory_pipeline.executor.orchestrator import RunRecord

        js = RunRecord(task_id="T001", title="x", query="q",
                       search_url="u").to_json()
        assert js["fingerprint"] == {}

    def test_序列化后仍是副本(self):
        from trajectory_pipeline.executor.orchestrator import RunRecord

        fp = {"engine": "camoufox"}
        rec = RunRecord(task_id="T001", title="x", query="q", search_url="u",
                        fingerprint=fp)
        fp["engine"] = "chromium"
        assert rec.to_json()["fingerprint"]["engine"] == "camoufox"

    def test_编排器从驱动取指纹(self):
        """**接线点**也要钉住：``RunRecord.fingerprint`` 的来源是
        ``self._driver.fingerprint``。取错（比如取成请求值而不是实测值）
        不会报错，只会读到一份假的读数。"""
        src = (Path(__file__).resolve().parents[2] / "executor"
               / "orchestrator.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        found = False
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and len(node.args) > 1
                    and isinstance(node.args[0], ast.Attribute)
                    and node.args[0].attr == "_driver"
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == "fingerprint"):
                found = True
        assert found, "编排器不再从驱动取指纹了——P6 的接线断了"


# ─────────────── 单站超时 ───────────────


class Test单站超时:
    def test_默认值是510(self):
        """默认值覆盖 22 步预算；超时记 unresolved，不混入负样本。"""
        assert RunConfig.per_site_timeout_s == 510.0


# ─────────────── 探针工具 ───────────────


# ─────────────── 作废的开关 ───────────────


# ─────────────── 执行层缺件 ───────────────


# ── 扫不到新批次：四条「产物扫描器」的通用守卫 ──────────────────────
#
# ⚠️ **为什么这一组是通用的、不是逐点的**：2026-10-22 第一批 camoufox
# 生产批落盘时抓到四条同源漏——`test_element_dialect._run_records` /
# `test_p1_contract._real_archives` / `test_p2_contract._real_archives`
# 三处都用 ``glob("*.json")``（只扫顶层），加上 `_ARCHIVE_NAME`
# 只放行两段名（把全部 P2 样本挡掉）。
#
# 四条的共同形状是**没有一条会报错**：扫得少 ⇒ 断言在残缺分母上照常绿。
# 逐点测试只能盯住这四处，**下一处新写的扫描器照样会漏**——所以这里
# 改成**扫全仓**：任何测试里出现「读产物目录的非递归 glob」就红。


class Test产物扫描不许只看顶层:
    """读 ``output/pipeline/`` 的扫描器**必须递归**。

    为什么这条值钱：批次落子目录是常态（``dualrun/`` 是双跑、
    ``camoufox_prod1/`` 是第一批生产批、``camoufox_smoke/`` 是冒烟）。
    只扫顶层 ⇒ 新批次**压根没进视野**⇒「存量口径」那类断言给出的
    是**假绿**——它核的还是上一批老数据，而报告上看不出任何异常。

    ⚠️ **只盯真实产物目录，不盯测试替身**：``tmp_path`` 上的
    ``glob("*.json")`` 是**对的**——那些测试造的是平铺结构，
    让它们递归反而会扫到别处去。所以判据是**扫的那个根是不是产物目录**，
    不是「有没有用 glob」。
    """

    #: **会随批次长出子目录**的产物根 —— 扫它们必须递归。
    #:
    #: 只有 ``output/pipeline/``（及其派生根）会长子目录：``--out``
    #: 可以给任意目录（``dualrun/`` 是双跑、``camoufox_prod1/`` 是第一批
    #: 生产批、``camoufox_smoke/`` 是冒烟）。
    #:
    #: ⚠️ **``SAMPLES`` / ``samples_dir()``（= ``output/pipeline/samples/``）
    #: 不在此列，而且这是对的**：``archive.py`` 的 ``DEFAULT_ROOT``
    #: 长注释明写「**平铺已是既定事实**，不是随手选的——4 处消费方
    #: 按文件名模式读它」。P2 样本按 ``<task>__<run_id>__<slot>.json``
    #: 平铺（实测 361 个文件 / **0 个子目录**）。**它现在只扫一层是对的。**
    #:
    #: 哪天真给 P2 开目录（``samples/<run_id>/``），改的是那个常量与
    #: 4 处消费方，**不是**先把这几处 glob 改成 rglob——那样会让它们
    #: 在改契约之前先扫到一个空目录，然后静默地什么都读不到。
    _PIPELINE_DIR = "pipeline"
    #: 明确的**测试替身**：这些根下面造的是平铺结构，扫一层才对。
    _TEST_DOUBLES = frozenset({"tmp_path", "out", "views_dir", "samples_dir"})

    def test_读产物目录的地方不许用非递归glob(self):
        offenders: list[str] = []
        for path in sorted(
            (Path(__file__).resolve().parents[1] / "contract").glob("test_*.py")
        ):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                # 只盯 ``X.glob("*.json")`` 这种「扫一层」的形态；
                # ``rglob`` 本身带 r，不匹配这个模式。
                if not (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "glob"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                        and node.args[0].value.endswith(".json")):
                    continue
                if self._root_is_pipeline(path, tree, node):
                    offenders.append(f"{path.name}:{node.lineno}")
        assert not offenders, (
            "这些地方读 output/pipeline/ 却用 glob(\"*.json\") 只扫一层，"
            "子目录下的批次（dualrun/ camoufox_prod1/ camoufox_smoke/ …）"
            f"会静默漏掉：{offenders}。要扫整棵子树用 rglob，或按形状认。"
        )

    def _root_is_pipeline(self, path: Path, tree, node) -> bool:
        """``node`` 扫的那个根是不是 ``output/pipeline``（或它的子树）。

        **按语义判，不按变量名判**：第一版守卫把
        ``{DEFAULT_ROOT, PIPELINE}`` 列成白名单，结果
        ``test_p1_contract`` 里那个**局部变量** ``root`` 没被认出来
        ——回退它的 ``rglob`` 守卫照样绿。**白名单会漏，而漏的方式正是
        这个类要防的那种**（静默）。

        判法：根的赋值链里出现 ``"output" / "pipeline"`` 字面量（模块级
        常量与局部变量一视同仁），**或**它就是 ``DEFAULT_ROOT`` /
        ``PIPELINE`` 这两个名字。测试替身（``tmp_path`` / ``out`` /
        ``samples_dir``）显式排除。
        """
        recv = node.func.value
        if isinstance(recv, ast.Call) and isinstance(recv.func, ast.Name):
            if recv.func.id in self._TEST_DOUBLES:
                return False
            recv = recv.func
        if isinstance(recv, ast.Name):
            if recv.id in self._TEST_DOUBLES:
                return False
            if recv.id in ("DEFAULT_ROOT", "PIPELINE"):
                return True
        # 往上追赋值：`root = REPO / "trajectory_pipeline" / "output" / "pipeline"`
        for parent in ast.walk(tree):
            targets = getattr(parent, "targets", None) or ()
            if not targets:
                continue
            for tgt in targets:
                if (isinstance(tgt, ast.Name) and isinstance(recv, ast.Name)
                        and tgt.id == recv.id
                        and "pipeline" in ast.dump(parent.value)):
                    return True
        return False

    def test_归档名正则必须放行三段名(self):
        """P2 样本是 ``<task>__<run_id>__<slot>.json``（三段），
        P1 存档是两段。**只放行两段 ⇒ 全部 P2 样本被挡在门外**。

        后果不是报错，是**静默换统计源**：``_observed_from_p2`` 恒返回 0
        ⇒ ``_observed`` 走 fallback 按 P1 算 ⇒ ``required`` 的统计口径
        与它自己文档里写的（「统计源选 P2 样本，训练数据是 P2」）不一致。
        两个口径结论相近时差异会被抹平，所以**永远不会自己显形**。
        """
        from trajectory_pipeline.tests.contract.test_tool_catalog_contract import (
            _ARCHIVE_NAME,
        )
        assert _ARCHIVE_NAME.match("T001__67a05faa.json"), "P1 两段名该放行"
        assert _ARCHIVE_NAME.match("T014__200a9529__search.json"), (
            "P2 样本是三段名（多了 slot），正则不放行它 ⇒ "
            "required 的首选统计源恒为空，静默退回 P1"
        )
