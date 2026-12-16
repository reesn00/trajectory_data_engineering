from __future__ import annotations

import json
from pathlib import Path

import pytest

from trajectory_pipeline.synthesis import Synthesis


def _obs(url="u", **kw):
    base = {"url": url, "page_title": "T", "body_text": "正文",
            "truncated": False, "degraded": [], "video_tag_count": 0,
            "iframe_count": 0, "interactive_elements": [], "links": []}
    base.update(kw)
    return base


def _archive(task_id="T001", run_id="a1", **over):
    base = {
        "task_id": task_id, "title": "功夫", "query": "功夫 在线观看",
        # 交付面（方案 23 R3-3）：分池后交付池只认 camofox-1
        "driver": "camofox",
        "user_prompt": "有没有能看正片的", "search_url": "https://s.test",
        "search_observation": _obs("https://s.test"), "search_blocked": "",
        "steps": [{"action": {"tool": "goto", "params": {"url": "https://s.test"},
                              "origin": "model", "target": None},
                   "observation": _obs("https://s.test"), "error": ""}],
        "run_config": {"engine": "bing", "max_candidates": 20},
        "provenance": {}, "candidates": [], "visits": [], "outcomes": [],
        "ledger": None, "warnings": [],
    }
    base.update(over)
    return base


def _write_batch(root: Path, *arcs):
    for arc in arcs:
        name = f"{arc['task_id']}__{arc.get('_run', 'a1')}.json"
        (root / name).write_text(json.dumps(arc, ensure_ascii=False),
                                 encoding="utf-8")
    return root


class Test两段独立可跑:
    def test_全流程(self, tmp_path):
        _write_batch(tmp_path, _archive())
        service = Synthesis(tmp_path, "semantic")
        service.build_samples()
        service.build_views()
        assert len(list((tmp_path / "samples").glob("*.json"))) == 1
        assert len(list((tmp_path / "views").glob("*.json"))) == 3

    def test_只跑P2(self, tmp_path):
        _write_batch(tmp_path, _archive())
        Synthesis(tmp_path, 'semantic').build_samples()
        assert len(list((tmp_path / "samples").glob("*.json"))) == 1
        assert not (tmp_path / "views").exists(), "只跑 P2 时不该建 views/"

    def test_只跑P3(self, tmp_path):
        """P3 的输入是 P2。先造 P2 再单独跑 P3——
        P1 变了才需要重跑 P2；只是视图口径改了只需重跑 P3。"""
        _write_batch(tmp_path, _archive())
        Synthesis(tmp_path, 'semantic').build_samples()
        assert len(list((tmp_path / "views").glob("*.json"))) == 0
        Synthesis(tmp_path, 'semantic').build_views()
        assert len(list((tmp_path / "views").glob("*.json"))) == 3


class Test默认不覆盖:
    def test_二次跑不覆盖(self, tmp_path):
        _write_batch(tmp_path, _archive())
        service = Synthesis(tmp_path, "semantic", overwrite=True)
        service.build_samples()
        service.build_views()
        # 把 P2 改成明显坏的内容
        (tmp_path / "samples" / "T001__a1.json").write_text(
            "坏", encoding="utf-8")
        service = Synthesis(tmp_path, "semantic")
        service.build_samples()
        service.build_views()
        # 没被覆盖回去
        assert (tmp_path / "samples" / "T001__a1.json").read_text(
            encoding="utf-8") == "坏"

    def test_显式overwrite才覆盖(self, tmp_path):
        _write_batch(tmp_path, _archive())
        service = Synthesis(tmp_path, "semantic", overwrite=True)
        service.build_samples()
        service.build_views()
        (tmp_path / "samples" / "T001__a1.json").write_text(
            "坏", encoding="utf-8")
        service = Synthesis(tmp_path, "semantic", overwrite=True)
        service.build_samples()
        service.build_views()
        json.loads((tmp_path / "samples" / "T001__a1.json")
                   .read_text(encoding="utf-8"))


class Test渲染模式:
    @pytest.mark.parametrize("mode", ["window", "semantic", "full"])
    def test_build模式传到P2和P3(self, tmp_path, mode):
        body = "甲" * 1000
        _write_batch(tmp_path, _archive(search_observation=_obs(
            "https://s.test", body_text=body,
        )))
        service = Synthesis(tmp_path, mode)
        service.build_samples()
        service.build_views()
        sample = json.loads((tmp_path / "samples" / "T001__a1.json")
                            .read_text(encoding="utf-8"))
        assert body in json.dumps(sample, ensure_ascii=False)
        for path in (tmp_path / "views").glob("*.json"):
            assert json.dumps(json.loads(path.read_text(encoding="utf-8")),
                              ensure_ascii=False).find("本次裁剪") == -1

    def test_默认semantic且无旁挂整条回退full(self, tmp_path):
        """不给任何模式开关 ⇒ ``semantic``；没有旁挂 ⇒ 整条回退 ``full``
        （完整保留、不裁剪），报表单独印出回退条数。"""
        _write_batch(tmp_path, _archive(search_observation=_obs(
            "https://s.test", body_text="短",
            interactive_elements=[
                {"ref": f"e{i + 1}", "role": "link", "name": f"入口{i}"}
                for i in range(60)
            ],
            links=[
                {"text": f"条目{i}", "href": f"https://s.test/p{i}"}
                for i in range(30)
            ],
        )))
        service = Synthesis(tmp_path, "semantic")
        report = service.build_samples()
        service.build_views()
        sample = json.loads((tmp_path / "samples" / "T001__a1.json")
                            .read_text(encoding="utf-8"))
        obs = sample["six"]["observations"][0]
        assert obs["view_mode"] == "full"
        assert obs["semantic_fallback"] is True
        assert len(obs["interactive_elements"]) == 60
        assert len(obs["links"]) == 30
        assert report.total_semantic_fallbacks == 1

    def test_window档切过的观察如实报账(self, tmp_path):
        """显式 ``--mode window``：超出窗口的元素 / 链接被切掉，
        ``truncated.view`` 置真，报表上印出「被窗口切过」的条数。"""
        _write_batch(tmp_path, _archive(search_observation=_obs(
            "https://s.test", body_text="短",
            interactive_elements=[
                {"ref": f"e{i + 1}", "role": "link", "name": f"入口{i}"}
                for i in range(60)
            ],
            links=[
                {"text": f"条目{i}", "href": f"https://s.test/p{i}"}
                for i in range(30)
            ],
        )))
        service = Synthesis(tmp_path, 'window')
        report = service.build_samples()
        service.build_views()
        sample = json.loads((tmp_path / "samples" / "T001__a1.json")
                            .read_text(encoding="utf-8"))
        obs = sample["six"]["observations"][0]
        assert obs["view_mode"] == "window"
        assert len(obs["interactive_elements"]) == 50
        assert len(obs["links"]) == 20
        assert obs["truncated"] == {"source": False, "view": True}
        assert report.total_window_cut == 1


class Test坏档可见:
    def test_坏档逐条点名(self, tmp_path):
        """被反爬拦下的 run 产出零条是**正常形态**，
        但「哪几份没切出」必须看得见——否则批次看起来只是少了几条。"""
        blocked = _archive(task_id="T002")
        blocked["search_blocked"] = "captcha"
        blocked["search_observation"] = None
        blocked["steps"] = []
        _write_batch(tmp_path, _archive(), blocked)
        report = Synthesis(tmp_path, "semantic").build_samples()
        assert any(Path(row.archive).name == "T002__a1.json" and not row.written for row in report.archives)

    def test_空目录不报错(self, tmp_path):
        """产物目录为空时也要正常退出——「没有样本」不是错误。"""
        (tmp_path).mkdir(exist_ok=True)
        service = Synthesis(tmp_path, "semantic")
        report = service.build_samples()
        service.build_views()
        assert not report.archives and report.total_written == 0


class Test产物隔离:
    def test_不落仓库根output(self, tmp_path):
        """D8：产物落 ``<out>/samples`` 与 ``<out>/views``，
        绝不碰仓库根的 ``output/``（存量目录）。"""
        _write_batch(tmp_path, _archive())
        service = Synthesis(tmp_path, "semantic")
        service.build_samples()
        service.build_views()
        assert (tmp_path / "samples").is_dir()
        assert (tmp_path / "views").is_dir()
        # 默认根（DEFAULT_ROOT）下是 trajectory_pipeline/output/，
        # 由 builder/views 的 Test产物根 盯，不在这里重复断言。

    def test_跑完check_archives仍认得这批(self, tmp_path):
        """build 之后门禁还认这批档案——选档口径没被 builder 改窄。"""
        from trajectory_pipeline.executor.integrity import check_root
        _write_batch(tmp_path, _archive())
        Synthesis(tmp_path, 'semantic').build_samples()
        rep = check_root(tmp_path)
        assert len(rep.archives) == 1


class Test旧面默认不重建:
    """旧面是只读存量（owner 裁定 **2026-11-10**）：**默认不重渲染**。

    清理过的 legacy 池不该自己长回来——而「没重建」必须**看得见**，
    否则「池里 legacy 为空」会被读成「旧面不存在」。
    """

    def test_默认不重建旧面(self, tmp_path):
        _write_batch(tmp_path, _archive(),
                     _archive(task_id="T002", driver="camoufox"))
        report = Synthesis(tmp_path, "semantic").build_samples()
        assert report.total_legacy_skipped == 1
        assert not (tmp_path / "legacy").exists(), "旧面默认不重渲染"

    def test_显式include_legacy才重建(self, tmp_path):
        _write_batch(tmp_path, _archive(),
                     _archive(task_id="T002", driver="camoufox"))
        Synthesis(tmp_path, 'semantic', include_legacy=True).build_samples()
        legacy = tmp_path / "legacy" / "camoufox-1" / "samples"
        assert {p.name for p in legacy.glob("*.json")} == {"T002__a1.json"}


class Test复核档优先:
    """``build`` 读哪一份**由 ``select_archives`` 定**（复核档优先）。

    这里曾有一个**静默断裂**：重生成写复核档、build 自己 glob 原始档，
    于是「跑完重生成，P2 上一个字节都没变」——两条命令都绿。
    """

    def test_有复核档时读复核档(self, tmp_path):
        raw = _archive()
        fixed = _archive(title="功夫（人工复核过）")
        (tmp_path / "T001__a1.json").write_text(
            json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        (tmp_path / "T001__a1.reviewed.json").write_text(
            json.dumps(fixed, ensure_ascii=False), encoding="utf-8")
        Synthesis(tmp_path, 'semantic').build_samples()
        files = list((tmp_path / "samples").glob("*.json"))
        assert len(files) == 1, "同一份存档的两份文件只该切出一套样本"
        blob = json.loads(files[0].read_text(encoding="utf-8"))
        assert blob["title"] == "功夫（人工复核过）"
        # sample_id 里的 run_id **不带** ``.reviewed``——带上的话同一份存档
        # 在复核前后会产出两套 id，批次去重就失效了
        assert ".reviewed" not in blob["sample_id"]
        assert files[0].name == "T001__a1.json"


def _written_step():
    """一步**写成了**的 rationale——分代标记要靠它才算数（``""`` 不算任何一代）。"""
    return {"action": {"tool": "goto", "params": {"url": "https://s.test"},
                       "origin": "model", "target": None},
            "observation": _obs("https://s.test"), "error": "",
            "rationale": {"status": "written",
                          "rationale": {"text": "先打开搜索页", "conclusion": ""}}}


class Test分代报警:
    def test_混批时分别统计两代(self, tmp_path):
        """默认照样产出，但**必须出声**：混批训练的伤害在报表上
        只表现为「分数略有下降」。"""
        new = _archive(task_id="T001", steps=[_written_step()])
        new["_run"] = "a1"
        new["reflection"] = None
        old = _archive(task_id="T002", steps=[_written_step()])
        old["_run"] = "b1"
        _write_batch(tmp_path, new, old)
        report = Synthesis(tmp_path, "semantic").build_samples()
        assert report.total_pre_action == 1
        assert report.total_post_hoc == 1

    def test_rationale_era只收一代(self, tmp_path):
        new = _archive(task_id="T001", steps=[_written_step()])
        new["_run"] = "a1"
        new["reflection"] = None
        old = _archive(task_id="T002", steps=[_written_step()])
        old["_run"] = "b1"
        _write_batch(tmp_path, new, old)
        Synthesis(tmp_path, 'semantic').build_samples(era_filter='pre_action')
        names = sorted(p.name for p in (tmp_path / "samples").glob("*.json"))
        assert names == ["T001__a1.json"]
