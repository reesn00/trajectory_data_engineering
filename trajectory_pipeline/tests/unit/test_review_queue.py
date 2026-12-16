"""人工复核队列的测试。

重点不是"能不能抽出来"，而是**复核员拿到的东西够不够做判断**——
上下文不全的队列等于把判断责任转嫁给复核员却没有给材料，
那种队列会退化成"打开网址自己再看一遍"，也就没有存在意义。
"""

from __future__ import annotations

import json

import pytest

from trajectory_pipeline.executor.branches import BRANCH_LABELS
from trajectory_pipeline.executor.archive import CredentialLeak
from trajectory_pipeline.executor.review_queue import (
    AUTO_BY_INSUFFICIENT,
    AUTO_BY_PORTAL,
    REVIEW_BRANCHES,
    VERDICTS,
    VERDICTS_SUFFIX,
    ReviewQueueError,
    apply_verdicts,
    collect,
    extract_items,
    prefill,
    settle_same_site,
    verdicts_path_for,
    write_queue,
    write_verdicts,
)


def _archive(outcomes: list[dict], visits: list[dict] | None = None) -> dict:
    return {
        "task_id": "T001",
        "title": "功夫",
        "query": "功夫 在线观看",
        "outcomes": outcomes,
        "visits": visits if visits is not None else [],
        "ledger": {"total_sites": len(outcomes), "by_branch": {}},
    }


def _visit(url: str, *, landed: str | None = None, **obs) -> dict:
    base = {
        "url": url,
        "landed_url": landed or url,
        "success": False,
        "notes": [],
        "player_obs": {
            "url": landed or url,
            "page_title": "功夫 - 搜狐视频",
            "body_preview": "功夫 在线播放 高清完整版",
            "body_len": 4210,
            "degraded": [],
            "video_tag_count": 1,
            "iframe_count": 3,
            "interactive_elements": [
                {"ref": "e1", "tag": "button", "label": "立即播放"},
                {"ref": "e2", "tag": "a", "label": "第1集"},
            ],
            **obs,
        },
        "site_obs": None,
    }
    return base


class TestExtract:
    def test_只抽需人工的分支(self):
        arch = _archive([
            {"url": "a.com", "branch": "unresolved", "evidence": "x"},
            {"url": "b.com", "branch": "trailer_suspect", "evidence": "y"},
            {"url": "c.com", "branch": "no_play_control", "evidence": "z"},
            {"url": "d.com", "branch": None, "evidence": "ok"},
        ])
        items = extract_items(arch)
        assert [i.url for i in items] == ["a.com", "b.com"]

    def test_真负样本不进队列(self):
        """代码已给出确定性结论的，复核它们属于抽检，不是本队列的事。"""
        assert "no_play_control" not in REVIEW_BRANCHES
        assert "component_unverified" not in REVIEW_BRANCHES

    def test_带齐复核所需上下文(self):
        arch = _archive(
            [{"url": "https://tv.sohu.com/kan", "branch": "unresolved",
              "evidence": "未见 <video>（iframe=3）", "reached_play_page": True}],
            [_visit("https://tv.sohu.com/kan")],
        )
        it = extract_items(arch)[0]
        assert it.page_title == "功夫 - 搜狐视频"
        assert it.video_tag_count == 1
        assert it.iframe_count == 3
        assert it.elements and it.elements[0]["label"] == "立即播放"
        assert "iframe=3" in it.evidence
        assert it.reached_play_page

    def test_按landed_url关联观察(self):
        """点击后落地 URL 变了，观察得跟着落地那份，不是候选那份。"""
        arch = _archive(
            [{"url": "https://a.com/x", "branch": "unresolved", "evidence": "e"}],
            [_visit("https://a.com/x", landed="https://a.com/play/1")],
        )
        it = extract_items(arch)[0]
        assert it.landed_url == "https://a.com/play/1"

    def test_找不到观察时不崩(self):
        arch = _archive([{"url": "z.com", "branch": "unresolved", "evidence": "e"}])
        it = extract_items(arch)[0]
        assert it.page_title == "" and it.video_tag_count == 0

    def test_元素样本有上限(self):
        arch = _archive(
            [{"url": "u.com", "branch": "unresolved", "evidence": "e"}],
            [_visit("u.com", interactive_elements=[
                {"ref": f"e{i}", "tag": "a", "label": f"L{i}"} for i in range(200)
            ])],
        )
        assert len(extract_items(arch)[0].elements) == 25

    def test_带媒体探针信号(self):
        """阶段 1：media_signal / paywall_type / screenshots 带进队列供复核
        （来源 outcome/obs 可能尚未写入，缺失一律空串/空元组，不崩）。"""
        arch = _archive(
            [{"url": "u.com", "branch": "player_unverified", "evidence": "e",
              "question": "player.ok",
              "media_signal": "duration=0",
              "paywall_type": "preview",
              "screenshots": ["s3://bucket/u.png"]}],
            [_visit("u.com")],
        )
        it = extract_items(arch)[0]
        assert it.media_signal == "duration=0"
        assert it.paywall_type == "preview"
        assert it.screenshots == ("s3://bucket/u.png",)

    def test_缺探针字段不崩(self):
        arch = _archive([{"url": "u.com", "branch": "unresolved", "evidence": "e"}])
        it = extract_items(arch)[0]
        assert it.media_signal == ""
        assert it.paywall_type == ""
        assert it.screenshots == ()


class TestApplyVerdicts:
    def test_确认成功改为成功样本(self):
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "player.ok",
                          "evidence": "e", "reached_play_page": True}])
        out, st = apply_verdicts(arch, {"a.com": {"verdict": "confirm_success",
                                                  "reviewed_by": "张"}})
        rec = out["outcomes"][0]
        assert rec["branch"] is None
        assert rec["source"] == "human"
        assert rec["is_negative_sample"] is False
        assert st["confirm_success"] == 1

    def test_人裁改了分支标签也跟着改(self):
        """**标签是分支的中文名，改分支就得改标签。**

        不改 ⇒ 记录自相矛盾（「分支说内容损坏、标签却写着未判定」），
        而下游取的是**行内**的 ``branch_label`` ⇒ 矛盾一路传到 LS 的
        人核卡上。实测（2026-11-04）：``T011__78621699`` 被人裁成
        ``broken``，标签还留着「感知层未给出结论（fail-closed）」。
        """
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "player.ok", "evidence": "e",
                          "reached_play_page": True,
                          "branch_label": "感知层未给出结论（fail-closed）"}])
        out, _ = apply_verdicts(arch, {"a.com": {"verdict": "confirm_broken"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "broken"
        assert rec["branch_label"] == BRANCH_LABELS["broken"]

    def test_保留代码原始判定(self):
        """覆盖掉就永远测不出"人工与代码的分歧率"。"""
        arch = _archive([{"url": "a.com", "branch": "unresolved", "evidence": "e"}])
        out, _ = apply_verdicts(arch, {"a.com": {"verdict": "confirm_success"}})
        assert out["outcomes"][0]["branch_before_review"] == "unresolved"

    def test_确认失败按是否到达播放页分岔(self):
        arch = _archive([
            {"url": "reached.com", "branch": "unresolved", "evidence": "e",
             "question": "player.ok", "reached_play_page": True},
            {"url": "site.com", "branch": "unresolved", "evidence": "e",
             "question": "site.find_play_control", "reached_play_page": False},
        ])
        out, _ = apply_verdicts(arch, {
            "reached.com": {"verdict": "confirm_negative"},
            "site.com": {"verdict": "confirm_negative"},
        })
        assert out["outcomes"][0]["branch"] == "component_unverified"
        assert out["outcomes"][1]["branch"] == "no_play_control"

    def test_裁定为预告片(self):
        arch = _archive([{"url": "a.com", "branch": "trailer_suspect",
                          "question": "site.find_play_control",
                          "evidence": "e"}])
        out, st = apply_verdicts(arch, {"a.com": {"verdict": "trailer"}})
        assert out["outcomes"][0]["branch"] == "trailer_only"
        assert st["trailer"] == 1

    def test_待看与跳过不动分支(self):
        arch = _archive([{"url": "a.com", "branch": "unresolved", "evidence": "e"}])
        out, st = apply_verdicts(arch, {"a.com": {"verdict": "need_browser"}})
        assert out["outcomes"][0]["branch"] == "unresolved"
        assert out["outcomes"][0]["review_pending"] is True
        assert st["skipped"] == 1

    def test_未裁定保持原样(self):
        """不默认成功也不默认丢弃。"""
        arch = _archive([{"url": "a.com", "branch": "unresolved", "evidence": "e"}])
        out, st = apply_verdicts(arch, {})
        assert out["outcomes"][0] == arch["outcomes"][0]
        assert st["unreviewed"] == 1

    def test_未知裁定显式抛(self):
        arch = _archive([{"url": "a.com", "branch": "unresolved", "evidence": "e"}])
        with pytest.raises(ReviewQueueError, match="未知裁定"):
            apply_verdicts(arch, {"a.com": {"verdict": "looks_good_to_me"}})

    def test_记复核人与备注(self):
        arch = _archive([{"url": "a.com", "branch": "unresolved", "evidence": "e"}])
        out, _ = apply_verdicts(arch, {"a.com": {
            "verdict": "confirm_success", "reviewed_by": "李",
            "note": "播放器确实能播"}})
        rec = out["outcomes"][0]
        assert rec["reviewed_by"] == "李"
        assert rec["review_note"] == "播放器确实能播"

    def test_真负样本不被回填覆盖(self):
        """误填一个 url 就把 no_play_control 改成成功 = 静默毁掉负样本池。"""
        arch = _archive([{"url": "a.com", "branch": "no_play_control", "evidence": "e"}])
        out, st = apply_verdicts(arch, {"a.com": {"verdict": "confirm_success"}})
        assert out["outcomes"][0]["branch"] == "no_play_control"
        assert st["ignored"] == 1
        assert st["confirm_success"] == 0

    def test_成功样本不被回填改写(self):
        arch = _archive([{"url": "a.com", "branch": None, "evidence": "e"}])
        out, st = apply_verdicts(arch, {"a.com": {"verdict": "confirm_negative"}})
        assert out["outcomes"][0]["branch"] is None
        assert st["ignored"] == 1

    def test_verdicts枚举是闭合的(self):
        assert set(VERDICTS) == {"confirm_success", "confirm_negative",
                                 "confirm_not_play_site", "confirm_paywall",
                                 "confirm_login", "confirm_blocked",
                                 "confirm_collection_blocked",
                                 "confirm_broken", "confirm_partial_free",
                                 "trailer", "need_browser", "skip"}

    def test_不是播放站与确认看不了是两个分支(self):
        """**这一支存在的理由**。导航站首页（hao123.com）点了导航项也是
        「到了播放页」，若按 ``confirm_negative`` 的 ``reached`` 分岔就会被
        贴成 ``component_unverified``——语义相反，且它是真负样本会进池。"""
        arch = _archive([
            {"url": "hao123.com", "branch": "unresolved", "evidence": "e",
             "question": "select.play_sites", "reached_play_page": True},
            {"url": "iqiyi.com", "branch": "unresolved", "evidence": "e",
             "question": "player.ok", "reached_play_page": True},
        ])
        out, st = apply_verdicts(arch, {
            "hao123.com": {"verdict": "confirm_not_play_site"},
            "iqiyi.com": {"verdict": "confirm_negative"},
        })
        assert out["outcomes"][0]["branch"] == "not_play_site"
        assert out["outcomes"][0]["is_negative_sample"] is True
        assert out["outcomes"][0]["source"] == "human"
        assert out["outcomes"][1]["branch"] == "component_unverified"
        assert st["confirm_not_play_site"] == 1

    def test_不是播放站在新档分类判断点上也能贴(self):
        """方案 12 阶段 A1（2026-10-16）：``not_play_site`` 双产地——①
        ``select.play_sites``（老档）与 ①.5 ``classify.search_links``
        （A1 起新档）。单一归属按 REGISTRY 注册顺序后者覆盖前者，老档
        的合法回填会被误降级 site_verdict（实测踩过：本测试的镜像用例
        ``test_不是播放站与确认看不了是两个分支`` 曾因此红）；复数核归属
        （:func:`questions.questions_of_branch`）后任一产地命中即合规。"""
        arch = _archive([
            {"url": "hao123.com", "branch": "unresolved", "evidence": "e",
             "question": "classify.search_links", "reached_play_page": False},
        ])
        out, st = apply_verdicts(
            arch, {"hao123.com": {"verdict": "confirm_not_play_site"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "not_play_site"
        assert rec["is_negative_sample"] is True
        assert rec["source"] == "human"
        assert st["confirm_not_play_site"] == 1
        assert st["off_question"] == 0

    def test_不是播放站是真负样本(self):
        """``not_play_site`` 不在 ``NON_SAMPLE_BRANCHES`` 里，所以这一档
        入池。守卫写死，避免将来有人把它挪进「没判出来」那三支。"""
        from trajectory_pipeline.executor.branches import NON_SAMPLE_BRANCHES
        assert "not_play_site" not in NON_SAMPLE_BRANCHES

    def test_付费墙单独成支(self):
        """优酷《功夫》页**有控件有播放器**，只卡在「立即购买/升SVIP」。
        贴 ``component_unverified`` 会说成「控件没渲染」，贴
        ``not_play_site`` 更是反的——优酷**就是**《功夫》的可观看站。"""
        from trajectory_pipeline.executor.branches import NON_SAMPLE_BRANCHES
        arch = _archive([
            {"url": "youku.com", "branch": "unresolved", "evidence": "e",
             "question": "player.ok", "reached_play_page": True},
        ])
        out, st = apply_verdicts(
            arch, {"youku.com": {"verdict": "confirm_paywall"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "subscription_wall"
        assert rec["is_negative_sample"] is True
        assert rec["source"] == "human"
        assert st["confirm_paywall"] == 1
        assert "subscription_wall" not in NON_SAMPLE_BRANCHES

    def test_付费墙分支名在注册表里(self):
        """分支 id 必须与 :data:`branches.BRANCH_LABELS` 一致，否则
        ``report`` 渲染成空白、``ledger.by_branch`` 与报表对不上。"""
        from trajectory_pipeline.executor.branches import BRANCH_LABELS
        assert "subscription_wall" in BRANCH_LABELS

    # ── 2026-10-12 阶段 1：②/④ payload 细分的人工裁定 ──────────────
    def test_确认登录墙落login_required(self):
        """② 的细分：登录后可免费看，agent 无登录态。归属 site.is_reachable。"""
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "site.is_reachable", "evidence": "e"}])
        out, st = apply_verdicts(arch, {"a.com": {"verdict": "confirm_login"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "login_required"
        assert rec["is_negative_sample"] is True
        assert rec["source"] == "human"
        assert st["confirm_login"] == 1

    def test_确认登录墙跨判断点不贴(self):
        """④ 的 outcome 上裁「登录墙」不贴 branch——那是②的结论。"""
        arch = _archive([{"url": "a.com", "branch": "player_unverified",
                          "question": "player.ok", "evidence": "e"}])
        out, st = apply_verdicts(arch, {"a.com": {"verdict": "confirm_login"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "player_unverified"
        assert rec["site_verdict"] == "login_required"
        assert st["off_question"] == 1
        assert st["confirm_login"] == 1

    def test_确认环境阻断落blocked但不进池(self):
        """2026-10-26 · R1：``blocked`` 是采集侧账（
        :data:`branches.COLLECTION_SIDE_BRANCHES`）——人确认「被拦住了」
        不是「这里看不了」，所以 branch 照贴、``is_negative_sample`` 恒 False，
        另记 ``collection_status`` 把「人确认过」这句话留下来。"""
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "site.is_reachable", "evidence": "e"}])
        out, st = apply_verdicts(arch, {"a.com": {"verdict": "confirm_blocked"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "blocked"
        assert rec["is_negative_sample"] is False
        assert rec["collection_status"] == "blocked"
        assert st["confirm_blocked"] == 1

    def test_确认采集侧阻断只写collection_status不改branch(self):
        """``confirm_collection_blocked``：人确认的是「这次没进去」——
        原判是什么就还是什么，只多一条采集侧记账。"""
        arch = _archive([{"url": "a.com", "branch": "blocked",
                          "question": "site.is_reachable", "evidence": "e"}])
        out, st = apply_verdicts(
            arch, {"a.com": {"verdict": "confirm_collection_blocked",
                             "reviewed_by": "reesn"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "blocked"
        assert rec["is_negative_sample"] is False
        assert rec["collection_status"] == "blocked"
        assert rec["reviewed_by"] == "reesn"
        assert st["confirm_collection_blocked"] == 1
        assert st["collection_written"] == 1

    def test_blocked进复核队列(self):
        """**这是 R1 的另一半**：出负样本池 ≠ 没人看。只有人能回答
        「我进得去、agent 进不去」是不是站点性质。"""
        arch = _archive([{"url": "a.com", "branch": "blocked",
                          "question": "site.is_reachable", "evidence": "e"}])
        items = extract_items(arch)
        assert [i.branch for i in items] == ["blocked"]

    def test_确认内容损坏落broken(self):
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "site.is_reachable", "evidence": "e"}])
        out, st = apply_verdicts(arch, {"a.com": {"verdict": "confirm_broken"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "broken"
        assert rec["is_negative_sample"] is True
        assert st["confirm_broken"] == 1

    def test_确认部分免费落partial_free(self):
        """④ 的细分：有免费部分（试看/预告），完整内容需付费。"""
        arch = _archive([{"url": "a.com", "branch": "player_unverified",
                          "question": "player.ok", "evidence": "e"}])
        out, st = apply_verdicts(
            arch, {"a.com": {"verdict": "confirm_partial_free"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "partial_free"
        assert rec["is_negative_sample"] is True
        assert st["confirm_partial_free"] == 1

    def test_确认部分免费跨判断点降级(self):
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "site.is_reachable", "evidence": "e"}])
        out, _ = apply_verdicts(
            arch, {"a.com": {"verdict": "confirm_partial_free"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "unresolved"
        assert rec["site_verdict"] == "partial_free"

    def test_新增细分裁定全落在负样本池(self):
        """三个新裁定都要入池（描述带「负样本」），否则人工确认的
        负样本会静默丢出统计与训练信号。

        ⚠️ ``confirm_blocked`` **不在这一组**（2026-10-26 · R1）：它写的是
        采集侧账，描述里明说「不进负样本池」——所以断言改成「明说」，
        而不是「带负样本三个字」（「不进负样本池」也含这三个字，
        用它做判据会把相反的事判成合格）。"""
        for v in ("confirm_login", "confirm_broken", "confirm_partial_free"):
            assert "负样本" in VERDICTS[v], v
        assert "不进负样本池" in VERDICTS["confirm_blocked"]
        assert "不进负样本池" in VERDICTS["confirm_collection_blocked"]

    def test_新分支名在注册表与归属表里(self):
        """分支 id 必须登记在 BRANCH_LABELS；归属必须由 question_of_branch
        给出（登录/阻断/损坏 → site.is_reachable，部分免费 → player.ok）。"""
        from trajectory_pipeline.executor.branches import BRANCH_LABELS
        from trajectory_pipeline.perception.questions import question_of_branch
        assert {"login_required", "blocked", "broken",
                "partial_free"} <= set(BRANCH_LABELS)
        assert question_of_branch("login_required") == "site.is_reachable"
        assert question_of_branch("blocked") == "site.is_reachable"
        assert question_of_branch("broken") == "site.is_reachable"
        assert question_of_branch("partial_free") == "player.ok"

    def test_多产地分支复数归属(self):
        """方案 12 阶段 A1：双产地分支的两个判断点都要能查到——
        ``not_play_site``（① + ①.5）与 ``not_aggregator``（①B + ⑤）。
        单产地分支返回单元素、未知分支返回空列表（= 拒绝贴任何
        question）。"""
        from trajectory_pipeline.perception.questions import (
            questions_of_branch,
        )
        assert set(questions_of_branch("not_play_site")) == {
            "select.play_sites", "classify.search_links"}
        assert set(questions_of_branch("not_aggregator")) == {
            "select.aggregator_results", "site.is_aggregator"}
        assert questions_of_branch("login_required") == ["site.is_reachable"]
        assert questions_of_branch("no_such_branch") == []


class Test跨判断点:
    """**B 口径**：人工给的是**站点级**结论，outcome 是**决策单元级**的。

    跨判断点贴分支会造出决策树里不存在的 ``(question, branch)`` 组合，
    且破坏是静默的——实测 14 条触发 15 条 D-5 一票否决，
    门禁 ``test_d5_scorer::Test同源`` 当场红。
    """

    def test_归属不对就不动branch(self):
        """③ 的行贴 ② 的细分分支（``login_required``）——归属不对，不动 branch。

        ⚠️ **2026-10-21 换了例子**：原来这里用的是「③ 的行 + 付费墙裁定」，
        那时 ③ 不产 ``subscription_wall``。现在**③ 也会产**（②③ 的付费墙
        救济路径，单一真源 ``questions.PAYLOAD_FINE_BRANCHES``），所以那个
        组合已经**归属正确**、照贴分支（见下面的新用例）。归属不对的
        例子换成「③ 的行 + ② 的细分」——``login_required`` 只有 ② 一个产地。
        """
        arch = _archive([{"url": "youku.com", "branch": "unresolved",
                          "question": "site.find_play_control",
                          "evidence": "e"}])
        out, st = apply_verdicts(arch, {"youku.com": {"verdict": "confirm_login"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "unresolved"            # ← 分支没动
        assert rec["site_verdict"] == "login_required"
        assert "site.is_reachable" in rec["site_verdict_mismatch"]
        assert "site.find_play_control" in rec["site_verdict_mismatch"]
        assert st["off_question"] == 1
        assert st["confirm_login"] == 1

    def test_三的行也能贴订阅墙(self):
        """**2026-10-21 新增**：③ 也会产 ``subscription_wall``（付费墙救济
        路径），所以人工在③ 的行上裁定「这是付费墙」是**归属正确**的，
        应当照贴。

        这条与 :data:`trajectory_pipeline.perception.questions.PAYLOAD_FINE_BRANCHES`
        同源——那张表是归属校验与 D-5 决策树的**单一真源**，两处各留一份
        就会「一边放行、一边拒绝」。
        """
        arch = _archive([{"url": "youku.com", "branch": "unresolved",
                          "question": "site.find_play_control",
                          "evidence": "e"}])
        out, st = apply_verdicts(arch, {"youku.com": {"verdict": "confirm_paywall"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "subscription_wall"
        assert "site_verdict" not in rec
        assert st["off_question"] == 0
        assert st["branch_written"] == 1

    def test_人工结论仍然留得住可统计(self):
        """不改 branch 不等于丢掉结论——``review_verdict`` 照记。"""
        arch = _archive([{"url": "hao123.com", "branch": "unresolved",
                          "question": "site.is_reachable", "evidence": "e"}])
        out, _ = apply_verdicts(
            arch, {"hao123.com": {"verdict": "confirm_not_play_site"}})
        rec = out["outcomes"][0]
        assert rec["review_verdict"] == "confirm_not_play_site"
        assert rec["site_verdict"] == "not_play_site"
        assert rec["branch_before_review"] == "unresolved"

    def test_归属对了就照贴(self):
        arch = _archive([{"url": "youku.com", "branch": "unresolved",
                          "question": "player.ok", "evidence": "e"}])
        out, st = apply_verdicts(arch, {"youku.com": {"verdict": "confirm_paywall"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "subscription_wall"
        assert "site_verdict" not in rec
        assert st["off_question"] == 0

    def test_成功也核归属只能落player_ok(self):
        """**曾经写错的一条**：以为「成功」不归属任何判断点，于是无条件放行。
        实测被 D-5 否掉 15 条——``branch=None`` 的含义是「这次访问成功了」，
        而 outcome 记的是②/③ 就说明控制流在③停了（没走到④）。
        人确认「这站能看」给出的是「**代码漏判了正样本**」，不是「访问成功」。
        """
        off = _archive([{"url": "a.com", "branch": "unresolved",
                         "question": "site.is_reachable", "evidence": "e"}])
        rec = apply_verdicts(off, {"a.com": {"verdict": "confirm_success"}})[0][
            "outcomes"][0]
        assert rec["branch"] == "unresolved"
        assert rec["site_verdict"] == "success"

        on = _archive([{"url": "a.com", "branch": "unresolved",
                        "question": "player.ok", "evidence": "e"}])
        out, st = apply_verdicts(on, {"a.com": {"verdict": "confirm_success"}})
        assert out["outcomes"][0]["branch"] is None
        assert "site_verdict" not in out["outcomes"][0]
        assert st["off_question"] == 0

    def test_question为空时拒绝贴(self):
        """老存档压根没记是哪个判断点。「无法核对」不等于「可以贴」。"""
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "", "evidence": "e"}])
        out, _ = apply_verdicts(arch, {"a.com": {"verdict": "confirm_paywall"}})
        assert out["outcomes"][0]["branch"] == "unresolved"
        assert out["outcomes"][0]["site_verdict"] == "subscription_wall"


class Test同步访问成功:
    def test_确认成功翻visits的success(self):
        """outcome.branch=None 与 visits[].success 是同一件事的两个副本。
        只翻一处就留下 ``success=False 但 branch=None``——assembler 切样本
        时按 visits 判终止，于是切出来的样本带着一条「失败」outcome，
        D-5 把它读成「分支走错」（实测 15 条一票否决）。"""
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "player.ok", "evidence": "e"}],
                        [_visit("a.com")])
        assert arch["visits"][0]["success"] is False
        out, _ = apply_verdicts(arch, {"a.com": {"verdict": "confirm_success"}})
        assert out["outcomes"][0]["branch"] is None
        assert out["visits"][0]["success"] is True
        assert "review --apply" in out["visits"][0]["success_by_review"]

    def test_按landed_url也认(self):
        """outcome 的 url 记的是**结论形成处**，visit 的 url 是候选地址，
        重定向后两者不同。只按 url 匹配会一条都翻不到。"""
        arch = _archive([{"url": "landed.com", "branch": "unresolved",
                          "question": "player.ok", "evidence": "e"}],
                        [_visit("origin.com", landed="landed.com")])
        out, _ = apply_verdicts(arch, {"landed.com": {"verdict": "confirm_success"}})
        assert out["visits"][0]["success"] is True

    def test_不翻无关的visit(self):
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "player.ok", "evidence": "e"}],
                        [_visit("a.com"), _visit("b.com")])
        out, _ = apply_verdicts(arch, {"a.com": {"verdict": "confirm_success"}})
        assert out["visits"][0]["success"] is True
        assert out["visits"][1]["success"] is False

    def test_非成功裁定不翻(self):
        arch = _archive([{"url": "a.com", "branch": "unresolved",
                          "question": "player.ok", "evidence": "e"}],
                        [_visit("a.com")])
        out, _ = apply_verdicts(arch, {"a.com": {"verdict": "confirm_paywall"}})
        assert out["visits"][0]["success"] is False


class TestIO:
    def test_写出可回读(self, tmp_path):
        arch = _archive([{"url": "a.com", "branch": "unresolved", "evidence": "e"}],
                        [_visit("a.com")])
        items = extract_items(arch)
        p = tmp_path / "q.jsonl"
        assert write_queue(p, items) == 1
        row = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
        # ⚠️ **队列档不带裁定栏**（P0-4a）：它会被 `review --write` 覆盖写，
        # 裁定在这里就是「迟早被静默擦掉」；裁定唯一落点是 `*.verdicts.jsonl`。
        assert "verdict" not in row and "reviewed_by" not in row
        assert row["verdict_options"] == dict(VERDICTS)
        assert row["video_tag_count"] == 1
        assert row["media_signal"] == ""
        assert row["paywall_type"] == ""
        assert row["screenshots"] == []

    def test_collect跳过非法json(self, tmp_path):
        (tmp_path / "good.json").write_text(
            json.dumps(_archive([{"url": "a", "branch": "unresolved", "evidence": "e"}])),
            encoding="utf-8")
        (tmp_path / "bad.json").write_text("{ not json", encoding="utf-8")
        assert len(collect(tmp_path)) == 1

    def test_collect跳过review文件本身(self, tmp_path):
        """否则把队列当存档重跑会自我复制。"""
        (tmp_path / "a_review.jsonl").write_text("{}\n", encoding="utf-8")
        assert collect(tmp_path) == []

    def test_目录不存在显式抛(self, tmp_path):
        with pytest.raises(ReviewQueueError, match="不是目录"):
            collect(tmp_path / "nope")


class Test凭据闸门:
    """P1-4（审查 13 号）：本模块的两个落点都会把**人工输入**写进文件。

    - 队列档：证据摘要（正文预览 / 元素 / 链接）来自 P1，而人工也可能
      把它当手输入口改过；
    - 裁定档：``note`` 是复核员手输的。

    两者此前都没有扫描，而红线是「凭据不得提交、打包、复制到测试、文档
    或日志」——贴一个带 token 的 URL 就进产物，随后被推给 Label Studio。
    """

    SECRET = "https://u:p4ssw0rd@a.test/x"

    def test_队列档证据带凭据时拒绝写(self, tmp_path):
        arch = _archive(
            [{"url": "a.com", "branch": "unresolved", "evidence": "e"}],
            [_visit("a.com", body_preview=f"页面里有 {self.SECRET}")],
        )
        p = tmp_path / "q.jsonl"
        with pytest.raises(CredentialLeak):
            write_queue(p, extract_items(arch))
        assert not p.exists(), "命中凭据时不得留下任何文件"

    def test_裁定档的note带凭据时拒绝写(self, tmp_path):
        """``note`` 是**人手输的**，而裁定档是人工制品的唯一写入点。"""
        v = verdicts_path_for(tmp_path / "q.jsonl")
        with pytest.raises(CredentialLeak):
            write_verdicts(v, [{
                "url": "https://a.test/",
                "verdict": "confirm_success",
                "reviewed_by": "owner",
                "note": f"播放器地址要带 {self.SECRET} 才能打开",
            }])
        assert not v.exists()

    def test_干净的队列与裁定照常写(self, tmp_path):
        arch = _archive(
            [{"url": "a.com", "branch": "unresolved", "evidence": "e"}],
            [_visit("a.com")],
        )
        p = tmp_path / "q.jsonl"
        assert write_queue(p, extract_items(arch)) == 1
        v = verdicts_path_for(p)
        assert write_verdicts(v, [{
            "url": "https://a.test/", "verdict": "confirm_success",
            "reviewed_by": "owner", "note": "画面在放正片",
        }]) == 1

    def test_旧队列里已有的凭据不会炸掉抢救流程(self, tmp_path):
        """⚠️ **覆盖写前的抢救先于闸门**：旧队列里若已有凭据，
        ``_rescue_verdicts_from_queue`` → ``write_verdicts`` 会命中闸门。

        这时**拒绝**是对的行为（凭据红线不容商量），但报错要说出
        是抢救那一步拦的——否则读的人会以为是新队列有问题。
        """
        q = tmp_path / "q.jsonl"
        q.write_text(json.dumps({
            "url": f"https://a.test/{self.SECRET}",
            "verdict": "confirm_success",
            "reviewed_by": "owner",
        }, ensure_ascii=False) + "\n", encoding="utf-8")
        with pytest.raises(CredentialLeak):
            write_queue(q, [])


class TestVerdictsFile:
    """P0-4a：队列与裁定**分成两个文件**。

    实测的丢法不是「代码写错了」，而是 CLI 打印的指引叫人在**同一份文件**
    里填裁定 —— 而那份文件被 ``review --write`` **覆盖写**。重跑一次，
    人工判读全没，无提示、无备份。
    """

    def test_裁定档路径确定(self, tmp_path):
        q = tmp_path / "review_queue.jsonl"
        assert verdicts_path_for(q) == tmp_path / "review_queue.verdicts.jsonl"
        # 幂等：给它裁定档，还给同一份。
        v = verdicts_path_for(q)
        assert verdicts_path_for(v) == v

    def test_队列写拒绝对裁定的覆盖(self, tmp_path):
        """拿裁定档路径当队列写 ⇒ 当场抛，不动文件。

        这是唯一能挡「下一个写错路径的人」的地方：``write_queue`` 是覆盖写，
        放过一次就把人填的裁定整批变成队列行（裁定栏都没了）。
        """
        v = tmp_path / "review_queue.verdicts.jsonl"
        v.write_text('{"url": "a", "verdict": "confirm_success"}\n',
                     encoding="utf-8")
        with pytest.raises(ReviewQueueError, match="裁定档"):
            write_queue(v, [])
        assert "confirm_success" in v.read_text(encoding="utf-8")

    def test_只写非空裁定且只带裁定三栏(self, tmp_path):
        v = tmp_path / "q.verdicts.jsonl"
        n = write_verdicts(v, [
            {"url": "u1", "landed_url": "L1", "verdict": "confirm_success",
             "reviewed_by": "reesn", "note": "看了", "body_preview": "噪声"},
            {"url": "u2", "landed_url": "L2", "verdict": "",
             "reviewed_by": "", "note": ""},
        ])
        assert n == 1
        rows = [json.loads(x) for x in v.read_text(encoding="utf-8").splitlines()]
        assert rows == [{"url": "u1", "landed_url": "L1",
                         "verdict": "confirm_success",
                         "reviewed_by": "reesn", "note": "看了"}]

    def test_零裁定也落空档(self, tmp_path):
        """空档必须真的被写成空——否则上一次的裁定会留在盘上被当成这一次的。"""
        v = tmp_path / "q.verdicts.jsonl"
        write_verdicts(v, [{"url": "u", "verdict": "confirm_success"}])
        assert write_verdicts(v, [{"url": "u", "verdict": ""}]) == 0
        assert v.read_text(encoding="utf-8") == ""

    def test_队列重跑不擦裁定档(self, tmp_path):
        """**这条就是 P0-4a 的回归**：填完裁定 → 重跑 --write → 裁定还在。"""
        q = tmp_path / "review_queue.jsonl"
        items = extract_items(_archive(
            [{"url": "a.com", "branch": "unresolved", "evidence": "e"}],
            [_visit("a.com")]))
        write_queue(q, items)
        # 复核员在队列里填了裁定，--settle 抽到裁定档
        rows = [json.loads(x) for x in q.read_text(encoding="utf-8").splitlines()]
        rows[0].update(verdict="confirm_success", reviewed_by="reesn")
        write_verdicts(verdicts_path_for(q), rows)
        # 下一轮：队列被重建（--write 覆盖写）
        write_queue(q, items)
        # 裁定档不受影响
        v = verdicts_path_for(q)
        kept = [json.loads(x) for x in v.read_text(encoding="utf-8").splitlines()]
        assert kept[0]["verdict"] == "confirm_success"
        # 而队列已经回到「无裁定」
        fresh = json.loads(q.read_text(encoding="utf-8").splitlines()[0])
        assert "verdict" not in fresh


    def test_旧队列里的裁定在重跑前被抢出来(self, tmp_path):
        """P0-4a 收口：**第一**次按新流程重跑 `review --write` 也不能擦掉旧裁定。

        旧口径下裁定填在队列里。重跑 `--write` 会覆盖它——所以覆盖前先抽到
        裁定档。不抽的话，这个 bug 在**修完之后**还会再发生一次。
        """
        q = tmp_path / "review_queue.jsonl"
        q.write_text(json.dumps({"url": "u", "landed_url": "L",
                                 "verdict": "confirm_blocked",
                                 "reviewed_by": "reesn"}) + "\n",
                     encoding="utf-8")
        items = extract_items(_archive(
            [{"url": "a.com", "branch": "unresolved", "evidence": "e"}],
            [_visit("a.com")]))
        write_queue(q, items)
        v = verdicts_path_for(q)
        assert v.exists(), "旧裁定必须被抽到裁定档"
        kept = [json.loads(x) for x in v.read_text(encoding="utf-8").splitlines()]
        assert kept[0]["verdict"] == "confirm_blocked"

    def test_已有裁定档时不拿队列残影反盖(self, tmp_path):
        """裁定档才是最新的那一份——队列里的旧值是残影，不能反向覆盖它。"""
        q = tmp_path / "review_queue.jsonl"
        q.write_text(json.dumps({"url": "u", "verdict": "confirm_paywall"}) + "\n",
                     encoding="utf-8")
        v = verdicts_path_for(q)
        write_verdicts(v, [{"url": "u", "verdict": "confirm_success"}])
        write_queue(q, [])
        kept = [json.loads(x) for x in v.read_text(encoding="utf-8").splitlines()]
        assert kept[0]["verdict"] == "confirm_success"

    def test_裁定档后缀是常量(self):
        assert VERDICTS_SUFFIX == ".verdicts.jsonl"

def _row(url, *, elements=0, verdict="", **over):
    row = {"url": url, "landed_url": url, "elements": elements,
           "verdict": verdict, "reviewed_by": "", "note": ""}
    row.update(over)
    return row


class Test预填:
    """按证据形态预填，**只填空行**。

    这套规则是从一批 58 条零交互元素的复核里提炼的，那批的教训
    有硬反证：58 条里 24 条 ``video_tag_count=1``（页面上有 ``<video>``
    标签——这是「它是播放页」的**正证据**）、14 条标题逐字就是
    「功夫 - 电影 - 高清完整版在线观看 - 西瓜视频」。把它们贴成
    ``not_play_site`` 就是把**采集失败**写成业务负样本，而那会直接
    进池污染它——理由通顺、零报错。
    """

    def test_零元素进need_browser不是负分支(self):
        """``need_browser`` 的含义是「**暂不裁定**」，不是「这里看不了」。

        它与四个会落分支的裁定（``confirm_negative`` /
        ``confirm_not_play_site`` / ``confirm_paywall`` / ``trailer``）
        的区别是**唯一要紧的**区别：前三个直接进负样本池，池被污染
        之后没人会回头查是哪一批进去的。
        """
        rows = [_row("https://www.iqiyi.com/v_19rrk40ajc.html")]
        prefill(rows)
        assert rows[0]["verdict"] == "need_browser"
        landing = {v for v in VERDICTS if "负样本" in VERDICTS[v]}
        assert landing, "VERDICTS 应当有落负样本池的裁定作为对照"
        assert rows[0]["verdict"] not in landing

    def test_门户站进not_play_site(self):
        """域名本身就是结论，与采没采到元素无关。"""
        rows = [_row("https://www.hao123.com/", elements=0)]
        prefill(rows)
        assert rows[0]["verdict"] == "confirm_not_play_site"

    def test_有元素一个字都不改(self):
        rows = [_row("https://www.iqiyi.com/v_x.html", elements=30)]
        prefill(rows)
        assert rows[0]["verdict"] == "" and rows[0]["note"] == ""

    def test_不覆盖人的裁定(self):
        rows = [_row("https://a.com", verdict="confirm_success")]
        stats = prefill(rows)
        assert rows[0]["verdict"] == "confirm_success"
        assert rows[0]["reviewed_by"] == ""
        assert stats["（已填，未动）"] == 1

    def test_来源标auto不写人名(self):
        """复核档是人工裁定的正式载体。记成人名等于**伪造
        「人看过证据」**，而这批行一个都没人看过。"""
        rows = [_row("https://www.hao123.com/", elements=0),
                _row("https://www.iqiyi.com/v_x.html", elements=0)]
        prefill(rows)
        assert rows[0]["reviewed_by"] == AUTO_BY_PORTAL
        assert rows[1]["reviewed_by"] == AUTO_BY_INSUFFICIENT
        for r in rows:
            assert not any(ch.isalpha() and ord(ch) < 128 and ch.isupper()
                           for ch in r["reviewed_by"].split(":")[-1])


class Test同URL收敛:
    """同 URL 多行必须收敛成一个裁定。

    实测某个《功夫》页 8 行里 1 行零元素（被填成 ``need_browser``）、
    7 行有元素（证据指向付费墙）。裁定按 URL 应用，两档并存就是
    **后一行静默吃掉前一行**，而 ``--apply`` 照常成功、一行报错都没有。
    """

    def test_结论档压过没证据档(self):
        url = "https://www.iqiyi.com/v_19rrk40ajc.html"
        rows = [_row(url, elements=0, verdict="need_browser"),
                _row(url, elements=40, verdict="confirm_paywall")]
        assert settle_same_site(rows) == 1
        assert {r["verdict"] for r in rows} == {"confirm_paywall"}

    def test_反向顺序同样收敛(self):
        """判据不是「哪个在后」——那是文件顺序的副产物。"""
        url = "https://www.iqiyi.com/v_19rrk40ajc.html"
        rows = [_row(url, elements=40, verdict="confirm_paywall"),
                _row(url, elements=0, verdict="need_browser")]
        assert settle_same_site(rows) == 1
        assert {r["verdict"] for r in rows} == {"confirm_paywall"}

    def test_两个结论档冲突时不动(self):
        """分歧必须暴露给人看（CLAUDE.md 红线）。**不替人选一个**——
        挑一个就是猜，而这条裁定决定样本进不进训练集。"""
        url = "https://a.com"
        rows = [_row(url, verdict="confirm_success"),
                _row(url, verdict="confirm_paywall")]
        assert settle_same_site(rows) == 0
        assert rows[0]["verdict"] == "confirm_success"
        assert rows[1]["verdict"] == "confirm_paywall"

    def test_两个都没证据时取任一(self):
        url = "https://a.com"
        rows = [_row(url, verdict="need_browser"),
                _row(url, verdict="skip")]
        settle_same_site(rows)
        assert len({r["verdict"] for r in rows}) == 1

    def test_不同URL互不影响(self):
        rows = [_row("https://a.com", verdict="need_browser"),
                _row("https://b.com", verdict="confirm_success")]
        assert settle_same_site(rows) == 0
        assert rows[0]["verdict"] == "need_browser"

    def test_同步那行留痕(self):
        """被改过的那行必须写清为什么变——否则复核员看到自己的
        裁定变了，却查不出是谁按什么规则改的。"""
        url = "https://a.com"
        rows = [_row(url, verdict="need_browser", note="零交互元素"),
                _row(url, verdict="confirm_success")]
        settle_same_site(rows)
        assert "同步为 confirm_success" in rows[0]["note"]


# ══════════════════════════════════════════════════════════════════════
# 增量三十六：L6 自动派发（extract_from_browser_result / dispatch_l6）
# ══════════════════════════════════════════════════════════════════════


from dataclasses import dataclass

from trajectory_pipeline.executor.review_queue import (
    AUTO_QUEUE_SUBDIR,
    AUTO_QUEUE_FILENAME,
    AUTO_REVIEW_NOTES,
    REVIEW_BRANCHES,
    append_to_queue,
    auto_queue_path,
    dispatch_l6,
    extract_from_browser_result,
    extract_from_p1_archive,
)


@dataclass
class _SiteOutcome:
    """L5 仲裁输出 duck 替身——L6 派发只读 branch + evidence。"""

    branch: str | None
    evidence: str = "test evidence"


@dataclass
class _BrowserResult:
    """mediabrowse BrowserProbeResult duck 替身——L6 派发只读
    l5_outcome / note / body_excerpt / final_url。"""

    l5_outcome: _SiteOutcome | None = None
    note: str = ""
    body_excerpt: str = ""
    snapshot_excerpt: str = ""
    final_url: str = "https://v.qq.com/x/page/x.html"
    requested_url: str = "https://v.qq.com/x/page/x.html"


class TestExtractFromBrowserResult:
    """L6 派发的判据线——守住「哪些该进、哪些不进」。"""

    def test_L5_unresolved_入列(self):
        """L5 仲裁落 unresolved → L6 必进。这是主路径。"""
        r = _BrowserResult(l5_outcome=_SiteOutcome(branch="unresolved"))
        items = extract_from_browser_result(r, task_id="P036")
        assert len(items) == 1
        assert items[0].branch == "unresolved"
        assert items[0].task_id == "P036"
        assert items[0].reached_play_page is True

    def test_L5_trailer_suspect_入列(self):
        r = _BrowserResult(l5_outcome=_SiteOutcome(branch="trailer_suspect"))
        items = extract_from_browser_result(r, task_id="P036")
        assert len(items) == 1
        assert items[0].branch == "trailer_suspect"

    def test_L5_player_unverified_入列(self):
        r = _BrowserResult(l5_outcome=_SiteOutcome(branch="player_unverified"))
        items = extract_from_browser_result(r, task_id="P036")
        assert items[0].branch == "player_unverified"

    def test_L5_真负样本_不进(self):
        """broken / no_play_control / subscription_wall 等已下结论的
        不进 L6 复核队列——与人工导出 review_queue.REVIEW_BRANCHES 同源。

        ⚠️ ``blocked`` **不在这一组**（2026-10-26 · R1）：它是采集侧账，
        代码给不出「这是不是站点性质」的结论，正需要人看。
        """
        for branch in ("broken", "no_play_control", "subscription_wall",
                       "not_play_site", "partial_free"):
            r = _BrowserResult(l5_outcome=_SiteOutcome(branch=branch))
            assert extract_from_browser_result(r, task_id="P036") == [], branch

    def test_L5_blocked_进(self):
        r = _BrowserResult(l5_outcome=_SiteOutcome(branch="blocked"))
        assert [i.branch for i in extract_from_browser_result(
            r, task_id="P036")] == ["blocked"]

    def test_成功_不进(self):
        """branch=None = 成功。成功不需要复核。"""
        r = _BrowserResult(l5_outcome=_SiteOutcome(branch=None))
        assert extract_from_browser_result(r, task_id="P036") == []

    def test_fail_closed_兜底(self):
        """采集 / 仲裁层主动 fail-closed → L6 必进（AUTO_REVIEW_NOTES）。"""
        for note in AUTO_REVIEW_NOTES:
            r = _BrowserResult(note=note, final_url=f"https://x.com/{note}")
            items = extract_from_browser_result(r, task_id="P036")
            assert len(items) == 1, f"note={note} should dispatch"
            assert items[0].branch == "unresolved"
            assert note in items[0].degraded

    def test_非fail_closed_note_不进(self):
        """note 不在 AUTO_REVIEW_NOTES 且 L5 不在 REVIEW_BRANCHES → 不进。"""
        r = _BrowserResult(note="happy_path", l5_outcome=_SiteOutcome(branch=None))
        assert extract_from_browser_result(r, task_id="P036") == []

    def test_L5_branch_优先于_fail_closed(self):
        """L5 真负样本时不应被 fail-closed 规则二次触发——同一 URL 派两条会
        让复核队列同 URL 多行，需要 settle_same_site 又多一份负担。"""
        r = _BrowserResult(
            l5_outcome=_SiteOutcome(branch="broken"),
            note="credential_leak",
        )
        items = extract_from_browser_result(r, task_id="P036")
        # L5 真负样本不进；fail-closed 兜底也不进（已经被 L5 判完了）。
        # 但若 L5 没出而仅 note 命中 → 进；在这里 L5 出且非 REVIEW，故不入。
        assert items == []


class TestAppendToQueue:
    """L6 追加写的同 URL 去重 + jsonl 落地。"""

    def test_首次_追加正常(self, tmp_path):
        from trajectory_pipeline.executor.review_queue import ReviewItem

        path = tmp_path / "l6.jsonl"
        items = [
            ReviewItem(
                task_id="P036", url="https://a.com",
                landed_url="https://a.com/landed", branch="unresolved",
                evidence="e1",
                reached_play_page=False, page_title="",
                video_tag_count=0, iframe_count=0, body_preview="",
                degraded=(),
            ),
        ]
        w, s = append_to_queue(path, items)
        assert (w, s) == (1, 0)
        assert path.read_text(encoding="utf-8").count("\n") == 1

    def test_同_URL_二次跑不重复(self, tmp_path):
        from trajectory_pipeline.executor.review_queue import ReviewItem

        path = tmp_path / "l6.jsonl"
        items = [
            ReviewItem(
                task_id="P036", url="https://a.com",
                landed_url="https://a.com", branch="unresolved",
                evidence="e1",
                reached_play_page=False, page_title="",
                video_tag_count=0, iframe_count=0, body_preview="",
                degraded=(),
            ),
        ]
        append_to_queue(path, items)
        w, s = append_to_queue(path, items)
        assert (w, s) == (0, 1)
        # 文件仍只 1 行——不重复写，老行 verdict 不动。
        assert path.read_text(encoding="utf-8").count("\n") == 1

    def test_不同_URL_累加(self, tmp_path):
        from trajectory_pipeline.executor.review_queue import ReviewItem

        path = tmp_path / "l6.jsonl"
        items_a = [ReviewItem(task_id="P036", url="https://a.com",
                              landed_url="https://a.com",
                              branch="unresolved", evidence="eA",
                              reached_play_page=False, page_title="",
                              video_tag_count=0, iframe_count=0,
                              body_preview="", degraded=())]
        items_b = [ReviewItem(task_id="P036", url="https://b.com",
                              landed_url="https://b.com",
                              branch="trailer_suspect", evidence="eB",
                              reached_play_page=False, page_title="",
                              video_tag_count=0, iframe_count=0,
                              body_preview="", degraded=())]
        append_to_queue(path, items_a)
        w, s = append_to_queue(path, items_b)
        assert (w, s) == (1, 0)
        assert path.read_text(encoding="utf-8").count("\n") == 2

    def test_坏_JSON_老行_不阻断新追加(self, tmp_path):
        """已有坏行（人手动改坏的）不会让整文件读崩；append 仍按
        现有**合法** URL 集合去重。"""
        path = tmp_path / "l6.jsonl"
        path.write_text('{"landed_url": "https://a.com", "verdict": ""}\n'
                        '{not valid json\n', encoding="utf-8")
        from trajectory_pipeline.executor.review_queue import ReviewItem
        items = [ReviewItem(task_id="P036", url="https://b.com",
                            landed_url="https://b.com",
                            branch="unresolved", evidence="eB",
                            reached_play_page=False, page_title="",
                            video_tag_count=0, iframe_count=0,
                            body_preview="", degraded=())]
        w, s = append_to_queue(path, items)
        # 老行坏 → URL 集合失败被忽略；新行写入。
        assert (w, s) == (1, 0)
        # 验证文件至少有 1 条合法行：坏行 + 新行 → 至少 1 个 \\n。
        contents = path.read_text(encoding="utf-8").splitlines()
        assert any("landed_url" in line for line in contents)

    def test_空_items_零写(self, tmp_path):
        path = tmp_path / "l6.jsonl"
        w, s = append_to_queue(path, [])
        assert (w, s) == (0, 0)
        # 不创建空文件——「零派发」与「通道没接」必须分得开。
        assert not path.exists()


class TestAutoQueuePath:
    """默认落点解析——与 cli review --write 物理隔离。"""

    def test_默认路径独立于人工_queue(self, tmp_path):
        # 临时改 root：直接调 auto_queue_path(tmp_path) 验证子目录形态。
        p = auto_queue_path(tmp_path)
        assert AUTO_QUEUE_SUBDIR in str(p)
        assert AUTO_QUEUE_FILENAME == "l6_dispatch.jsonl"
        assert p.name == "l6_dispatch.jsonl"
        # 独立于人工 review/queue.jsonl（已有约定）。
        assert "review_auto" in str(p)
        assert "review/queue" not in str(p)


class TestDispatchL6:
    """hook 钩子的鸭子分发——两条路径都到 append。"""

    def test_BrowserResult_走_L5(self, tmp_path):
        r = _BrowserResult(l5_outcome=_SiteOutcome(branch="unresolved"))
        w, s = dispatch_l6(r, task_id="P036", queue_path=tmp_path / "q.jsonl")
        assert (w, s) == (1, 0)
        assert (tmp_path / "q.jsonl").exists()

    def test_P1_archive_走_extract_items(self, tmp_path):
        arch = {
            "task_id": "P036",
            "outcomes": [
                {"url": "https://a.com", "branch": "unresolved",
                 "evidence": "e1"},
                {"url": "https://b.com", "branch": "broken",
                 "evidence": "e2"},
            ],
            "visits": [
                {"url": "https://a.com", "landed_url": "https://a.com",
                 "player_obs": {"video_tag_count": 1, "iframe_count": 3,
                                "degraded": [], "page_title": "t"}},
            ],
        }
        w, s = dispatch_l6(arch, task_id="P036",
                           queue_path=tmp_path / "q.jsonl")
        # unresolved 进；broken 是真负样本不进。
        assert (w, s) == (1, 0)

    def test_RunRecord_dataclass_走_p1_archive(self, tmp_path):
        """run 路径 RunRecord dataclass 内存对象 → 鸭子进 p1_archive 路径。"""
        @dataclass
        class FakeRunRecord:
            task_id: str
            outcomes: list
            visits: list = None

            def __post_init__(self):
                if self.visits is None:
                    self.visits = []

        rec = FakeRunRecord(
            task_id="P036",
            outcomes=[{"url": "https://a.com", "branch": "unresolved",
                       "evidence": "e1"}],
        )
        w, s = dispatch_l6(rec, task_id="P036",
                           queue_path=tmp_path / "q.jsonl")
        assert (w, s) == (1, 0)

    def test_空_outcomes_不写(self, tmp_path):
        arch = {"task_id": "P036", "outcomes": [], "visits": []}
        w, s = dispatch_l6(arch, task_id="P036",
                           queue_path=tmp_path / "q.jsonl")
        assert (w, s) == (0, 0)
        assert not (tmp_path / "q.jsonl").exists()

    def test_未知形态_零派发(self, tmp_path):
        """既不是 BrowserResult 也不是 archive / RunRecord → 0 派发。"""
        w, s = dispatch_l6("not a queue", task_id="P036",
                           queue_path=tmp_path / "q.jsonl")
        assert (w, s) == (0, 0)


class TestExtractFromP1Archive:
    """P1 archive 形态薄包装——守住与 extract_items 同源 + 空 task_id 兜底。"""

    def test_空_task_id_零返回(self):
        arch = {
            "task_id": "",
            "outcomes": [
                {"url": "https://a.com", "branch": "unresolved",
                 "evidence": "e1"},
            ],
            "visits": [
                {"url": "https://a.com", "landed_url": "https://a.com",
                 "player_obs": {"video_tag_count": 1, "iframe_count": 0,
                                "degraded": [], "page_title": "t"}},
            ],
        }
        assert extract_from_p1_archive(arch) == []

    def test_正常_task_id_走_extract_items(self):
        arch = {
            "task_id": "P036",
            "outcomes": [
                {"url": "https://a.com", "branch": "unresolved",
                 "evidence": "e1"},
            ],
            "visits": [
                {"url": "https://a.com", "landed_url": "https://a.com",
                 "player_obs": {"video_tag_count": 1, "iframe_count": 0,
                                "degraded": [], "page_title": "t"}},
            ],
        }
        items = extract_from_p1_archive(arch)
        assert len(items) == 1
        assert items[0].branch == "unresolved"


class Test无题产地的终局形态:
    """**无 question 的行也要能裁**（2026-10-29 · Q-25 甲护栏落地后暴露）。

    ⚠️ 背景：Q-25 甲护栏（``executor/branches.py::terminal_shape_branch``）
    落的是**代码层对页面正文的事实核**（404 / 地区限制 / 验证码）⇒
    **不回答任何一道题** ⇒ 它写出来的行 **question 恒为空**（实测本批
    12 行 ``broken`` 全是空 question）。

    而 :func:`_fits` 原来有一条「question 为空时一律拒绝」⇒ **人裁不了
    执行层自己已经判出来的东西**：实测 28 行 kmslxsh 的 404 页卡在这儿
    ——代码判得出，人一裁就变成「只落 site_verdict、分支不动」⇒ 真负样本
    永远进不了池。

    而 D-5 早就接受 ``("", "broken")`` / ``("", "blocked")``（从
    ``executor.branches.TERMINAL_SHAPE_BRANCHES`` 推导）⇒ **两处口径必须
    一致**，否则就是同一个仓库里两套规矩（H-16 记的那类）。
    """

    def test_无题的unresolved能改判成broken(self):
        arch = _archive([{"url": "https://kmslxsh.com/v/31445/x.html",
                          "branch": "unresolved",
                          "evidence": "页面正文命中终局形态 not_found"}])
        out, st = apply_verdicts(arch, {
            "https://kmslxsh.com/v/31445/x.html": {
                "verdict": "confirm_broken", "reviewed_by": "reesn",
                "note": "现场复核：404 Not Found"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "broken"
        assert rec["is_negative_sample"] is True
        assert rec["source"] == "human"
        assert rec["branch_before_review"] == "unresolved"
        assert st["branch_written"] == 1
        assert st["off_question"] == 0

    def test_无题的判断点分支仍然拒收(self):
        """⚠️ **例外只给终局形态那两支**。

        ``not_play_site`` 说的是「**这个判断点**上判出了这个结论」⇒
        它**真的要归属到某道题** ⇒ 空 question 照样拒收（只落
        ``site_verdict``，分支不动）。放它进来会造出决策树里不存在的
        组合，而那种破坏在报告上看不出异常。
        """
        arch = _archive([{"url": "https://www.hao123.com/",
                          "branch": "unresolved", "evidence": "导航首页"}])
        out, st = apply_verdicts(arch, {"https://www.hao123.com/": {
            "verdict": "confirm_not_play_site"}})
        rec = out["outcomes"][0]
        assert rec["branch"] == "unresolved"
        assert rec["site_verdict"] == "not_play_site"
        assert st["off_question"] == 1
        assert st["branch_written"] == 0

    def test_叠加回填保留代码原判(self):
        """回填可以叠加，但 ``branch_before_review`` 记的必须是**代码原判**。

        ⚠️ ``blocked`` 在 ``REVIEW_BRANCHES`` 里 ⇒ 第一轮裁成 ``blocked``
        的行**第二轮还能再裁** ⇒ 那时 ``outcome["branch"]`` 已经是
        人改过的分支 ⇒ 不保留就会把「代码原判」抹成上一轮的人裁，
        「人工与代码的分歧率」从此不可测。
        """
        arch = _archive([{"url": "https://a.com/x.html",
                          "branch": "unresolved", "evidence": "e"}])
        first, _ = apply_verdicts(arch, {"https://a.com/x.html": {
            "verdict": "confirm_blocked", "reviewed_by": "reesn"}})
        second, _ = apply_verdicts(first, {"https://a.com/x.html": {
            "verdict": "confirm_broken", "reviewed_by": "李"}})
        rec = second["outcomes"][0]
        assert rec["branch"] == "broken"
        assert rec["branch_before_review"] == "unresolved"
