"""精炼计划去重、预算和失败归因。"""
import json

import pytest

from trajectory_pipeline.refine.batch import execute_refine, plan_refine


def _body(seed: str, lines: int = 60) -> str:
    """一份多行正文；语义模式只要有候选就值得发请求。"""
    return "\n".join(f"{seed}第{i}行内容" for i in range(1, lines))


def _archive(bodies: list[str]) -> dict:
    return {
        "title": "测试任务",
        "steps": [
            {"action": {}, "observation": {"body_text": b}} for b in bodies
        ],
    }


def _write(tmp_path, name: str, archive: dict):
    p = tmp_path / name
    p.write_text(json.dumps(archive, ensure_ascii=False), encoding="utf-8")
    return p


class Test失败原因分类:
    """失败原因要**分类**报出来（H-39）——「失败 N 条」不说是谁在失败。"""

    def test_原因只取前缀不取全文(self):
        from trajectory_pipeline.refine.batch import _refine_reason_head

        assert _refine_reason_head("http:401") == "http:401"
        assert _refine_reason_head("circuit:open") == "circuit"
        assert _refine_reason_head("transport:ConnectError") == "transport"
        assert _refine_reason_head("budget:max_tokens 用尽") == "budget"
        assert _refine_reason_head("动作目标没保住") == "模型质量"
        assert _refine_reason_head("") == "未记录原因"

    def test_模型质量类不带正文片段(self):
        """模型质量类的错误文本可能带页面正文 ⇒ 分类里不许回显它。"""
        from trajectory_pipeline.refine.batch import _refine_reason_head

        head = _refine_reason_head("行号越界: 正文里没有第 999 行 «机密内容»")
        assert head == "模型质量"
        assert "密" not in head


@pytest.mark.parametrize("seeds,expected", [("aa", 1), ("ab", 2), ("a", 1)])
def test_plan_counts_unique_candidates(tmp_path, seeds, expected):
    path = _write(tmp_path, "T001__run.json", _archive([_body(s) for s in seeds]))
    plan = plan_refine([path], semantic=True)
    assert plan.estimated_calls == expected
    assert list(tmp_path.iterdir()) == [path]


def test_budget_exhaustion_does_not_publish_partial_archive(tmp_path):
    path = _write(tmp_path, "T001__run.json", _archive([_body("a"), _body("b")]))
    plan = plan_refine([path], semantic=True)
    out = tmp_path / "refined"
    class Offline:
        def chat(self, *_args, **_kwargs):
            return None

    report = execute_refine(plan, client=Offline(), out_dir=out, max_calls=1)
    assert report.budget_hit and report.written == 0
    assert not list(out.glob("*.json"))
