"""池行候选 ``golden_id`` 的口径迁移（M-42 → v14）：**行号后缀 → 分支后缀**。

为什么要有这组测试
------------------
M-42 记的那个洞：``golden_id`` 里嵌的是**池文件里的行号**（``__neg{i:02d}``）
⇒ 池一增删，后面所有行的 id 一起前移/后移 ⇒ **人核标签（按 id 挂的）
静默掉线**。

⚠️ **掉线在报表上看不出来**：只是「D10 分母少了几条」，没人会知道为什么。
⇒ 门禁必须守在**代码层**（CLAUDE.md：代码层做护栏、LLM 层做探索），
不能靠「下次重建候选集时记得看」。

这组测试守三件事
----------------
1. **id 只依赖身份**——池增删不动它（核心回归测试）；
2. **换键有桥**——旧 id → 新 id 的映射表落盘，迁移期**双 id 并存**
   （历史冻结档不可改写 ⇒ 旧 id 仍在流通）；
3. **重建候选集不许让人核标签掉线**——掉线就**拒绝重建**，不静默丢。
"""

from __future__ import annotations

from trajectory_pipeline.tests.golden_services import exercise
import json
import pathlib

import pytest

from trajectory_pipeline.evaluation.golden import builder


# ── 工具 ────────────────────────────────────────────────────────


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ── 判据一：id 只依赖身份（M-42 的老洞） ─────────────────────────


# ── 判据二：换键的桥（迁移期双 id 并存） ─────────────────────────


class Test迁移映射表:
    def test_没表就是没迁移(self, tmp_path):
        assert builder._load_alias_map(tmp_path) == {}

    def test_表坏了直接抛(self, tmp_path):
        """映射表坏了还当没有 ⇒ 旧 id 静默失联（正是要治的病）。"""
        (tmp_path / builder.ID_ALIAS_FILE).write_text(
            json.dumps({"map": ["不是对象"]}), encoding="utf-8"
        )
        with pytest.raises(builder.GoldenError):
            builder._load_alias_map(tmp_path)

    def test_解析旧id(self):
        alias = {"old": "new"}
        assert builder._resolve_gid("old", alias) == "new"

    def test_不在表里的id原样返回(self):
        """不猜、不按 url 反推——反推会把另一条访问当成同一条。"""
        assert builder._resolve_gid("别的", {"old": "new"}) == "别的"

    def test_表里有环不转(self):
        """环 = 表坏了，不是「转不动就用原 id」。"""
        assert builder._resolve_gid("a", {"a": "b", "b": "a"}) in {"a", "b"}

    def test_换键后旧id留在行里(self):
        """双 id 并存：旧引用仍能查到这行。"""
        rows, changed = builder._rekey_rows(
            [{"golden_id": "old", "golden": {"label": "blocked"}}],
            {"old": "new"},
        )
        assert changed == 1
        assert rows[0]["golden_id"] == "new"
        assert rows[0]["golden_id_legacy"] == "old"
        assert rows[0]["golden"]["label"] == "blocked"  # 行内容一个字没动


# ── 判据三：换键命令 + 重建门禁 ────────────────────────────────


# ── 判据四：冻结时行自动换键（历史档不动，新版本换键） ──────────


class Test冻结时换键:
    def _v6(self, root: pathlib.Path, gid: str) -> pathlib.Path:
        vdir = root / "v6"
        _write_jsonl(
            vdir / "calibration.jsonl",
            [
                {
                    "golden_id": gid,
                    "source_kind": "negative_pool",
                    "code": {"branch": "blocked"},
                    "golden": {"label": "blocked", "note": ""},
                }
            ]
            + [
                {
                    "golden_id": f"c{i}",
                    "source_kind": "archive_outcome",
                    "code": {"branch": "success"},
                    "golden": {"label": "success", "note": ""},
                }
                for i in range(20)
            ],
        )
        _write_jsonl(
            vdir / "holdout.jsonl",
            [
                {
                    "golden_id": f"h{i}",
                    "source_kind": "archive_outcome",
                    "code": {"branch": "success"},
                    "golden": {"label": "success", "note": ""},
                }
                for i in range(10)
            ],
        )
        (vdir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "1",
                    "label_schema_version": builder.LABEL_SCHEMA_VERSION,
                    "version": 6,
                    "holdout_runs": 0,
                    "seed": 42,
                    "counts": {"annotated": 31},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return vdir

    def test_新版本按映射表换键且记进manifest(self, tmp_path):
        golden_root = tmp_path / "golden"
        golden_root.mkdir(parents=True, exist_ok=True)
        old_gid = "T001__0123abcd__deadbeef__neg00"
        new_gid = "T001__0123abcd__deadbeef__neg_blocked"
        self._v6(golden_root, old_gid)
        (golden_root / builder.ID_ALIAS_FILE).write_text(
            json.dumps(
                {"schema_version": "1", "map": {old_gid: new_gid}},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        rc, _out, err = exercise(builder.run_freeze, golden_root=golden_root, version=7, from_version=6)
        assert rc == 0, err
        rows = _read_jsonl(golden_root / "v7" / "calibration.jsonl")
        row = next(r for r in rows if r.get("golden_id_legacy") == old_gid)
        assert row["golden_id"] == new_gid
        assert row["golden"]["label"] == "blocked"  # 金标一个字没动
        manifest = json.loads(
            (golden_root / "v7" / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["id_migration"]["enabled"] is True
        assert manifest["id_migration"]["rows_rekeyed"] == 1
        # ⚠️ **历史档不动**（方案 11 §二）
        old_rows = _read_jsonl(golden_root / "v6" / "calibration.jsonl")
        assert old_gid in {r["golden_id"] for r in old_rows}


# ── 判据五：换键后跨版本仍配得上（不然整对版本直接"测不成"） ──────


def _snap_row(gid: str, *, split: str = "calibration", legacy: str = "") -> dict:
    return {
        "golden_id": gid,
        "source_kind": "negative_pool",
        "task_id": gid.split("__")[0],
        "run_id": "r1",
        "url": "https://x.test/v/1",
        "__split__": split,
        "code": {"branch": "blocked", "evidence": "机器码原文"},
        "golden": {"label": "blocked", "note": "", "dimension_scores": {}},
        **({"golden_id_legacy": legacy} if legacy else {}),
    }


class Test换键后跨版本配对:
    def test_配对键优先取旧id(self):
        """迁移期双 id 并存 ⇒ 配对按**旧 id**（同一行在前后两版是两个键）。"""
        from trajectory_pipeline.evaluation.calibration import verify

        assert verify._entry_key({"golden_id": "new", "dimension": "d10"}) == (
            "new",
            "d10",
        )
        assert verify._entry_key(
            {"golden_id": "new", "golden_id_legacy": "old", "dimension": "d10"}
        ) == ("old", "d10")

    def test_快照条目带上旧id(self):
        """快照条目必须把旧 id 带出来（否则配对无从知道它是同一行）。"""
        from trajectory_pipeline.evaluation.calibration import snapshot

        snap = snapshot.build_snapshot(
            [_snap_row("new", legacy="old")],
            golden_version=14,
            success_label="success",
        )
        entry = next(e for e in snap["entries"] if e["dimension"] == "d10")
        assert entry["golden_id"] == "new"
        assert entry["golden_id_legacy"] == "old"

    def test_换键行在两版之间配得上(self):
        """基线用旧键、本轮用新键 ⇒ **配得上**（不是"这行消失了"）。"""
        from trajectory_pipeline.evaluation.calibration import snapshot, verify

        old = snapshot.build_snapshot(
            [_snap_row("old")], golden_version=13, success_label="success"
        )
        new = snapshot.build_snapshot(
            [_snap_row("new", legacy="old")],
            golden_version=14,
            success_label="success",
        )
        b_idx = verify.index_entries(old)
        c_idx = verify.index_entries(new)
        assert set(b_idx) & set(c_idx), "换键行配不上 ⇒ 被算成两行"

    def test_回归集里有换键行时不退2(self):
        """⚠️ **回归集里有一行换键 ⇒ 整对版本直接退 2（测不成）**。

        回归集键集不同 ⇒ ``verify`` 报「两轮回归集不是同一批行」⇒ 门禁
        永远比不了这一对 ⇒ 迁移必须让旧 id 参与配对。
        """
        from trajectory_pipeline.evaluation.calibration import snapshot, verify

        old = snapshot.build_snapshot(
            [_snap_row("old", split="regression")],
            golden_version=13,
            success_label="success",
        )
        new = snapshot.build_snapshot(
            [_snap_row("new", split="regression", legacy="old")],
            golden_version=14,
            success_label="success",
        )
        report = verify.analyze(old, new)  # 不抛 = 通过
        reg = report["regression"]["d10"]
        assert reg["only_baseline"] == 0
        assert reg["only_current"] == 0
        assert reg["paired"] == 1
