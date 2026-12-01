# -*- coding: utf-8 -*-
"""W22：审计工具（只读库、只写报告、没领域不跑）。

模型调用被 monkeypatch 掉；库用临时 sqlite 造，报告落在 tmp_path。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

import kb_llm
from kb_ingest import noise_audit as N

pytestmark = pytest.mark.wiki_line

SCHEMA = """
CREATE TABLE pages (
    canonical TEXT PRIMARY KEY, page_path TEXT, page_type TEXT, degree REAL,
    definition TEXT, aliases TEXT NOT NULL DEFAULT '[]',
    links TEXT NOT NULL DEFAULT '[]', sources TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL DEFAULT '', backlinks TEXT NOT NULL DEFAULT '[]'
)
"""


def _db(tmp_path: Path, rows: list[tuple[str, str]]) -> Path:
    path = tmp_path / "idx.db"
    conn = sqlite3.connect(path)
    conn.execute(SCHEMA)
    for canonical, definition in rows:
        conn.execute(
            "INSERT INTO pages (canonical, page_path, page_type, degree, definition, links, sources)"
            " VALUES (?,?,?,?,?,?,?)",
            (canonical, f"概念/{canonical}.md", "concept", 2.0, definition,
             json.dumps(["甲"]), json.dumps([{"rel_path": "a.md", "start_line": 1, "end_line": 3}])),
        )
    conn.commit()
    conn.close()
    return path


def _silent(*_a, **_kw) -> None:
    return None


def test_audit_writes_jsonl_counts_and_unsure_for_missing(monkeypatch, tmp_path):
    """模型只回了 2 页 → 第 3 页必须落 unsure，不能悄悄消失（红线：零静默失败）。"""
    db = _db(tmp_path, [("宋体", "一种字体。"), ("序列", "按序排列的一列元素。"), ("杭州", "一座城市。")])

    def fake_chat(messages, cfg, **kw):
        assert "这个知识库" in messages[0]["content"] or "领域" in messages[0]["content"]
        return {"items": [
            {"canonical": "宋体", "verdict": "noise", "reason": "排版参数，不是论述对象"},
            {"canonical": "序列", "verdict": "keep", "reason": "被笔记专门讲"},
        ]}

    monkeypatch.setattr(kb_llm, "chat_completion", fake_chat)
    out = tmp_path / "report.jsonl"
    summary = N.audit(db, "技术研发库：讲框架与工程实践", out, progress=_silent)

    assert summary["total"] == 3
    assert (summary["keep"], summary["noise"], summary["unsure"]) == (1, 1, 1)
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
    # sqlite 的 ORDER BY 是字节序（不是拼音），这里只断言集合，不绑死顺序
    assert {x["canonical"] for x in lines} == {"杭州", "序列", "宋体"}
    by_name = {x["canonical"]: x for x in lines}
    assert by_name["杭州"]["verdict"] == "unsure" and "模型未给出" in by_name["杭州"]["reason"]
    assert by_name["宋体"]["verdict"] == "noise"
    assert by_name["序列"]["n_sources"] == 1 and by_name["序列"]["n_links"] == 1


def test_audit_creates_out_dir_and_never_writes_db(monkeypatch, tmp_path):
    db = _db(tmp_path, [("甲", "定义甲。"), ("乙", "定义乙。")])
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    mtime = db.stat().st_mtime

    monkeypatch.setattr(kb_llm, "chat_completion",
                        lambda m, c, **kw: {"items": [
                            {"canonical": "甲", "verdict": "keep", "reason": "专门讲到"},
                            {"canonical": "乙", "verdict": "noise", "reason": "顺带提及"}]})
    out = tmp_path / "deep" / "dir" / "report.jsonl"
    N.audit(db, "运营/营销库：讲活动与增长", out, progress=_silent)

    assert out.exists()
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    assert db.stat().st_mtime == mtime


def test_audit_requires_domain(tmp_path):
    db = _db(tmp_path, [("甲", "定义。")])
    with pytest.raises(ValueError) as exc:
        N.audit(db, "   ", tmp_path / "r.jsonl", progress=_silent)
    assert "必须有领域" in str(exc.value)
    assert N.main(["--db", str(db), "--out", str(tmp_path / "r.jsonl")]) == 2
    assert not (tmp_path / "r.jsonl").exists()


def test_audit_limit_and_token_estimate(tmp_path, monkeypatch):
    db = _db(tmp_path, [("甲", "a"), ("乙", "b"), ("丙", "c")])
    monkeypatch.setattr(kb_llm, "chat_completion",
                        lambda m, c, **kw: {"items": [
                            {"canonical": n, "verdict": "keep", "reason": "x"} for n in ("甲", "乙")]})
    out = tmp_path / "r.jsonl"
    summary = N.audit(db, "技术研发库", out, limit=2, progress=_silent)
    assert summary["total"] == 2
    assert N.estimate_tokens(2) == (180, 120)
