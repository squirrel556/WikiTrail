# -*- coding: utf-8 -*-
# ============== 测试：W7 cards_adapter（卡片层管线 -> /api/wiki 响应形状）==============
# 全部离线：FakeProvider 脚本化选卡、假 LLM 作答，不碰真实企业库与真实模型。
# 运行：.venv\Scripts\python.exe -m pytest tests/test_cards_adapter.py -q

import sqlite3

from kb_retrieval import cards as C
from kb_retrieval.cards import Card
from kb_retrieval.cards_adapter import (
    ANSWER_MAX_TOKENS,
    ANSWER_RETRIES,
    run_cards,
    to_cards_response,
)
from kb_retrieval.nav_adapter import RESULT_KEYS
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def make_cards_db(tmp_path):
    """最小企业库：2 张卡（微服务/RAG）+ 1 条证据笔记（双链指向微服务卡）+ 1 段 chunks。"""
    db_path = tmp_path / "cards.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE files (
            id INTEGER PRIMARY KEY, rel_path TEXT, title TEXT, note_type TEXT,
            summary TEXT, abs_path TEXT, is_evidence INTEGER DEFAULT 0
        );
        CREATE TABLE links (
            id INTEGER PRIMARY KEY, file_id INTEGER, resolved_file_id INTEGER
        );
        CREATE TABLE anchor_terms (file_id INTEGER, term_norm TEXT, in_degree INTEGER);
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY, file_id INTEGER, seq INTEGER, heading_path TEXT,
            start_line INTEGER, end_line INTEGER, text TEXT
        );
        """
    )
    files = [
        (1, "实体/微服务.md", "微服务", "实体", "微服务是一种架构风格。",
         "E:/tmp/实体/微服务.md", 0),
        (2, "概念/RAG.md", "RAG", "概念", "检索增强生成。", "E:/tmp/概念/RAG.md", 0),
        (3, "notes/ms-notes.md", "微服务实践笔记", "笔记", "",
         "E:/tmp/notes/ms-notes.md", 1),
    ]
    conn.executemany("INSERT INTO files VALUES (?,?,?,?,?,?,?)", files)
    conn.execute("INSERT INTO links (file_id, resolved_file_id) VALUES (3, 1)")
    conn.execute("INSERT INTO anchor_terms VALUES (1, 'MSA', 2)")
    conn.execute("INSERT INTO anchor_terms VALUES (2, '检索增强', 3)")
    conn.execute(
        "INSERT INTO chunks (file_id, seq, heading_path, start_line, end_line, text) "
        "VALUES (3, 1, '', 1, 3, ?)",
        ("微服务是把单体应用按业务边界拆成可独立部署小服务的架构风格。",),
    )
    conn.commit()
    conn.close()
    return db_path


class FakeProvider:
    """脚本化决策 provider：select_cards 只依赖 decide 协议。"""

    name = "fake"

    def __init__(self, script=None, fail=False):
        self.script = list(script or [])
        self.fail = fail
        self.calls = []

    def decide(self, state, questions, edges=None):
        self.calls.append(state)
        if self.fail:
            raise RuntimeError("决策接口炸了")
        if self.script:
            return self.script.pop(0)
        return {"answers": {}, "usage": {}}


def _fake_llm(messages, cfg):
    return {"action": "answer",
            "answer": "微服务是把单体应用按业务边界拆成可独立部署小服务的架构风格。[1]",
            "insufficient": False, "used_evidence": [1]}


def test_answer_budget_matches_eval_cards():
    """作答口径与 tools/eval_cards.py 实测对齐：3000 token + 2 次重试。"""
    assert ANSWER_MAX_TOKENS == 3000
    assert ANSWER_RETRIES == 2


def test_run_cards_end_to_end_offline(tmp_path):
    """一条龙：脚本选卡 -> 双链反查取证 -> 假 LLM 作答，产出 12 键完整响应。"""
    db = make_cards_db(tmp_path)
    provider = FakeProvider(script=[{
        "answers": {"b0": {"choices": ["p0"], "probabilities": {"p0": 0.98}}},
        "usage": {"input_tokens": 5},
    }])
    pick, resp = run_cards("微服务是什么", provider=provider, db_path=db,
                           llm=_fake_llm, cfg={})
    assert pick.cards and pick.cards[0].title == "微服务"
    assert set(resp.keys()) == set(RESULT_KEYS)
    assert resp["mode"] == "cards"
    assert resp["evidence"][0]["rel_path"] == "notes/ms-notes.md"
    assert resp["evidence"][0]["start_line"] == 1
    assert resp["evidence"][0]["source"] == "card"
    assert resp["answer"] is not None
    assert "[1]" in resp["answer"]["text"]
    assert resp["answer"]["insufficient"] is False
    assert resp["completeness"] == "完整"
    assert resp["decision_api"]["calls"] == 1
    assert resp["stop_reason"].startswith("卡片取证完成")
    assert [t["stage"] for t in resp["trace"]] == ["入口", "卡片选择", "引用证据", "取证说明"]


def test_run_cards_degraded_keeps_answer_none(tmp_path):
    """决策模型炸了 -> select_cards 降级 -> answer=None（由 kb_web 路由 RAG 补答）。"""
    db = make_cards_db(tmp_path)
    provider = FakeProvider(fail=True)
    pick, resp = run_cards("微服务是什么", provider=provider, db_path=db,
                           llm=_fake_llm, cfg={})
    assert pick.degraded is True
    assert resp["mode"] == "cards"
    assert resp["answer"] is None
    assert "降级" in resp["stop_reason"]
    assert resp["decision_api"]["error"]
    assert resp["completeness"] == "证据可能不完整"


def test_to_cards_response_no_evidence_marks_incomplete():
    """选了卡但反查没取到证据：stop_reason 说明未取到，answer 允许为 None。"""
    pick = C.CardPick(cards=[Card(key="实体/微服务.md", file_id=1, title="微服务",
                                  kind="实体", mentions=3, summary="",
                                  aliases=[])],
                      terms=["微服务"], used=True,
                      reason="卡片层：1 批 / 1 张卡 → 选中 1 张")
    resp = to_cards_response("微服务是什么", pick, [],
                             "卡片反查：1 张卡 → 0 条笔记 → 0 段证据", answer=None)
    assert resp["stop_reason"].startswith("未取到证据")
    assert resp["completeness"] == "证据可能不完整"
    assert resp["answer"] is None
    assert resp["directory"]["recall_source"].startswith("卡片选择")
