# -*- coding: utf-8 -*-
# ============== 测试：kb_search 包（RAG 线自己的检索底座）==============
# seam 说明：
#   seam   = kb_search 的公开接口：parse / direct_hits / Channel+fuse / compose_answer；
#   真实依赖 = KBIndexer 在 tmp 目录建的真索引（SQLite + FTS5），不 mock 数据库；
#   纯函数   = fuse / compose 直接构造通道与证据，验证打分规则与引用编号；
#   抓不到   = embedding 质量、Qdrant 侧行为、界面展示（分别由 tests/test_vector_*、
#              tests/test_web_api.py 与人工核验覆盖）。
#
# 运行：.venv/Scripts/python.exe -m pytest tests/test_kb_search.py -q

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import kb_search  # noqa: E402
from kb_indexer import KBIndexer  # noqa: E402

# W10 测试分账：本文件属于 RAG 线（kb_search 包/kb_answer/kb_agent）。
pytestmark = pytest.mark.rag_line

BODY = "# 智能客服系统\n\n客户需求调研显示，智能客服系统的响应时长需要控制在三秒以内。\n"
OTHER = "## 无关内容\n\n今天天气不错，适合出门散步，顺便买点水果。\n"


def _vault(tmp_path) -> Path:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "智能客服系统.md").write_text(BODY, encoding="utf-8")
    (vault / "其他笔记.md").write_text(OTHER, encoding="utf-8")
    return vault


def _build(tmp_path, vault) -> Path:
    db = tmp_path / "idx.db"
    indexer = KBIndexer(db_path=db, vault_root=vault,
                        chunking_config={"target_chars": 500, "merge_min": 0, "split_level": 2})
    try:
        indexer.build()
    finally:
        indexer.conn.close()
    return db


@pytest.fixture
def conn(tmp_path):
    db = _build(tmp_path, _vault(tmp_path))
    c = sqlite3.connect(str(db))
    c.row_factory = sqlite3.Row
    yield c
    c.close()


# ---------------- parse ----------------

def test_parse_returns_structured_query():
    parsed = kb_search.parse("智能客服系统的客户需求调研是什么")

    assert isinstance(parsed, kb_search.ParsedQuery)
    assert parsed.raw == "智能客服系统的客户需求调研是什么"
    assert parsed.keywords and "调研" in "".join(parsed.keywords)
    assert parsed.question_type in {"simple", "multi_hop", "semantic"}
    assert set(parsed.as_dict()) == {"raw", "keywords", "exact_terms", "question_type"}


# ---------------- direct_hits（真索引）----------------

def test_direct_hits_finds_page_by_title(conn):
    hits = kb_search.direct_hits(conn, kb_search.parse("智能客服系统"))

    assert hits
    assert hits[0]["rel_path"].endswith("智能客服系统.md")
    assert hits[0]["match_type"] in {"标题", "文件名", "全文分词", "全文精确"}
    assert hits[0]["is_evidence"] is True
    assert hits[0]["snippet"] and hits[0]["start_line"] >= 1


def test_direct_hits_never_carries_graph_expansion(conn):
    """RAG 线的边界：命中只来自文本/名字匹配，没有沿双链走出来的条目。"""
    hits = kb_search.direct_hits(conn, kb_search.parse("客户需求调研 智能客服"))

    assert hits
    assert all(hit["expand_via"] is None for hit in hits)


def test_direct_hits_respects_limit_and_filters(conn):
    parsed = kb_search.parse("智能客服系统")

    assert len(kb_search.direct_hits(conn, parsed, limit=1)) == 1
    assert kb_search.direct_hits(conn, parsed, note_type="不存在的类型") == []
    assert kb_search.direct_hits(conn, parsed, dir_prefix="不存在目录") == []
    assert kb_search.direct_hits(conn, parsed, dir_prefix="")


# ---------------- fuse（纯函数）----------------

def _hit(rel_path, text, start_line=1, match_type="全文精确"):
    return {
        "rel_path": rel_path,
        "abs_path": "/vault/" + rel_path,
        "title": rel_path,
        "note_type": "知识页",
        "is_evidence": True,
        "heading_path": "",
        "seq": 0,
        "start_line": start_line,
        "end_line": start_line + 2,
        "text": text,
        "match_type": match_type,
    }


def test_channel_decay_scales_whole_score():
    parsed = kb_search.parse("客户需求调研")
    base = _hit("a.md", "客户需求调研显示响应时长要控制。")
    scaled = _hit("b.md", "客户需求调研显示响应时长要控制。")

    fused = kb_search.fuse(parsed, [
        kb_search.Channel("全文", [base]),
        kb_search.Channel("双链扩展", [scaled], source="双链扩展", decay=0.5),
    ])
    scores = {e["rel_path"]: e["score"] for e in fused}

    assert scores["b.md"] == pytest.approx(scores["a.md"] * 0.5, abs=1e-3)
    assert [e["rel_path"] for e in fused] == ["a.md", "b.md"]


def test_vector_floor_drops_low_similarity():
    parsed = kb_search.parse("客户需求调研")
    vec = dict(_hit("v.md", "毫无关系的文本。"), score=0.10)

    kept = kb_search.fuse(parsed, [kb_search.Channel("向量", [vec], match_type="语义", vector=True)])
    dropped = kb_search.fuse(
        parsed,
        [kb_search.Channel("向量", [vec], match_type="语义", vector=True)],
        tuning={"vector_floor": 0.05},
    )

    assert kept == []
    assert len(dropped) == 1 and dropped[0]["vec_score"] == pytest.approx(0.10)


def test_coverage_reworks_generic_word_hits():
    """只命中泛词（「智能」）的片段，不能靠命中类型压过命中全部问题词的片段。"""
    parsed = kb_search.parse("智能客服客户需求调研")
    full = _hit("full.md", "客户需求调研显示智能客服响应时长要控制。", match_type="全文分词")
    generic = _hit("generic.md", "智能音箱的说明书。", match_type="标题")

    fused = kb_search.fuse(parsed, [kb_search.Channel("全文", [full, generic])])

    assert fused[0]["rel_path"] == "full.md"
    assert fused[0]["coverage"] > fused[1]["coverage"]


# ---------------- compose（纯函数）----------------

def test_compose_answer_without_evidence_says_insufficient():
    answer = kb_search.compose_answer(kb_search.parse("客户需求调研"), [])

    assert answer["answer_type"] == "证据不足"
    assert answer["citations"] == []
    assert "未找到足够依据" in answer["text"]


def test_compose_answer_numbers_citations_in_order():
    parsed = kb_search.parse("客户需求调研")
    evidence = [
        dict(_hit("a.md", "客户需求调研显示响应时长要控制。"), score=0.9, source="直接命中"),
        dict(_hit("b.md", "客户需求调研还提到知识库维护。", start_line=8), score=0.8,
             source="直接命中"),
    ]

    answer = kb_search.compose_answer(parsed, evidence)

    assert [c["n"] for c in answer["citations"]] == [1, 2]
    assert answer["text"].startswith("[1] ")
    assert answer["answer_type"] == "跨笔记归纳（综合 2 篇笔记）"
    assert answer["notes"]


def test_extract_sentences_prefers_question_words():
    sentences = kb_search.extract_sentences(
        "第一句无关内容。客户需求调研显示响应时长要控制。第三句也无关。",
        ["客户需求调研"],
        max_sentences=1,
    )

    assert sentences == ["客户需求调研显示响应时长要控制。"]
