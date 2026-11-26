# -*- coding: utf-8 -*-
"""Wiki 线独立模块的契约测试：kb_graph / kb_wiki_search / kb_citation。

这三块是「Wiki 不再借 kb_answer._fuse、engine.searcher、KBAgent._compose」后的替代品，
所以测试直接打它们的公共接口：图结构读得准、融合打分口径稳定、引用编造一律丢弃。
"""
import sqlite3

from kb_citation import cited_numbers, compose_with_citations
from kb_graph import LinkGraph
from kb_wiki_search import SOURCE_DECAY, VECTOR_FLOOR, WikiSearch, parse_terms
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _make_db(tmp_path):
    """造一个最小索引库：files / links 两张表就够图结构与融合用。"""
    db = tmp_path / "kb.db"
    con = sqlite3.connect(str(db))
    con.executescript(
        """
        CREATE TABLE files (id INTEGER PRIMARY KEY, rel_path TEXT, abs_path TEXT,
                            title TEXT, note_type TEXT, is_empty INTEGER, is_evidence INTEGER);
        CREATE TABLE links (file_id INTEGER, resolved_file_id INTEGER, status TEXT,
                            is_embed INTEGER, line_no INTEGER, target_name TEXT, alias TEXT);
        """
    )
    rows = [
        (1, "Wiki/甲.md", "/v/Wiki/甲.md", "甲", "知识页", 0, 1),
        (2, "Wiki/乙.md", "/v/Wiki/乙.md", "乙", "知识页", 0, 1),
        (3, "Wiki/锚点.md", "/v/Wiki/锚点.md", "锚点", "概念", 1, 0),
        (4, "Wiki/目录.md", "/v/Wiki/目录.md", "目录", "目录", 0, 0),
    ]
    con.executemany("INSERT INTO files VALUES (?,?,?,?,?,?,?)", rows)
    links = [
        # 甲 -> 乙（第 3 行），甲 -> 锚点（第 9 行）；乙 -> 锚点；目录 -> 甲
        (1, 2, "resolved", 0, 3, "乙", None),
        (1, 3, "resolved", 0, 9, "锚点", "锚"),
        (2, 3, "resolved", 0, 1, "锚点", None),
        (4, 1, "resolved", 0, 2, "甲", None),
        (2, 1, "unresolved", 0, 5, "甲", None),   # 未解析的链接不算图边
        (2, 1, "resolved", 1, 7, "甲", None),     # 嵌入的链接不算图边
    ]
    con.executemany("INSERT INTO links VALUES (?,?,?,?,?,?,?)", links)
    con.commit()
    con.close()
    return db


def _hit(**kw):
    """构造一条融合输入（片段级），默认是有证据资格的正文片段。"""
    base = {
        "rel_path": "Wiki/甲.md", "abs_path": "/v/Wiki/甲.md", "title": "甲",
        "note_type": "知识页", "is_empty": 0, "is_evidence": 1,
        "heading_path": "甲 > 一", "seq": 0, "start_line": 1, "end_line": 5,
        "text": "甲正文提到检索与融合", "match_type": "全文分词", "expand_via": None,
    }
    base.update(kw)
    return base


# ============== kb_graph ==============

def test_out_links_follows_resolved_links_in_line_order(tmp_path):
    graph = LinkGraph(_make_db(tmp_path))
    out = graph.out_links("Wiki/甲.md")
    assert [h["rel_path"] for h in out] == ["Wiki/乙.md", "Wiki/锚点.md"]
    assert [h["line_no"] for h in out] == [3, 9]
    assert out[1]["alias"] == "锚"


def test_out_links_ignores_unresolved_embedded_and_missing_pages(tmp_path):
    graph = LinkGraph(_make_db(tmp_path))
    # 乙 -> 甲 的两条边一条 unresolved、一条 is_embed=1，都不该出现；乙 -> 锚点 是正常边
    assert [h["rel_path"] for h in graph.out_links("Wiki/乙.md")] == ["Wiki/锚点.md"]
    assert graph.out_links("Wiki/不存在.md") == []


def test_backlinks_returns_source_pages(tmp_path):
    graph = LinkGraph(_make_db(tmp_path))
    backs = graph.backlinks("Wiki/锚点.md")
    assert sorted(h["rel_path"] for h in backs) == ["Wiki/乙.md", "Wiki/甲.md"]


def test_in_degrees_counts_resolved_backlinks(tmp_path):
    graph = LinkGraph(_make_db(tmp_path))
    deg = graph.in_degrees(["Wiki/甲.md", "Wiki/乙.md", "Wiki/锚点.md"])
    assert deg == {"Wiki/甲.md": 1, "Wiki/乙.md": 1, "Wiki/锚点.md": 2}
    assert graph.in_degrees([]) == {}


# ============== kb_wiki_search ==============

def test_parse_terms_drops_stopwords_single_chars_and_duplicates():
    terms = parse_terms("请问 什么是 混合检索 的 融合 排序？")
    # jieba 搜索模式会把「混合检索」切成分词粒度，这里只断言有效词进入、停用词与单字被挡
    assert {"混合", "检索", "融合", "排序"} <= set(terms)
    for bad in ("什么", "请问", "的"):
        assert bad not in terms
    assert len(terms) == len(set(terms))


def test_fuse_ranks_title_hit_above_body_hit(tmp_path):
    search = WikiSearch(_make_db(tmp_path), vector=None)
    title = _hit(title="混合检索", match_type="标题", rel_path="Wiki/甲.md")
    body = _hit(match_type="全文分词", rel_path="Wiki/乙.md", abs_path="/v/Wiki/乙.md")
    fused = search.fuse("混合检索 融合", [title, body])
    assert [h["rel_path"] for h in fused] == ["Wiki/甲.md", "Wiki/乙.md"]
    assert fused[0]["score"] > fused[1]["score"]


def test_fuse_marks_link_hits_as_double_link_with_decay(tmp_path):
    search = WikiSearch(_make_db(tmp_path), vector=None)
    fused = search.fuse("检索", [], link_hits=[_hit(rel_path="Wiki/乙.md")])
    assert fused[0]["source"] == "双链扩展"
    assert fused[0]["decay"] == SOURCE_DECAY["双链扩展"]
    assert fused[0]["channels"] == ["双链扩展"]


def test_fuse_vector_floor_filters_noise_but_keeps_strong_hit(tmp_path):
    search = WikiSearch(_make_db(tmp_path), vector=None)
    weak = search.fuse("检索", [], vector_hits=[_hit(score=VECTOR_FLOOR - 0.01)])
    strong = search.fuse("检索", [], vector_hits=[_hit(score=0.62)])
    assert weak == []
    assert strong[0]["vec_score"] == 0.62
    assert strong[0]["match_type"] == "语义"


def test_fuse_merges_same_fragment_from_text_and_vector(tmp_path):
    search = WikiSearch(_make_db(tmp_path), vector=None)
    fused = search.fuse("检索 融合", [_hit(match_type="全文精确")],
                        vector_hits=[_hit(score=0.5)])
    assert len(fused) == 1
    assert fused[0]["channels"] == ["全文", "语义"]
    assert fused[0]["text_score"] > 0 and fused[0]["vec_score"] == 0.5


def test_fuse_direct_hit_never_gets_downgraded(tmp_path):
    search = WikiSearch(_make_db(tmp_path), vector=None)
    fused = search.fuse("检索", [_hit()], link_hits=[_hit()])
    assert fused[0]["source"] == "直接命中"
    assert fused[0]["decay"] == 1.0


def test_evidence_skips_directory_pages_and_dedupes_keys(tmp_path):
    search = WikiSearch(_make_db(tmp_path), vector=None)
    search.retrieve = lambda q, limit=8: [
        _hit(rel_path="Wiki/甲.md", start_line=1),
        _hit(rel_path="Wiki/目录.md", is_evidence=0),
        _hit(rel_path="Wiki/甲.md", start_line=1),
        _hit(rel_path="Wiki/乙.md", start_line=1),
    ]
    keys = set()
    got = search.evidence("检索", keys)
    assert [(h["rel_path"], h["start_line"]) for h in got] == [
        ("Wiki/甲.md", 1), ("Wiki/乙.md", 1)]
    # 第二次调用：已进证据池的片段不再返回
    assert search.evidence("检索", keys) == []


def test_pages_dedupes_by_page_and_keeps_top_ranked(tmp_path):
    search = WikiSearch(_make_db(tmp_path), vector=None)
    search.retrieve = lambda q, limit=8: [
        _hit(rel_path="Wiki/甲.md", start_line=1, score=0.9),
        _hit(rel_path="Wiki/甲.md", start_line=20, score=0.5),
        _hit(rel_path="Wiki/目录.md", is_evidence=0, score=0.8),
        _hit(rel_path="Wiki/乙.md", start_line=1, score=0.3),
    ]
    pages = search.pages("检索", limit=5)
    assert [h["rel_path"] for h in pages] == ["Wiki/甲.md", "Wiki/乙.md"]
    assert pages[0]["start_line"] == 1


def test_vector_hits_without_vector_store_is_silently_empty(tmp_path):
    assert WikiSearch(_make_db(tmp_path), vector=None).vector_hits("检索") == []


# ============== kb_citation ==============

def _evidence(n, **kw):
    item = {
        "n": n, "title": f"标题{n}", "rel_path": f"Wiki/{n}.md", "abs_path": f"/v/Wiki/{n}.md",
        "heading_path": "页 > 节", "start_line": 10, "end_line": 20,
        "text": "原文" * 400, "match_type": "全义分词", "source": "直接命中",
        "expand_via": None, "score": 0.5,
    }
    item.update(kw)
    return item


def test_cited_numbers_drops_fabricated_numbers():
    evidence = [_evidence(1), _evidence(2)]
    assert cited_numbers("甲结论[1]，乙结论[9]", evidence) == [1]
    assert cited_numbers("", evidence) == []


def test_compose_keeps_only_valid_citations_and_carries_locators():
    evidence = [_evidence(1), _evidence(2)]
    result = compose_with_citations("问题", {"answer": "甲[1] 乙[2] 编造[7]"}, evidence)
    assert result["used_evidence"] == [1, 2]
    assert result["insufficient"] is False
    assert [c["rel_path"] for c in result["citations"]] == ["Wiki/1.md", "Wiki/2.md"]
    assert result["citations"][0]["start_line"] == 10


def test_compose_without_valid_citation_is_insufficient():
    result = compose_with_citations("问题", {"answer": "全部靠猜[5]"}, [_evidence(1)])
    assert result["insufficient"] is True
    assert result["citations"] == []


def test_compose_respects_explicit_insufficient_flag():
    result = compose_with_citations(
        "问题", {"answer": "知识库未找到足够依据", "insufficient": True}, [_evidence(1)])
    assert result["insufficient"] is True


def test_compose_truncates_evidence_sentences_to_limit():
    result = compose_with_citations(
        "问题", {"answer": "甲[1]"}, [_evidence(1)], text_limit=50)
    assert len(result["citations"][0]["sentences"][0]) == 50
