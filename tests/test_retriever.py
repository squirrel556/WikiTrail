# -*- coding: utf-8 -*-
# ============== 测试：三路召回的合并与各路的边界 ==============
# 对应 T8 的契约：
#   - 三路各自返回候选，同名页面合并时只留一条、取最高分、保留所有来路
#   - 图扩展只走一跳，出链和入链都算
#   - 向量路对短查询不工作，且用相对阈值挡"模型也分不清"的情况
#
# 不加载真模型：向量那一路把 embed_texts 换成假实现。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_retriever.py -q

import pytest

from kb_ingest.index_table import build_index
from kb_retrieval import vectors
from kb_retrieval.retriever import PageRef, from_graph, from_index, from_vector, merge, retrieve
from kb_ingest.schema import RefinedGroup

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _g(canonical, aliases=None, *, type="concept", links=None):
    return RefinedGroup(canonical=canonical, aliases=aliases or [], type=type,
                        definition="定义", links=links or [], confidence=0.9)


BASE = {
    "大语言模型": _g("大语言模型", ["LLM"], links=["RAG"]),
    "RAG": _g("RAG", ["检索增强生成"], links=["大语言模型"]),
    "DeepSeek": _g("DeepSeek", type="entity"),
}


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "index.db"
    build_index(BASE, p)
    return p


# ---------------- 合并 ----------------


def test_merge_dedups_and_keeps_best_score():
    a = [PageRef("RAG", "概念/RAG.md", "concept", 1.0, "index")]
    b = [PageRef("RAG", "", "", 0.7, "vector")]
    merged = merge([a, b])
    assert len(merged) == 1
    assert merged[0].score == 1.0
    assert "index" in merged[0].via and "vector" in merged[0].via


def test_merge_keeps_first_seen_order():
    a = [PageRef("甲", "x", "concept", 0.9, "index"), PageRef("乙", "y", "concept", 0.8, "index")]
    assert [r.canonical for r in merge([a])] == ["甲", "乙"]


# ---------------- W3：合并不丢 confidence、元数据补齐不依赖分数分支 ----------------

def test_merge_preserves_confidence():
    """W3②：决策模型给的概率（confidence）不能在合并时丢。"""
    a = [PageRef("RAG", "概念/RAG.md", "concept", 0.75, "term-vector", confidence=0.42)]
    merged = merge([a])
    assert merged[0].confidence == 0.42


def test_merge_fills_page_fields_outside_score_branch():
    """W3②：page_path/page_type 补齐不该依赖「分数上涨」——低分来路也可能带元数据。"""
    a = [PageRef("RAG", "", "", 1.0, "index")]
    b = [PageRef("RAG", "概念/RAG.md", "concept", 0.75, "term-index")]
    merged = merge([a, b])
    assert merged[0].page_path == "概念/RAG.md"
    assert merged[0].page_type == "concept"


def test_merge_confidence_follows_winning_score():
    """W3②：分数被顶替时，confidence 跟着赢家走（对应同一个来路的把握）。"""
    a = [PageRef("RAG", "", "", 0.6, "term-vector", confidence=0.42)]
    b = [PageRef("RAG", "概念/RAG.md", "concept", 0.9, "term-index", confidence=0.95)]
    merged = merge([a, b])
    assert merged[0].score == 0.9 and merged[0].confidence == 0.95


# ---------------- 索引路 ----------------


def test_from_index_scores_exact_higher(db):
    """整句精确命中给满分，后面的包含匹配降一档。"""
    hits = from_index("检索增强生成", db)
    assert hits[0].canonical == "RAG"
    assert hits[0].score == 1.0


def test_from_index_long_sentence_token_hit_not_exact(db):
    """2026-11-21：长句里抽到一个词块（LLM）不算整句精确，只给弱分，交决策判断。
    否则「用 LLM 做一个 XX」会被 LLM 短路，正是 test B06 暴露的问题。
    """
    hits = from_index("一群 LLM 分工协作完成任务", db, limit=8)
    llm = [h for h in hits if h.canonical == "大语言模型"]
    assert llm and llm[0].score < 1.0       # 词块命中不再拿满分，不触发短路
    whole = from_index("LLM", db)
    assert whole[0].canonical == "大语言模型" and whole[0].score == 1.0


# ---------------- 图扩展 ----------------


def test_graph_expands_outgoing_links(db):
    seeds = [PageRef("大语言模型", "概念/大语言模型.md", "concept")]
    names = {r.canonical for r in from_graph(seeds, db)}
    assert "RAG" in names          # 大语言模型 → RAG（出链）


def test_graph_expands_incoming_links(db):
    """反方向也能找到：谁的双链里写了这一页。"""
    seeds = [PageRef("RAG", "概念/RAG.md", "concept")]
    names = {r.canonical for r in from_graph(seeds, db)}
    assert "大语言模型" in names


def test_graph_returns_nothing_without_seeds(db):
    assert from_graph([], db) == []


# ---------------- 向量路 ----------------


@pytest.fixture
def fake_embed(monkeypatch):
    """假 embedding：把文本映射成固定方向的二维向量，避免加载真模型。"""
    def _fake(texts):
        out = []
        for t in texts:
            if "大语言模型" in t or "LLM" in t:
                out.append([1.0, 0.0])
            elif "RAG" in t:
                out.append([0.0, 1.0])
            else:
                out.append([0.7, 0.7])
        return out

    monkeypatch.setattr("kb_vector.embed_texts", _fake)
    return _fake


def test_vector_skips_short_query(fake_embed):
    """两字以下不走向量——「序列」这类泛词跟谁都像。"""
    names = ["大语言模型", "RAG"]
    matrix = __import__("numpy").array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    assert vectors.search("值", names, matrix) == []


def test_vector_finds_semantic_neighbor(fake_embed):
    import numpy as np

    names = ["大语言模型", "RAG"]
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    hits = vectors.search("大型语言模型", names, matrix, top_k=2)
    assert hits and hits[0][0] == "大语言模型"


def test_searchable_guard_allows_english_words(fake_embed):
    """2026-11-25：换 1024 维多语言模型后，英文词能区分（LLM vs Git = 0.085），
    所以"纯英文不走向量"的旧禁令解除；只有 2 字母缩写和单字仍是噪音。"""
    assert vectors._is_searchable("LLM")            # 3 字母英文词：值得查
    assert vectors._is_searchable("NovaForge")
    assert vectors._is_searchable("那个 vector 数据库")   # 混排里也有英文词
    assert not vectors._is_searchable("AI")          # 2 字母缩写交给别名表精确匹配
    assert not vectors._is_searchable("值")           # 单字纯噪音
    assert not vectors._is_searchable("  ")


def test_vector_returns_empty_when_score_too_low(fake_embed):
    import numpy as np

    names = ["RAG"]
    matrix = np.array([[0.0, 1.0]], dtype="float32")
    # 查「大语言模型」→ 与大语言模型方向 [1,0] 对齐，与 RAG 的 [0,1] 正交，分数 0
    assert vectors.search("大语言模型", names, matrix) == []


# ---------------- 端到端 ----------------


def test_retrieve_without_vector(db):
    """关掉向量路时，索引 + 图扩展仍然能给出候选。"""
    hits = retrieve("LLM", db_path=db, use_vector=False)
    assert hits[0].canonical == "大语言模型"
    assert any(r.via.startswith("graph") for r in hits) or len(hits) >= 1


def test_retrieve_returns_empty_for_unknown(db):
    assert retrieve("量子纠缠", db_path=db, use_vector=False) == []
