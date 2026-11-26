# -*- coding: utf-8 -*-
"""词项初筛（kb_retrieval.terms）的离线测试：不联网、不调真模型。"""

import sqlite3

import pytest

from kb_ingest.index_table import _norm
from kb_retrieval import terms
from kb_retrieval.retriever import PageRef

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _make_db(path):
    conn = sqlite3.connect(str(path))
    conn.executescript(
        "CREATE TABLE pages (canonical TEXT PRIMARY KEY, page_path TEXT, page_type TEXT, "
        "degree INTEGER, definition TEXT, aliases TEXT, links TEXT, sources TEXT);"
        "CREATE TABLE alias_index (norm TEXT, canonical TEXT);"
    )
    rows = [
        ("RAG", "概念/RAG.md", "concept", 12, "检索增强生成：先检索资料再让模型作答。",
         '["rag", "检索增强生成"]'),
        ("Embedding", "概念/Embedding.md", "concept", 9, "把文字变成数字向量，便于算相似度。",
         '["向量化", "嵌入"]'),
        ("多智能体", "概念/多智能体.md", "concept", 15, "多个智能体分工协作完成任务的形态。",
         '[]'),
    ]
    for canonical, path_, ptype, degree, definition, aliases in rows:
        conn.execute(
            "INSERT INTO pages VALUES (?,?,?,?,?,?, '[]', '[]')",
            (canonical, path_, ptype, degree, definition, aliases),
        )
        import json

        names = [canonical, *json.loads(aliases)]
        for name in names:
            conn.execute("INSERT INTO alias_index VALUES (?,?)", (_norm(name), canonical))
    conn.commit()
    conn.close()


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "index.db"
    _make_db(path)
    return path


def test_extract_query_terms_keeps_nouns_drops_function_words():
    got = terms.extract_query_terms("把文字变成数字，好算相似度")
    assert "文字" in got and "数字" in got and "相似度" in got
    assert "把" not in got and "变成" not in got
    # 第二层（宽松分词）要把被词性白名单误杀的名词捡回来
    assert "相似度" in got


def test_extract_query_terms_dedupes_and_keeps_order():
    got = terms.extract_query_terms("RAG 和 RAG 的区别，RAG 是什么")
    assert got.count("RAG") == 1


def test_keyword_hits_scores_first_full_then_weak(db):
    refs = terms.keyword_hits(["RAG"], db_path=db)
    assert refs and refs[0].canonical == "RAG"
    assert refs[0].score == pytest.approx(1.0)
    assert refs[0].via == "term-index"


def test_keyword_hits_uses_alias(db):
    refs = terms.keyword_hits(["检索增强生成"], db_path=db)
    assert refs[0].canonical == "RAG"


def test_vector_hits_maps_score_and_via():
    names = ["RAG", "Embedding"]
    matrix = [[1.0], [0.0]]

    def fake_search(queries, names_, matrix_, top_k=2):
        return [[("Embedding", 0.83)], []]

    refs = terms.vector_hits(["把文字变成数字"], names, matrix, search=fake_search)
    assert refs[0].canonical == "Embedding"
    assert refs[0].via == "term-vector"
    assert refs[0].score == pytest.approx(0.6 * 0.83, abs=1e-3)


def test_merge_hits_keeps_best_and_fills_path():
    kw = [PageRef("RAG", "概念/RAG.md", "concept", 1.0, "term-index")]
    vec = [PageRef("RAG", "", "", 0.5, "term-vector"), PageRef("Embedding", "", "", 0.6, "term-vector")]
    merged = terms.merge_hits([kw, vec])
    assert [r.canonical for r in merged] == ["RAG", "Embedding"]
    assert merged[0].score == pytest.approx(1.0)
    assert merged[0].page_path == "概念/RAG.md"


def test_initial_candidates_reports_unmatched_terms(db):
    got = terms.initial_candidates("量子纠缠是什么", db_path=db)
    assert got.refs == []
    # 库外词会被 jieba 切成「量子 + 纠缠」——初筛只保证词进得来、候选为空
    assert "量子" in got.terms
    assert got.missed
    assert got.used is False and got.usage == {"input_tokens": 0, "output_tokens": 0}


def test_initial_candidates_matches_known_page(db):
    got = terms.initial_candidates("RAG 是什么", db_path=db)
    assert got.refs and got.refs[0].canonical == "RAG"
    assert got.missed == []


def test_initial_candidates_survives_missing_vector_file(db):
    got = terms.initial_candidates("RAG 是什么", db_path=db, vector_path=db.with_name("nope.npz"))
    assert got.refs and got.refs[0].canonical == "RAG"
    assert "实体向量不可用" in got.reason


def test_load_entities_parses_aliases(db):
    ents = {e["canonical"]: e for e in terms.load_entities(db)}
    assert ents["RAG"]["aliases"] == ["rag", "检索增强生成"]
    assert ents["RAG"]["degree"] == 12
    assert ents["多智能体"]["definition"].startswith("多个智能体")


def test_entity_criteria_contains_type_degree_definition_alias():
    crit = terms.entity_criteria([
        {"canonical": "RAG", "page_type": "concept", "degree": 12,
         "definition": "检索增强", "aliases": ["rag"]},
    ])
    assert crit["p0"].startswith("《RAG》（概念，连接 12）")
    assert "也叫：rag" in crit["p0"]


class _FakeProvider:
    name = "fake"

    def __init__(self, answer="p1", usage=None, fail_on=None):
        self.answer = answer
        self.usage = usage or {"input_tokens": 10, "output_tokens": 2}
        self.fail_on = fail_on
        self.calls = []
        self.questions = {}

    def last_questions(self):
        return self.questions

    def decide(self, state, questions, edges=None):
        self.calls.append(state)
        self.questions = questions
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise RuntimeError("boom")
        answers = {qid: {"choices": [self.answer],
                         "probabilities": {self.answer: 0.87}}
                   for qid in questions}
        return {"answers": answers, "usage": self.usage}


def _entities(n):
    return [{"canonical": f"E{i}", "page_path": f"概念/E{i}.md", "page_type": "concept",
             "degree": i, "definition": "定义", "aliases": []} for i in range(n)]


def test_refine_packs_batches_into_one_request():
    # 45 个实体 = 3 批（每批 20）；不逐批发请求，而是合成一次调用里的 3 个问题。
    provider = _FakeProvider(answer="p0")
    got = terms.refine_all_entities("随便问", provider=provider, entities=_entities(45))
    assert len(provider.calls) == 1
    assert len(provider.last_questions()) == 3
    assert {r.canonical for r in got.refs} == {"E0", "E20", "E40"}
    assert all(r.confidence == 0.87 for r in got.refs)
    assert got.used is True and got.degraded is False
    assert got.usage == {"input_tokens": 10, "output_tokens": 2}


def test_refine_splits_when_batches_exceed_question_cap():
    # 700 个实体 = 35 批 > 单次 32 问上限（W9 定数）→ 两次调用（32 + 3）。
    provider = _FakeProvider(answer="p0")
    got = terms.refine_all_entities("随便问", provider=provider, entities=_entities(700),
                                    max_select=50)
    assert len(provider.calls) == 2
    assert len(got.refs) == 35


def test_refine_caps_batches_for_debug():
    provider = _FakeProvider()
    got = terms.refine_all_entities("随便问", provider=provider, entities=_entities(45), max_batches=1)
    assert len(provider.calls) == 1
    assert len(got.refs) == 1


def test_refine_degrades_when_provider_raises():
    # 700 个实体 = 35 批 > 32 问 → 2 次调用；第 2 次失败 → 降级但保留第 1 次选出的 32 页。
    provider = _FakeProvider(answer="p0", fail_on=2)
    got = terms.refine_all_entities("随便问", provider=provider, entities=_entities(700),
                                    max_select=50)
    assert got.used is True and got.degraded is True
    assert "第 2 次调用决策失败" in got.reason
    assert len(got.refs) == 32


def test_refine_empty_library_does_not_call_model():
    provider = _FakeProvider()
    got = terms.refine_all_entities("随便问", provider=provider, entities=[])
    assert provider.calls == []
    assert got.reason == "索引库为空，无页面可筛"
