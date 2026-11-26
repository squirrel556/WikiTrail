# -*- coding: utf-8 -*-
"""测试：词项初筛接入召回层（第 2b 路）与决策层线索传递。"""

from kb_retrieval import retriever as R
from kb_retrieval import terms as T
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def test_from_terms_merges_keyword_and_vector(monkeypatch):
    monkeypatch.setattr(T, "keyword_hits", lambda ts, db_path=None, **kw: [
        R.PageRef("智能体", "概念/智能体.md", "concept", 1.0, "term-index")])
    monkeypatch.setattr(T, "vector_hits", lambda ts, names, matrix, **kw: [
        R.PageRef("RAG", "", "", 0.5, "term-vector")])
    monkeypatch.setattr(R.vectors, "load", lambda p: (["智能体", "RAG"], None))
    monkeypatch.setattr(R.Path, "exists", lambda self: True)

    refs = R.from_terms(["智能体", "RAG"], db_path="x.db")
    assert [r.canonical for r in refs] == ["智能体", "RAG"]
    assert [r.via for r in refs] == ["term-index", "term-vector"]


def test_from_terms_works_without_vector_file(monkeypatch):
    monkeypatch.setattr(T, "keyword_hits", lambda ts, db_path=None, **kw: [
        R.PageRef("RAG", "概念/RAG.md", "concept", 1.0, "term-index")])
    monkeypatch.setattr(R.Path, "exists", lambda self: False)

    refs = R.from_terms(["RAG"], db_path="x.db")
    assert [r.canonical for r in refs] == ["RAG"]


def test_from_terms_empty_terms_returns_empty():
    assert R.from_terms([], db_path="x.db") == []


def test_retrieve_skips_terms_route_when_not_given(monkeypatch):
    called = {"n": 0}

    def spy(ts, **kw):
        called["n"] += 1
        return []

    monkeypatch.setattr(R, "from_terms", spy)
    monkeypatch.setattr(R, "from_index", lambda q, db: [])
    monkeypatch.setattr(R, "from_graph", lambda seeds, db, limit=12: [])
    R.retrieve("随便", use_vector=False)
    assert called["n"] == 0
    R.retrieve("随便", use_vector=False, terms=["RAG"])
    assert called["n"] == 1


def test_confirm_passes_missed_terms_into_state():
    from kb_retrieval import confirm as C

    seen = {}

    class FakeProvider:
        name = "fake"

        def decide(self, state, questions, edges=None):
            seen.update(state)
            seen["questions"] = questions
            return {"answers": {"pick": {"choices": ["p0"]}, "relevant": {"noul": 0.9}},
                    "usage": {"input_tokens": 1, "output_tokens": 1}}

    refs = [R.PageRef("智能体", "概念/智能体.md", "concept", 0.7, "vector")]
    res = C.confirm("那个能自己干活的 AI", refs, provider=FakeProvider(), enabled=True,
                    missed_terms=["智能体"])
    assert seen["missed_terms"] == ["智能体"]
    assert res.used is True and [p.canonical for p in res.pages] == ["智能体"]
    assert "只选真正指同一个东西的" in seen["questions"]["pick"]["instructions"]


def test_confirm_omits_field_when_no_missed_terms():
    from kb_retrieval import confirm as C

    seen = {}

    class FakeProvider:
        name = "fake"

        def decide(self, state, questions, edges=None):
            seen.update(state)
            return {"answers": {"pick": {"choices": []}, "relevant": {"noul": 0.1}}}

    refs = [R.PageRef("智能体", "概念/智能体.md", "concept", 0.7, "vector")]
    C.confirm("随便问问", refs, provider=FakeProvider(), enabled=True)
    assert "missed_terms" not in seen
