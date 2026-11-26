# -*- coding: utf-8 -*-
"""测试：候选决议流水线（本地初筛 → 全库精筛，可选决策确认）的行为契约。"""

import pytest

from kb_retrieval import terms as T
from kb_retrieval.retriever import PageRef

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _ent(name):
    return {"canonical": name, "page_path": f"概念/{name}.md", "page_type": "concept",
            "degree": 1, "definition": "", "aliases": []}


class FakeProvider:
    """按官方协议形状返回：每个答案都带 type，否则 validate_answers 判降级。"""
    name = "fake"

    def __init__(self, choices=None, raise_exc=None):
        self.choices = list(choices or [])
        self.raise_exc = raise_exc
        self.calls = 0

    def decide(self, state, questions, edges=None):
        self.calls += 1
        if self.raise_exc:
            raise self.raise_exc("boom")
        qid = "pick" if "pick" in questions else "match"
        return {"answers": {qid: {"type": "multi-choice", "choices": list(self.choices)},
                            "relevant": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 10, "output_tokens": 2}, "layers": []}


def _patch_init(monkeypatch, refs, terms=None, missed=None):
    monkeypatch.setattr(T, "initial_candidates", lambda q, **kw: T.TermCandidates(
        terms=list(terms or ["模型"]), refs=list(refs), missed=list(missed or [])))


def _patch_refine(monkeypatch, picked=("多智能体",)):
    calls = {"n": 0}

    def fake_refine(q, **kw):
        calls["n"] += 1
        return T.TermCandidates(terms=["AI"],
                                refs=[PageRef(n, "", "", 1.0, "term-all") for n in picked],
                                used=True, reason="全库精筛：12 批 / 223 页")

    monkeypatch.setattr(T, "refine_all_entities", fake_refine)
    return calls


def test_default_runs_initial_then_refine(monkeypatch):
    """默认不跑决策确认，直接初筛 → 精筛 → 合并（精筛选中的在前）。"""
    _patch_init(monkeypatch, [PageRef("人工智能", "", "", 1.0, "term-index")])
    calls = _patch_refine(monkeypatch)
    monkeypatch.setattr(T, "load_entities", lambda db: pytest.fail("默认不该读全库做确认"))

    got = T.resolve_candidates("一群 AI 分工协作", provider=FakeProvider(["p0"]))
    assert calls["n"] == 1
    assert [r.canonical for r in got.refs] == ["多智能体", "人工智能"]
    assert got.used is True and got.degraded is False
    assert "合并 2 候选" in got.reason


def test_union_keeps_refine_first(monkeypatch):
    _patch_init(monkeypatch, [PageRef("A", "", "", 1.0, "term-index"),
                              PageRef("B", "", "", 0.75, "term-index")])
    _patch_refine(monkeypatch, picked=("B", "C"))
    got = T.resolve_candidates("随便")
    assert [r.canonical for r in got.refs] == ["B", "C", "A"]


def test_use_model_false_skips_all_model_calls(monkeypatch):
    _patch_init(monkeypatch, [PageRef("RAG", "", "", 1.0, "term-index")])
    monkeypatch.setattr(T, "refine_all_entities", lambda *a, **kw: pytest.fail("不该调模型"))

    got = T.resolve_candidates("RAG 是什么", use_model=False)
    assert [r.canonical for r in got.refs] == ["RAG"]
    assert got.used is False
    assert "use_model=False" in got.reason


def test_confirm_strong_hit_short_circuits_refine(monkeypatch):
    """开回三级时，模型选中项本身是字面命中才算确认，省掉精筛。"""
    _patch_init(monkeypatch, [PageRef("智能体", "概念/智能体.md", "concept", 1.0, "term-index")])
    monkeypatch.setattr(T, "load_entities", lambda db: [_ent("智能体")])
    monkeypatch.setattr(T, "refine_all_entities", lambda *a, **kw: pytest.fail("不该走到精筛"))

    got = T.resolve_candidates("能自己干活的 AI", provider=FakeProvider(["p0"]), use_confirm=True)
    assert [r.canonical for r in got.refs] == ["智能体"]
    assert "字面命中" in got.reason
    assert got.usage["input_tokens"] == 10


def test_confirm_weak_pick_still_goes_to_refine(monkeypatch):
    _patch_init(monkeypatch, [PageRef("人工智能", "", "", 0.75, "term-vector")])
    monkeypatch.setattr(T, "load_entities", lambda db: [_ent("人工智能")])
    calls = _patch_refine(monkeypatch)

    got = T.resolve_candidates("一群 AI 分工协作", provider=FakeProvider(["p0"]), use_confirm=True)
    assert calls["n"] == 1
    assert [r.canonical for r in got.refs] == ["多智能体", "人工智能"]


def test_confirm_degraded_keeps_local_results(monkeypatch):
    _patch_init(monkeypatch, [PageRef("RAG", "", "", 1.0, "term-index")])
    monkeypatch.setattr(T, "load_entities", lambda db: [_ent("RAG")])
    monkeypatch.setattr(T, "refine_all_entities", lambda *a, **kw: pytest.fail("降级不该走精筛"))

    got = T.resolve_candidates("RAG 是什么", provider=FakeProvider(raise_exc=RuntimeError),
                               use_confirm=True)
    assert [r.canonical for r in got.refs] == ["RAG"]
    assert got.degraded is True
    assert "降级" in got.reason


def test_empty_merge_returns_no_pages(monkeypatch):
    _patch_init(monkeypatch, [])
    _patch_refine(monkeypatch, picked=())
    got = T.resolve_candidates("量子纠缠是什么")
    assert got.refs == []
    assert got.used is True
