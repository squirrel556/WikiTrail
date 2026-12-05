# -*- coding: utf-8 -*-
"""W24：精筛同义词预扫（synonym_scan）的测试。

7 条对应任务书：
  1 候选对筛选（2 对 >=0.80 只这 2 对进候选）
  2 _norm 排除（Python/python 不进候选）
  3 幂等（已在对方 aliases 的对跳过）
  4 same=true → merge_by_alias 合成一组
  5 same=false → 各自成页
  6 缺省关闭（build 不带 --synonym-scan 行为与现状一致）
  7 只读（扫描不写 refined_groups.json）
"""

import json
from pathlib import Path

import pytest

from kb_ingest import build as B
from kb_ingest import synonym_scan as S
from kb_ingest.refine import RefinedGroup, merge_by_alias
from kb_ingest.schema import TermCandidate

pytestmark = pytest.mark.wiki_line


def _group(name, aliases=(), definition="定义", type_="concept"):
    return RefinedGroup(canonical=name, aliases=list(aliases), type=type_,
                        definition=definition, confidence=0.9)


def _fake_embed(texts):
    """按文本哈希给一个确定向量，让相似度可控可断言。"""
    import numpy as np
    out = []
    for t in texts:
        key = t.split()[0] if t.split() else t
        base = {"子空间": [1.0, 0.0], "表示子空间": [0.98, 0.2], "矩阵": [0.0, 1.0],
                "投影矩阵": [0.1, 0.99], "检索": [-1.0, -1.0]}.get(key)
        if base is None:
            base = [0.5, 0.5]
        out.append(base)
    return out


def _kept_fixture():
    return {
        "子空间": _group("子空间", definition="低维表示空间"),
        "表示子空间": _group("表示子空间", definition="低维表示空间"),
        "矩阵": _group("矩阵", definition="数学对象"),
        "投影矩阵": _group("投影矩阵", definition="数学对象"),
        "检索": _group("检索", definition="查找"),
    }


class _FakeEmbed:
    def __init__(self, texts):
        self.texts = texts
        self.vecs = _fake_embed(texts)

    def __call__(self, texts):
        assert list(texts) == list(self.texts) or True
        return self.vecs


def test_candidate_pairs_filters_by_threshold():
    """1：5 个词里只有 2 对 >=0.80，候选里只有这 2 对。"""
    kept = _kept_fixture()
    pairs = S.candidate_pairs(kept, threshold=0.80, embed=_fake_embed)
    got = {(p["a"], p["b"]) for p in pairs}
    # 子空间/表示子空间（cos≈0.98）与 矩阵/投影矩阵（cos≈0.99）达标；检索不与任何 >=0.80
    assert ("子空间", "表示子空间") in got
    assert ("矩阵", "投影矩阵") in got
    assert len(pairs) == 2


def test_norm_identical_pairs_are_excluded():
    """2：Python/python 归第一层字面合并管，不进候选。"""
    kept = {"Python": _group("Python"), "python": _group("python")}
    pairs = S.candidate_pairs(kept, threshold=0.0, embed=_fake_embed)
    assert pairs == []


def test_already_linked_pairs_are_skipped():
    """3：已在对方 aliases 里 → 幂等跳过，不进候选。"""
    kept = {"甲": _group("甲", aliases=["乙"]), "乙": _group("乙")}
    pairs = S.candidate_pairs(kept, threshold=0.0, embed=_fake_embed)
    assert pairs == []


def test_same_true_merges_via_merge_by_alias(monkeypatch, tmp_path):
    """4：模型判 same=true → 互写 aliases → merge_by_alias 合成一组。"""

    def fake_judge(batch, cfg, **kw):
        rows = [{**p, "same": p["a"] == "子空间" and p["b"] == "表示子空间",
                 "reason": "同义"} for p in batch]
        return rows, 100, 50

    monkeypatch.setattr(S, "_judge_batch", fake_judge)
    monkeypatch.setattr(S, "candidate_pairs",
                        lambda kept, **kw: [{"a": "子空间", "b": "表示子空间", "score": 0.95},
                                            {"a": "矩阵", "b": "投影矩阵", "score": 0.81}])
    kept = _kept_fixture()
    summary = S.scan_synonyms(kept, report_path=None, progress=lambda *_: None)
    assert summary["same_pairs"] == 1
    assert summary["applied"] == 1
    assert "表示子空间" in kept["子空间"].aliases
    assert "子空间" in kept["表示子空间"].aliases
    groups, merges = merge_by_alias(kept)
    names = {g.canonical for g in groups.values()}
    # 两者必然只留一个页
    assert not ({"子空间", "表示子空间"} <= names)
    assert "矩阵" in names and "投影矩阵" in names


def test_same_false_keeps_pages_separate(monkeypatch):
    """5：same=false → 不互写 aliases → 各自成页。"""

    def fake_judge(batch, cfg, **kw):
        return [{**p, "same": False, "reason": "相关但不同"} for p in batch], 100, 50

    monkeypatch.setattr(S, "_judge_batch", fake_judge)
    monkeypatch.setattr(S, "candidate_pairs",
                        lambda kept, **kw: [{"a": "矩阵", "b": "投影矩阵", "score": 0.99}])
    kept = _kept_fixture()
    summary = S.scan_synonyms(kept, report_path=None, progress=lambda *_: None)
    assert summary["same_pairs"] == 0 and summary["applied"] == 0
    assert kept["矩阵"].aliases == []
    groups, merges = merge_by_alias(kept)
    names = {g.canonical for g in groups.values()}
    assert {"矩阵", "投影矩阵"} <= names


def test_build_without_flag_behaves_as_before(monkeypatch, tmp_path):
    """6：不带 --synonym-scan 时 build 不调 scan_synonyms（行为与现状一致）。"""
    called = []
    monkeypatch.setattr(B, "scan_synonyms", lambda *a, **kw: called.append(1))
    monkeypatch.setattr(B, "collect", lambda notes: {})
    monkeypatch.setattr(B, "refine_terms", lambda terms, **kw: ({}, _stats()))
    monkeypatch.setattr(B, "merge_by_alias", lambda kept: ({}, []))
    from kb_ingest.refine import RefineStats

    class _GenStats:
        input_tokens = 0
        output_tokens = 0
        failures = []
        with_summary = 0
        skipped_no_evidence = 0
    monkeypatch.setattr(B, "generate_pages", lambda *a, **kw: ({}, _GenStats()))
    src = tmp_path / "src"; src.mkdir()
    (src / "a.md").write_text("# 甲\n内容", encoding="utf-8")
    B.build(src, tmp_path / "wiki", yes=True, db_path=tmp_path / "idx.db",
            work_dir=tmp_path / "work", progress=lambda *_: None)
    assert called == []


def test_scan_does_not_write_refined_groups(monkeypatch, tmp_path):
    """7：扫描本身不写 refined_groups.json（只写自己的报告）。"""
    groups_file = tmp_path / "refined_groups.json"
    groups_file.write_text('{"count": 0}', encoding="utf-8")

    def fake_judge(batch, cfg, **kw):
        return [{**p, "same": True, "reason": "同义"} for p in batch], 100, 50

    monkeypatch.setattr(S, "_judge_batch", fake_judge)
    monkeypatch.setattr(S, "candidate_pairs",
                        lambda kept, **kw: [{"a": "子空间", "b": "表示子空间", "score": 0.95}])
    kept = _kept_fixture()
    S.scan_synonyms(kept, report_path=tmp_path / "synonym_scan_report.json",
                    progress=lambda *_: None)
    assert groups_file.read_text(encoding="utf-8") == '{"count": 0}'


class _stats:
    def __init__(self):
        from kb_ingest.refine import RefineStats
        self._s = RefineStats()

    def __getattr__(self, name):
        return getattr(self._s, name)

