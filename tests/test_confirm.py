# -*- coding: utf-8 -*-
# ============== 测试：决策确认层（T8 的"实在匹配不了就用决策模型"）==============
# 用假 provider，不加载真模型、不花钱。
#
# 覆盖的契约：
#   - 索引精确命中 → 跳过决策（零成本）
#   - 空候选 → 跳过决策
#   - 匹配不了 → 调决策，按选中项过滤候选
#   - relevant 概率低且没选页 → 返回空（未找到）；概率低但选了页 → 以选页为准（不一票否决）
#   - 决策抛异常 / 没配 key → 降级退回词法结果，degraded=True 可见
#   - 模型选出不存在的选项 → 校验剔除，不污染结果

import pytest

from kb_retrieval.confirm import ConfirmResult, confirm, has_exact_match
from kb_retrieval.retriever import PageRef

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _refs(*specs):
    """specs: (name, via, score)"""
    return [PageRef(n, f"概念/{n}.md", "concept", s, v) for n, v, s in specs]


class FakeProvider:
    """可注入返回值的假决策器，满足 DecisionProvider 协议形状。"""
    name = "systemone"

    def __init__(self, answers=None, raise_exc=None):
        self.answers = answers or {}
        self.raise_exc = raise_exc
        self.calls = []

    def decide(self, state, questions, edges=None):
        self.calls.append((state, questions, edges))
        if self.raise_exc:
            raise self.raise_exc("boom")
        return {"answers": self.answers,
                "usage": {"input_tokens": 10, "output_tokens": 5}, "layers": []}


def _yes_pick(*keys):
    return {
        "relevant": {"type": "noul", "noul": 0.9},
        "pick": {"type": "multi-choice", "choices": list(keys)},
    }


# ---------------- 总开关 ----------------

def test_disabled_by_default_returns_refs_without_calling():
    """决策层默认关闭：原样返回候选、used=False、零调用（2026-11-21 实测负收益后关）。"""
    p = FakeProvider(_yes_pick("p0"))
    refs = _refs(("A", "vector", 0.6), ("B", "vector", 0.5))
    r = confirm("说法", refs, provider=p)          # 不传 enabled
    assert p.calls == []                           # 一次都没调
    assert r.pages == refs and r.used is False and not r.degraded
    assert "关闭" in r.reason


# ---------------- 跳过条件 ----------------

def test_exact_match_skips_decision():
    p = FakeProvider(_yes_pick("p0"))
    refs = _refs(("大语言模型", "index", 1.0), ("RAG", "vector", 0.6))
    r = confirm("LLM", refs, provider=p, enabled=True)
    assert p.calls == []                       # 一次都没调
    assert r.used is False and not r.degraded
    assert r.pages == refs                     # 原样返回


def test_empty_candidates_skip_decision():
    p = FakeProvider(_yes_pick("p0"))
    r = confirm("量子纠缠", [], provider=p, enabled=True)
    assert p.calls == []
    assert r.used is False and r.pages == []


def test_has_exact_match_helper():
    assert has_exact_match(_refs(("A", "index", 1.0)))
    assert not has_exact_match(_refs(("A", "index+graph", 0.75)))


def test_criteria_stays_within_official_limit():
    """选项数不超过官方 choice 上限 20（曾试过 none 出口占一位，已回退）。"""
    from kb_retrieval.confirm import _criteria, DEFAULT_CANDIDATES
    refs = _refs(*[(f"P{i}", "vector", 0.5) for i in range(DEFAULT_CANDIDATES)])
    crit = _criteria(refs, {}, {})
    assert len(crit) == DEFAULT_CANDIDATES <= 20
    assert "none" not in crit


# ---------------- 正常调用 ----------------

def test_weak_match_calls_decision_and_filters_by_pick():
    p = FakeProvider(_yes_pick("p1"))
    refs = _refs(("Context", "vector", 0.62), ("注意力机制", "vector", 0.4))
    r = confirm("让模型理解上下文的机制", refs,
                provider=p, definitions={"注意力机制": "按相关性加权求和"}, enabled=True)
    assert len(p.calls) == 1
    assert r.used is True and not r.degraded
    assert [x.canonical for x in r.pages] == ["注意力机制"]   # 模型选了 p1
    assert r.provider == "systemone"
    assert r.usage["input_tokens"] == 10


def test_low_relevance_with_no_pick_returns_not_found():
    p = FakeProvider({"relevant": {"type": "noul", "noul": 0.1},
                      "pick": {"type": "multi-choice", "choices": []}})
    refs = _refs(("Context", "vector", 0.62))
    r = confirm("量子纠缠", refs, provider=p, enabled=True)
    assert r.used is True and not r.degraded
    assert r.pages == []                       # 概率明确低 + 没选页 = 未找到
    assert "未找到" in r.reason


def test_low_relevance_does_not_veto_a_pick():
    """2026-11-21 修正：relevant 概率低但模型选了页，以选页为准，不再被一票否决。"""
    p = FakeProvider({"relevant": {"type": "noul", "noul": 0.3},
                      "pick": {"type": "multi-choice", "choices": ["p0"]}})
    refs = _refs(("Embedding", "vector", 0.6))
    r = confirm("把文字变成数字", refs, provider=p, enabled=True)
    assert r.used is True and not r.degraded
    assert [x.canonical for x in r.pages] == ["Embedding"]   # 没被低概率误杀


def test_invalid_option_is_dropped_by_validation():
    # 模型挑了 p5（不存在）和 p0（存在）——非法的要被剔除，合法的留下
    p = FakeProvider(_yes_pick("p5", "p0"))
    refs = _refs(("A", "vector", 0.6), ("B", "vector", 0.5))
    r = confirm("说法", refs, provider=p, enabled=True)
    assert [x.canonical for x in r.pages] == ["A"]
    assert "不合规" in r.reason


def test_no_pick_means_not_found_even_if_relevance_high():
    """2026-11-21 二次修正：模型选空集=没找到，采信之；不再因概率高就退回词法。"""
    p = FakeProvider({"relevant": {"type": "noul", "noul": 0.86},
                      "pick": {"type": "multi-choice", "choices": []}})
    refs = _refs(("A", "vector", 0.6))
    r = confirm("股票 K 线怎么看", refs, provider=p, enabled=True)
    assert r.used is True and not r.degraded
    assert r.pages == []                       # 选空集 = 未找到
    assert "未找到" in r.reason


def test_missing_pick_answer_degrades():
    """只有 pick 这道题答案缺失才是数据异常，降级退回词法。"""
    p = FakeProvider({"relevant": {"type": "noul", "noul": 0.9}})
    refs = _refs(("A", "vector", 0.6))
    r = confirm("说法", refs, provider=p, enabled=True)
    assert r.degraded is True and r.pages == refs


# ---------------- 降级可见 ----------------

def test_provider_exception_degrades_to_lexical():
    p = FakeProvider(raise_exc=RuntimeError)
    refs = _refs(("A", "vector", 0.6), ("B", "graph", 0.4))
    r = confirm("说法", refs, provider=p, enabled=True)
    assert r.degraded is True
    assert r.pages == refs                     # 退回词法结果
    assert "降级" in r.reason
    assert "RuntimeError" in r.reason


def test_no_provider_configured_degrades(monkeypatch):
    from kb_core import config
    from kb_core.decision.provider import DecisionError

    def _none():
        return None, "没有任何可用的模型密钥"

    monkeypatch.setattr(config, "try_build_provider", _none)
    refs = _refs(("A", "vector", 0.6))
    r = confirm("说法", refs, provider=None, enabled=True)
    assert r.degraded is True and r.pages == refs
    assert "降级" in r.reason


def test_result_exposes_observability_fields():
    p = FakeProvider(_yes_pick("p0"))
    r = confirm("说法", _refs(("A", "vector", 0.6)), provider=p, enabled=True)
    # 降级/用量/提供方都必须显式可见，不能只藏在指标里
    assert isinstance(r, ConfirmResult)
    assert hasattr(r, "provider") and hasattr(r, "degraded") and hasattr(r, "usage")
