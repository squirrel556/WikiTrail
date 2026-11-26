# -*- coding: utf-8 -*-
# ============== 测试：generate 的正文契约（W4，此前零测试的孤儿模块） ==============
# generate_pages 给每个枢纽页生成「综述 + 要点 + 链接说明」，是建库最贵的
# 一段（每页一次 LLM 调用）。这里测的全是「不用模型也能验证的纪律」：
#   1. 片段怎么选：行号、每篇几条、别名也要能命中
#   2. _validate 丢什么：无出处的要点、自创的链接目标——防死链防编造
#   3. generate_pages 的批量纪律：only/limit/无证据跳过/失败如实记账
#
# LLM 调用本身不在这层测（费用与波动留给验收脚本），generate_for_group
# 被替换成可控假实现。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_generate.py -q

import json

from kb_ingest.generate import (
    collect_evidence,
    generate_pages,
    _validate,
)
from kb_ingest.schema import RefinedGroup, WikiPage
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _notes():
    return [
        ("a.md", "第一行开头。\n这篇笔记提到智能体，讲它的用法。\n最后一句收尾。"),
        ("b.md", "另一篇提到检索增强生成，也顺带提到智能体。\n结束。"),
        ("c.md", "第三篇只提到向量数据库相关内容。"),
    ]


def _group(canonical, aliases=()):
    return RefinedGroup(canonical=canonical, aliases=list(aliases), type="concept",
                        definition=f"{canonical}的定义", links=[], confidence=0.9)


# ---------------- collect_evidence：片段选择 ----------------

def test_collect_evidence_finds_lines_and_sources():
    ev = collect_evidence("智能体", [], _notes())
    assert ev and ev[0]["source"] == "a.md"
    assert ev[0]["line"] == 2                     # 行号要能回查原文
    assert "智能体" in ev[0]["text"]


def test_collect_evidence_alias_also_matches():
    """别名命中的笔记也要进证据池——别名白收不查等于白收。"""
    ev = collect_evidence("智能体", ["检索增强生成"], _notes())
    sources = {e["source"] for e in ev}
    assert "a.md" in sources and "b.md" in sources


def test_collect_evidence_respects_limit():
    ev = collect_evidence("智能体", [], _notes(), limit=1)
    assert len(ev) == 1


def test_collect_evidence_no_hit_returns_empty():
    ev = collect_evidence("根本不存在的词组", [], _notes())
    assert ev == []


# ---------------- _validate：丢什么、留什么（输入是模型的 JSON 原文） ----------------

def _evidence():
    return [
        {"source": "a.md", "text": "智能体的上下文", "line": 2},
        {"source": "b.md", "text": "检索增强生成的上下文", "line": 1},
    ]


def test_validate_drops_points_without_source():
    """要点引用 [n] 必须对得上片段编号——引用不到出处的句子进不了页面。"""
    payload = {"points": ["对的要点（来源 [1]）", "编号超界（来源 [3]）", "没有编号的要点"]}
    page, dropped = _validate(json.dumps(payload, ensure_ascii=False), "智能体",
                              _evidence(), neighbors=["检索增强生成"], allow_summary=True)
    assert page.points == ["对的要点（来源 [1]）"]
    assert dropped == 2


def test_validate_drops_self_invented_link_targets():
    """链接目标只能是给定的相关词条——模型自创的词会变成死链。"""
    payload = {"link_notes": [{"target": "检索增强生成", "note": "相关"},
                              {"target": "模型自创的页", "note": "不存在"}]}
    page, _ = _validate(json.dumps(payload, ensure_ascii=False), "智能体",
                        _evidence(), neighbors=["检索增强生成"], allow_summary=False)
    assert [n.target for n in page.link_notes] == ["检索增强生成"]


def test_validate_blank_summary_when_not_allowed():
    """来源不足时综述必须为空（不硬凑），哪怕模型编了一段。"""
    payload = {"summary": "模型硬凑的综述。"}
    page, _ = _validate(json.dumps(payload, ensure_ascii=False), "智能体",
                        _evidence(), neighbors=[], allow_summary=False)
    assert page.summary == ""


def test_validate_orders_sources_like_evidence():
    """sources 按送模型的片段顺序去重——[n] 与来源列表才能一一对上。"""
    page, _ = _validate("{}", "智能体", _evidence(), neighbors=[], allow_summary=False)
    assert page.sources == ["a.md", "b.md"]
    # 片段清单原样带出（含行号）——页面 [n] 按这个顺序编号才有处可查
    assert [(e.source, e.line) for e in page.evidence] == [("a.md", 2), ("b.md", 1)]


# ---------------- generate_pages：批量纪律 ----------------

def _fake_gen(monkeypatch, fail=()):
    """把单页生成换成假实现，记录调用顺序（不碰网络与配置文件）。"""
    from kb_ingest import generate as G
    calls = []

    def fake(g, evidence, neighbors, cfg, **_kw):
        calls.append(g.canonical)
        if g.canonical in fail:
            raise RuntimeError("模拟失败")
        page = WikiPage(canonical=g.canonical, summary="综述一句话。",
                        points=[], link_notes=[], sources=["a.md"])
        return page, 0, 100

    monkeypatch.setattr(G, "generate_for_group", fake)
    return calls


def test_generate_pages_only_filter(monkeypatch):
    calls = _fake_gen(monkeypatch)
    groups = {"智能体": _group("智能体"), "检索增强生成": _group("检索增强生成")}
    pages, stats = generate_pages(groups, _notes(), only=["智能体"],
                                  cfg={}, progress=False)
    assert calls == ["智能体"]
    assert set(pages) == {"智能体"}
    assert stats.pages == 1


def test_generate_pages_limit(monkeypatch):
    calls = _fake_gen(monkeypatch)
    groups = {"智能体": _group("智能体"), "检索增强生成": _group("检索增强生成")}
    pages, stats = generate_pages(groups, _notes(), limit=1, cfg={}, progress=False)
    assert len(calls) == 1 and len(pages) == 1


def test_generate_pages_skips_no_evidence(monkeypatch):
    """没有任何片段的词不送模型（送了也只会编），如实记为跳过。"""
    calls = _fake_gen(monkeypatch)
    groups = {"根本不存在的词组": _group("根本不存在的词组")}
    pages, stats = generate_pages(groups, _notes(), cfg={}, progress=False)
    assert calls == []
    assert pages == {}
    assert stats.pages == 0
    assert stats.skipped_no_evidence == 1


def test_generate_pages_records_failures(monkeypatch):
    """单页失败不炸整批（build 会决定要不要中止），但必须如实记账。"""
    calls = _fake_gen(monkeypatch, fail=("检索增强生成",))
    groups = {"智能体": _group("智能体"), "检索增强生成": _group("检索增强生成")}
    pages, stats = generate_pages(groups, _notes(), cfg={}, progress=False)
    assert "智能体" in pages and "检索增强生成" not in pages
    assert len(stats.failures) == 1
    assert stats.failures[0]["term"] == "检索增强生成"
    assert stats.pages == 1                        # 产出数，不是计划数
