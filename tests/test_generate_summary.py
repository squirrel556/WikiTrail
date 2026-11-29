# -*- coding: utf-8 -*-
"""W20 批 4：枢纽页综述 = 「它是什么」的一句话定义（不是内容概述）。"""

from __future__ import annotations

import json

import pytest

from kb_ingest import generate as G


def test_prompt_asks_for_one_sentence_definition():
    prompt = G.SYSTEM_PROMPT
    assert "一句话定义" in prompt
    assert "讲它讲了什么" in prompt and "知识页" in prompt
    assert "3-5 句" not in prompt           # 旧口径整段被替换，不能只加不删


def test_banned_word_raises_when_retry_left():
    with pytest.raises(ValueError) as exc:
        G._clean_summary("本库中它被列为高频词条", "多智能体", strict=True)
    assert "本库" in str(exc.value)


def test_banned_word_degrades_on_last_attempt():
    out = G._clean_summary("本库中它被列为高频词条", "多智能体", strict=False)
    assert out == "多智能体：待补充定义"


def test_long_summary_raises_then_truncates():
    long_text = "由多个智能体协同分工共同完成任务的 AI 系统形态" + "，并且还负责调度与仲裁" * 3
    with pytest.raises(ValueError):
        G._clean_summary(long_text, "多智能体", strict=True)
    out = G._clean_summary(long_text, "多智能体", strict=False)
    assert len(out) == G.SUMMARY_MAX_CHARS == 40


def test_definition_sentence_passes_untouched():
    text = "由多个智能体协同分工、共同完成任务的 AI 系统形态"
    assert G._clean_summary(text, "多智能体", strict=True) == text


def test_validate_retries_bad_summary_then_accepts(monkeypatch):
    """坏综述（讲收录位置）触发严格校验抛错 → 上层重试；第二轮好综述被收下。"""
    ev = [{"source": "notes/a.md", "text": "多个智能体协同", "line": 3}]
    good = {"summary": "由多个智能体协同分工、共同完成任务的 AI 系统形态",
            "points": ["多个角色分工 [1]"], "link_notes": []}
    bad = {"summary": "本库中被列为一个词条", "points": ["多个角色分工 [1]"], "link_notes": []}
    calls = {"n": 0}

    def fake_chat(messages, cfg, **kw):
        calls["n"] += 1
        return bad if calls["n"] == 1 else good

    import kb_llm
    monkeypatch.setattr(kb_llm, "chat_completion", fake_chat)
    from kb_ingest.schema import RefinedGroup

    g = RefinedGroup(canonical="多智能体", type="concept", aliases=[], definition="d", confidence=0.9)
    page, dropped, _tok = G.generate_for_group(g, ev, [], {}, source_count=3, max_retries=2)
    assert calls["n"] == 2
    assert page.summary == good["summary"]
    assert dropped == 0


def test_banned_sentence_stripped_keeps_definition():
    """最后一次仍带收录说明：剥掉那句，别把定义一起判死（33/117 实测问题）。"""
    text = "由多个智能体协同分工、共同完成任务的 AI 系统形态。本库中被列为高频词条。"
    out = G._clean_summary(text, "多智能体", strict=False)
    assert out == "由多个智能体协同分工、共同完成任务的 AI 系统形态。"


def test_banned_only_sentence_still_degrades():
    out = G._clean_summary("本库中被列为高频词条。", "多智能体", strict=False)
    assert out == "多智能体：待补充定义"
