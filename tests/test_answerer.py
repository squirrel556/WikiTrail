# -*- coding: utf-8 -*-
# ============== 测试：作答与引用校验（T10）==============
# 用假 LLM 函数，不调真模型、不花钱。
#
# 覆盖的契约（TICKETS T10 验收）：
#   - 证据重编号从 1 连续；带文件路径 + 行号（引用可反查）
#   - 正常引用：文本 [n] → used_evidence + citations（含出处）
#   - 编造引用：文本出现不存在的编号 → invalid_citation 标记，但**文本不改**
#   - used_evidence 字段越界 → invalid_field 标记
#   - invalid_citation_rate 计算正确
#   - 证据为空 → 不调模型，直接"未找到足够依据"
#   - 模型调用失败 / 输出不符合协议 → 明确报错，不静默

import pytest

from kb_retrieval.answerer import (
    Evidence, answer, build_evidence, build_prompt, validate_answer,
)


def _evidence(*nums):
    """造证据字典，模拟 kb_answer 的 evidence 条目。"""
    out = []
    for n in nums:
        out.append({
            "n": n, "text": f"这是第 {n} 条证据的原文内容，讲的是一个完整的技术概念。",
            "rel_path": f"笔记/第{n}篇.md", "abs_path": f"D:/笔记/第{n}篇.md",
            "start_line": n * 10, "end_line": n * 10 + 3,
            "title": f"第{n}篇", "heading_path": "概念/小节", "score": 0.8, "source": "直接命中",
        })
    return out


# ---------------- 证据与提示词 ----------------

def test_build_evidence_renumbers_from_one():
    ev = build_evidence(_evidence(3, 7, 9))   # kb_answer 的 n 可能跳号
    assert [e.n for e in ev] == [1, 2, 3]     # 重编号连续


def test_build_evidence_keeps_location():
    ev = build_evidence(_evidence(5))
    assert ev[0].rel_path == "笔记/第5篇.md"
    assert ev[0].start_line == 50 and ev[0].end_line == 53


def test_build_prompt_carries_all_evidence():
    ev = build_evidence(_evidence(1, 2))
    msgs = build_prompt("测试问题", ev)
    assert msgs[0]["role"] == "system"
    user = msgs[1]["content"]
    assert "[1]" in user and "[2]" in user
    assert "测试问题" in user
    assert "第1篇.md" in user                   # 出处进了提示词


# ---------------- 引用校验（核心） ----------------

def test_normal_citations():
    ev = build_evidence(_evidence(1, 2, 3))
    r = validate_answer({"action": "answer", "answer": "结论一。[1] 结论二。[2][3]",
                         "used_evidence": [1, 2, 3], "insufficient": False}, ev)
    assert r.used_evidence == [1, 2, 3]
    assert r.invalid_citation == [] and r.invalid_field == []
    assert len(r.citations) == 3
    assert r.citations[0]["rel_path"] == "笔记/第1篇.md"   # 可反查
    assert r.citations[0]["start_line"] == 10
    assert r.invalid_citation_rate == 0.0
    assert not r.insufficient


def test_fabricated_citation_marked_but_text_unchanged():
    """用户拍板：编造的 [9] 标记出来，但回答文本保持原样。"""
    ev = build_evidence(_evidence(1, 2))       # 只有 1、2 两条
    original = "结论正确。[1] 但这里编造了出处。[9]"
    r = validate_answer({"action": "answer", "answer": original,
                         "used_evidence": [1], "insufficient": False}, ev)
    assert r.invalid_citation == [9]
    assert r.used_evidence == [1]
    assert r.text == original                  # 文本一字不改
    assert r.invalid_citation_rate > 0


def test_invalid_used_evidence_field():
    ev = build_evidence(_evidence(1, 2))
    r = validate_answer({"action": "answer", "answer": "结论。[1]",
                         "used_evidence": [1, 8], "insufficient": False}, ev)
    assert r.invalid_field == [8]
    assert r.invalid_citation == []            # 文本里没写 [8]，只有字段越界


def test_insufficient_when_no_valid_citation():
    ev = build_evidence(_evidence(1))
    r = validate_answer({"action": "answer", "answer": "全是编造。[9]",
                         "used_evidence": [], "insufficient": False}, ev)
    assert r.insufficient is True              # 没有有效引用 → 判证据不足
    assert r.invalid_citation == [9]


def test_rate_denominator_includes_both_sources():
    ev = build_evidence(_evidence(1))
    # 文本 2 个引用（1 有效 / 9 越界），字段 1 个（8 越界）→ 3 个引用里 2 个越界
    r = validate_answer({"action": "answer", "answer": "结论。[1] 编造。[9]",
                         "used_evidence": [8], "insufficient": False}, ev)
    assert r.invalid_citation_rate == round(2 / 3, 4)


# ---------------- 作答主入口 ----------------

def _fake_llm_action(*args, **kwargs):
    return {"action": "answer", "answer": "基于证据的结论。[1]",
            "used_evidence": [1], "insufficient": False}


def test_answer_with_injected_llm():
    r = answer("问题", _evidence(1, 2), llm=_fake_llm_action)
    assert r.text.endswith("[1]")
    assert r.used_evidence == [1]
    assert not r.insufficient


def test_empty_evidence_skips_llm():
    def never_call(*a, **k):
        raise AssertionError("证据为空时绝不该调模型")
    r = answer("问题", [], llm=never_call)
    assert "未找到足够依据" in r.text
    assert r.insufficient is True


def test_llm_failure_reports_error():
    def boom(*a, **k):
        raise RuntimeError("网络错误")
    r = answer("问题", _evidence(1), llm=boom)
    assert "调用失败" in r.text and r.error == "网络错误"


def test_llm_bad_protocol_reports_error():
    def bad(*a, **k):
        return {"action": "search", "query": "xxx"}
    r = answer("问题", _evidence(1), llm=bad)
    assert "未返回 answer 动作" in r.text and r.error
