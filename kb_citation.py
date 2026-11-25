# -*- coding: utf-8 -*-
# ============== 模块名称：kb_citation（引用校验与回答组装）==============
# 两条线共用同一套「引用红线」：回答里出现的 [n] 必须真实存在于证据池，
# 编造的编号一律丢弃；证据池为空时不假装作答。
# 这里不 import kb_agent / kb_answer / kb_search：谁拼提示词谁调用本模块，校验逻辑只有一份。

import re

from kb_config import EVIDENCE_TEXT_LIMIT


def cited_numbers(text: str, evidence: list) -> list:
    """从回答文本里取出真实存在的引用编号（丢弃模型编造的编号）。"""
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text or "")})
    valid = {h["n"] for h in evidence}
    return [n for n in cited if n in valid]


def compose_with_citations(query: str, action: dict, evidence: list,
                           text_limit: int = EVIDENCE_TEXT_LIMIT) -> dict:
    """把模型的作答动作组装成回答，只保留可回链的引用。

    参数 action：模型输出的 action=answer 动作；evidence：证据池（每条须含 n）。
    返回：{text, insufficient, used_evidence, citations}，citations 带文件路径与行号可回链。
    """
    text = (action.get("answer") or "").strip()
    cited = cited_numbers(text, evidence)
    insufficient = bool(action.get("insufficient")) or not cited
    by_n = {h["n"]: h for h in evidence}
    citations = []
    for n in cited:
        h = by_n[n]
        citations.append({
            "n": n,
            "title": h["title"],
            "rel_path": h["rel_path"],
            "abs_path": h["abs_path"],
            "heading_path": h["heading_path"],
            "start_line": h["start_line"],
            "end_line": h["end_line"],
            "match_type": h.get("match_type"),
            "source": h.get("source"),
            "expand_via": h.get("expand_via"),
            "score": h.get("score"),
            "sentences": [h["text"][:text_limit]],
        })
    return {"text": text, "insufficient": insufficient, "used_evidence": cited,
            "citations": citations}
