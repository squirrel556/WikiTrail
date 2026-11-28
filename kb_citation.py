# -*- coding: utf-8 -*-
# ============== 模块名称：kb_citation（引用校验与回答组装）==============
# 两条线共用同一套「引用红线」：回答里出现的 [n] 必须真实存在于证据池，
# 编造的编号不进 citations；证据池为空时不假装作答。
# 这里不 import kb_agent / kb_answer / kb_search：谁拼提示词谁调用本模块，校验逻辑只有一份。
#
# W2（2026-11-26，V2 整改第 2 票）口径统一为「标记不删」（T10 用户 2026-11-21 拍板）：
#   回答文本保持模型原话，越界编号原样留在文本里，同时记进
#   invalid_citation（文本越界）/ invalid_field（used_evidence 字段越界）/
#   invalid_citation_rate（越界占比），供评测与前端显示「模型这里编造了出处」。
#   kb_agent._compose 的「静默丢弃」与 kb_retrieval/answerer 的独立实现
#   都已收敛到这里：全仓库引用校验逻辑只有这一份。

import re

from kb_config import EVIDENCE_TEXT_LIMIT

# 引用编号正则：匹配回答文本里的 [数字]，如 [1]、[12]。
_CITE_RE = re.compile(r"\[(\d+)\]")


def cited_numbers(text: str, evidence: list) -> list:
    """从回答文本里取出真实存在的引用编号（丢弃模型编造的编号）。"""
    cited = sorted({int(n) for n in _CITE_RE.findall(text or "")})
    valid = {h["n"] for h in evidence}
    return [n for n in cited if n in valid]


def _field_numbers(action: dict) -> list:
    """模型 used_evidence 字段里声明的编号（容错解析：非数字一律跳过）。"""
    out = []
    for x in action.get("used_evidence") or []:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out


def compose_with_citations(query: str, action: dict, evidence: list,
                           text_limit: int = EVIDENCE_TEXT_LIMIT) -> dict:
    """把模型的作答动作组装成回答，校验引用编号真实存在（防模型编造引用）。

    参数 query：问题原文（保留在签名里供调用方语义完整，校验本身用不到）；
    参数 action：模型输出的 action=answer 动作；evidence：证据池（每条须含 n）。
    返回：{text, insufficient, used_evidence, invalid_citation, invalid_field,
           invalid_citation_rate, citations}
      text              —— 回答原文（保持模型输出，不因越界引用而改写）；
      used_evidence     —— 文本里实际引用且真实存在的编号（去重排序）；
      invalid_citation  —— 文本里出现、但证据池里不存在的编号（越界/编造）；
      invalid_field     —— used_evidence 字段里越界的编号；
      model_insufficient —— 模型自己声明的证据不足（W3① 拆出：拒答意图）；
      no_valid_citation  —— 程序判定的零有效引用（W3① 拆出：漏引用）；
      insufficient      —— 合成口径 = model_insufficient 或 no_valid_citation（兼容旧消费方）；
      invalid_citation_rate —— 越界引用占比（分母 = 文本引用 ∪ 字段声明，分母 0 记 0）；
      citations         —— 有效引用逐条带出处（文件路径 + 行号，可回查核验）；
                          条目 text 与模型实见同长（按 text_limit 截断，W3③）。
    """
    text = (action.get("answer") or "").strip()
    valid = {h["n"] for h in evidence}
    # W14：综述条目（source="wiki-summary"）进上下文只作定位参考，不可被引用——
    # citations 只允许指向原文块；模型引用综述编号视为无效引用（与提示词说明一致）。
    citable = {h["n"] for h in evidence if h.get("source") != "wiki-summary"}

    # ① 文本里实际引用的编号（正则提取，去重排序）
    cited_all = sorted({int(n) for n in _CITE_RE.findall(text)})
    used = [n for n in cited_all if n in citable]
    invalid_text = [n for n in cited_all if n not in citable]

    # ② used_evidence 字段里的编号也校验（模型可能字段填了但文本没写，或填了不存在的号）
    field_nums = _field_numbers(action)
    invalid_field = [n for n in field_nums if n not in citable]

    # W3①：拆成两个字段——「模型声明不足」与「零有效引用」是两件事；
    # 旧口径 or not used 会把拒答和漏引用混成一个布尔，评测分不清。
    # insufficient 保留合成口径，kb_wiki 等旧消费方不感知变化。
    model_insufficient = bool(action.get("insufficient"))
    no_valid_citation = not used
    insufficient = model_insufficient or no_valid_citation

    # 越界率：越界编号数 / 全部引用编号数（文本 + 字段），分母为 0 时记 0
    total_refs = len(set(cited_all) | set(field_nums))
    invalid_all = len(set(invalid_text) | set(invalid_field))
    rate = invalid_all / total_refs if total_refs else 0.0

    # ③ 有效引用逐条带出处（可回查到文件 + 行号）
    by_n = {h["n"]: h for h in evidence}
    citations = []
    for n in used:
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
            "text": h["text"][:text_limit],  # W3③：与模型实见同长，不拿全文做核验
            "sentences": [h["text"][:text_limit]],
        })

    return {
        "text": text,
        "insufficient": insufficient,
        "model_insufficient": model_insufficient,
        "no_valid_citation": no_valid_citation,
        "used_evidence": used,
        "invalid_citation": invalid_text,
        "invalid_field": invalid_field,
        "invalid_citation_rate": round(rate, 4),
        "citations": citations,
    }
