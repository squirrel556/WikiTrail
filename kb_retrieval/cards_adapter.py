# -*- coding: utf-8 -*-
# ============== 模块名称：cards_adapter（卡片层管线 -> /api/wiki 响应形状的薄转换层）==============
# W7 接线层：cards（企业库·无拓扑库的专用路线）跑「决策模型选卡 → 顺双链反查原始
# 笔记 → 带行号取证 → 回答模型作答」，本模块把管线产物映射成 nav_adapter.RESULT_KEYS
# 的 12 键响应形状（/api/wiki 的前端与 T11 评测认这个形状）。
# 只做形状映射不装业务：选卡/反查/打分规则都在 kb_retrieval/cards.py；
# navigator 线的对应层是 nav_adapter，两边形状共用、实现各管各的。
#   run_cards          一条龙（选卡 -> 反查取证 -> 作答）
#   to_cards_response  管线产物 -> 12 键响应
# 降级（决策模型不可用）时 response 不带答案（answer=None、evidence=[]），
# 由 kb_web 调用方路由到 RAG 线入口，再用 nav_adapter.with_rag_fallback 补答（形状复用）。

from __future__ import annotations

from dataclasses import asdict

from kb_retrieval import cards as C
from kb_retrieval.answerer import answer as answer_with_citations

# 作答口径对齐 tools/eval_cards.py 的实测：10 条证据时回答模型爱写长答案，
# 默认 2000 token 会被截成半截 JSON，放宽到 3000；解析失败重试 2 次再记 error。
ANSWER_MAX_TOKENS = 3000
ANSWER_RETRIES = 2


def _card_entry(card) -> dict:
    """卡片条目 -> legacy selected 形状（pid/title/rel_path/note_type/is_evidence）。"""
    return {
        "pid": card.title,
        "title": card.title,
        "rel_path": card.key,
        "note_type": card.kind,
        "is_evidence": False,  # 卡片只负责路由，不作证据（红线同 navigator）
    }


def _brief(pick) -> dict:
    """选卡决策摘要（键对齐 legacy kb_wiki._decision_brief 与 nav_adapter._brief）。"""
    return {
        "enough_prob": None,   # 卡片层没有逐轮「证据够不够」判断：证据条数由上限控制
        "expand_prob": None,   # 也没有「要不要继续扩展」：无拓扑，无处可跳
        "selected": [c.title for c in pick.cards],
        "confidence": None,
        "latency_ms": None,
        "usage": pick.usage or None,
    }


def _rounds(query, pick, evidence, stop_reason) -> list:
    """轮次记录：select（选卡）+ answer（作答）两轮，形状镜像 nav_adapter._rounds。"""
    return [{
        "round": 0,
        "action": "select",
        "query": query,
        "candidate_count": None,  # select_cards 分批问模型，不保留完整候选清单
        "selected": [_card_entry(c) for c in pick.cards],
        "read": ["《" + c.title + "》" for c in pick.cards],
        "expansions": [],         # 无拓扑：卡片层没有双链扩展动作
        "decision": _brief(pick),
        "new_evidence": [i + 1 for i in range(len(evidence))],
        "reason": pick.reason,
    }, {
        "round": 1,
        "action": "answer",
        "query": None,
        "candidate_count": None,
        "selected": [],
        "read": [],
        "expansions": [],
        "decision": None,
        "new_evidence": [],
        "reason": stop_reason,
    }]


def _trace(pick, evidence, ev_note) -> list:
    """检索轨迹（{stage, items}，与 nav_adapter._trace 同构）。"""
    trace = [{"stage": "入口", "items": [
        "cards 卡片层（无拓扑库专用路线）：决策模型选卡 → 顺双链反查原始笔记 → 带行号取证 → 作答",
    ]}]
    if pick.cards:
        trace.append({"stage": "卡片选择", "items": [
            "选中 " + str(len(pick.cards)) + " 张卡："
            + "、".join("《" + c.title + "》" for c in pick.cards),
            "选卡说明：" + (pick.reason or "（无）"),
        ]})
    if evidence:
        trace.append({"stage": "引用证据", "items": [
            "[" + str(h.get("n")) + "] 《" + str(h.get("title")) + "》（第 "
            + str(h.get("start_line")) + "-" + str(h.get("end_line")) + " 行） "
            + str(h.get("rel_path"))
            for h in evidence
        ]})
    trace.append({"stage": "取证说明", "items": [ev_note or "（无）"]})
    return trace


def _decision_api(pick, model_name) -> dict:
    """决策 API 调用日志（键对齐 nav_adapter._decision_api）。"""
    error = pick.reason if pick.degraded else None
    return {
        "status": "ok" if error is None else "有失败调用（已标注/已降级）",
        "model": model_name,
        "calls": 1 if pick.used else 0,
        "usage": pick.usage or None,
        "error": error,
        "call_log": [{"round": 0, "phase": "卡片选择", "usage": pick.usage}],
    }


def to_cards_response(query, pick, evidence, ev_note, *, answer, model_name=None) -> dict:
    """管线产物 -> 12 键响应。answer 传 AnswerResult 的 asdict（None = 没作答/降级）。"""
    complete = bool(evidence) and not pick.degraded
    if pick.degraded:
        stop_reason = pick.reason
    elif not evidence:
        stop_reason = "未取到证据（" + (ev_note or "无") + "）"
    else:
        stop_reason = "卡片取证完成（" + (ev_note or "无") + "）"
    return {
        "query": query,
        "mode": "cards",
        "coverage": False,
        "directory": {
            "status": "ok",
            "recall_source": "卡片选择（kb_retrieval.cards，无拓扑库专用）",
            "fallback_reason": None,
        },
        "rounds": _rounds(query, pick, evidence, stop_reason),
        "candidate_snapshot": [{"round": 0, "batch": 0,
                                "paths": [c.title for c in pick.cards]}],
        "stop_reason": stop_reason,
        "completeness": "完整" if complete else "证据可能不完整",
        "evidence": evidence,
        "answer": answer,
        "trace": _trace(pick, evidence, ev_note),
        "decision_api": _decision_api(pick, model_name),
    }


def run_cards(query, *, provider, db_path, llm=None, cfg=None, model_name=None,
              max_select=C.DEFAULT_MAX_SELECT, per_note=C.CHUNK_PER_NOTE,
              evidence_limit=C.EVIDENCE_LIMIT):
    """一条龙：选卡 -> 双链反查取证 -> 回答模型作答（全部走 cards 公开入口）。

    返回 (CardPick, response)。两种「没作答」的形态都把 answer 留成 None，
    由调用方决定是否路由到 RAG 线入口补答：
      pick.degraded  —— 决策模型不可用/卡片池空（导航层没跑起来）；
      无证据          —— 卡片对了但反查没取到原文（说明库里没讲这个）。
    llm/cfg 传 None 时由本层现场加载 kb_llm（真调用，花钱）；
    作答口径对齐 tools/eval_cards.py：max_tokens 3000 + 失败重试 2 次。
    """
    pick = C.select_cards(query, provider=provider, db_path=db_path,
                          max_select=max_select)
    evidence: list = []
    ev_note = "没有选中卡片，无证据可取"
    if pick.cards and not pick.degraded:
        evidence, ev_note = C.evidence_for_cards(
            pick.cards, query=query, db_path=db_path,
            per_note=per_note, limit=evidence_limit)

    answer_result = None
    if evidence and not pick.degraded:
        if llm is None:
            from kb_llm import chat_completion, load_llm_config

            cfg = load_llm_config()

            def llm(messages, _cfg):
                return chat_completion(messages, cfg, max_tokens=ANSWER_MAX_TOKENS)

        # 回答模型偶尔返回半截 JSON（输出被截断）：重试两次，仍失败把 error
        # 原样放进答案（不静默吞，也不重试到超时）。
        for _ in range(ANSWER_RETRIES):
            answer_result = answer_with_citations(query, evidence, llm=llm, cfg={})
            if not getattr(answer_result, "error", None):
                break
    answer = asdict(answer_result) if answer_result is not None else None
    return pick, to_cards_response(query, pick, evidence, ev_note,
                                   answer=answer, model_name=model_name)
