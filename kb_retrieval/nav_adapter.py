# -*- coding: utf-8 -*-
# ============== 模块名称：nav_adapter（navigator 状态 -> 旧引擎响应形状的薄转换层）==============
# T28 接线层：navigator（真·多跳导航）产出 NavState，本模块把它映射成 kb_wiki
# 旧引擎 /api/wiki 已有的响应形状（前端与 T11 评测都认这个形状）。
# 只做形状映射，不装业务逻辑；导航与证据选择的规则都在 navigator 里：
#   materialize_evidence  证据占位 -> 原始笔记正文证据（红线：definition 绝不作证据）
#   to_response           NavState + 答案 -> 旧引擎 12 键响应
#   with_rag_fallback     降级响应 + RAG 信封 -> 注记「没有专门页面」的最终响应
#   run_navigator         一条龙（粗筛 -> 导航 -> 取证 -> 作答）
# 本模块不 import kb_wiki / kb_answer / kb_search（Wiki 线不依赖旧链路与 RAG 线；
# 降级时的 RAG 路由由 kb_web 调用方执行，这里只接收 RAG 的结果信封做形状映射）。

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from kb_config import VAULT_ROOT
from kb_ingest.index_table import connect
from kb_retrieval.answerer import answer as answer_with_citations
from kb_retrieval.navigator import NavState, navigate
from kb_wiki_search import parse_terms

# 旧引擎响应的 12 个顶层键（kb_wiki result 组装形状，T28 起两边共用同一契约）
RESULT_KEYS = (
    "query", "mode", "coverage", "directory", "rounds", "candidate_snapshot",
    "stop_reason", "completeness", "evidence", "answer", "trace", "decision_api",
)

# 原始笔记文件名尾部的抓取哈希（如 …-6a0a7a.md）：标题展示时剥掉
_HASH_SUFFIX = re.compile(r"-[0-9a-f]{6,8}$")

_PAGE_TYPE_LABEL = {"concept": "概念", "entity": "实体"}


def _decode(value, default=None):
    """容错解码 pages 表的 JSON 字段（可能仍是 JSON 字符串，也可能已是 list/dict）。"""
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return default
    return default


def _norm_rel(path) -> str:
    """路径归一：反斜杠 -> 正斜杠（pages.sources 用反斜杠，检索结果用正斜杠）。"""
    if isinstance(path, dict):
        path = path.get("rel_path")
    return str(path or "").replace("\\", "/")


def _read_lines(path: Path):
    """读整个笔记文件成行列表；文件不存在/编码错误返回 None（由调用方跳过）。"""
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return raw.splitlines() or [""]


def _strip_frontmatter(lines: list) -> list:
    """剥掉 Obsidian 页文件头部的 frontmatter（--- … ---）。"""
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                return lines[i + 1:]
    return lines


def _score_text(text: str, needles: list) -> int:
    """确定性打分：问题词项（含页面正名）在文本里的子串计数，大小写不敏感。"""
    low = text.lower()
    return sum(low.count(n) for n in needles)


def _evidence_item(rel: str, abs_path: Path, start: int, end: int, text: str, *, source: str) -> dict:
    """组装 answerer 认的证据字典（形状与 kb_answer 的 evidence 一致）。"""
    stem = Path(rel).stem
    title = _HASH_SUFFIX.sub("", stem) or stem
    return {
        "n": 0,  # 由 materialize_evidence 统一连续编号
        "text": text,
        "rel_path": rel,
        "abs_path": str(abs_path),
        "start_line": start,
        "end_line": end,
        "title": title,
        "heading_path": "",
        "score": 1.0,
        "source": source,
    }


def _materialize_from_sources(canonical: str, sources: list, query: str, vault: Path):
    """从来源笔记里挑一条最相关的，整篇作为证据（行号 = 全文范围）。

    多个来源时按「问题词项 + 页面正名」的子串计数挑最优（确定性、零模型调用；
    语义级取证升级属于 W5/W6 范围，接线层不偷做）。dict 形式的来源带行号时按行号取段。
    """
    terms = [t.lower() for t in parse_terms(query) if t] + [canonical.lower()]
    best = None
    for src in sources:
        rel = _norm_rel(src)
        lines = _read_lines(vault / rel)
        if lines is None:
            continue
        start, end = 1, len(lines)
        if isinstance(src, dict) and (src.get("start_line") or src.get("end_line")):
            start = max(1, int(src.get("start_line") or 1))
            end = min(len(lines), int(src.get("end_line") or len(lines)))
        text = "\n".join(lines[start - 1:end])
        score = _score_text(text, terms)
        if best is None or score > best[0]:
            best = (score, rel, start, end, text)
    if best is None:
        return None
    _, rel, start, end, text = best
    return _evidence_item(rel, vault / rel, start, end, text, source="raw_note")


def _materialize_wiki_page(canonical: str, row, vault: Path):
    """无来源笔记时的兜底：读 _wiki 页文件正文并如实标注（不冒充原始笔记）。"""
    if row is None:
        return None
    rel = "_wiki/" + _norm_rel(row["page_path"])
    lines = _read_lines(vault / rel)
    if lines is None:
        return None
    body = _strip_frontmatter(lines)
    if not "".join(body).strip():
        return None
    return _evidence_item(rel, vault / rel, 1, len(lines), "\n".join(body), source="wiki_page")


def materialize_evidence(state: NavState, *, db_path, vault_root=None) -> list:
    """把 NavState 的证据占位换成真实正文证据（answerer 的证据字典形状）。

    W16 修复 1：原文块 n 从 1 连续编号；综述条目 n=0，不占编号（提示词里渲染成
    独立段落「【综述·不可引用】」），[n] 引用体系里根本不存在综述的位置。

    红线（ENTERPRISE-SCALE-PLAN 第 0 节）：概念/实体页的 definition 是枢纽页摘要，
    永不作为证据——证据一律取该页面 sources 指向的原始笔记正文。
    同一笔记只进证据池一次（去重保序）；无 sources 的页面兜底读 _wiki 页文件本身，
    如实标注 source="wiki_page"。
    W14 综述分层：命中页的 LLM 综述（pages.summary）作为首条证据进入证据池
    （source="wiki-summary"），只作定位参考、不作引用依据——kb_citation 与
    answerer 对综述编号一律视为不可引用（引用即无效）。旧库无 summary 列时
    自动退化，不带综述。
    """
    vault = Path(vault_root or VAULT_ROOT)
    conn = connect(db_path)
    try:
        has_summary = "summary" in [
            r[1] for r in conn.execute("PRAGMA table_info(pages)").fetchall()
        ]
        select = "SELECT canonical, page_path, page_type, sources"
        if has_summary:
            select += ", summary"
        pages = {
            row["canonical"]: row
            for row in conn.execute(select + " FROM pages")
        }
    finally:
        conn.close()

    # W14：综述条目（定位参考）与原文块证据分开收集，最后综述在前、统一编号
    summary_items, seen_summary = [], set()
    block_items, seen_rel = [], set()
    for ph in state.evidence:
        canonical = ph.get("canonical") or ""
        row = pages.get(canonical)
        if has_summary and canonical and canonical not in seen_summary:
            text = str((row["summary"] if row is not None else "") or "").strip()
            if text:
                seen_summary.add(canonical)
                rel = _norm_rel(row["page_path"]) if row is not None else canonical
                summary_items.append({
                    "n": 0,  # W16：综述不占编号（只有原文块参与 [n] 引用）
                    "text": text,
                    "rel_path": rel,
                    "abs_path": str(vault / rel) if rel else "",
                    "start_line": 0,
                    "end_line": 0,
                    "title": canonical,
                    "heading_path": "",
                    "score": 0.0,
                    "source": "wiki-summary",
                })
        sources = [
            s for s in (_decode(row["sources"], []) if row is not None else [])
            if _norm_rel(s)
        ]
        if row is None:
            # W18：知识页不在 pages 表里（它由 blocks 表描述），位置本来就被
            # _read_pages 写在占位上了 —— 直接用它，否则知识页读进来又被整条丢掉。
            rel = _norm_rel(ph.get("rel_path") or "")
            if rel:
                sources = [{
                    "rel_path": rel,
                    "start_line": ph.get("start_line") or 1,
                    "end_line": ph.get("end_line") or 0,
                }]
        if sources:
            item = _materialize_from_sources(canonical, sources, state.query, vault)
        else:
            item = _materialize_wiki_page(canonical, row, vault)
        if item is None or item["rel_path"] in seen_rel:
            continue
        seen_rel.add(item["rel_path"])
        block_items.append(item)
    # W16 修复 1：只给原文块编号（从 1 连续）。旧做法把综述也算进编号，模型
    # 看到「[1] 综述」就顺手引用，而综述本来就不可引用 → 整题判无效引用。
    for i, item in enumerate(block_items, start=1):
        item["n"] = i
    return summary_items + block_items


def _page_meta(db_path) -> dict:
    """canonical -> {page_path, page_type}（供轮次记录与候选快照标注页面信息）。"""
    conn = connect(db_path)
    try:
        return {
            row["canonical"]: {
                "page_path": _norm_rel(row["page_path"]),
                "page_type": row["page_type"] or "",
            }
            for row in conn.execute("SELECT canonical, page_path, page_type FROM pages")
        }
    finally:
        conn.close()


def _entry_name(entry) -> str:
    """起始页/候选条目取正名：navigator 的 start_pages/start_candidates 条目既可能是 dict（page_candidates 粗筛结果）也可能是带属性的对象（注入的检索器）。"""
    if isinstance(entry, dict):
        return entry.get("canonical") or entry.get("title") or ""
    return getattr(entry, "canonical", None) or getattr(entry, "title", None) or ""


def _entry_via(entry) -> str:
    """同上，取 via（粗筛来源），缺省按起始页处理。"""
    if isinstance(entry, dict):
        return entry.get("via") or "起始页"
    return getattr(entry, "via", None) or "起始页"


def _selected_entry(canonical: str, page_meta: dict) -> dict:
    meta = page_meta.get(canonical) or {}
    return {
        "pid": canonical,
        "title": canonical,
        "rel_path": meta.get("page_path") or canonical,
        "note_type": _PAGE_TYPE_LABEL.get(meta.get("page_type"), meta.get("page_type") or ""),
        "is_evidence": False,  # 导航页不是证据：证据只来自原始笔记（materialize_evidence）
    }


def _brief(decision: dict, usage: dict) -> dict:
    """一轮决策摘要（键对齐 legacy kb_wiki._decision_brief，旧前端可直读）。"""
    answers = decision or {}
    q1 = answers.get("q1") or {}
    q2 = answers.get("q2") or {}
    q3 = answers.get("q3") or {}
    return {
        "enough_prob": q1.get("probability"),
        "expand_prob": q2.get("probability"),
        "selected": q3.get("choices"),
        "confidence": q3.get("confidence"),
        "latency_ms": None,
        "usage": usage or None,
    }


def _rounds(state: NavState, page_meta: dict) -> list:
    """轮次记录：镜像 legacy 三种动作形状（select / answer；navigator 无 fallback 动作）。"""
    rounds = []
    if state.start_pages:
        rounds.append({
            "round": 0,
            "action": "select",
            "query": state.query,
            "candidate_count": len(state.start_candidates),
            "selected": [_selected_entry(_entry_name(p), page_meta) for p in state.start_pages],
            "read": ["《" + _entry_name(p) + "》" for p in state.start_pages],
            "expansions": [],
            "decision": {
                "enough_prob": None,
                "expand_prob": None,
                "selected": [_entry_name(p) for p in state.start_pages],
                "confidence": None,
                "latency_ms": None,
                "usage": None,
            },
            "new_evidence": [i + 1 for i, ph in enumerate(state.evidence) if ph.get("hop") == 0],
            "reason": "起始页选择：从 " + str(len(state.start_candidates)) + " 个粗筛候选中选 "
                      + str(len(state.start_pages)) + " 页",
        })
    for hop in state.hops:
        rounds.append({
            "round": hop.round,
            "action": "select",
            "query": None,
            "candidate_count": None,  # navigator 不保留每跳候选清单（快照只记起始与实际读取）
            "selected": [_selected_entry(c, page_meta) for c in hop.read_pages],
            "read": ["《" + c + "》" for c in hop.read_pages],
            "expansions": [],
            "decision": _brief(hop.decision, hop.usage),
            "new_evidence": [i + 1 for i, ph in enumerate(state.evidence) if ph.get("hop") == hop.round],
            "reason": "第 " + str(hop.round) + " 跳：读取 " + str(len(hop.read_pages)) + " 页",
        })
    rounds.append({
        "round": len(state.hops),
        "action": "answer",
        "reason": state.stop_reason,
        "selected": [],
        "read": [],
        "expansions": [],
        "new_evidence": [],
        "decision": _brief(state.hops[-1].decision, state.hops[-1].usage) if state.hops else None,
    })
    return rounds


def _candidate_snapshot(state: NavState, page_meta: dict) -> list:
    """决策模型实际看到的候选快照（legacy 形状 {round, batch, paths}）。

    navigator 只有「起始候选」是完整清单（每跳候选不落状态）；每跳记录实际
    选中并读取的页面，供评测看导航路径。paths 里是页面正名（canonical）。
    """
    snapshots = []
    if state.start_candidates:
        snapshots.append({
            "round": 0,
            "batch": 0,
            "paths": [_entry_name(c) for c in state.start_candidates],
        })
    for hop in state.hops:
        if hop.read_pages:
            snapshots.append({
                "round": hop.round,
                "batch": 0,
                "paths": list(hop.read_pages),
            })
    return snapshots


def _fmt_prob(value):
    return ("%.2f" % value) if isinstance(value, (int, float)) else str(value)


def _trace(state: NavState, evidence) -> list:
    """检索轨迹（与 legacy 同构：{stage, items} 列表，人读 + T11 评测读）。"""
    trace = [{"stage": "入口", "items": [
        "navigator 多跳导航（Wiki 线）：起始页粗筛 → 起始页选择 → 逐跳选页/读页 → 停步 → 取原始笔记证据作答",
    ]}]
    if state.start_candidates:
        trace.append({"stage": "起始页粗筛", "items": [
            "WikiSearch 文件级命中映射为 " + str(len(state.start_candidates)) + " 个页面候选："
            + "、".join("《" + str(_entry_name(c)) + "》" for c in state.start_candidates),
        ]})
    if state.start_pages:
        trace.append({"stage": "起始页选择", "items": [
            "选中起点：" + "、".join(
                "《" + _entry_name(p) + "》（" + _entry_via(p) + "）" for p in state.start_pages),
        ]})
    for hop in state.hops:
        q1 = (hop.decision.get("q1") or {}).get("probability")
        q2 = (hop.decision.get("q2") or {}).get("probability")
        read = "、".join("《" + c + "》" for c in hop.read_pages) or "（无）"
        trace.append({"stage": "第 " + str(hop.round) + " 跳：选页与判断", "items": [
            "证据足够概率 " + _fmt_prob(q1) + "，继续扩展概率 " + _fmt_prob(q2),
            "选择读取：" + read,
        ]})
    if evidence:
        trace.append({"stage": "证据材料化", "items": [
            "共 " + str(len(evidence)) + " 条正文证据（来自页面 sources 指向的原始笔记；枢纽页 definition 不作证据）",
        ]})
        items = []
        for h in evidence:
            if h.get("source") == "wiki-summary":
                # W16：综述不占编号，trace 里也不给假编号
                items.append("【综述·不可引用】《" + str(h.get("title")) + "》 " + str(h.get("rel_path")))
                continue
            items.append("[" + str(h.get("n")) + "] 《" + str(h.get("title")) + "》（第 "
                         + str(h.get("start_line")) + "-" + str(h.get("end_line")) + " 行） "
                         + str(h.get("rel_path")))
        trace.append({"stage": "引用证据", "items": items})
    trace.append({"stage": "停止原因", "items": [state.stop_reason]})
    return trace


def _decision_api(state: NavState, model_name) -> dict:
    """决策 API 调用日志（legacy decision_api 的键：status/model/calls/usage/error/call_log）。"""
    call_log = []
    if state.start_candidates:
        call_log.append({"round": 0, "phase": "起始页选择", "usage": None})
    for hop in state.hops:
        call_log.append({"round": hop.round, "phase": "逐跳决策", "usage": hop.usage})
    error = None
    if state.stop_reason.startswith("决策异常") or state.stop_reason == "起始页无法确定":
        error = state.stop_reason
    return {
        "status": "ok" if error is None else "有失败调用（已标注/已降级）",
        "model": model_name,
        "calls": len(call_log),
        "usage": state.usage or None,
        "error": error,
        "call_log": call_log,
    }


def to_response(state: NavState, *, answer, evidence, db_path, model_name=None) -> dict:
    """NavState + 作答结果 → 旧引擎 /api/wiki 响应形状（RESULT_KEYS 的 12 键）。

    answer 传 AnswerResult 的 asdict（None = 降级，由 with_rag_fallback 补答）。
    completeness 与 legacy 同口径：决策模型判定证据充分且有证据才记「完整」。
    """
    page_meta = _page_meta(db_path)
    complete = state.stop_reason == "证据足够" and bool(evidence)
    return {
        "query": state.query,
        "mode": "wiki",
        "coverage": False,
        "directory": {
            "status": "ok",
            "recall_source": "起始页粗筛（kb_wiki_search.page_candidates）",
            "fallback_reason": None,
        },
        "rounds": _rounds(state, page_meta),
        "candidate_snapshot": _candidate_snapshot(state, page_meta),
        "stop_reason": state.stop_reason,
        "completeness": "完整" if complete else "证据可能不完整",
        "evidence": evidence,
        "answer": answer,
        "trace": _trace(state, evidence),
        "decision_api": _decision_api(state, model_name),
    }


def with_rag_fallback(query, response, rag_result, *, note="没有专门页面，以下来自原文检索"):
    """降级路由（T28 第 4 点）：把 RAG 线入口（KBAnswer.ask）的结果装进响应。

    只做形状映射：answer 取 RAG 的回答（文本前加注记），evidence 取 RAG 的
    证据池，trace 追加降级说明；mode 保持 wiki（入口是 wiki，检索降级到原文）。
    停步原因保持导航层原话（为什么降级），不伪装成正常完成。
    """
    rag = rag_result if isinstance(rag_result, dict) else {}
    rag_answer = rag.get("answer") if isinstance(rag.get("answer"), dict) else {}
    text = str(rag_answer.get("text") or rag.get("text_result") or "")
    answer = dict(rag_answer)
    answer["text"] = (note + "。\n\n" + text) if text else note
    answer.setdefault("citations", [])
    out = dict(response)
    out["answer"] = answer
    out["evidence"] = rag.get("evidence") or []
    out["completeness"] = "证据可能不完整"
    out["directory"] = dict(out.get("directory") or {})
    out["directory"]["status"] = "回退"
    out["directory"]["fallback_reason"] = (
        "Wiki 线停步原因：" + str(out.get("stop_reason") or "导航未收敛") + "，已改走 RAG 原文检索")
    trace = list(out.get("trace") or [])
    rag_path = rag.get("path") if isinstance(rag.get("path"), dict) else {}
    trace.append({"stage": "降级路由", "items": [
        note,
        "导航停步原因：" + str(out.get("stop_reason") or "未知"),
        "RAG 原文检索：融合命中 " + str(rag_path.get("fused", 0)) + " 条，取证 "
        + str(len(out["evidence"])) + " 条（hops=0）",
    ]})
    out["trace"] = trace
    return out


def _rag_connection():
    """W14：RAG 检索库连接（证据按节回补要查 chunks/files 表）。

    库文件缺失或打开失败时返回 None——回补自动跳过，导航主链路不受影响。
    """
    try:
        import sqlite3
        from kb_config import DB_PATH
        if not Path(DB_PATH).exists():
            return None
        return sqlite3.connect(DB_PATH)
    except Exception:
        return None


# W16 修复 2b 的守卫：降级后仍作答要求「模型自己没把整题判成无关」。
# 实测 36 题里 q1 在降级态下对「库内答得出/库外没这回事」几乎没有区分力
# （B08 语义题 0.0186 vs D01 库外题 0.0189），但库外题一致落在很低的档位上。
#
# T19 抬档 0.05 → 0.12：0.05 时库外题拒答率只有 6/8（D06 q1=0.078、D08 q1=0.103
# 被放进来作答，产出证据后判成「有答案」）。抬到 0.12 后这两题回到拒答，库内题
# 里最接近挡位的 A06（0.326）/B05（0.329）/C01（0.234）仍远在挡位之上，不受影响。
DEGRADED_ANSWER_FLOOR = 0.12


def _last_answer_prob(state):
    """取最后一跳决策里的作答概率（q1），取不到返回 None。"""
    for hop in reversed(getattr(state, "hops", []) or []):
        q1 = (getattr(hop, "decision", None) or {}).get("q1") or {}
        for key in ("probability", "noul"):
            value = q1.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def _degraded_answer_allowed(state) -> bool:
    """降级但已读到页时是否仍作答（W16 修复 2b 的守卫）。"""
    prob = _last_answer_prob(state)
    if prob is None:
        return True
    return prob >= DEGRADED_ANSWER_FLOOR


def run_navigator(query, *, provider, db_path, retriever=None, llm=None, cfg=None,
                  vault_root=None, model_name=None, max_hops=3, max_pages=8,
                  pages_per_hop=1):
    """一条龙：粗筛 → 多跳导航 → 证据材料化 → 回答模型作答（全部走公开入口）。

    返回 (NavState, response)。降级且**没有**可材料化的证据时 response 不带答案
    （answer=None、evidence=[]），由调用方路由到 RAG 线入口再用 with_rag_fallback 补答。
    W16 修复 2b：降级但已读到页（证据非空）时仍作答——原先整题丢证据、跳过作答，
    实测 A06/A07/A11/C01/C02/C04 起始页选对、页也读了，却因 q1 低于作答阈值被判降级，
    证据白丢；trace 会标注「降级但有证据」。
    llm/cfg 传 None 时由 answerer 现场加载 kb_llm（真调用，花钱）。
    """
    state = navigate(query, provider=provider, retriever=retriever, db_path=db_path,
                     max_hops=max_hops, max_pages=max_pages, pages_per_hop=pages_per_hop)
    evidence = materialize_evidence(state, db_path=db_path, vault_root=vault_root)
    if state.degraded and (not evidence or not _degraded_answer_allowed(state)):
        return state, to_response(state, answer=None, evidence=[], db_path=db_path,
                                  model_name=model_name)
    degraded_with_evidence = bool(state.degraded)
    # W14 第 3 步：作答前按节回补证据（expand_evidence 走 RAG 库的 chunks 表）
    rag_conn = _rag_connection()
    try:
        answer_result = answer_with_citations(query, evidence, llm=llm, cfg=cfg,
                                               conn=rag_conn)
    finally:
        if rag_conn is not None:
            rag_conn.close()
    response = to_response(state, answer=asdict(answer_result), evidence=evidence,
                           db_path=db_path, model_name=model_name)
    if degraded_with_evidence:
        response["trace"].append({"stage": "降级但有证据", "items": [
            "导航判定证据不足（q1 低于作答阈值），但已材料化 " + str(len(evidence))
            + " 条证据，仍照常作答（W16 修复 2b：不再整题丢弃）",
            "停止原因：" + str(state.stop_reason or "未知"),
        ]})
        response["directory"]["fallback_reason"] = "导航未收敛但已有证据，按已读页作答"
    return state, response