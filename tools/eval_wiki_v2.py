# -*- coding: utf-8 -*-
# ============== 模块名称：T11 统一评测脚本（tools/eval_wiki_v2.py）==============
# 职责：Wiki 线三引擎（navigator / legacy / cards）同口径评测 + navigator 路径质量指标。
# 规格来源：docs/WIKI-LINE-REFACTOR-V2.md T11 票 + docs/T26-EXECUTION.md §3（用户文档，权威）。
#
# 为什么是独立新文件、而不是按 T26 §3.2 字面「重写 tools/eval.py」（偏离说明，T11 记录）：
#   T26-EXECUTION.md 成文时 tools/eval.py 还是 wiki 评测；其后它已演进为 RAG 线 37 题评测
#   （T25）+ 共享判定库——tools/eval_cards.py 用 importlib 按路径加载它的
#   judge / judge_disambig / summarize / baseline_metrics，签名不能动。
#   把两条线的 main 合进一个文件与 V2 的解耦方向相反；本文件复用 eval.py 的判定
#   函数（同口径单源），只承载 Wiki 线的引擎评测入口。
#
# 红线（T26 §3.2 第 1 点）：只走公开入口，脚本绝不复制生产内部逻辑——
#   navigator  kb_retrieval.nav_adapter.run_navigator（生产 /api/wiki 同款入口）
#   legacy     kb_wiki.KBWikiAgent.run_events（对照基线引擎；只读不优化，T30 红线）
#   cards      kb_retrieval.cards.select_cards + evidence_for_cards + answerer.answer
#   判定       tools/eval.py 的 judge_disambig / summarize / baseline_metrics（对答案，
#              不参与生产流程）；judge_wiki 是本文件新增的「gold 空间归一」判定层
#
# gold 空间归一（judge_wiki，本脚本的关键口径决定）：
#   两套用例的 gold 空间不同——
#     data/eval_cases_wiki.json        gold = 页面正名（canonical，如「大语言模型」）；
#     data/eval_cases_enterprise.json  gold = 笔记相对路径（如 Raw/xxx.md，T0 基线空间）。
#   引擎产出的证据/引用是相对路径（navigator=来源笔记、legacy=页面/笔记、cards=笔记）。
#   统一办法：从 Wiki 索引库建 page_map（page_path 与 sources 里的每个笔记路径 → 正名集合），
#   判定时把证据/引用的 rel_path 映射回正名再与 gold 相交；路径空间的 gold 仍直接按
#   归一化路径相交（与 T0 基线 judge 可比）。一套公式同时覆盖两种用例，不做两份判定。
#
# 路径质量指标（只对 navigator 产出，V2 T11 唯一新增项）：
#   起始页选对率（起始页 canonical ∈ gold；T29 门 ≥80%）、平均跳数（len(hops)，门 ≤3）、
#   收敛率（stop_reason == "证据足够" 且未降级；门 ≥60%）、误跳率（每跳读的页 ∉ gold 的比例）。
#
# 用法：
#   python tools/eval_wiki_v2.py --engine navigator --limit 5     # 先小样
#   python tools/eval_wiki_v2.py --engine legacy --limit 5        # 对照基线引擎
#   python tools/eval_wiki_v2.py --engine cards --cases data/eval_cases_enterprise.json
#   费用预估在执行前打印；DeepSeek 作答模型欠费（402）时 navigator/cards 的作答段会报错，
#   可先用 --limit 1 验证链路。

from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kb_answer import KBAnswer
from kb_ingest.index_table import DEFAULT_DB as WIKI_INDEX_DB
from kb_llm import LAST_LLM_USAGE, chat_completion, load_llm_config
from kb_retrieval.answerer import answer as answer_with_citations
from kb_retrieval.cards import (
    CHUNK_PER_NOTE,
    DEFAULT_MAX_SELECT,
    EVIDENCE_LIMIT,
    evidence_for_cards,
    load_cards,
    select_cards,
)
from kb_wiki import KBWikiAgent

# ---- 复用 tools/eval.py 的判定/汇总（同口径单源；独立模块实例，不污染其他加载方）----
def _load_shared_eval():
    spec = importlib.util.spec_from_file_location(
        "eval_shared_for_wiki_v2", PROJECT_ROOT / "tools" / "eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_shared_eval()
judge_disambig = EVAL.judge_disambig
summarize_rows = EVAL.summarize
baseline_metrics = EVAL.baseline_metrics

# eval.summarize 按 TYPE_LABEL 分组；Wiki 用例的题型不在其中，补齐标签即可复用同一份
# 汇总代码（只改本进程内加载的模块实例，不动 eval.py 文件本身）。
EVAL.TYPE_LABEL.update({
    "alias": "别名", "semantic": "语义改写", "not_in_kb": "库外题",
    "multi_entity": "多实体", "short_word": "短词",
})

ENGINE_CHOICES = ("navigator", "legacy", "cards")
WIKI_CASES = PROJECT_ROOT / "data" / "eval_cases_wiki.json"
ENTERPRISE_CASES = PROJECT_ROOT / "data" / "eval_cases_enterprise.json"
DEFAULT_BASELINE_WIKI = PROJECT_ROOT / "data" / "baseline" / "metrics_full_t0.json"
STOP_CONVERGED = "证据足够"

# 作答预算口径与 tools/eval_cards.py 一致（默认 2000 会把 JSON 答案截成半截）
ANSWER_MAX_TOKENS = 3000
ANSWER_RETRIES = 2


# ============== gold 空间归一：page_map ==============

def _norm(path) -> str:
    """路径归一：反斜杠 -> 正斜杠（与 nav_adapter._norm_rel 同规则，评测层自持一份）。"""
    return str(path or "").replace("\\", "/")


def _entry_name(entry) -> str:
    """NavState.start_pages 条目取正名（与 nav_adapter._entry_name 同语义：
    navigator 的 start_pages 是 PageRef，dict 或带属性对象都兼容，评测层不能假设形状）。"""
    if isinstance(entry, dict):
        return entry.get("canonical") or entry.get("title") or ""
    return getattr(entry, "canonical", None) or getattr(entry, "title", None) or ""


def build_page_map(wiki_db) -> dict:
    """Wiki 索引库 -> {归一化路径: {页面正名}}。

    覆盖两个键空间：pages.page_path（渲染页文件）与 pages.sources（来源笔记列表）。
    判定层用它把引擎产出的证据/引用路径映射回页面正名，与 canonical gold 相交。
    """
    mapping = defaultdict(set)
    conn = sqlite3.connect(str(wiki_db))
    try:
        rows = conn.execute("SELECT canonical, page_path, sources FROM pages").fetchall()
    finally:
        conn.close()
    for canonical, page_path, sources in rows:
        if page_path:
            mapping[_norm(page_path)].add(canonical)
        try:
            src_list = json.loads(sources) if sources else []
        except (TypeError, ValueError):
            src_list = []
        if isinstance(src_list, list):
            for s in src_list:
                rel = s.get("rel_path") if isinstance(s, dict) else s
                if rel:
                    mapping[_norm(rel)].add(canonical)
    return dict(mapping)


def _evidence_keys(paths, page_map) -> set:
    """证据路径集合 -> {归一化路径} ∪ {映射出的页面正名}（一套公式覆盖两种 gold 空间）。"""
    keys = set()
    for p in paths:
        if not p:
            continue
        normed = _norm(p)
        keys.add(normed)
        keys.update(page_map.get(normed, ()))
    return keys


# ============== 判定（gold 空间归一层；结构与 eval.judge 对齐，口径可比）==============

def judge_wiki(case: dict, evidence_paths: list, citations: list, page_map: dict) -> dict:
    """按金标准判定单题指标。指标键与 tools/eval.py judge() 一致，便于同一套汇总/对比。

    与 eval.judge 的唯一差别：证据/引用先经 page_map 归一到「路径 ∪ 正名」双空间再与
    gold 相交——路径型 gold（企业库用例）行为与 eval.judge 完全一致（可比 T0 基线）；
    正名型 gold（Wiki 用例）靠映射层命中。引用自洽率恒在引擎原生路径空间判定（防编造）。
    """
    gold = set(case.get("gold") or [])
    ev_norm = {_norm(p) for p in (evidence_paths or []) if p}
    ev_keys = _evidence_keys(evidence_paths or [], page_map)
    cites = citations or []

    def _cite_hit(c) -> bool:
        rel = _norm(c.get("rel_path"))
        if not rel:
            return False
        return bool(gold & ({rel} | set(page_map.get(rel, ()))))

    cite_in_gold = sum(1 for c in cites if _cite_hit(c))
    cite_in_ev = sum(1 for c in cites if _norm(c.get("rel_path")) in ev_norm)
    covered = len(gold & ev_keys)
    return {
        "decision_hit": bool(covered),
        "evidence_coverage": (covered / len(gold)) if gold else 0.0,
        "citation_total": len(cites),
        "citation_accuracy": (cite_in_gold / len(cites)) if cites else 0.0,
        # W20 批 2b：hit 率（引用集与 gold 交集非空即 1 分）——A04 这类
        # 「引了两条、一条落在 gold」的题在精确率里只有 0.5，但它确实给出了正确依据。
        "citation_hit": bool(cite_in_gold),
        "citation_self_consistent": (cite_in_ev / len(cites)) if cites else 0.0,
        "invalid_citation_rate": 0.0,  # 由作答结果覆盖
    }


def _gold_is_canonical(case: dict) -> bool:
    gold = case.get("gold") or []
    return bool(gold) and not any("/" in g or str(g).lower().endswith(".md") for g in gold)


# ============== 引擎 runner（只调公开入口）==============

def _reset_llm_usage():
    LAST_LLM_USAGE["input_tokens"] = 0
    LAST_LLM_USAGE["output_tokens"] = 0


def _usage_dict(usage) -> dict:
    u = usage if isinstance(usage, dict) else {}
    return {"input_tokens": int(u.get("input_tokens") or 0),
            "output_tokens": int(u.get("output_tokens") or 0)}


REFUSAL_MARKERS = ("未找到足够依据", "没有足够依据", "没有找到足够依据", "证据不足",
                   "资料不足", "无法回答", "未找到相关", "没有关于")


def looks_like_refusal(text: str) -> bool:
    """答案本身在说「没找到依据」——库外题里这同样算正确拒答。

    W20 实测 D02：系统读到两篇无关笔记后仍明确写「现有证据中没有关于考驾照的内容」，
    旧判据（只看有没有产出证据）会把它判成答错。判据改成「没证据 或 答案自述没依据」。
    """
    t = text or ""
    return any(marker in t for marker in REFUSAL_MARKERS)


def run_navigator_case(case: dict, *, provider, wiki_db, page_map, llm=None, cfg=None,
                       retriever=None, vault_root=None,
                       max_hops=3, max_pages=8, pages_per_hop=2) -> dict:
    """navigator 引擎单题：nav_adapter.run_navigator 一条龙（生产 /api/wiki 同款入口）。

    retriever / vault_root 缺省走生产默认（page_candidates 粗筛、默认 vault 根），
    测试与专项评测可以注入自己的检索器/语料根。
    """
    from kb_retrieval.nav_adapter import run_navigator  # 局部 import：仅 navigator 模式需要

    query = case["query"]
    _reset_llm_usage()
    t0 = time.perf_counter()
    state, response = run_navigator(query, provider=provider, db_path=str(wiki_db),
                                    retriever=retriever, llm=llm, cfg=cfg,
                                    vault_root=vault_root,
                                    max_hops=max_hops, max_pages=max_pages,
                                    pages_per_hop=pages_per_hop)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    evidence = response.get("evidence") or []
    answer = response.get("answer") or {}
    if not isinstance(answer, dict):
        answer = {}
    citations = answer.get("citations") or []
    dapi = response.get("decision_api") or {}
    ev_paths = [e.get("rel_path") for e in evidence if e.get("rel_path")]

    gold = set(case.get("gold") or [])
    snapshot_pages = set()
    for snap in (response.get("candidate_snapshot") or []):
        snapshot_pages.update(snap.get("paths") or [])
    visited = set(state.visited.keys()) if isinstance(state.visited, dict) else set()
    recall_hit = bool(gold & _evidence_keys(snapshot_pages | visited, page_map)) if gold else None

    start_pages = [_entry_name(p) for p in (state.start_pages or [])]
    canonical_gold = _gold_is_canonical(case)
    start_hit = (bool(gold & set(start_pages)) if (gold and start_pages and canonical_gold)
                 else (None if not canonical_gold else False))
    read_pages = []
    for hop in (state.hops or []):
        read_pages.extend(getattr(hop, "read_pages", None) or [])

    score = judge_wiki(case, ev_paths, citations, page_map)
    score["invalid_citation_rate"] = float(answer.get("invalid_citation_rate") or 0.0)
    score.update(judge_disambig(case, citations, answer.get("text") or ""))
    return {
        "engine": "navigator",
        "id": case["id"], "type": case.get("type", ""), "query": query,
        "gold": case.get("gold") or [],
        "evidence_paths": ev_paths,
        "citations": [{"n": c.get("n"), "rel_path": c.get("rel_path")} for c in citations],
        "answer": answer.get("text") or "",
        "answer_tokens": {"input_tokens": LAST_LLM_USAGE["input_tokens"],
                          "output_tokens": LAST_LLM_USAGE["output_tokens"]},
        "decision_tokens": _usage_dict(dapi.get("usage")),
        "decision_calls": int(dapi.get("calls") or 0),
        "elapsed_ms": round(elapsed_ms, 1),
        "stop_reason": state.stop_reason,
        "degraded": bool(state.degraded),
        "converged": state.stop_reason == STOP_CONVERGED and not bool(state.degraded),
        "start_pages": start_pages,
        "start_hit": start_hit,
        "hops": len(state.hops or []),
        "read_pages": read_pages,
        "recall_hit": recall_hit,
        "correct_refusal": (not ev_paths) or looks_like_refusal(answer.get("text") or ""),  # 库外题：没产出证据 或 答案自述没依据
        **score,
    }


def run_legacy_case(case: dict, *, agent, page_map) -> dict:
    """legacy 引擎单题：KBWikiAgent.run_events（对照基线引擎，只读不优化）。"""
    query = case["query"]
    _reset_llm_usage()
    t0 = time.perf_counter()
    result = None
    for event in agent.run_events(query):
        if event.get("type") == "result":
            result = event.get("data")
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if not result:
        return {"engine": "legacy", "id": case["id"], "type": case.get("type", ""),
                "query": query, "gold": case.get("gold") or [],
                "evidence_paths": [], "citations": [], "answer": "",
                "answer_tokens": {"input_tokens": 0, "output_tokens": 0},
                "decision_tokens": {"input_tokens": 0, "output_tokens": 0},
                "decision_calls": 0, "elapsed_ms": round(elapsed_ms, 1),
                "stop_reason": "检索流程没有产出结果", "degraded": True, "converged": False,
                "start_pages": None, "start_hit": None, "hops": None, "read_pages": [],
                "recall_hit": None, "correct_refusal": True,
                "decision_hit": False, "evidence_coverage": 0.0, "citation_total": 0,
                "citation_accuracy": 0.0, "citation_self_consistent": 0.0,
                "invalid_citation_rate": 0.0}
    evidence = result.get("evidence") or []
    answer = result.get("answer") or {}
    if not isinstance(answer, dict):
        answer = {}
    citations = answer.get("citations") or []
    dapi = result.get("decision_api") or {}
    ev_paths = [e.get("rel_path") for e in evidence if e.get("rel_path")]

    gold = set(case.get("gold") or [])
    snapshot_pages = set()
    for snap in (result.get("candidate_snapshot") or []):
        snapshot_pages.update(snap.get("paths") or [])
    recall_hit = bool(gold & _evidence_keys(snapshot_pages, page_map)) if gold else None

    score = judge_wiki(case, ev_paths, citations, page_map)
    score["invalid_citation_rate"] = float(answer.get("invalid_citation_rate") or 0.0)
    score.update(judge_disambig(case, citations, answer.get("text") or ""))
    return {
        "engine": "legacy",
        "id": case["id"], "type": case.get("type", ""), "query": query,
        "gold": case.get("gold") or [],
        "evidence_paths": ev_paths,
        "citations": [{"n": c.get("n"), "rel_path": c.get("rel_path")} for c in citations],
        "answer": answer.get("text") or "",
        "answer_tokens": {"input_tokens": LAST_LLM_USAGE["input_tokens"],
                          "output_tokens": LAST_LLM_USAGE["output_tokens"]},
        "decision_tokens": _usage_dict(dapi.get("usage")),
        "decision_calls": int(dapi.get("calls") or 0),
        "elapsed_ms": round(elapsed_ms, 1),
        "stop_reason": result.get("stop_reason"),
        "degraded": False,  # 旧引擎没有 degraded 概念；收敛看 stop_reason
        "converged": result.get("stop_reason") == STOP_CONVERGED,
        "start_pages": None, "start_hit": None, "hops": None, "read_pages": [],
        "recall_hit": recall_hit,
        "correct_refusal": (not ev_paths) or looks_like_refusal(answer.get("text") or ""),
        **score,
    }


def run_cards_case(case: dict, *, provider, db_path, cards, page_map,
                   llm=None, cfg=None, max_select=DEFAULT_MAX_SELECT,
                   per_note=CHUNK_PER_NOTE, evidence_limit=EVIDENCE_LIMIT) -> dict:
    """cards 引擎单题：卡片选择 → 反查取证 → 作答（口径与 tools/eval_cards.py 一致）。"""
    query = case["query"]
    _reset_llm_usage()
    t0 = time.perf_counter()

    pick = select_cards(query, provider=provider, db_path=str(db_path),
                        cards=cards, max_select=max_select)
    evidence, ev_note = [], ""
    if pick.cards and not pick.degraded:
        evidence, ev_note = evidence_for_cards(pick.cards, query=query, db_path=str(db_path),
                                               per_note=per_note, limit=evidence_limit)

    out = None
    if evidence and not pick.degraded:
        def _call(messages, _cfg):
            if llm is not None:
                return llm(messages, _cfg)
            return chat_completion(messages, cfg, max_tokens=ANSWER_MAX_TOKENS)
        for _ in range(ANSWER_RETRIES + 1):
            out = answer_with_citations(query, evidence, llm=_call, cfg=cfg)
            if not getattr(out, "error", ""):
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000
    citations = list(getattr(out, "citations", None) or []) if out else []
    answer_text = getattr(out, "text", "") if out else ""
    invalid = float(getattr(out, "invalid_citation_rate", 0.0) or 0.0) if out else 0.0
    ev_paths = [e.get("rel_path") for e in evidence if e.get("rel_path")]

    gold = set(case.get("gold") or [])
    score = judge_wiki(case, ev_paths, citations, page_map)
    score["invalid_citation_rate"] = invalid
    score.update(judge_disambig(case, citations, answer_text))
    return {
        "engine": "cards",
        "id": case["id"], "type": case.get("type", ""), "query": query,
        "gold": case.get("gold") or [],
        "evidence_paths": ev_paths,
        "citations": [{"n": c.get("n"), "rel_path": c.get("rel_path")} for c in citations],
        "answer": answer_text,
        "answer_tokens": {"input_tokens": LAST_LLM_USAGE["input_tokens"],
                          "output_tokens": LAST_LLM_USAGE["output_tokens"]},
        "decision_tokens": _usage_dict(pick.usage),
        "decision_calls": 1 if (pick.cards and not pick.degraded) else 0,
        "elapsed_ms": round(elapsed_ms, 1),
        "stop_reason": pick.reason if pick.degraded else (ev_note or pick.reason),
        "degraded": bool(pick.degraded),
        "converged": bool(evidence) and not pick.degraded,
        "start_pages": None, "start_hit": None, "hops": None, "read_pages": [],
        "recall_hit": None,  # 卡片层没有候选快照，快照召回不计
        "correct_refusal": (not ev_paths) or looks_like_refusal(answer_text),
        **score,
    }


# ============== 路径质量指标（只对 navigator）==============

def path_quality(rows: list) -> dict:
    """navigator 路径质量：起始页选对率 / 平均跳数 / 收敛率 / 误跳率（T29 验收门）。"""
    nav = [r for r in rows if r.get("engine") == "navigator"]
    if not nav:
        return {}
    starts = [r for r in nav if r.get("start_hit") is not None]
    total_read = sum(len(r.get("read_pages") or []) for r in nav)
    wrong_read = sum(1 for r in nav for p in (r.get("read_pages") or [])
                     if p not in set(r.get("gold") or []))
    out = {
        "count": len(nav),
        "start_page_hit_rate": (sum(1 for r in starts if r["start_hit"]) / len(starts))
                               if starts else None,
        "avg_hops": statistics.mean([r.get("hops") or 0 for r in nav]),
        "convergence_rate": sum(1 for r in nav if r.get("converged")) / len(nav),
        "detour_rate": (wrong_read / total_read) if total_read else 0.0,
        "pages_read_total": total_read,
        "wrong_read_total": wrong_read,
    }
    # T29 验收门（docs/WIKI-LINE-REFACTOR-V2.md）：起始页 ≥80%、平均跳数 ≤3、收敛率 ≥60%
    out["gate_start_page"] = (out["start_page_hit_rate"] or 0) >= 0.80
    out["gate_avg_hops"] = out["avg_hops"] <= 3
    out["gate_convergence"] = out["convergence_rate"] >= 0.60
    return out


def correct_refusal_rate(rows: list) -> dict:
    """库外题（gold 为空）单独成组：没产出证据 = 正确拒答。"""
    nik = [r for r in rows if not (r.get("gold") or [])]
    if not nik:
        return {}
    return {"count": len(nik),
            "correct_refusal_rate": sum(1 for r in nik if r.get("correct_refusal")) / len(nik)}


def bucket_metrics(rows: list) -> dict:
    """W19：按 gold 是否为空分桶，库内/库外各用独立分母（口径归位）。

    历史口径把 8 道库外题（gold 为空、正确行为是拒答）当成"答错"计入同一分母：
    citation_accuracy=0 / decision_hit=False 直接把均值拉低约 18pt，报告失真。
    本函数只重算口径，不碰任何检索/导航/作答逻辑：

    - in_kb（gold 非空）：决策后命中、引用正确率等按库内题各自分母；
    - not_in_kb（gold 空）：正确率 = correct_refusal_rate（没产出证据 = 正确拒答），
      decision_hit / citation_accuracy 在桶里保留原值但标注不适用。

    桶内字段由 summarize() 的 agg() 产出（同一套汇总公式，避免第二真相源）。
    """
    def _bucket(items: list, name: str, correctness: str) -> dict | None:
        if not items:
            return None
        out = {"bucket": name, "count": len(items), "correctness_metric": correctness}
        out.update(summarize_rows(items).get("all") or {})
        if name == "in_kb":
            # W20 批 2b：in_kb 报两个数——精确率（每条引用都在 gold，严格）与
            # hit 率（引用集与 gold 有交集即 1 分，多引不扣杀）。
            # 历史报告没有 citation_hit 字段时用 citation_accuracy>0 回推（等价定义）。
            hit = sum(1 for r in items if r.get("citation_hit")
                      or (r.get("citation_accuracy") or 0) > 0)
            out["citation_hit_rate"] = hit / len(items)
            out["citation_precision"] = out.get("citation_accuracy")
        if name == "not_in_kb":
            refuse = sum(1 for r in items if r.get("correct_refusal")) / len(items)
            out["correct_refusal_rate"] = refuse
            out["answered_rate"] = 1 - refuse
            out["decision_hit_note"] = "gold 为空，命中与否无定义"
            out["citation_accuracy_note"] = "库外题不看引用正确率"
        return out

    return {
        "in_kb": _bucket([r for r in rows if r.get("gold")], "in_kb", "citation_accuracy"),
        "not_in_kb": _bucket([r for r in rows if not r.get("gold")], "not_in_kb",
                             "correct_refusal_rate"),
    }


# ============== 基线与报告 ==============

def load_baseline(path) -> dict:
    """读基线指标。兼容两种形状：baseline_before.json（eval_baseline 包装）与
    metrics_full_t0.json（summarize 直出/带 metrics 键）。"""
    p = Path(path) if path else None
    if not p or not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "eval_baseline" in data:
        return baseline_metrics(p)
    metrics = data.get("metrics") if isinstance(data, dict) else None
    if isinstance(metrics, dict):
        return metrics
    return data if isinstance(data, dict) else {}


def _pct(value) -> str:
    """百分比渲染；None / 非数值显示为 —（分桶后部分指标不适用）。"""
    return f"{value:.1%}" if isinstance(value, (int, float)) else "—"


def render_markdown(rows: list, metrics: dict, path_q: dict, refusal: dict,
                    base: dict, engine: str, meta: dict) -> str:
    lines = [
        f"# Wiki 线统一评测报告（T11 · engine={engine}）", "",
        f"- 用例：`{meta['cases']}`（{len(rows)} 题）",
        f"- Wiki 索引库：`{meta['wiki_db']}`",
        f"- RAG 索引库：`{meta['db']}`",
        "- 链路：只走公开入口（nav_adapter.run_navigator / KBWikiAgent.run_events /"
        " cards.select_cards + evidence_for_cards + answerer.answer），脚本不复刻生产逻辑",
        "- 判定口径：judge_wiki 把证据/引用经 page_map 归一到「路径 ∪ 页面正名」再与 gold"
        " 相交——路径型 gold 与 T0 基线 judge 可比；正名型 gold（Wiki 用例）靠映射层命中。",
        "  引用自洽率恒在引擎原生路径空间判定。汇总代码复用 tools/eval.py summarize。",
        "- 路径质量指标只对 navigator 产出（V2 T11）。", "",
    ]
    cur = metrics.get("all") or {}
    old = base.get("all") or {}

    # W19：库内/库外分桶（正文主口径）。all 口径保留在下方"与基线对比"里只作历史对照。
    in_kb = cur.get("in_kb") or {}
    nik = cur.get("not_in_kb") or {}
    if in_kb or nik:
        lines += ["## 分桶指标（库内 / 库外分母分离）", "",
                  "| 桶 | 题数 | 决策后命中 | 引用命中率 | 引用精确率 | 引用自洽率 | 越界引用率 | 正确拒答率 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        if in_kb:
            lines.append(
                f"| 库内（gold 非空） | {in_kb['count']} | {_pct(in_kb.get('decision_hit'))} | "
                f"{_pct(in_kb.get('citation_hit_rate'))} | "
                f"{_pct(in_kb.get('citation_accuracy'))} | "
                f"{_pct(in_kb.get('citation_self_consistent'))} | "
                f"{_pct(in_kb.get('invalid_citation_rate'))} | — |")
        if nik:
            lines.append(
                f"| 库外（gold 空） | {nik['count']} | — | — | — | — | — | "
                f"{_pct(nik.get('correct_refusal_rate'))} |")
        lines += ["",
                  "> 引用命中率 = 引用集与 gold 交集非空的题占比（多引不扣杀，A04 场景）；"
                  "引用精确率 = 逐条引用落在 gold 的比例。库外题的正确行为是拒答，正确率按 correct_refusal_rate 计，不参与"
                  "引用正确率/决策命中的判定。历史版本（v2–v7 报告的 metrics.all）把库外题"
                  "的 0 分混进同一分母，已不是本表口径，两者**不可直接混比**。"]
    keys = [
        ("decision_hit", "决策后命中"),
        ("citation_accuracy", "引用正确率"),
        ("citation_self_consistent", "引用自洽率"),
        ("invalid_citation_rate", "越界引用率"),
        ("recall@24", "快照命中（参考）"),
    ]
    lines += ["", "## 与基线对比（all 口径，含库外题分母）", "",
              "> 历史口径：库外题（gold 空）也计入分母，数值系统性偏低；"
              "与上方分桶表不可混比，保留仅为对齐旧报告。", "",
              "| 指标 | 基线 | 本次 | 变化 |", "|---|---:|---:|---:|"]
    for key, label in keys:
        c = cur.get(key, 0)
        o = old.get(key)
        if o is None:
            delta = "（基线无此项）"
        else:
            d = (c - o) * 100
            delta = f"{'+' if d >= 0 else ''}{d:.1f}pt"
        o_s = f"{o:.1%}" if o is not None else "—"
        lines.append(f"| {label} | {o_s} | {c:.1%} | {delta} |")

    if path_q:
        gate = "✅" if (path_q["gate_start_page"] and path_q["gate_avg_hops"]
                        and path_q["gate_convergence"]) else "❌"
        lines += ["", f"## 路径质量（navigator，T29 门 {gate}）", "",
                  "| 指标 | 值 | T29 门 |", "|---|---:|---:|",
                  f"| 起始页选对率 | {path_q['start_page_hit_rate'] or 0:.1%} | ≥80% |",
                  f"| 平均跳数 | {path_q['avg_hops']:.2f} | ≤3 |",
                  f"| 收敛率 | {path_q['convergence_rate']:.1%} | ≥60% |",
                  f"| 误跳率 | {path_q['detour_rate']:.1%} | 参考值 |",
                  f"| 读页总数（误跳） | {path_q['pages_read_total']}（{path_q['wrong_read_total']}） | — |",
                  "",
                  "> 误跳率口径：每跳读的页 ∉ gold（gold 只给关键页时该值为噪声参考，"
                  "中间页是否该读由人工抽查 trace 判断）。"]
    if refusal:
        lines += ["", "## 库外题（gold 为空，正确拒答率）", "",
                  f"- {refusal['count']} 题，正确拒答（未产出证据）"
                  f"{refusal['correct_refusal_rate']:.1%}"]

    lines += ["", "## 成本", "",
              f"- 决策 token：输入 {sum(r['decision_tokens']['input_tokens'] for r in rows)}"
              f" / 输出 {sum(r['decision_tokens']['output_tokens'] for r in rows)}"
              f"（调用 {sum(r.get('decision_calls') or 0 for r in rows)} 次）",
              f"- 作答 token：输入 {sum(r['answer_tokens']['input_tokens'] for r in rows)}"
              f" / 输出 {sum(r['answer_tokens']['output_tokens'] for r in rows)}",
              f"- 平均耗时：{(statistics.mean([r.get('elapsed_ms', 0) for r in rows])
                              if rows else 0):.0f} ms/题",
              "", "## 逐题明细", "",
              "| 题号 | 类型 | 起始页 | 跳数 | 停步原因 | 决策调用 | 决策tok | 作答tok | 命中 | 引用正确 | 耗时ms |",
              "|---|---|---|---:|---|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        start = (r.get("start_pages") or ["—"])[0]
        lines.append(
            f"| {r['id']} | {r.get('type', '')} | {start} | {r.get('hops') if r.get('hops') is not None else '—'} | "
            f"{str(r.get('stop_reason') or '')[:24]} | {r.get('decision_calls', 0)} | "
            f"{r['decision_tokens']['input_tokens']} | {r['answer_tokens']['input_tokens']} | "
            f"{'是' if r.get('decision_hit') else '否'} | {r.get('citation_accuracy', 0):.0%} | "
            f"{r.get('elapsed_ms', 0):.0f} |")
    return "\n".join(lines) + "\n"


# ============== 费用预估（执行前打印）==============

def print_cost_estimate(engine: str, n: int, args) -> None:
    if engine == "navigator":
        print(f"[费用预估] navigator × {n} 题：决策 ≈ 每题 1 次起始页 + 最多 {args.max_hops} 轮×3 题；"
              "按 T28/W5 实测 ≈ 900–1200 决策 input token/题")
        print("[费用预估] 作答 ≈ 每题 1 次 chat 调用，input ≈ 1500–2500、output ≈ 300 token")
    elif engine == "legacy":
        print(f"[费用预估] legacy × {n} 题：逐轮决策 + 1 次作答；按 T0 基线 37 题均值 ≈ "
              "决策 3,087 + 作答 2,254 token/题")
    else:
        print(f"[费用预估] cards × {n} 题：每题 1 次卡片选择（多批聚合）+ 1 次作答；"
              "按 T25 cards 37 题均值 ≈ 决策 11,363 + 作答 4,281 token/题")
    print("[费用预估] 建议先 --limit 5 小样；执行中 Ctrl-C 可中断")


# ============== 主入口 ==============

def main():
    ap = argparse.ArgumentParser(description="T11 Wiki 线统一评测（navigator/legacy/cards）")
    ap.add_argument("--engine", required=True, choices=ENGINE_CHOICES)
    ap.add_argument("--cases", default=None,
                    help="用例 JSON；缺省 navigator/legacy=data/eval_cases_wiki.json、"
                         "cards=data/eval_cases_enterprise.json")
    ap.add_argument("--db", default=str(PROJECT_ROOT / "data" / "kb_index.db"),
                    help="RAG 索引库（legacy 作答检索 / cards 卡片表）")
    ap.add_argument("--qdrant", default=None, help="向量目录；缺省与 db 同目录 qdrant")
    ap.add_argument("--wiki-db", default=str(WIKI_INDEX_DB),
                    help="Wiki 索引库（navigator 页面/来源，page_map 数据源）")
    ap.add_argument("--baseline", default=None,
                    help="基线指标 JSON；缺省 navigator/legacy 用 data/baseline/metrics_full_t0.json")
    ap.add_argument("--out", default=None, help="指标 JSON 输出；缺省 data/eval_report_v2_<engine>.json")
    ap.add_argument("--md", default=None, help="Markdown 报告；缺省 data/评测报告_v2_<engine>.md")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题（先小样）")
    ap.add_argument("--max-hops", type=int, default=3)
    ap.add_argument("--max-pages", type=int, default=8)
    ap.add_argument("--pages-per-hop", type=int, default=1)  # T19：pph=1 为生产默认
    ap.add_argument("--max-select", type=int, default=DEFAULT_MAX_SELECT)
    args = ap.parse_args()

    engine = args.engine
    cases_path = Path(args.cases) if args.cases else (
        ENTERPRISE_CASES if engine == "cards" else WIKI_CASES)
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]

    out_path = Path(args.out) if args.out else (
        PROJECT_ROOT / "data" / f"eval_report_v2_{engine}.json")
    md_path = Path(args.md) if args.md else (
        PROJECT_ROOT / "data" / f"评测报告_v2_{engine}.md")
    baseline_path = args.baseline or (
        str(DEFAULT_BASELINE_WIKI) if engine in ("navigator", "legacy") else None)

    db_path = Path(args.db)
    qdrant_path = Path(args.qdrant) if args.qdrant else db_path.parent / "qdrant"
    wiki_db = Path(args.wiki_db)

    print_cost_estimate(engine, len(cases), args)

    page_map = build_page_map(wiki_db)
    rows = []

    if engine == "navigator":
        from kb_core.config import build_provider
        provider = build_provider()
        for c in cases:
            r = run_navigator_case(c, provider=provider, wiki_db=wiki_db, page_map=page_map,
                                   max_hops=args.max_hops, max_pages=args.max_pages,
                                   pages_per_hop=args.pages_per_hop)
            rows.append(r)
            print(f"[{r['id']}/{r['type']}] 命中={'是' if r['decision_hit'] else '否'} "
                  f"跳数={r['hops']} 停步={str(r['stop_reason'])[:20]} "
                  f"决策tok={r['decision_tokens']['input_tokens']} 耗时={r['elapsed_ms']:.0f}ms")
    elif engine == "legacy":
        engine_obj = KBAnswer(db_path=db_path, qdrant_path=qdrant_path)
        agent = KBWikiAgent(engine_obj)
        try:
            for c in cases:
                r = run_legacy_case(c, agent=agent, page_map=page_map)
                rows.append(r)
                print(f"[{r['id']}/{r['type']}] 命中={'是' if r['decision_hit'] else '否'} "
                      f"停步={str(r['stop_reason'])[:20]} "
                      f"决策tok={r['decision_tokens']['input_tokens']} 耗时={r['elapsed_ms']:.0f}ms")
        finally:
            engine_obj.close()
    else:
        from kb_core.config import build_provider
        provider = build_provider()
        cards = load_cards(db_path)
        cfg = load_llm_config()
        for c in cases:
            r = run_cards_case(c, provider=provider, db_path=db_path, cards=cards,
                               page_map=page_map, cfg=cfg, max_select=args.max_select)
            rows.append(r)
            print(f"[{r['id']}/{r['type']}] 命中={'是' if r['decision_hit'] else '否'} "
                  f"证据={len(r['evidence_paths'])} 耗时={r['elapsed_ms']:.0f}ms")

    metrics = summarize_rows(rows)
    # W19：metrics.all 保留原口径数字（历史对照用），另挂 in_kb / not_in_kb 两个子桶。
    metrics.setdefault("all", {}).update(bucket_metrics(rows))
    path_q = path_quality(rows)
    refusal = correct_refusal_rate(rows)
    base = load_baseline(baseline_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "engine": engine, "cases": str(cases_path), "count": len(rows),
        "metrics": metrics, "path_quality": path_q,
        "not_in_kb": refusal, "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(
        rows, metrics, path_q, refusal, base, engine,
        {"cases": str(cases_path), "wiki_db": str(wiki_db), "db": str(db_path)}),
        encoding="utf-8")

    tot_in = sum(r["decision_tokens"]["input_tokens"] for r in rows)
    ans_in = sum(r["answer_tokens"]["input_tokens"] for r in rows)
    print(f"报告: {md_path} | 指标: {out_path}")
    print(f"决策 input token 合计 {tot_in}；作答 input token 合计 {ans_in}")


if __name__ == "__main__":
    main()
