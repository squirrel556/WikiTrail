# -*- coding: utf-8 -*-
# ============== 模块名称：T11 正式评测脚本（tools/eval.py）==============
# 职责：走**公开入口**跑 37 题企业评测集，算四项指标，与改造前基线逐项对比。
#
# 为什么单独写这个脚本（而不复用 tools/eval_wiki.py）：
#   eval_wiki.py 是改造前的老评测，它复刻了一套生产逻辑（自己拼候选、自己调决策、
#   自己调回答），正是 T11 要根治的病根——"评测分数与生产实际不一致"。
#   本脚本严格只调公开模块，不在脚本里重写任何检索/决策/作答逻辑：
#     - 路由   kb_retrieval.router.route()        选库 + 选路径（单库跳过、默认 hybrid）
#     - 检索   kb_answer.KBAnswer.ask()           全文 + 向量双路，拿原文证据（带路径行号）
#     - 作答   kb_retrieval.answerer.answer()     生成带引用回答 + 引用校验
#     - 判定   judge()                            只做"对答案"，不参与生产流程
#
# 三个口径决定（别改回去，均有据可查）：
#   1. recall@24 **仅作参考值、不作验收**（SPEC 第 13 节）：它曾因评测自建候选池而与生产
#      不一致。本脚本不自建候选，recall 直接从公开检索的 fused 结果算，且在报告里标明参考。
#   2. 决策后命中 / 引用正确 / 引用自洽 的判定口径与老基线 judge() 完全一致，保证逐项可比：
#       decision_hit = 证据页含任一 gold；citation_accuracy = 引用落在 gold 的比例；
#       citation_self_consistent = 引用页都在证据池内（防编造）。
#   3. 证据来自 KBAnswer 的原文片段（rel_path + 行号），枢纽页不进证据池（红线）。
#
# 用法：
#   python tools/eval.py --db data/eval_work/kb_index.db --qdrant data/eval_work/qdrant \
#       --cases data/eval_cases_enterprise.json --baseline data/baseline/baseline_before.json
#   --limit N  只跑前 N 题（烟测）；--no-answer 只检索不调回答模型（零费用，验证链路）。

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

# 作为 `python tools/eval.py` 直接运行时，项目根目录不在 sys.path，
# 显式加进去才能 import kb_* 模块（老脚本 eval_wiki.py 同样处理）。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kb_answer import KBAnswer
from kb_retrieval.answerer import answer as answer_with_citations
from kb_retrieval.router import route
from kb_agent import load_llm_config, chat_completion, LAST_LLM_USAGE

DEFAULT_CASES = PROJECT_ROOT / "data" / "eval_cases_enterprise.json"
DEFAULT_BASELINE = PROJECT_ROOT / "data" / "baseline" / "baseline_before.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval_report.json"
DEFAULT_MD = PROJECT_ROOT / "data" / "评测报告_v2.md"

TYPE_LABEL = {
    "definition": "定义", "proper": "专有名词", "compare": "对比",
    "stat": "统计", "multihop": "多跳", "disambig": "同名消歧",
}


# ============== 判定（只对答案，不碰生产逻辑）==============

def judge(case: dict, evidence_paths: list[str], citations: list[dict]) -> dict:
    """按金标准判定四项指标的单题得分。口径与改造前 eval_wiki.judge 一致，保证可比。"""
    gold = set(case.get("gold") or [])
    ev = set(evidence_paths or [])
    cites = citations or []
    covered = len(gold & ev)
    cite_in_gold = sum(1 for c in cites if c.get("rel_path") in gold)
    cite_in_ev = sum(1 for c in cites if c.get("rel_path") in ev)
    return {
        "decision_hit": bool(covered),
        "evidence_coverage": (covered / len(gold)) if gold else 0.0,
        "citation_total": len(cites),
        "citation_accuracy": (cite_in_gold / len(cites)) if cites else 0.0,
        "citation_self_consistent": (cite_in_ev / len(cites)) if cites else 0.0,
        "invalid_citation_rate": 0.0,  # 由作答结果覆盖（越界引用比例，T10 验收项）
    }


def judge_disambig(case: dict, citations: list[dict], answer_text: str) -> dict:
    """同名消歧专项：gold 是全部同名页，看是否都列出、都被引。

    口径 = 改造前冻结基线 tools/eval_wiki.py:judge_disambig（2026-11-24 统一回该口径）：
      listed —— gold 中「被引用」或「回答文本按页面文件名（词干）点名」的个数；
      listed_ratio —— listed / 同名页数；
      all_listed —— 是否全部同名页都被分别说明（规范要求的「全部列出」）；
      distinct_cited —— 被引用的不同同名页数（=1 说明很可能被合并成一个结论）。
    为什么不能只看证据页：同名页多是概念/实体空页（is_empty=1、无 chunks），按证据红线
    永不进 evidence（see kb_wiki.py:763），只看证据会让本指标结构性恒为 0，与基线不可比。
    已知弱点（基线同样存在，保留不改）：同名页文件名相同（concept/Docker.md 与
    entity/Docker.md 词干都是 Docker），「点名」只能证明提到该实体、不能证明分别说明；
    「不合并」由 distinct_cited 与 all_listed 两个指标共同体现。
    """
    if case.get("type") != "disambig":
        return {}
    gold = list(case.get("gold") or [])
    if not gold:
        return {}
    cited = {c.get("rel_path") for c in (citations or []) if c.get("rel_path")}
    text = answer_text or ""
    listed = sum(1 for rel in gold if rel in cited or Path(rel).stem in text)
    return {
        "disambig_listed": listed,
        "disambig_listed_ratio": listed / len(gold),
        "disambig_all_listed": listed == len(gold),
        "disambig_distinct_cited": len(cited & set(gold)),
    }


def summarize(rows: list[dict]) -> dict:
    """逐题汇总成分组指标，字段与 baseline_before.json 一致（decision_hit/citation_accuracy/...）。"""
    def agg(items):
        if not items:
            return {}
        out = {
            "count": len(items),
            # recall@24 参考值：本脚本候选来自公开检索的 fused，不自建；无快照的题不硬算 0
            "recall@24": (sum(1 for r in items if r.get("recall_hit")) /
                          sum(1 for r in items if r.get("recall_hit") is not None))
                         if any(r.get("recall_hit") is not None for r in items) else 0.0,
            "decision_hit": sum(1 for r in items if r.get("decision_hit")) / len(items),
            "citation_accuracy": statistics.mean([r.get("citation_accuracy", 0) for r in items]),
            "citation_self_consistent": statistics.mean(
                [r.get("citation_self_consistent", 0) for r in items]),
            "invalid_citation_rate": statistics.mean(
                [r.get("invalid_citation_rate", 0) for r in items]),
            "elapsed_ms_mean": statistics.mean([r.get("elapsed_ms", 0) for r in items]),
            "decision_tokens": sum(sum(r.get("decision_tokens", {}).values())
                                   for r in items if isinstance(r.get("decision_tokens"), dict)),
            "answer_tokens": sum(sum(r.get("answer_tokens", {}).values())
                                 for r in items if isinstance(r.get("answer_tokens"), dict)),
        }
        dis = [r for r in items if "disambig_all_listed" in r]
        if dis:
            out["disambig_all_listed"] = sum(1 for r in dis if r["disambig_all_listed"]) / len(dis)
            out["disambig_listed_ratio"] = statistics.mean([r["disambig_listed_ratio"] for r in dis])
            out["disambig_distinct_cited"] = statistics.mean([r["disambig_distinct_cited"] for r in dis])
        return out

    out = {"all": agg(rows)}
    for t in TYPE_LABEL:
        subset = [r for r in rows if r.get("type") == t]
        if subset:
            out[t] = agg(subset)
    # 必过用例单列（基线 full_run_reproduced 有这一组，不单列就无法逐组对比）
    must = [r for r in rows if r.get("must_pass")]
    if must:
        out["must_pass"] = agg(must)
    return out


def baseline_metrics(baseline_path: Path) -> dict:
    """从基线文件取"实测重跑"那组指标（full_run_reproduced 优先，其次 full_run）。"""
    if not baseline_path or not baseline_path.is_file():
        return {}
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    ev = data.get("eval_baseline") or {}
    return (ev.get("full_run_reproduced") or {}).get("metrics") or ev.get("full_run") or {}


# ============== 跑一题（只调公开入口）==============

def run_case(case: dict, engine: KBAnswer, cfg: dict | None, *, no_answer: bool,
             estimate: bool = False, size_collector: list | None = None) -> dict:
    """跑单题：route 选路 -> KBAnswer 检索 -> answerer 作答 -> 判定。

    estimate=True 时回答用假函数拦截：只把请求内容字符数记进 size_collector，
    不真调用模型、不花钱。用于跑前按红线报费用。
    """
    query = case["query"]
    t0 = time.time()
    # 公开入口 1：路由（单库默认 hybrid，不花钱）
    rt = route(query, auto_register=True)
    # 公开入口 2：检索（全文+向量双路，拿原文证据，带路径行号）
    res = engine.ask(query, limit=24, retrieval_mode="hybrid", final_limit=10)
    evidence = res.get("evidence") or []
    ev_paths = [e.get("rel_path") for e in evidence if e.get("rel_path")]

    # recall@24 参考值：fused 前 24 条的 rel_path 是否覆盖 gold（不自建候选池）
    gold = set(case.get("gold") or [])
    fused_paths = [h.get("rel_path") for h in (res.get("fused") or [])][:24]
    recall_hit = bool(gold & set(fused_paths)) if gold else None

    # 公开入口 3：作答（生成带引用回答 + 校验），no_answer 时跳过以零成本验证链路
    citations, invalid_rate, answer_text = [], 0.0, ""
    ans_tokens = {"input_tokens": 0, "output_tokens": 0}
    if not no_answer and evidence and (cfg is not None or estimate):
        LAST_LLM_USAGE["input_tokens"] = 0
        LAST_LLM_USAGE["output_tokens"] = 0

        def llm(messages, _cfg):
            if estimate:
                # 假回答：只记录请求规模，返回合规动作让 answerer 正常收尾（零费用）
                if size_collector is not None:
                    size_collector.append(len(json.dumps(messages, ensure_ascii=False)))
                return {"action": "answer",
                        "answer": "估算模式，不实际作答。[1]" if evidence else "未找到",
                        "used_evidence": [1] if evidence else [],
                        "insufficient": False}
            return chat_completion(messages, cfg)

        out = answer_with_citations(query, evidence, llm=llm, cfg={})
        citations = out.citations
        invalid_rate = out.invalid_citation_rate
        answer_text = out.text
        ans_tokens = {
            "input_tokens": LAST_LLM_USAGE["input_tokens"],
            "output_tokens": LAST_LLM_USAGE["output_tokens"],
        }

    score = judge(case, ev_paths, citations)
    score["invalid_citation_rate"] = invalid_rate
    score.update(judge_disambig(case, citations, answer_text))
    return {
        "id": case["id"], "type": case.get("type", ""), "query": query,
        "gold": case.get("gold") or [],
        "must_pass": bool(case.get("must_pass")),  # 必过用例单列（与基线分组对齐）
        "evidence_paths": ev_paths, "citations": citations,
        "recall_hit": recall_hit,
        "route": {"library": rt.library, "path": rt.path,
                  "used_model": rt.used_model, "degraded": rt.degraded},
        "answer": answer_text, "answer_tokens": ans_tokens,
        "decision_tokens": {"input_tokens": 0, "output_tokens": 0},  # 新链路决策层默认关，零成本
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        **score,
    }


# ============== 报告渲染 ==============

def render_markdown(rows: list, metrics: dict, base: dict, db_label: str) -> str:
    lines = [
        "# 正式评测报告 v2（T11）", "",
        f"- 评测库：`{db_label}`",
        f"- 用例数：{len(rows)}",
        "- 指标口径：与改造前基线 judge() 一致；消歧专项与基线 judge_disambig() 一致"
        "（引用 ∪ 回答文本点名文件名）；recall@24 仅参考（SPEC 第 13 节，不作验收）",
        "- 链路：route（公开）→ KBAnswer.ask（公开）→ answerer.answer（公开）；脚本未复刻生产逻辑",
        "",
        "## 与基线对比（all）", "",
        "| 指标 | 改造前 | 本次 | 变化 |", "|---|---:|---:|---:|",
    ]
    keys = [
        ("decision_hit", "决策后命中"),
        ("citation_accuracy", "引用正确率"),
        ("citation_self_consistent", "引用自洽率"),
        ("invalid_citation_rate", "越界引用率"),
        ("recall@24", "recall@24（参考）"),
    ]
    cur = metrics.get("all") or {}
    old = base.get("all") or {}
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

    lines += ["", "## 分组指标", "",
              "| 分组 | 题数 | 决策后命中 | 引用正确 | 引用自洽 | 越界率 |",
              "|---|---:|---:|---:|---:|---:|"]
    for g in ("all", *TYPE_LABEL):
        m = metrics.get(g) or {}
        if not m:
            continue
        lines.append(
            f"| {TYPE_LABEL.get(g, g)} | {m['count']} | {m.get('decision_hit', 0):.1%} | "
            f"{m.get('citation_accuracy', 0):.1%} | {m.get('citation_self_consistent', 0):.1%} | "
            f"{m.get('invalid_citation_rate', 0):.1%} |")

    lines += ["", "## 逐题明细", "",
              "| 题号 | 类型 | 决策后命中 | 引用正确 | 引用自洽 | 引用数 | 耗时ms |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['id']} | {TYPE_LABEL.get(r['type'], r['type'])} | "
            f"{'是' if r['decision_hit'] else '否'} | {r.get('citation_accuracy', 0):.1%} | "
            f"{r.get('citation_self_consistent', 0):.1%} | {r.get('citation_total', 0)} | "
            f"{r.get('elapsed_ms', 0):.0f} |")
    return "\n".join(lines) + "\n"


# ============== 主入口 ==============

def main():
    ap = argparse.ArgumentParser(description="T11 正式评测（走公开入口，与基线对比）")
    ap.add_argument("--db", required=True, help="索引库路径（企业库工作副本）")
    ap.add_argument("--qdrant", default=None, help="向量目录；不传则与 db 同目录的 qdrant")
    ap.add_argument("--cases", default=str(DEFAULT_CASES))
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="指标 JSON 输出")
    ap.add_argument("--md", default=str(DEFAULT_MD), help="Markdown 报告输出")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题（烟测）")
    ap.add_argument("--no-answer", action="store_true", help="只检索不调回答模型（零费用，验证链路）")
    ap.add_argument("--estimate", action="store_true",
                    help="干跑估算费用：假回答拦截，只数 token 不真调用（零费用）")
    args = ap.parse_args()

    db_path = Path(args.db)
    qdrant_path = Path(args.qdrant) if args.qdrant else db_path.parent / "qdrant"
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]

    cfg = None if (args.no_answer or args.estimate) else load_llm_config()
    engine = KBAnswer(db_path=db_path, qdrant_path=qdrant_path)
    rows = []
    sizes = []
    try:
        for c in cases:
            r = run_case(c, engine, cfg, no_answer=args.no_answer,
                         estimate=args.estimate, size_collector=sizes)
            rows.append(r)
            print(f"[{r['id']}/{r['type']}] 命中={'是' if r['decision_hit'] else '否'} "
                  f"引用正确={r.get('citation_accuracy', 0):.0%} 耗时={r['elapsed_ms']:.0f}ms")
    finally:
        engine.close()

    metrics = summarize(rows)
    base = baseline_metrics(Path(args.baseline))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"db": str(db_path), "cases": len(rows), "no_answer": args.no_answer,
         "metrics": metrics, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.md).write_text(render_markdown(rows, metrics, base, str(db_path)), encoding="utf-8")
    tot_in = sum(r["answer_tokens"]["input_tokens"] for r in rows)
    tot_out = sum(r["answer_tokens"]["output_tokens"] for r in rows)
    print(f"报告: {args.md} | 指标: {args.out}")
    print(f"回答 token: 输入 {tot_in} / 输出 {tot_out}")
    if args.estimate:
        # 请求内容以中文为主，按 1 字符 ≈ 1.3~1.8 token 估算输入规模。
        # deepseek-flash 定价见 SPEC 第 11 节，这里只给保守上限，真跑前供用户确认。
        chars = sum(sizes)
        est_lo, est_hi = int(chars * 1.3), int(chars * 1.8)
        print(f"[估算] 实际会调回答模型 {len(sizes)}/{len(cases)} 题")
        print(f"[估算] 请求字符数合计 {chars}，输入 token 约 {est_lo}~{est_hi}")
        print(f"[估算] 输出 token 按每题约 200 估 {len(sizes) * 200}")


if __name__ == "__main__":
    main()
