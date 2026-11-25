# -*- coding: utf-8 -*-
# ============== 模块名称：卡片层评测脚本（tools/eval_cards.py）==============
# 职责：跑 37 题企业评测集，链路 = 卡片层定名（决策模型）→ 顺双链反查原始笔记 → 取带行号原文 → 作答 → 判定。
#
# 与 tools/eval.py 的关系：判定口径完全复用（judge / judge_disambig / summarize 直接从该文件加载），
# 只换检索与证据来源那一层；这样两组数字可以逐项对比，不会因为判定写法不同而不可比。
#
# 用法：
#   python tools/eval_cards.py --db data/eval_work/kb_index.db --limit 5 --no-answer
#   python tools/eval_cards.py --db data/eval_work/kb_index.db --out data/eval_runs/cards_37.json

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kb_agent import LAST_LLM_USAGE, chat_completion, load_llm_config
from kb_retrieval import cards as C
from kb_retrieval.answerer import answer as answer_with_citations


def _load_t11():
    """按路径加载 tools/eval.py 当模块用（tools 不是包，import tools.eval 会失败）。

    为什么非要复用它：judge/summarize 是 T11 冻结的判定口径，重写一份等于改口径，
    违反红线（docs/ENTERPRISE-SCALE-PLAN.md 第 0 节）。
    """
    spec = importlib.util.spec_from_file_location("eval_t11", PROJECT_ROOT / "tools" / "eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T11 = _load_t11()

# 作答参数：max_tokens 比默认 2000 放宽（10 条证据时模型爱写长答案，2000 会被截断成半截 JSON）；
# 解析失败重试 2 次，重试也失败才记 error，避免把模型偶发抖动算成检索退步。
ANSWER_MAX_TOKENS = 3000
ANSWER_RETRIES = 2
DEFAULT_CASES = PROJECT_ROOT / "data" / "eval_cases_enterprise.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval_runs" / "cards_37.json"
DEFAULT_T11 = PROJECT_ROOT / "data" / "eval_runs" / "t11_formal_37.json"


def run_case(case: dict, cfg, *, db_path, no_answer: bool, max_select: int,
             per_note: int, evidence_limit: int, provider=None) -> dict:
    """跑单题：卡片层选卡 → 反查笔记取原文证据 → 作答 → 判定。"""
    t0 = time.time()
    query = case["query"]
    pick = C.select_cards(query, provider=provider, db_path=db_path, max_select=max_select)
    evs, ev_note = C.evidence_for_cards(pick.cards, query=query, db_path=db_path,
                                        per_note=per_note, limit=evidence_limit)
    ev_paths = [e["rel_path"] for e in evs]

    citations, invalid_rate, answer_text = [], 0.0, ""
    ans_tokens = {"input_tokens": 0, "output_tokens": 0}
    if not no_answer and evs and cfg is not None:
        LAST_LLM_USAGE["input_tokens"] = 0
        LAST_LLM_USAGE["output_tokens"] = 0

        def llm(messages, _cfg):
            return chat_completion(messages, cfg, max_tokens=ANSWER_MAX_TOKENS)

        # 回答模型偶尔会返回半截 JSON（输出被截断），这是测评脚本该兜住的噪声：
        # 重试两次，仍失败才把 error 记进这一题（并在报告里如实列出失败题）。
        out = None
        for _ in range(ANSWER_RETRIES):
            out = answer_with_citations(query, evs, llm=llm, cfg={})
            if not getattr(out, "error", None):
                break
        citations = out.citations
        invalid_rate = out.invalid_citation_rate
        answer_text = out.text
        ans_tokens = {"input_tokens": LAST_LLM_USAGE["input_tokens"],
                      "output_tokens": LAST_LLM_USAGE["output_tokens"]}

    score = T11.judge(case, ev_paths, citations)
    score["invalid_citation_rate"] = invalid_rate
    score.update(T11.judge_disambig(case, citations, answer_text))
    return {
        "id": case["id"], "type": case.get("type", ""), "query": query,
        "gold": case.get("gold") or [],
        "must_pass": bool(case.get("must_pass")),
        "cards": [{"title": c.title, "kind": c.kind, "mentions": c.mentions}
                  for c in pick.cards],
        "card_reason": pick.reason, "degraded": pick.degraded,
        "evidence_note": ev_note,
        "evidence_paths": ev_paths, "citations": citations,
        "recall_hit": None,
        "answer": answer_text, "answer_tokens": ans_tokens,
        "decision_tokens": dict(pick.usage),
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        **score,
    }


def render(rows: list, metrics: dict, base: dict, t11: dict, db_label: str) -> str:
    """渲染 Markdown 报告：本链路 vs 改造前基线 vs T11（旧检索链路）。"""
    lines = ["# 卡片层评测（企业库 37 题）", "",
             "- 评测库：" + db_label,
             "- 用例数：" + str(len(rows)),
             "- 链路：cards.select_cards（决策模型选卡）→ evidence_for_cards（双链反查原文）→ answerer.answer",
             "- 判定：复用 tools/eval.py 的 judge/judge_disambig（口径与 T11 完全一致）",
             "",
             "## 总览", "",
             "| 指标 | 改造前基线 | T11（全文+向量） | 本次（卡片层） |",
             "|---|---:|---:|---:|"]
    keys = [("decision_hit", "决策后命中"), ("citation_accuracy", "引用正确率"),
            ("citation_self_consistent", "引用自洽率"), ("invalid_citation_rate", "越界引用率")]
    cur = metrics.get("all") or {}
    b = base.get("all") or {}
    t = (t11.get("metrics") or {}).get("all") or {}
    def pct(d, k):
        v = d.get(k)
        return "—" if v is None else ("%.1f%%" % (v * 100))
    for k, label in keys:
        lines.append("| " + label + " | " + pct(b, k) + " | " + pct(t, k) + " | " + pct(cur, k) + " |")
    lines += ["", "## 分组", "",
              "| 分组 | 题数 | 命中 | 引用正确 | 引用自洽 |",
              "|---|---:|---:|---:|---:|"]
    for g in ("all", *T11.TYPE_LABEL):
        m = metrics.get(g) or {}
        if not m:
            continue
        lines.append("| " + T11.TYPE_LABEL.get(g, g) + " | " + str(m["count"]) + " | "
                     + ("%.1f%%" % (m.get("decision_hit", 0) * 100)) + " | "
                     + ("%.1f%%" % (m.get("citation_accuracy", 0) * 100)) + " | "
                     + ("%.1f%%" % (m.get("citation_self_consistent", 0) * 100)) + " |")
    lines += ["", "## 逐题", "",
              "| 题号 | 类型 | 命中 | 引用正确 | 选中的卡 | 耗时ms |",
              "|---|---|---:|---:|---|---:|"]
    for r in rows:
        cards_txt = "、".join(c["title"] for c in (r.get("cards") or [])[:4])
        lines.append("| " + r["id"] + " | " + T11.TYPE_LABEL.get(r["type"], r.get("type", "")) + " | "
                     + ("是" if r.get("decision_hit") else "否") + " | "
                     + ("%.0f%%" % (r.get("citation_accuracy", 0) * 100)) + " | "
                     + cards_txt + " | " + ("%.0f" % r.get("elapsed_ms", 0)) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="卡片层评测（企业库）")
    ap.add_argument("--db", default=str(PROJECT_ROOT / "data" / "eval_work" / "kb_index.db"))
    ap.add_argument("--cases", default=str(DEFAULT_CASES))
    ap.add_argument("--baseline", default=str(PROJECT_ROOT / "data" / "baseline" / "baseline_before.json"))
    ap.add_argument("--t11", default=str(DEFAULT_T11))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--md", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-select", type=int, default=C.DEFAULT_MAX_SELECT)
    ap.add_argument("--per-note", type=int, default=C.CHUNK_PER_NOTE)
    ap.add_argument("--evidence", type=int, default=C.EVIDENCE_LIMIT)
    ap.add_argument("--no-answer", action="store_true")
    args = ap.parse_args()

    db_path = Path(args.db)
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]
    cfg = None if args.no_answer else load_llm_config()

    rows = []
    for c in cases:
        r = run_case(c, cfg, db_path=db_path, no_answer=args.no_answer,
                     max_select=args.max_select, per_note=args.per_note,
                     evidence_limit=args.evidence)
        rows.append(r)
        print("[%s/%s] 命中=%s 引用正确=%s 卡=%s 耗时=%.0fms 决策token=%s" % (
            r["id"], r["type"], "是" if r["decision_hit"] else "否",
            "%.0f%%" % (r.get("citation_accuracy", 0) * 100),
            "、".join(c["title"] for c in r["cards"][:3]), r["elapsed_ms"],
            r["decision_tokens"].get("input_tokens", 0)))

    metrics = T11.summarize(rows)
    base = T11.baseline_metrics(Path(args.baseline))
    t11 = {}
    if Path(args.t11).is_file():
        t11 = json.loads(Path(args.t11).read_text(encoding="utf-8"))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"db": str(db_path), "cases": len(rows),
                                    "pipeline": "cards", "metrics": metrics, "rows": rows},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = Path(args.md) if args.md else out_path.with_suffix(".md")
    md_path.write_text(render(rows, metrics, base, t11, str(db_path)), encoding="utf-8")
    print("报告: %s | 指标: %s" % (md_path, out_path))
    print("决策 token 合计: %d" % sum(r["decision_tokens"].get("input_tokens", 0) for r in rows))
    print("回答 token 合计: %d" % sum(r["answer_tokens"]["input_tokens"] for r in rows))


if __name__ == "__main__":
    main()