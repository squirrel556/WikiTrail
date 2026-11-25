# -*- coding: utf-8 -*-
# ============== 模块名称：eval_rag（RAG 线自有指标）==============
# 模块名由来：eval = 评测，rag = 直接检索问答线。
# 与 tools/eval.py 的区别：eval.py 评的是 Wiki/决策线（目录页选页、决策模型、引用正确率）；
# 本脚本只评 RAG 线（kb_answer.ask 的直接检索：全文四路 + 向量语义 + 融合），不调任何模型，
# 口径与 docs/notes/rag-wiki-decoupling.md 第 5 节「RAG 待定指标」对齐：
#   1. 直接命中率 hit@K   —— 任一 gold 页进入前 K 篇文章即算命中
#   2. gold 覆盖率 cov@K  —— 前 K 篇文章里覆盖了 gold 的几成（多 gold 题更敏感）
#   3. 首条命中排名 MRR   —— 第一个 gold 页排名的倒数
#   4. 证据命中 ev@5      —— gold 页是否进了送给作答的证据池（EVIDENCE_TOP_N=5）
# 用法：
#   python tools/eval_rag.py --cases data/eval_cases_enterprise.json \
#       --db data/eval_work/kb_index.db --qdrant data/eval_work/qdrant --topk 10
import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kb_answer import KBAnswer  # noqa: E402
from kb_search import Channel, direct_hits, fuse, parse  # noqa: E402
from kb_search.retrieve import core_terms  # noqa: E402
from kb_search.compose import EVIDENCE_TOP_N  # noqa: E402


def _uniq(seq):
    out, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


class KeywordEngine:
    """只走文本四路的轻量引擎：不建 Qdrant 连接（重建向量时目录被锁也能跑）。"""

    def __init__(self, db_path):
        self.db_path = Path(db_path)

    def ask(self, query, limit=10, retrieval_mode="keyword", final_limit=10):
        parsed = parse(query)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            parsed = core_terms(conn, parsed)
            direct = direct_hits(conn, parsed, limit=limit)
        finally:
            conn.close()
        fused = fuse(parsed, [Channel("全文", direct)])
        evidence = [h for h in fused if h["is_evidence"]][:EVIDENCE_TOP_N]
        return {"fused": fused, "evidence": evidence}

    def close(self):
        pass


def run(cases, engine, topk, mode):
    rows = []
    for case in cases:
        res = engine.ask(case["query"], limit=topk, retrieval_mode=mode, final_limit=topk)
        ranked = _uniq(h["rel_path"] for h in res["fused"])
        gold = [g for g in case["gold"]]
        top = ranked[:topk]
        hit_paths = [g for g in gold if g in top]
        rank = next((i + 1 for i, p in enumerate(ranked) if p in gold), None)
        ev_paths = {h["rel_path"] for h in res["evidence"]}
        rows.append({
            "id": case.get("id"),
            "type": case.get("type"),
            "query": case["query"],
            "hit": bool(hit_paths),
            "coverage": len(hit_paths) / len(gold) if gold else 0.0,
            "rr": (1.0 / rank) if rank else 0.0,
            "ev_hit": any(g in ev_paths for g in gold),
            "gold_rank": rank,
            "top": top,
            "miss": [g for g in gold if g not in top],
        })
    return rows


def summarize(rows):
    def agg(sub):
        n = len(sub)
        if not n:
            return None
        return {
            "n": n,
            "hit@K": round(sum(r["hit"] for r in sub) / n, 4),
            "coverage@K": round(sum(r["coverage"] for r in sub) / n, 4),
            "mrr": round(sum(r["rr"] for r in sub) / n, 4),
            "ev_hit@5": round(sum(r["ev_hit"] for r in sub) / n, 4),
        }
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"] or "unknown"].append(r)
    return {"overall": agg(rows), "by_type": {k: agg(v) for k, v in sorted(by_type.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/eval_cases_enterprise.json")
    ap.add_argument("--db", default="data/eval_work/kb_index.db")
    ap.add_argument("--qdrant", default="data/eval_work/qdrant")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "keyword", "semantic"])
    ap.add_argument("--out", default="data/eval_rag_metrics.json")
    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    if args.mode == "keyword":
        engine = KeywordEngine(args.db)
    else:
        engine = KBAnswer(db_path=Path(args.db), qdrant_path=Path(args.qdrant))
    try:
        rows = run(cases, engine, args.topk, args.mode)
    finally:
        engine.close()
    report = {"cases": args.cases, "db": args.db, "mode": args.mode, "topk": args.topk,
              "summary": summarize(rows), "rows": rows}
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]["overall"]
    print(f"[{args.mode}] n={s['n']} hit@{args.topk}={s['hit@K']:.1%} "
          f"coverage={s['coverage@K']:.1%} mrr={s['mrr']:.3f} ev_hit@5={s['ev_hit@5']:.1%}")
    for t, v in report["summary"]["by_type"].items():
        print(f"  {t:<12} n={v['n']:<3} hit={v['hit@K']:.1%} cov={v['coverage@K']:.1%} "
              f"mrr={v['mrr']:.3f} ev={v['ev_hit@5']:.1%}")
    misses = [r for r in rows if not r["hit"]]
    if misses:
        print("未命中：", ", ".join(f"{r['id']}({r['query'][:14]}…)" for r in misses))
    print("写出", args.out)


if __name__ == "__main__":
    main()
