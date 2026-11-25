# -*- coding: utf-8 -*-
"""评测枢纽页三路召回：给一个说法，能不能找到该命中的枢纽页。

和 tools/eval_wiki.py 的区别：
  老脚本评测的是「能不能找到原文证据页」（企业库，37 题）；
  本脚本评测的是「能不能找到枢纽页」（小红书库，新口径），两者不混。

运行：
  python tools/eval_hubs.py --split dev          # 开发集，用于调阈值
  python tools/eval_hubs.py --split test         # 验收集，最后只跑一次
  python tools/eval_hubs.py                       # 全部

判定口径：
  - 有 gold 的题：gold 里任一页出现在候选里 = 命中（算 recall@k）；
  - 无 gold 的题（库里没有）：候选为空 = 正确拒绝；否则 = 误命中。
不调用任何大模型，零 token。
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from kb_retrieval import retriever
from kb_retrieval.confirm import confirm
from kb_ingest.index_table import connect, DEFAULT_DB

CASES = PROJECT_ROOT / "data" / "eval_cases_wiki.json"


def _definitions() -> dict:
    """从索引表读 {页面名: 定义}，只用于给决策模型渲染候选描述（导航用，不进证据）。"""
    conn = connect(DEFAULT_DB)
    try:
        return {r["canonical"]: r["definition"] or ""
                for r in conn.execute("SELECT canonical, definition FROM pages")}
    finally:
        conn.close()


def _aliases() -> dict:
    """从索引表读 {页面名: 别名文本}，同样只用于候选描述，帮模型把"说法"对上页。"""
    conn = connect(DEFAULT_DB)
    try:
        return {r["canonical"]: r["aliases"] or ""
                for r in conn.execute("SELECT canonical, aliases FROM pages")}
    finally:
        conn.close()


def judge(query: str, gold: list, refs: list, k: int) -> dict:
    names = [r.canonical for r in refs[:k]]
    if gold:
        hit = [g for g in gold if g in names]
        return {"correct": bool(hit), "hit": hit, "top": names[:3]}
    # 库里没有：候选为空才算对
    return {"correct": not names, "hit": [], "top": names[:3]}


def run(split: str | None, k: int, decide: bool = False) -> dict:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    if split:
        cases = [c for c in cases if c["split"] == split]

    definitions = _definitions() if decide else {}
    aliases = _aliases() if decide else {}
    rows = []
    tokens = {"input": 0, "output": 0}
    used_n = degraded_n = 0
    t0 = time.time()
    for c in cases:
        # 决策模式：放宽向量门槛取满 20 个候选（严格模式下低分答案被滤光，模型无从判断），
        # confirm 内部按 DEFAULT_CANDIDATES 截断，最终判定仍取前 k 个
        refs = retriever.retrieve(c["query"], top_k=20 if decide else 8,
                                  loose=decide)
        decision = None
        if decide:
            # 决策层默认关闭；本脚本 --decide 是显式重开，故 enabled=True
            decision = confirm(c["query"], refs, definitions=definitions,
                               aliases=aliases, enabled=True)
            used_n += int(decision.used)
            degraded_n += int(decision.degraded)
            tokens["input"] += decision.usage.get("input_tokens", 0)
            tokens["output"] += decision.usage.get("output_tokens", 0)
            refs = decision.pages
        r = judge(c["query"], c.get("gold") or [], refs, k)
        extra = {}
        if decision is not None:
            extra = {"decision_used": decision.used, "degraded": decision.degraded,
                     "provider": decision.provider, "reason": decision.reason}
        rows.append({**c, **r, **extra})

    # 分题型、分集统计
    stats = {}
    for key in ("all",) + tuple(sorted({r["type"] for r in rows})):
        sub = rows if key == "all" else [r for r in rows if r["type"] == key]
        if not sub:
            continue
        stats[key] = {
            "count": len(sub),
            "correct": sum(1 for r in sub if r["correct"]),
            "accuracy": sum(1 for r in sub if r["correct"]) / len(sub),
        }

    print(f"\n=== 枢纽页召回评测 split={split or '全部'} top_k={k} "
          f"决策={'开' if decide else '关'} ===")
    for key, s in stats.items():
        print(f"  {key:14s} {s['correct']}/{s['count']}  {s['accuracy']:.0%}")
    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        print(f"\n错题 {len(wrong)} 条：")
        for r in wrong:
            print(f"  [{r['id']}/{r['type']}] {r['query'][:20]:20s} "
                  f"gold={r['gold']} 得到={r['top']}")
    if decide:
        print(f"\n决策：调用 {used_n}/{len(rows)} 题 | 降级 {degraded_n} 题 | "
              f"token 输入 {tokens['input']} / 输出 {tokens['output']}")
    print(f"\n耗时 {time.time()-t0:.1f}s" + ("（含决策模型调用）" if decide else "（零 token）"))

    return {"split": split, "k": k, "decide": decide, "stats": stats,
            "decision": {"used": used_n, "degraded": degraded_n, "tokens": tokens},
            "rows": [{k2: r[k2] for k2 in ("id", "type", "split", "query", "gold",
                                           "correct", "hit", "top", "decision_used",
                                           "degraded", "provider", "reason") if k2 in r}
                     for r in rows]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--decide", action="store_true", help="匹配不了时调用决策模型确认")
    ap.add_argument("--out", default=None, help="结果 JSON 输出路径（可选）")
    args = ap.parse_args()

    result = run(args.split, args.k, decide=args.decide)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
