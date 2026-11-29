# -*- coding: utf-8 -*-
"""W19：评测口径分桶重算（零模型调用，只读历史报告的逐题数据）。

背景：v2–v7 的 metrics.all 把 36 题混在同一分母，其中 8 道库外题（gold 为空）
正确行为是拒答，却被记 citation_accuracy=0 / decision_hit=False，把引用正确率
结构性拉低约 18pt。本脚本用 tools/eval_wiki_v2.bucket_metrics（与评测脚本同一实现）
重算分桶指标，输出全版本对照表；并可用新版 render_markdown 重出 v7 修订报告。

用法：
    .venv\\Scripts\\python.exe tools/recompute_buckets.py
    .venv\\Scripts\\python.exe tools/recompute_buckets.py --v7-md data/评测报告_v7_w18_分桶.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 36 题全量报告（与 v5 起报告文件名一致；分桶只看逐题数据，不关心当时代码版本）
DEFAULT_VERSIONS = [
    ("v2", "data/eval_report_v2_full_w13w14.json", "W13/W14 起（摘要层上线）"),
    ("v3", "data/eval_report_v3_full_with_bodies.json", "W15 全量重建（综述层激活）"),
    ("v4", "data/eval_report_v4_fix123.json", "W16 三修复（综述不占编号/首跳直读/防漂移）"),
    ("v5", "data/eval_report_v5_drift_fixed.json", "W17 canonical 定向重建"),
    ("v6", "data/eval_report_v6_t19.json", "T19 阈值标定（answer 0.35 / pph 1）"),
    ("v7", "data/eval_report_v7_w18.json", "W18 知识页<->枢纽页互链"),
]


def load_v2():
    """按路径加载 tools/eval_wiki_v2.py（tools 不是包，与测试同一加载模式）。"""
    spec = importlib.util.spec_from_file_location(
        "eval_wiki_v2_for_recompute", PROJECT_ROOT / "tools" / "eval_wiki_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pct(value) -> str:
    return f"{value:.1%}" if isinstance(value, (int, float)) else "—"


def _pt(value) -> str:
    return f"{value * 100:.1f}" if isinstance(value, (int, float)) else "—"


def recompute(v2, path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") or []
    # W20 批 2b：历史报告没有 citation_hit 字段，用「精确率 > 0」回推
    # （引用集与 gold 交集非空 ⟺ 至少一条引用落在 gold），两者定义等价。
    for row in rows:
        row.setdefault("citation_hit", (row.get("citation_accuracy") or 0) > 0)
    buckets = v2.bucket_metrics(rows)
    old_all = (data.get("metrics") or {}).get("all") or {}
    return {"rows": rows, "buckets": buckets, "old_all": old_all,
            "engine": data.get("engine"), "count": data.get("count") or len(rows)}


def render_table(v2, versions: list, results: dict) -> str:
    lines = [
        "# 评测口径分桶重算（W19 · 库内/库外分母分离）", "",
        "- 数据来源：各版本 36 题报告的逐题行（gold / citation_accuracy / correct_refusal），"
        "零模型调用、无重跑。",
        "- 分桶规则：gold 非空 = 库内（in_kb），gold 空 = 库外（not_in_kb）。"
        "库外题的正确行为是拒答，正确率按 correct_refusal_rate 计。",
        "- 旧 all 口径把库外题当 0 分计入分母，故与分桶数差 15–20pt，"
        "**两者不可直接混比**。", "",
        "| 版本 | 引擎 | 题数 | 库内题数 | 库内 决策命中 | 库内 引用命中率 | "
        "库内 引用精确率 | 库外题数 | 库外 正确拒答率 | 旧 all 引用正确率 | 旧 all 决策命中 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, path, _desc in versions:
        r = results.get(tag)
        if not r:
            lines.append(f"| {tag} | — | — | — | — | — | — | — | — | — | — |（缺报告）")
            continue
        in_kb = r["buckets"].get("in_kb") or {}
        nik = r["buckets"].get("not_in_kb") or {}
        lines.append(
            f"| {tag} | {r['engine'] or '—'} | {r['count']} | {in_kb.get('count', 0)} | "
            f"{_pct(in_kb.get('decision_hit'))} | {_pct(in_kb.get('citation_hit_rate'))} | "
            f"{_pct(in_kb.get('citation_accuracy'))} | "
            f"{nik.get('count', 0)} | {_pct(nik.get('correct_refusal_rate'))} | "
            f"{_pct(r['old_all'].get('citation_accuracy'))} | "
            f"{_pct(r['old_all'].get('decision_hit'))} |")
    lines += [
        "",
        "## 口径差从哪来", "",
        "旧 all 的 citation_accuracy = 全部 36 题的均值（库外题恒为 0.0），"
        "库内均值乘以 28/36 ≈ 0.778 即得旧值。举例：v7 库内 "
        f"{_pct((results.get('v7') or {}).get('buckets', {}).get('in_kb', {}).get('citation_accuracy'))}"
        f" × 28/36 应约等于 "
        f"{_pct((results.get('v7') or {}).get('old_all', {}).get('citation_accuracy'))}，"
        "两列对得上就说明只是分母问题、不是数字被改写。",
        "",
        "## 说明", "",
        "- 本表只做口径归位：A03/A04/A09/B06/E01 等真损失的题原样留在库内桶的低分里，"
        "不做任何美化。",
        "- 库外桶的 decision_hit / citation_accuracy 在 JSON 里仍保留原值（便于取证），"
        "但桶内正确率只认 correct_refusal_rate。",
        "- 历史版本报告的 metrics.all 未改动（JSON 里 all 仍是旧口径），"
        "新版评测脚本会在 all 下另挂 in_kb / not_in_kb 子桶。",
    ]
    return "\n".join(lines) + "\n"


def rebuild_v7_md(v2, result: dict, out_path: Path, cases: str) -> None:
    """用新版 render_markdown 重出 v7 修订报告（正文用分桶数字）。"""
    rows = result["rows"]
    metrics = {"all": dict(result["old_all"])}
    metrics["all"].update(result["buckets"])
    base = v2.load_baseline(v2.DEFAULT_BASELINE_WIKI)
    meta = {"cases": cases, "wiki_db": "（沿用 v7 原报告，本修订只换汇总口径）",
            "db": "（同上）"}
    md = v2.render_markdown(rows, metrics, {}, result.get("refusal") or {},
                            base, result["engine"] or "navigator", meta)
    md = md.replace("# Wiki 线统一评测报告（T11 · engine=navigator）",
                    "# Wiki 线统一评测报告（v7 修订版 · W19 分桶口径）", 1)
    md = md.replace("## 逐题明细",
                    "> 本修订版未重跑任何题：逐题行与 v7 原报告完全相同，"
                    "只把正文指标换成库内/库外分桶口径。", 1)
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="W19 评测口径分桶重算（离线）")
    ap.add_argument("--out", default="data/口径重算_全版本.md")
    ap.add_argument("--v7-md", default=None, help="额外重出 v7 修订报告（分桶口径）")
    ap.add_argument("--cases", default="data/eval_cases_wiki.json")
    args = ap.parse_args()

    v2 = load_v2()
    results = {}
    for tag, rel, _desc in DEFAULT_VERSIONS:
        p = PROJECT_ROOT / rel
        if not p.is_file():
            print(f"[跳过] {tag}: 缺 {rel}")
            continue
        results[tag] = recompute(v2, p)
        b = results[tag]["buckets"]
        in_kb = b.get("in_kb") or {}
        nik = b.get("not_in_kb") or {}
        print(f"[{tag}] 库内 {in_kb.get('count', 0)} 题 引用正确率 "
              f"{_pct(in_kb.get('citation_accuracy'))} / 决策命中 "
              f"{_pct(in_kb.get('decision_hit'))}；库外 {nik.get('count', 0)} 题 拒答 "
              f"{_pct(nik.get('correct_refusal_rate'))}")

    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_table(v2, DEFAULT_VERSIONS, results), encoding="utf-8")
    print(f"对照表: {out_path}")

    if args.v7_md and "v7" in results:
        v7 = results["v7"]
        v7["refusal"] = v2.correct_refusal_rate(v7["rows"])
        md_path = PROJECT_ROOT / args.v7_md
        rebuild_v7_md(v2, v7, md_path, args.cases)
        print(f"v7 修订报告: {md_path}")


if __name__ == "__main__":
    main()
