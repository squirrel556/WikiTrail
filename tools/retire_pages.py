# -*- coding: utf-8 -*-
"""W25：噪音页退役工具（只删 verdict=\'noise\'，unsure 一律保留）。

用法：
    python -m tools.retire_pages --db <index.db> --wiki-out <_wiki> \
        --report data/noise_audit_report_v2.jsonl [--prune-files] [--out data/retire_report.json]

红线（docs/W25-RETIRE-PROMPT.md）：
  * 只删审计判 noise 的页；unsure 一律保留；
  * 备份先行：每页完整数据（canonical/aliases/definition/summary/sources/links）
    追加写 data/retired_pages.jsonl，写成功才 DELETE；
  * 默认 dry-run：--prune-files 才真删页面文件；不传 --force 时数据库默认也只出报告
    （本工具不设 --force：真实执行用 --apply）；
  * 排除清单不可绕过（硬编码）：Langchain（重复页应走合并）、HTML（21 链，删前先断链本票不做）、
    任何 n_links >= 10 的页——命中即跳过并写明原因；
  * 不重新调模型：只读既有审计报告；
  * 源笔记只读。
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

# ============== 排除清单（W25 红线：硬编码，不可绕过）==============
# Langchain：审计理由是「与 LangChain 仅大小写变体的重复词条应合并」——合并，不是退役。
# HTML：21 条双链，删它之前要先断链（本票范围外）。
EXCLUDE_CANONICALS = {"Langchain"}
EXCLUDE_MIN_LINKS = 10          # 链接数达到此值的页一律跳过（可能是枢纽，退役前先人工过目）

BACKUP_LOG = Path("data/retired_pages.jsonl")


def _parse_report(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"⚠ 审计报告坏行已跳过：{line[:50]}…", file=sys.stderr)
    return rows


def _n_links(row: dict, page_links: dict[str, list]) -> int:
    """该页当前在库里的 links+backlinks 总数（报告里没有的用现库数字）。"""
    if "n_links" in row and row["n_links"] is not None:
        return int(row["n_links"])
    return len(page_links.get(row.get("canonical", ""), []) or [])


def plan_retire(report_rows, db_path, wiki_out, backup_log=BACKUP_LOG):
    """dry-run：算出 retire / skipped / already-gone 三张清单，不写任何东西。"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    pages = {r["canonical"]: dict(r) for r in conn.execute("SELECT * FROM pages")}
    conn.close()

    retire, skipped = [], []
    for row in report_rows:
        if row.get("verdict") != "noise":
            continue                                   # unsure/keep 一律保留
        canon = row.get("canonical", "")
        if canon not in pages:
            skipped.append({"canonical": canon, "reason": "not_in_index", "n_links": None})
            continue
        links = json.loads(pages[canon].get("links") or "[]")
        backs = json.loads(pages[canon].get("backlinks") or "[]")
        n_links = len(links) + len(backs)
        if canon in EXCLUDE_CANONICALS:
            skipped.append({"canonical": canon, "reason": "exclude_list(重复页应走合并)", "n_links": n_links})
            continue
        if n_links >= EXCLUDE_MIN_LINKS:
            skipped.append({"canonical": canon, "reason": f"exclude_high_links({n_links}>=10,删前先断链)", "n_links": n_links})
            continue
        retire.append({"canonical": canon, "n_links": n_links, "page": pages[canon]})
    return retire, skipped


def apply_retire(retire, db_path, wiki_out, *, prune_files, backup_log=BACKUP_LOG):
    """真实执行：备份 → DELETE → 清死链 → （可选）删文件。返回逐页报告。"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    backup_log.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for item in retire:
        canon = item["canonical"]
        p = item["page"]
        backup = {
            "canonical": canon,
            "aliases": json.loads(p.get("aliases") or "[]"),
            "definition": p.get("definition") or "",
            "summary": p.get("summary") or "",
            "sources": json.loads(p.get("sources") or "[]"),
            "links": json.loads(p.get("links") or "[]"),
            "backlinks": json.loads(p.get("backlinks") or "[]"),
            "page_path": p.get("page_path") or "",
            "page_type": p.get("page_type") or "",
        }
        # 备份先行：追加写，成功才动库
        with backup_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(backup, ensure_ascii=False) + "\n")

        dead = set([canon] + backup["aliases"])
        cur.execute("DELETE FROM pages WHERE canonical = ?", (canon,))
        cur.execute("DELETE FROM alias_index WHERE canonical = ?", (canon,))
        # 清死链：其他页的 links / backlinks 里去掉该 canonical（别名也一样）
        for tbl, col in (("pages", "links"), ("pages", "backlinks")):
            for r in cur.execute(f"SELECT canonical, {col} AS v FROM pages WHERE {col} LIKE ?", (f"%{canon}%",)).fetchall():
                vals = [v for v in json.loads(r["v"] or "[]") if v not in dead]
                cur.execute(f"UPDATE pages SET {col} = ? WHERE canonical = ?", (json.dumps(vals, ensure_ascii=False), r["canonical"]))
        removed = 0
        if prune_files and p.get("page_path"):
            fp = Path(p["page_path"])
            if fp.exists() and wiki_out.resolve() in fp.resolve().parents:
                fp.unlink()
                removed = 1
        out.append({"canonical": canon, "action": "retired", "backup": True, "links_removed": backup["links"] + backup["backlinks"], "file_removed": removed})
    conn.commit()
    conn.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="噪音页退役（只删 verdict=noise；unsure 一律保留）")
    ap.add_argument("--db", required=True)
    ap.add_argument("--wiki-out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", default="data/retire_report.json")
    ap.add_argument("--prune-files", action="store_true", help="真删 _wiki 页面文件（默认 dry-run 不删）")
    ap.add_argument("--apply", action="store_true", help="真实执行（默认 dry-run 只出报告）")
    args = ap.parse_args(argv)

    rows = _parse_report(Path(args.report))
    retire, skipped = plan_retire(rows, Path(args.db), Path(args.wiki_out))
    report = {
        "mode": "apply" if args.apply else "dry-run",
        "prune_files": args.prune_files,
        "retire_count": len(retire),
        "retire": [{"canonical": i["canonical"], "n_links": i["n_links"]} for i in retire],
        "skipped": skipped,
        "backup_log": str(BACKUP_LOG),
    }
    if args.apply:
        report["applied"] = apply_retire(retire, Path(args.db), Path(args.wiki_out), prune_files=args.prune_files)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"模式 {report['mode']}  退役 {len(retire)} 页  跳过 {len(skipped)} 页")
    print(f"报告：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
