# -*- coding: utf-8 -*-
# ============== 工具：向量复核清单（W23 第三层）==============
# 为什么要有这个工具：字面归并（_norm 相等）只能合并写法差异，
# 同义但写法完全不同的两页（中文/英文、全称/简称）闸门管不到；人工又不会主动翻 300 页。
# 向量相似度能给出线索，但**不能做判定**——实测在 0.88~0.91 这一段里，
# 既有“该合的中英文同义页”，也有“同领域但绝不能合的两个不同产品”，
# 再往下还有语义对立、只是定义结构对称的两页（0.81）。
# 根因：编码文本是「正名 + 别名 + 定义句」整句，结构对称的两句定义向量天然接近。
# 所以本工具的产出是**清单**，suggestion 固定 "review"，绝不自动合并任何东西。
#
# 三层职责（docs/W23-REVIEW-CANDIDATES.md §1）：
#   一 字面重复（_norm 相等）→ 自动合并（merge_by_alias + build_index 闸门）
#   二 人工语义合并          → data/manual_merges.json（tools/dedupe_index.py --manual-merges）
#   三 向量复核清单          → 本工具，只出清单，判定交人
#
# 用法：
#   python -m tools.review_candidates --db <索引库> [--threshold 0.88] [--out data/review_candidates.jsonl]
#
# 只读索引库（sqlite mode=ro），只写清单文件；不碰 pages、不碰 refined_groups.json。

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from kb_ingest.index_table import DEFAULT_DB
from kb_ingest.refine import _norm
from kb_retrieval.vectors import page_encoding_text
from kb_vector import embed_texts

DEFAULT_THRESHOLD = 0.88
DEFAULT_OUT = Path("data/review_candidates.jsonl")
SUGGESTION = "review"
BUCKET = 0.05


def load_pages(db_path: Path) -> list[dict]:
    """只读打开索引库，取出编码所需的全部字段。

    为什么用 mode=ro：本工具不该有能力改库；只读打开连误写都会直接报错。
    summary 列可能不存在（W4 之前的旧库），取不到就当空串，退回 definition。
    """
    uri = f"file:{Path(db_path).as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT canonical, aliases, definition, summary, sources FROM pages"
        ).fetchall()
    finally:
        conn.close()

    out: list[dict] = []
    for row in rows:
        keys = row.keys()
        aliases = json.loads(row["aliases"] or "[]")
        summary = row["summary"] if "summary" in keys else ""
        body = (summary or "").strip() or row["definition"]
        out.append({
            "canonical": row["canonical"],
            "aliases": aliases,
            "definition": row["definition"],
            "summary": summary or "",
            "sources": len(json.loads(row["sources"] or "[]")),
            "text": page_encoding_text(row["canonical"], aliases, body),
        })
    return out


def pair_scores(pages: list[dict], *, embed=embed_texts) -> list[tuple[int, int, float]]:
    """两两余弦，排除 _norm 相同的对（那归第一层，闸门已保证为 0）。"""
    if len(pages) < 2:
        return []
    matrix = np.asarray([np.asarray(vec, dtype=np.float64) for vec in embed([p["text"] for p in pages])])
    lengths = np.linalg.norm(matrix, axis=1)
    lengths[lengths == 0] = 1.0
    unit = matrix / lengths[:, None]
    sims = unit @ unit.T

    out: list[tuple[int, int, float]] = []
    for i, j in combinations(range(len(pages)), 2):
        if _norm(pages[i]["canonical"]) == _norm(pages[j]["canonical"]):
            continue
        out.append((i, j, float(sims[i, j])))
    return out


def build_candidates(pages: list[dict], *, threshold: float = DEFAULT_THRESHOLD,
                     pairs: list[tuple[int, int, float]] | None = None) -> list[dict]:
    """筛出 >= threshold 的对，按分数降序排；每行带定义与来源数供人判断。"""
    if pairs is None:
        pairs = pair_scores(pages)
    out: list[dict] = []
    for i, j, score in pairs:
        if score < threshold:
            continue
        a, b = pages[i], pages[j]
        out.append({
            "score": round(score, 4),
            "a": a["canonical"],
            "b": b["canonical"],
            "a_sources": a["sources"],
            "b_sources": b["sources"],
            "a_definition": a["definition"],
            "b_definition": b["definition"],
            "suggestion": SUGGESTION,
        })
    out.sort(key=lambda row: row["score"], reverse=True)
    return out


def bucket_counts(pairs: list[tuple[int, int, float]]) -> list[tuple[float, int]]:
    """按 0.05 分档计数（只看 >= 0.5 的档，低分档对复核没有意义）。"""
    buckets: dict[float, int] = {}
    for _i, _j, score in pairs:
        if score < 0.5:
            continue
        low = int(score / BUCKET) * BUCKET
        buckets[round(low, 2)] = buckets.get(round(low, 2), 0) + 1
    return sorted(buckets.items(), reverse=True)


def write_candidates(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="向量复核清单：列相似度高的页对，判定交人")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not Path(args.db).exists():
        print(f"索引库不存在：{args.db}（本工具只读，不会建库）", file=sys.stderr)
        return 2

    started = time.time()
    pages = load_pages(args.db)
    pairs = pair_scores(pages, embed=embed_texts)
    rows = build_candidates(pages, threshold=args.threshold, pairs=pairs)
    write_candidates(args.out, rows)

    print(f"页面：{len(pages)}；两两比对（排除 _norm 相同）：{len(pairs)} 对；"
          f"耗时 {time.time() - started:.1f}s")
    print(f">= {args.threshold} 的对：{len(rows)}（清单：{args.out}）")
    print("分档计数（>=0.5）：")
    for low, count in bucket_counts(pairs):
        print(f"  {low:.2f}-{low + BUCKET:.2f}: {count}")
    print("提示：本清单只是线索——判定请人看过定义再写进 manual_merges 配置；"
          "工具不会自动合并任何一对。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
