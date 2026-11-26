# -*- coding: utf-8 -*-
# ============== 测试：分节结构采集与体检推荐值的稳定性 ==============
# 这一组盯的是"推荐值自我指涉"：
#   体检原来从 chunks 按 heading_path 反推节长，而 merge_min 会把短节并进邻居、target 又改变分组，
#   于是量到的是"块"。结果是按 550 建完推 1000、按 1000 建完推 1200，一路往上棘轮。
#   现在改由 build_chunks 在切块之前把"合并前、无重叠"的原始节长交出来，索引器按文件记进 meta，
#   体检优先用它——同一份原文无论怎么调 target / merge_min，推荐输入都不变。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_chunk_sections.py -q

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import chunk_health as H  # noqa: E402
from kb_chunker import build_chunks  # noqa: E402
from kb_parser import parse_markdown  # noqa: E402

# W10 测试分账：共用底座（kb_core/kb_llm/建库底座），两条线都算。
pytestmark = [pytest.mark.wiki_line, pytest.mark.rag_line]

FILL = "这是一句用来填充长度的正文。" * 40   # 560 字


def _doc(tmp_path, body: str, name="a.md"):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return parse_markdown(path, name)


def test_stats_ignore_target_and_merge(tmp_path):
    """同一份原文：target / merge_min 怎么变，交出来的原始节长都一样。"""
    # 总长必须超过 min(CHUNK_PAGE_MAX, target)：否则走"整页一块"分支，测不出分节
    body = "## 第一节\n\n" + FILL * 3 + "\n\n## 第二节\n\n" + FILL[:400] + "\n"
    doc = _doc(tmp_path, body)
    seen = []
    for options in ({"target_chars": 500, "merge_min": 0, "split_level": 2},
                    {"target_chars": 1200, "merge_min": 200, "split_level": 2}):
        stats = {}
        build_chunks(doc, options, stats)
        seen.append(stats["section_lens"])
    assert seen[0] == seen[1]
    assert len(seen[0]) == 2
    assert seen[0][0] > seen[0][1]


def test_short_page_counts_as_one_section(tmp_path):
    """短页走"整页一块"分支，但它照样是一个节——漏掉它，小笔记多的库统计就缺一截。"""
    doc = _doc(tmp_path, "## 只有一节\n\n" + "短正文。" * 20 + "\n")
    stats = {}
    chunks = build_chunks(doc, {"target_chars": 1200}, stats)
    assert len(chunks) == 1
    assert len(stats["section_lens"]) == 1
    assert stats["section_lens"][0] > 0


def _db(tmp_path, rows, meta=None, name="idx.db"):
    path = tmp_path / name
    conn = sqlite3.connect(str(path))
    conn.executescript(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);"
        "CREATE TABLE files (id INTEGER PRIMARY KEY, rel_path TEXT);"
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY, file_id INTEGER, seq INTEGER,"
        " heading_path TEXT, start_line INTEGER, end_line INTEGER, text TEXT);"
    )
    conn.execute("INSERT INTO files (rel_path) VALUES ('a.md')")
    for i, (seq, heading, text) in enumerate(rows):
        conn.execute("INSERT INTO chunks (file_id, seq, heading_path, start_line, end_line, text)"
                     " VALUES (1,?,?,?,?,?)", (seq, heading, i + 1, i + 2, text))
    for key, value in (meta or {}).items():
        conn.execute("INSERT INTO meta (key, value) VALUES (?,?)", (key, value))
    conn.commit()
    conn.close()
    return str(path)


def test_raw_sections_win_over_block_derivation(tmp_path):
    """传了原始节长：sections / section_len / total_chars 都以它为准，块只提供单块成节比例。"""
    path = _db(tmp_path, [(0, "## 甲", "字" * 100), (1, "## 乙", "字" * 100)])
    conn = sqlite3.connect(path)
    try:
        derived = H.build_metrics(conn)
        raw = H.build_metrics(conn, [50, 60, 70, 5000])
    finally:
        conn.close()
    assert derived["section_source"] == "derived"
    assert derived["sections"] == 2
    assert raw["section_source"] == "raw"
    assert raw["sections"] == 4
    assert raw["total_chars"] == 5180
    assert raw["section_len"]["max"] == 5000
    # 单块成节比例只能从块上量：分母是块反推出来的 2 节，不是原始 4 节（否则会 >1）
    assert raw["single_chunk_ratio"] == 1.0


def test_over_limit_follows_built_target(tmp_path):
    """超限门槛 = 上次重建的上限 + 重叠；否则按 1200 建、块尾叠 150 字，立刻几十块"超限"。"""
    rows = [(0, "## 甲", "字" * 1300)]
    plain = _db(tmp_path, rows, name="plain.db")
    built = _db(tmp_path, rows, name="built.db", meta={
        "chunk_built_config": json.dumps({"target_chars": 1200, "merge_min": 0, "split_level": 2}),
    })
    conn = sqlite3.connect(plain)
    try:
        assert H.build_metrics(conn)["over_limit"] == 1
    finally:
        conn.close()
    conn = sqlite3.connect(built)
    try:
        metrics = H.build_metrics(conn, None, 1200 + H.CHUNK_OVERLAP)
        assert metrics["over_limit"] == 0
        assert metrics["over_limit_chars"] == 1350
    finally:
        conn.close()


def test_missing_section_lens_asks_for_rebuild(tmp_path):
    """旧版建的库没有分节结构记录 —— 体检只能从块反推，必须提示重建一次。"""
    rows = [(0, "## 甲", "字" * 100)]
    meta_ok = {
        "chunking_config": json.dumps({"target_chars": 550, "merge_min": 100, "split_level": 2}),
        "chunk_built_config": json.dumps({"target_chars": 550, "merge_min": 100, "split_level": 2}),
        "chunk_section_lens": json.dumps({"a.md": [100]}),
    }
    meta_old = dict(meta_ok)
    meta_old.pop("chunk_section_lens")
    ok = _db(tmp_path, rows, meta=meta_ok, name="ok.db")
    old = _db(tmp_path, rows, meta=meta_old, name="old.db")
    assert H.health_report(ok)["needs_rebuild"] is False
    report = H.health_report(old)
    assert report["needs_rebuild"] is True
    assert "分节结构记录" in report["rebuild_reason"]
