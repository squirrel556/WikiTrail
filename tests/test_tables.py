# -*- coding: utf-8 -*-
# ============== 测试：表格入库链路（切片不拆 + 转 HTML + 抽句可读）==============
# seam = 「一篇笔记 → 切片 → 入库 → 检索/抽句」这条链路对表格的处理：
#   1. 表格整块成片段，超过 target_chars 也不拆（用户要求「识别表格不能切」）；
#   2. 片段文本里是 HTML（一行原文对应一行 <tr>），行号范围覆盖原表；
#   3. FTS 索引用去标签的纯文本，标签名不进索引；
#   4. 抽句把表格还原成「列：值；列：值」，不会把整张表拼成一句。
# 抓不到什么：界面渲染效果、向量检索对 HTML 的相似度（那要重建向量后看真实命中）。

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import kb_search  # noqa: E402
import kb_tables  # noqa: E402
from kb_indexer import KBIndexer  # noqa: E402
import pytest

# W10 测试分账：本文件属于 RAG 线（kb_search 包/kb_answer/kb_agent）。
pytestmark = pytest.mark.rag_line

ROWS = "".join("| 客户%d | 202%d | %d |\n" % (i, i % 10, i * 100) for i in range(40))
TABLE = "| 客户 | 年份 | 金额 |\n| --- | --- | --- |\n" + ROWS


def _build(tmp_path, pages: dict, target=500):
    vault = tmp_path / "vault"
    vault.mkdir()
    for name, body in pages.items():
        (vault / name).write_text(body, encoding="utf-8")
    db = tmp_path / "idx.db"
    indexer = KBIndexer(db_path=db, vault_root=vault,
                        chunking_config={"target_chars": target, "merge_min": 0, "split_level": 2})
    try:
        indexer.build()
    finally:
        indexer.conn.close()
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    return conn


def _chunks_of(conn, rel_path):
    return conn.execute(
        "SELECT c.text, c.start_line, c.end_line FROM chunks c JOIN files f ON f.id = c.file_id"
        " WHERE f.rel_path = ? ORDER BY c.seq", (rel_path,)).fetchall()


def test_long_table_stays_in_one_chunk(tmp_path):
    conn = _build(tmp_path, {"合同台账.md": "# 合同台账\n\n" + TABLE})
    chunks = _chunks_of(conn, "合同台账.md")

    tables = [c for c in chunks if kb_tables.has_table(c["text"])]
    assert len(tables) == 1, "40 行的表格被切成了 %d 块" % len(tables)
    text = tables[0]["text"]
    assert len(text) > 500, "表格块被按 target_chars 切小了：%d 字" % len(text)
    assert text.count("<tr>") == 41  # 1 行表头 + 40 行数据
    assert tables[0]["end_line"] - tables[0]["start_line"] >= 40


def test_overlap_never_bleeds_table_rows_into_next_chunk(tmp_path):
    """尾重叠不许把上一片段的表格行贴进下一片段。

    实测踩到的坑：企业库里 672 个片段以「<tr><td>」开头——上一片段正好以表格结尾，
    旧实现对 <table> 是否在重叠窗口内的判断看不出来，把半张表整段贴到了下一片段。
    """
    body = "# 台账\n\n" + TABLE + "\n后续说明段落，用来保证表格后面还有一个片段。\n"
    conn = _build(tmp_path, {"台账.md": body}, target=500)
    chunks = _chunks_of(conn, "台账.md")

    assert len(chunks) >= 2
    for c in chunks:
        assert not c["text"].lstrip().startswith("<tr"), "片段以表格行开头：%r" % c["text"][:40]
        assert c["text"].count("<table") == c["text"].count("</table>"), "片段里是半张表"


def test_table_text_is_html_with_original_line_span(tmp_path):
    conn = _build(tmp_path, {"台账.md": "# 台账\n\n第一段说明文字。\n\n" + TABLE})
    chunks = _chunks_of(conn, "台账.md")
    text = "".join(c["text"] for c in chunks)

    assert "<th>客户</th>" in text and "<td>客户39</td>" in text
    assert "| 客户 | 年份 |" not in text, "原文管道表格没有转成 HTML"


def test_fts_indexes_plain_text_not_tags(tmp_path):
    conn = _build(tmp_path, {"台账.md": "# 台账\n\n" + TABLE})

    hits = kb_search.direct_hits(conn, kb_search.parse("客户7"))

    assert hits and hits[0]["rel_path"] == "台账.md"
    assert "<td>" not in hits[0]["snippet"], "片段摘要里不该出现标签"
    tags_in_index = conn.execute(
        "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'table'").fetchone()[0]
    assert tags_in_index == 0


def test_sentences_from_table_are_readable(tmp_path):
    conn = _build(tmp_path, {"台账.md": "# 台账\n\n" + TABLE})
    text = [c["text"] for c in _chunks_of(conn, "台账.md") if kb_tables.has_table(c["text"])][0]

    sentences = kb_search.extract_sentences(text, ["客户7"], max_sentences=1)

    assert sentences
    assert "客户：客户7" in sentences[0]
    assert "<" not in sentences[0] and "|" not in sentences[0]


def test_table_inside_fence_is_left_alone(tmp_path):
    body = "# 代码示例\n\n```\n| a | b |\n| --- | --- |\n| 1 | 2 |\n```\n"
    conn = _build(tmp_path, {"示例.md": body})
    text = "".join(c["text"] for c in _chunks_of(conn, "示例.md"))

    assert not kb_tables.has_table(text)
    assert "| a | b |" in text
