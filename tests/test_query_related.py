# -*- coding: utf-8 -*-
"""W8 回归：kb_query.related_pages 的证据资格判定必须走 kb_config.is_evidence_page。

背景：改口径前 kb_query.py:544/:573 是内联判定 not is_empty and note_type != "目录"，
两份逻辑并行维护（一处改了另一处不改就会分叉）。W8 把它们统一到 kb_config 单一真相源。
"""
import sqlite3

import pytest

import kb_query
from kb_config import is_evidence_page

# W10 测试分账：本文件属于 RAG 线（kb_search 包/kb_answer/kb_agent）。
pytestmark = pytest.mark.rag_line


def make_db(tmp_path):
    """最小图：目标笔记 1；入链含目录页 2/普通笔记 3/空笔记 6；空概念节点 4 挂 1 与 5、6。"""
    db = tmp_path / "related.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """CREATE TABLE files (
            id INTEGER PRIMARY KEY, rel_path TEXT UNIQUE, title TEXT,
            note_type TEXT, is_empty INTEGER
        )"""
    )
    rows = [
        (1, "notes/a.md", "笔记A", "知识页", 0),
        (2, "toc.md", "目录", "目录", 0),
        (3, "notes/b.md", "笔记B", "知识页", 0),
        (4, "nodes/x.md", "概念X", "概念", 1),
        (5, "notes/c.md", "笔记C", "知识页", 0),
        (6, "empty/e.md", "空笔记", "知识页", 1),
    ]
    conn.executemany("INSERT INTO files VALUES (?,?,?,?,?)", rows)
    conn.execute(
        """CREATE TABLE links (
            id INTEGER PRIMARY KEY, file_id INTEGER, resolved_file_id INTEGER,
            raw_target TEXT, anchor TEXT, alias TEXT, line_no INTEGER, status TEXT
        )"""
    )
    # 入链：目录页、普通笔记、空笔记都链向笔记A
    # 空节点扩展：笔记A 与 笔记C、空笔记 共同挂在空概念节点 X 上
    links = [
        (1, 2, 1, "目录", "目录", None, 1, "ok"),
        (2, 3, 1, "笔记B", "笔记B", None, 2, "ok"),
        (3, 6, 1, "空笔记", "空笔记", None, 3, "ok"),
        (4, 1, 4, "概念X", "概念X", None, 4, "ok"),
        (5, 5, 4, "概念X", "概念X", None, 5, "ok"),
        (6, 6, 4, "概念X", "概念X", None, 6, "ok"),
    ]
    conn.executemany("INSERT INTO links VALUES (?,?,?,?,?,?,?,?)", links)
    conn.commit()
    conn.close()
    return db


@pytest.fixture()
def searcher(tmp_path):
    s = kb_query.KBSearch(make_db(tmp_path))
    yield s
    s.close()


def test_related_pages_marks_follow_unified_judgment(searcher):
    rp = searcher.related_pages(1)

    in_marks = {e["rel_path"]: e["is_evidence"] for e in rp["in_links"]}
    # 目录页导航不作证据；普通笔记作证据；空文件不作证据
    assert in_marks["toc.md"] is False
    assert in_marks["notes/b.md"] is True
    assert in_marks["empty/e.md"] is False

    co_marks = {e["rel_path"]: e["is_evidence"] for e in rp["co_pages"]}
    assert co_marks["notes/c.md"] is True
    assert co_marks["empty/e.md"] is False


def test_related_pages_delegates_to_config_function(searcher, monkeypatch):
    calls = []
    returns = []
    real = is_evidence_page

    def spy(note_type, is_empty):
        calls.append((note_type, is_empty))
        out = real(note_type, is_empty)
        returns.append(out)
        return out

    spy.returns = returns

    monkeypatch.setattr(kb_query, "is_evidence_page", spy)
    rp = searcher.related_pages(1)

    # in_links 3 条 + co_pages 2 条，每条都应经过 kb_config 的单一判定入口
    assert len(calls) == 5
    assert ("目录", False) in calls          # 目录页（非空文件）
    assert ("知识页", True) in calls         # 空笔记
    assert ("知识页", False) in calls        # 普通笔记
    # 发出的 is_evidence 标记与 spy 的返回值按文档顺序一一对应
    marks = [e["is_evidence"] for e in rp["in_links"]] + [e["is_evidence"] for e in rp["co_pages"]]
    assert marks == spy.returns
