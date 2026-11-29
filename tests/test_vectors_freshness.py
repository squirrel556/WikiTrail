# -*- coding: utf-8 -*-
"""向量文件增量判断（W15）：只看文件在不在会漏掉「综述重写但页数没变」。"""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from kb_retrieval import vectors


def make_db(tmp_path, rows):
    """建一个 9 列 pages 表（含 summary），返回库路径。"""
    db = tmp_path / "index.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE pages (canonical TEXT PRIMARY KEY, page_path TEXT NOT NULL, "
        "page_type TEXT NOT NULL, degree INTEGER NOT NULL, definition TEXT NOT NULL, "
        "summary TEXT NOT NULL DEFAULT '', aliases TEXT NOT NULL, "
        "links TEXT NOT NULL, sources TEXT NOT NULL)"
    )
    for canonical, definition, summary in rows:
        conn.execute(
            "INSERT INTO pages VALUES (?, ?, 'concept', 0, ?, ?, '[]', '[]', '[]')",
            (canonical, f"概念/{canonical}.md", definition, summary),
        )
    conn.commit()
    conn.close()
    return db


@pytest.fixture
def captured(monkeypatch):
    """假 embedding：记录每次编码的文本，返回可区分的向量。"""
    seen = []

    def fake(texts):
        seen.extend(texts)
        out = []
        for i, _t in enumerate(texts):
            v = np.zeros(4, dtype=np.float32)
            v[i % 4] = 1.0
            out.append(v)
        return out

    monkeypatch.setattr("kb_vector.embed_texts", fake)
    return seen


def test_missing_npz_builds(tmp_path, captured):
    db = make_db(tmp_path, [("RAG", "检索增强生成", "讲检索与生成如何配合")])
    vp = db.with_name("entity_vectors.npz")
    assert vectors.ensure_fresh(db, vp) is True
    assert vp.exists()
    assert "讲检索与生成如何配合" in " ".join(captured)
    assert vectors.stored_digest(vp) == vectors.current_digest(db)


def test_unchanged_content_skips_rebuild(tmp_path, captured):
    db = make_db(tmp_path, [("RAG", "检索增强生成", "综述一")])
    vp = db.with_name("entity_vectors.npz")
    assert vectors.ensure_fresh(db, vp) is True
    calls_after_first = len(captured)
    assert vectors.ensure_fresh(db, vp) is False
    assert len(captured) == calls_after_first  # 没有再次编码


def test_summary_change_triggers_rebuild(tmp_path, captured):
    db = make_db(tmp_path, [("RAG", "检索增强生成", "旧综述")])
    vp = db.with_name("entity_vectors.npz")
    vectors.ensure_fresh(db, vp)
    conn = sqlite3.connect(db)
    conn.execute("UPDATE pages SET summary='新综述写着别的内容' WHERE canonical='RAG'")
    conn.commit()
    conn.close()
    assert vectors.ensure_fresh(db, vp) is True
    assert "新综述写着别的内容" in " ".join(captured[-2:])


def test_legacy_npz_without_digest_is_rebuilt(tmp_path, captured):
    db = make_db(tmp_path, [("RAG", "检索增强生成", "综述")])
    vp = db.with_name("entity_vectors.npz")
    np.savez(vp, names=np.array(["RAG"], dtype=object),
             matrix=np.ones((1, 4), dtype=np.float32), allow_pickle=True)
    assert vectors.stored_digest(vp) == ""
    assert vectors.ensure_fresh(db, vp) is True
    assert vectors.stored_digest(vp) != ""


def test_empty_db_does_not_write(tmp_path, captured):
    db = make_db(tmp_path, [])
    vp = db.with_name("entity_vectors.npz")
    assert vectors.ensure_fresh(db, vp) is False
    assert not vp.exists()

def test_summary_replaces_definition_in_encoding(tmp_path, captured):
    """W20 批 4：综述就是定义句，编码用 summary；没有综述的页才退回 definition。"""
    db = make_db(tmp_path, [
        ("RAG", "旧口径定义：检索增强生成", "先检索资料再生成的问答技术"),
        ("序列", "按顺序排列的一列数", ""),
    ])
    vectors.ensure_fresh(db, db.with_name("entity_vectors.npz"))
    joined = " ".join(captured)
    assert "先检索资料再生成的问答技术" in joined
    assert "旧口径定义" not in joined          # 有综述就不再拼 definition（同义重复会稀释信号）
    assert "按顺序排列的一列数" in joined        # 缺综述的页退回 definition
