# -*- coding: utf-8 -*-
"""全量重建必须真正清空旧点（Qdrant 本地模式会复活同名集合的旧点）。"""

import sqlite3

import pytest

from kb_config import QDRANT_COLLECTION
from kb_vector import KBVectorStore

# W10 测试分账：共用底座（kb_core/kb_llm/建库底座），两条线都算。
pytestmark = [pytest.mark.wiki_line, pytest.mark.rag_line]


def _fake_embed(texts):
    """固定二维向量，避免加载真模型。"""
    return [[1.0, float(i % 2)] for i, _ in enumerate(texts)]


def _make_db(path, chunk_counts):
    """建一个最小索引库：files + chunks，chunks 数按 chunk_counts 指定。"""
    conn = sqlite3.connect(str(path))
    conn.executescript(
        "CREATE TABLE files (id INTEGER PRIMARY KEY, rel_path TEXT, abs_path TEXT, title TEXT, "
        "  note_type TEXT, is_empty INTEGER, is_evidence INTEGER, content_hash TEXT);"
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY, file_id INTEGER, seq INTEGER, "
        "  heading_path TEXT, start_line INTEGER, end_line INTEGER, text TEXT);"
    )
    for rel, n in chunk_counts.items():
        conn.execute(
            "INSERT INTO files (rel_path, abs_path, title, note_type, is_empty, is_evidence, content_hash) "
            "VALUES (?, ?, ?, ?, 0, 1, ?)",
            (rel, rel, rel, "raw", "hash-" + rel),
        )
        file_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        for seq in range(n):
            conn.execute(
                "INSERT INTO chunks (file_id, seq, heading_path, start_line, end_line, text) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (file_id, seq, rel, seq + 1, seq + 2, f"{rel} 第 {seq} 块正文"),
            )
    conn.commit()
    conn.close()


def _point_count(store):
    return int(store.client.count(collection_name=QDRANT_COLLECTION, exact=True).count)


def test_full_rebuild_purges_stale_points(tmp_path, monkeypatch):
    """第 6 块的文件重切后只剩 3 块：旧点必须消失，count == 块数。"""
    monkeypatch.setattr("kb_vector.embed_texts", _fake_embed)
    db = tmp_path / "kb.db"
    qd = tmp_path / "qdrant"

    _make_db(db, {"a.md": 6, "b.md": 2})
    first = KBVectorStore(db_path=db, qdrant_path=qd)
    try:
        stats = first.build(full=True)
        assert stats["vectorized_chunks"] == 8
        assert _point_count(first) == 8
    finally:
        first.close()

    # 重切：a.md 从 6 块降到 3 块，b.md 不变
    db.unlink()
    _make_db(db, {"a.md": 3, "b.md": 2})
    second = KBVectorStore(db_path=db, qdrant_path=qd)
    try:
        second.build(full=True)
        assert _point_count(second) == 5, "全量重建后旧点仍在：Qdrant 同名集合复活了残留数据"
    finally:
        second.close()

    # 增量更新也应保持一致（不依赖 full 的清理）
    third = KBVectorStore(db_path=db, qdrant_path=qd)
    try:
        third.build(full=False)
        assert _point_count(third) == 5
    finally:
        third.close()


def test_purge_points_returns_zero(tmp_path, monkeypatch):
    monkeypatch.setattr("kb_vector.embed_texts", _fake_embed)
    db = tmp_path / "kb.db"
    qd = tmp_path / "qdrant"
    _make_db(db, {"a.md": 3})
    store = KBVectorStore(db_path=db, qdrant_path=qd)
    try:
        store.build(full=True)
        assert store._purge_points() == 0
        assert _point_count(store) == 0
    finally:
        store.close()
