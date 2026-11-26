# -*- coding: utf-8 -*-
"""知识库索引路径解析：项目内共享索引复用，其它路径不采信。"""
import json

import pytest

import kb_library

# W10 测试分账：本文件属于 RAG 线（kb_search 包/kb_answer/kb_agent）。
pytestmark = pytest.mark.rag_line

KB_ID = "abcdef123456"


@pytest.fixture
def managed(tmp_path, monkeypatch):
    root = tmp_path / "managed"
    root.mkdir()
    registry = root / "registry.json"
    monkeypatch.setattr(kb_library, "MANAGED_ROOT", root)
    monkeypatch.setattr(kb_library, "REGISTRY_PATH", registry)
    monkeypatch.setattr(kb_library, "DATA_DIR", tmp_path / "data")
    return registry


def _register(registry, source, **paths):
    record = {
        "id": KB_ID,
        "name": "示例库",
        "source_path": str(source),
        "source_mode": "local_readonly",
        "storage_path": str(source),
        "status": "ready",
    }
    record.update(paths)
    registry.write_text(json.dumps([record], ensure_ascii=False), encoding="utf-8")
    return record


def _source(tmp_path):
    source = tmp_path / "vault"
    source.mkdir()
    (source / "note.md").write_text("# 示例", encoding="utf-8")
    return source


def test_resolve_reuses_shared_index_inside_data_dir(managed, tmp_path):
    shared = tmp_path / "data" / "eval_work"
    (shared / "index").mkdir(parents=True)
    db_path = shared / "index" / "kb_index.db"
    db_path.write_text("", encoding="utf-8")
    qdrant_path = shared / "qdrant"
    qdrant_path.mkdir()
    _register(managed, _source(tmp_path), index_path=str(db_path), qdrant_path=str(qdrant_path))

    resolved = kb_library.resolve_search_base(KB_ID)

    assert resolved["db_path"] == db_path.resolve()
    assert resolved["qdrant_path"] == qdrant_path.resolve()


def test_resolve_ignores_registry_path_outside_data_dir(managed, tmp_path):
    outside = tmp_path / "elsewhere"
    (outside / "index").mkdir(parents=True)
    db_path = outside / "index" / "kb_index.db"
    db_path.write_text("", encoding="utf-8")
    (outside / "qdrant").mkdir()
    _register(managed, _source(tmp_path), index_path=str(db_path), qdrant_path=str(outside / "qdrant"))

    with pytest.raises(ValueError) as exc:
        kb_library.resolve_search_base(KB_ID)
    assert "文本索引文件缺失" in str(exc.value)


def test_searchable_bases_follow_shared_index(managed, tmp_path):
    shared = tmp_path / "data" / "eval_work"
    (shared / "index").mkdir(parents=True)
    (shared / "index" / "kb_index.db").write_text("", encoding="utf-8")
    (shared / "qdrant").mkdir()
    _register(managed, _source(tmp_path),
              index_path=str(shared / "index" / "kb_index.db"),
              qdrant_path=str(shared / "qdrant"))

    bases = {b["id"]: b for b in kb_library.get_searchable_bases()}
    assert bases[KB_ID]["queryable"] is True

    (shared / "index" / "kb_index.db").unlink()
    bases = {b["id"]: b for b in kb_library.get_searchable_bases()}
    assert bases[KB_ID]["queryable"] is False
    assert bases[KB_ID]["status_label"] == "索引文件缺失"
