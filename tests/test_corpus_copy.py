# -*- coding: utf-8 -*-
"""语料副本隔离：RAG 只在镜像副本上处理，原始目录一个字节都不改。"""
import hashlib
import os
import sqlite3
from pathlib import Path

import pytest

import kb_library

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


def _fingerprint(root):
    snap = {}
    for path in sorted(Path(root).rglob("*")):
        if ".obsidian" in path.parts:
            continue
        if path.is_file():
            data = path.read_bytes()
            stat = path.stat()
            snap[path.relative_to(root)] = (len(data), stat.st_mtime_ns,
                                            hashlib.sha256(data).hexdigest())
    return snap


def _source(tmp_path):
    source = tmp_path / "vault"
    (source / "sub").mkdir(parents=True)
    (source / "note.md").write_text("# 告警策略", encoding="utf-8")
    (source / "sub" / "nested.md").write_text("# 系统架构", encoding="utf-8")
    (source / ".obsidian").mkdir()
    (source / ".obsidian" / "app.json").write_text("{}", encoding="utf-8")
    return source


def test_sync_copies_files_and_preserves_mtime(managed, tmp_path):
    source = _source(tmp_path)
    corpus = tmp_path / "corpus"
    before = _fingerprint(source)

    stats = kb_library._sync_rag_corpus(source, corpus, kb_library.CUSTOM_VAULT_EXCLUDED_DIR_NAMES)

    assert stats["copied"] == 2          # 两个 md；.obsidian 不复制
    assert stats["total_files"] == 2
    assert (corpus / "note.md").is_file()
    assert (corpus / "sub" / "nested.md").is_file()
    assert not (corpus / ".obsidian").exists()
    for rel, (size, mtime_ns, _sha) in before.items():
        copied = corpus / rel
        assert copied.stat().st_size == size
        assert copied.stat().st_mtime_ns == mtime_ns  # copy2 保时间 → 索引增量跳过成立
    assert _fingerprint(source) == before            # 原始目录字节与时间戳未动


def test_sync_is_incremental_and_mirrors_changes(managed, tmp_path):
    source = _source(tmp_path)
    (source / "gone.md").write_text("待删除", encoding="utf-8")
    corpus = tmp_path / "corpus"

    first = kb_library._sync_rag_corpus(source, corpus, kb_library.CUSTOM_VAULT_EXCLUDED_DIR_NAMES)
    second = kb_library._sync_rag_corpus(source, corpus, kb_library.CUSTOM_VAULT_EXCLUDED_DIR_NAMES)
    assert first["copied"] == 3
    assert second == {"copied": 0, "unchanged": 3, "removed": 0, "total_files": 3}

    (source / "note.md").write_text("# 告警策略（更新）", encoding="utf-8")
    (source / "new.md").write_text("新增笔记", encoding="utf-8")
    (source / "sub" / "nested.md").unlink()          # 删掉后 sub/ 变空目录

    third = kb_library._sync_rag_corpus(source, corpus, kb_library.CUSTOM_VAULT_EXCLUDED_DIR_NAMES)
    assert third["copied"] == 2                       # note.md 覆盖 + new.md 新增
    assert third["removed"] == 1                      # nested.md 从副本镜像删除
    assert third["unchanged"] == 1                    # gone.md
    assert (corpus / "new.md").read_text(encoding="utf-8") == "新增笔记"
    assert not (corpus / "sub" / "nested.md").exists()
    assert not (corpus / "sub").exists()              # 空目录一并清掉
    assert (corpus / "note.md").read_text(encoding="utf-8") == "# 告警策略（更新）"


def test_sync_rejects_nested_directories(managed, tmp_path):
    source = tmp_path / "vault"
    source.mkdir()

    inside = source / "inner"
    with pytest.raises(ValueError):
        kb_library._sync_rag_corpus(source, inside, kb_library.CUSTOM_VAULT_EXCLUDED_DIR_NAMES)

    deep = tmp_path / "deep"
    deep.mkdir()
    with pytest.raises(ValueError):
        kb_library._sync_rag_corpus(deep / "child", deep, kb_library.CUSTOM_VAULT_EXCLUDED_DIR_NAMES)


class _FakeIndexer:
    instances = []

    def __init__(self, db_path, vault_root, excluded_dir_paths=None,
                 excluded_dir_names=None, chunking_config=None):
        self.db_path = Path(db_path)
        self.vault_root = Path(vault_root)
        self.seen_files = [str(p) for p in sorted(self.vault_root.rglob("*.md"))]
        _FakeIndexer.instances.append(self)

    def build(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)  # 真 KBIndexer 也会建目录
        if self.db_path.exists():
            self.db_path.unlink()  # 重建语义：真索引器每次都是全新落库
        con = sqlite3.connect(self.db_path)
        try:
            con.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, rel_path TEXT)")
            con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, file_id INTEGER, seq INTEGER, text TEXT)")
            con.execute("CREATE TABLE links (id INTEGER PRIMARY KEY, status TEXT)")
            for rel in self.seen_files:
                con.execute("INSERT INTO files (rel_path) VALUES (?)", (rel,))
            con.execute("INSERT INTO chunks (file_id, seq, text) VALUES (1, 0, '示例片段')")
            con.execute("INSERT INTO links (status) VALUES ('resolved')")
            con.commit()
        finally:
            con.close()
        return {"parse_errors": []}

    def close(self):
        pass


class _FakeVector:
    instances = []

    def __init__(self, db_path, qdrant_path):
        self.db_path = Path(db_path)
        _FakeVector.instances.append(self)

    def build(self, full=True):
        return {"vectorized_chunks": 3, "errors": []}

    def close(self):
        pass


@pytest.fixture
def fakes(monkeypatch):
    _FakeIndexer.instances.clear()
    _FakeVector.instances.clear()
    monkeypatch.setattr(kb_library, "KBIndexer", _FakeIndexer)
    monkeypatch.setattr(kb_library, "KBVectorStore", _FakeVector)


def test_run_index_job_builds_on_corpus_copy_only(managed, tmp_path, fakes):
    source = _source(tmp_path)
    before = _fingerprint(source)
    record, created = kb_library.create_local_vault(source)
    assert created
    kb_id = record["id"]
    corpus = Path(record["rag_corpus_path"])
    assert corpus == Path(record["qdrant_path"]).parent / "corpus"

    kb_library.run_index_job(kb_id)

    after = _read_record(managed, kb_id)
    assert after["status"] == "ready"
    assert after["rag_corpus_path"] == str(corpus)
    assert (corpus / "note.md").is_file()
    assert not (corpus / ".obsidian").exists()
    assert _fingerprint(source) == before                 # 原始目录前后完全一致
    assert _FakeIndexer.instances[0].vault_root == corpus  # 切块发生在副本上
    assert all(str(source) not in p for p in _FakeIndexer.instances[0].seen_files)
    assert Path(after["index_path"]).is_file()
    assert after["stats"]["markdown_files"] == 2
    assert after["stats"]["vectorized_chunks"] == 3


def test_source_missing_still_indexable_from_corpus(managed, tmp_path, fakes):
    source = _source(tmp_path)
    record, _ = kb_library.create_local_vault(source)
    kb_id = record["id"]
    kb_library.run_index_job(kb_id)
    corpus = Path(record["rag_corpus_path"])

    shutil_rmtree(source)                                # 原始文件夹整个消失

    kb_library.run_index_job(kb_id)                      # 只剩副本也能重建
    after = _read_record(managed, kb_id)
    assert after["status"] == "ready"
    assert _FakeIndexer.instances[-1].vault_root == corpus

    bases = {b["id"]: b for b in kb_library.get_searchable_bases()}
    assert bases[kb_id]["queryable"] is True
    assert bases[kb_id]["status_label"] == "可检索"

    resolved = kb_library.resolve_search_base(kb_id)
    assert resolved["source_path"] == corpus.resolve()


def test_source_and_corpus_both_missing_fails_cleanly(managed, tmp_path, fakes):
    source = _source(tmp_path)
    record, _ = kb_library.create_local_vault(source)
    kb_id = record["id"]

    shutil_rmtree(source)

    kb_library.run_index_job(kb_id)  # 异常被任务收进记录，不向上抛

    after = _read_record(managed, kb_id)
    assert after["status"] == "failed"
    assert "语料副本" in (after.get("error") or "")


def _read_record(registry, kb_id):
    import json
    records = json.loads(Path(registry).read_text(encoding="utf-8"))
    return next(r for r in records if r["id"] == kb_id)


def shutil_rmtree(path):
    import shutil
    shutil.rmtree(path, ignore_errors=False)
