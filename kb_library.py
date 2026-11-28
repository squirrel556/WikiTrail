# -*- coding: utf-8 -*-
"""多知识库导入、格式识别与独立索引。"""
import json
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
import os
import sys

from kb_config import (CUSTOM_VAULT_EXCLUDED_DIR_NAMES, DATA_DIR, DB_PATH,
                       MARKDOWN_SUFFIXES, QDRANT_PATH, VAULT_ROOT)
from kb_indexer import KBIndexer
from kb_vector import KBVectorStore

def _user_app_data_dir():
    """返回本机用户数据目录，避免把大型索引写进源码仓库。"""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "LLMWiki"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "LLMWiki"
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "llmwiki"


MANAGED_ROOT = _user_app_data_dir() / "knowledge_bases"
REGISTRY_PATH = MANAGED_ROOT / "registry.json"
JOBS = {}
JOBS_LOCK = threading.Lock()
REGISTRY_LOCK = threading.Lock()


def _read_registry():
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _write_registry(records):
    MANAGED_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(REGISTRY_PATH)


def list_imported_bases():
    with REGISTRY_LOCK:
        return _read_registry()


def _record_index_paths(record, kb_id):
    """解析知识库的索引与向量路径。

    默认位置是本机受管目录 MANAGED_ROOT/kb_id；如果注册表登记了位于本项目数据目录
    （DATA_DIR，例如 data/eval_work）内的共享索引，则优先复用该共享副本，避免同一份
    语料被重复向量化。其它任意位置的路径一律不采信，仍回退到默认位置。
    """
    default_db = MANAGED_ROOT / kb_id / "index" / "kb_index.db"
    default_qdrant = MANAGED_ROOT / kb_id / "qdrant"
    if not re.fullmatch(r"[a-f0-9]{12}", kb_id or ""):
        return None, None
    raw_db = str(record.get("index_path") or "").strip()
    raw_qdrant = str(record.get("qdrant_path") or "").strip()
    if not raw_db or not raw_qdrant:
        return default_db, default_qdrant
    try:
        db_path = Path(raw_db).expanduser().resolve()
        qdrant_path = Path(raw_qdrant).expanduser().resolve()
    except (OSError, RuntimeError):
        return default_db, default_qdrant
    shared_root = DATA_DIR.resolve()
    for candidate in (db_path, qdrant_path):
        if shared_root not in candidate.parents:
            return default_db, default_qdrant
    return db_path, qdrant_path


def _corpus_dir_for(qdrant_path):
    """RAG 专属语料副本目录：向量库目录旁的 corpus/（qdrant 的兄弟目录）。

    无论索引落在受管目录还是项目共享目录，语料副本始终跟着索引走，一个知识库一个 corpus。
    """
    if not qdrant_path:
        return None
    return Path(qdrant_path).parent / "corpus"


def _sync_rag_corpus(source, corpus_dir, excluded_dir_names):
    """把来源知识库镜像同步到 RAG 专属语料副本（只读来源、只写副本）。

    硬规矩：原始文档一个字节都不改，切块与向量化全部发生在副本上。
    - 用 copy2 保留原文件修改时间：索引按 mtime/size/内容哈希做增量跳过，
      副本与原库时间一致，换到副本不会触发无谓的重新切块/向量化；
    - 来源里删除的文件会从副本同步删除（镜像语义，只删副本）；
    - excluded_dir_names（.obsidian/.git/.trash 等）不复制。
    """
    source = Path(source).resolve()
    corpus_dir = Path(corpus_dir).resolve()
    if source == corpus_dir or source in corpus_dir.parents or corpus_dir in source.parents:
        raise ValueError("语料副本目录不能与来源目录互相嵌套")

    source_files = {}
    for current_root, dirnames, filenames in os.walk(source):
        dirnames[:] = [d for d in dirnames if d not in excluded_dir_names]
        for name in filenames:
            path = Path(current_root) / name
            source_files[path.relative_to(source)] = path

    copied = removed = unchanged = 0
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for rel, src in sorted(source_files.items()):
        dst = corpus_dir / rel
        try:
            src_stat, dst_stat = src.stat(), dst.stat()
            same = (src_stat.st_size == dst_stat.st_size
                    and src_stat.st_mtime_ns == dst_stat.st_mtime_ns)
        except OSError:
            same = False
        if same:
            unchanged += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(src, dst)
            copied += 1
        except FileNotFoundError:
            continue  # 同步期间来源文件被移走：跳过，下次同步再清理残留副本

    existing_files = {}
    for current_root, dirnames, filenames in os.walk(corpus_dir):
        dirnames[:] = [d for d in dirnames if d not in excluded_dir_names]
        for name in filenames:
            path = Path(current_root) / name
            existing_files[path.relative_to(corpus_dir)] = path
    for rel, path in existing_files.items():
        if rel not in source_files:
            path.unlink()
            removed += 1
    for current_root, dirnames, _filenames in os.walk(corpus_dir, topdown=False):
        dirnames[:] = [d for d in dirnames if d not in excluded_dir_names]
        if current_root != str(corpus_dir):
            try:
                Path(current_root).rmdir()
            except OSError:
                pass
    return {"copied": copied, "unchanged": unchanged, "removed": removed,
            "total_files": len(source_files)}


def get_searchable_bases():
    """列出检索页可选的知识库，并说明索引是否可用。"""
    primary_ready = DB_PATH.is_file()
    bases = [{
        "id": "primary",
        "name": VAULT_ROOT.name or "主知识库",
        "status": "ready" if primary_ready else "not_indexed",
        "status_label": "可检索" if primary_ready else "尚未建立索引",
        "queryable": primary_ready,
    }]
    for record in list_imported_bases():
        kb_id = str(record.get("id") or "")
        source_raw = (record.get("source_path") or "").strip()
        source = Path(source_raw).expanduser() if source_raw else None
        index_path, qdrant_path = _record_index_paths(record, kb_id)
        status = record.get("status") or "unknown"
        corpus_dir = _corpus_dir_for(qdrant_path)
        source_ok = bool((source and source.is_dir()) or (corpus_dir and corpus_dir.is_dir()))
        index_ok = bool(index_path and index_path.is_file())
        queryable = status in ("ready", "partial") and source_ok and index_ok
        if not source_ok:
            label = "原文件夹暂不可用"
        elif not index_ok:
            label = "索引文件缺失"
        elif status == "partial":
            label = "可检索（语义索引可能不完整）"
        else:
            label = {"ready": "可检索", "queued": "等待建立索引",
                     "indexing": "正在建立索引", "failed": "索引失败"}.get(status, "索引未就绪")
        bases.append({"id": kb_id, "name": record.get("name") or (source.name if source else "") or "本机知识库",
                      "status": status, "status_label": label, "queryable": queryable})
    return bases


def resolve_search_base(kb_id="primary"):
    """把 UI 提交的知识库 ID 解析为经过登记校验的本机索引路径。"""
    kb_id = str(kb_id or "primary").strip()
    if kb_id == "primary":
        if not DB_PATH.is_file():
            raise ValueError("主知识库还没有索引，请先在命令行运行索引构建。")
        return {"id": "primary", "db_path": DB_PATH, "qdrant_path": QDRANT_PATH,
                "source_path": VAULT_ROOT}

    record = next((r for r in list_imported_bases() if str(r.get("id")) == kb_id), None)
    if not record:
        raise KeyError("找不到所选知识库，请刷新页面后重新选择。")
    if record.get("status") not in ("ready", "partial"):
        raise ValueError(record.get("progress") or "所选知识库的索引尚未就绪。")
    source = Path(record.get("source_path") or "").expanduser()

    # 索引路径默认由知识库 ID 决定；只有登记在本项目数据目录下的共享索引才复用注册表路径，
    # 以免信任任意可被改写的路径字段。
    if not re.fullmatch(r"[a-f0-9]{12}", kb_id):
        raise KeyError("知识库标识无效，请从知识库管理页面重新登记。")
    db_path, qdrant_path = _record_index_paths(record, kb_id)
    if not db_path.is_file():
        raise ValueError("所选知识库的文本索引文件缺失，请重新建立索引。")
    # RAG 在自己的语料副本上处理，原始文件夹只是登记的来源。原文件夹拿不走时，
    # 只要副本还在，检索照常可用。
    corpus_dir = _corpus_dir_for(qdrant_path)
    base_dir = source if source.is_dir() else corpus_dir
    if not (base_dir and base_dir.is_dir()):
        raise ValueError("原知识库文件夹目前无法访问，且还没有可用的语料副本。")
    return {"id": kb_id, "db_path": db_path, "qdrant_path": qdrant_path,
            "source_path": base_dir.resolve()}


def _save_record(record):
    with REGISTRY_LOCK:
        records = _read_registry()
        for i, old in enumerate(records):
            if old.get("id") == record["id"]:
                records[i] = record
                break
        else:
            records.append(record)
        _write_registry(records)


def create_local_vault(source_path, chunking_config=None):
    """登记一个本机原始目录：原文件只读不改；建索引时复制出 RAG 专属副本再处理。"""
    root = Path(source_path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("所选位置不是文件夹")
    if root == VAULT_ROOT.resolve():
        raise ValueError("这已经是当前主知识库")
    for protected in (DATA_DIR.resolve(), MANAGED_ROOT.resolve()):
        if root == protected or protected in root.parents or root in protected.parents:
            raise ValueError("不能把项目或索引数据目录及其上级目录作为来源知识库")
    primary = VAULT_ROOT.resolve()
    if primary in root.parents or root in primary.parents:
        raise ValueError("不能选择当前主知识库或其上级/子级目录，以免重复索引")
    has_markdown = False
    for _current_root, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in CUSTOM_VAULT_EXCLUDED_DIR_NAMES]
        if any(Path(name).suffix.lower() in MARKDOWN_SUFFIXES for name in filenames):
            has_markdown = True
            break
    if not has_markdown:
        raise ValueError("所选文件夹里没有可索引的 .md 或 .markdown 文件")

    chunking_config = dict(chunking_config or {})
    strategy = chunking_config.get("strategy", "auto")
    if strategy not in ("auto", "heading"):
        raise ValueError("不支持的切片方式")
    try:
        target_chars = int(chunking_config.get("target_chars", 800))
    except (TypeError, ValueError):
        raise ValueError("切片目标大小必须是 400 到 1600 之间的整数")
    if not 400 <= target_chars <= 1600:
        raise ValueError("切片目标大小必须是 400 到 1600 之间的整数")
    chunking_config = {"strategy": strategy, "target_chars": target_chars}

    canonical = str(root)
    for rec in list_imported_bases():
        if rec.get("source_mode") == "local_readonly" and rec.get("source_path") == canonical:
            old_config = rec.get("chunking_config") or {"strategy": "auto", "target_chars": 800}
            if old_config != chunking_config:
                if rec.get("status") in ("queued", "indexing"):
                    raise ValueError("这个知识库正在建立索引，请完成后再更改切片设置")
                rec["chunking_config"] = chunking_config
                rec["status"] = "queued"
                rec["progress"] = "切片设置已更改，等待重新建立索引"
                rec["error"] = None
                _save_record(rec)
                return rec, True
            return rec, False

    kb_id = uuid.uuid4().hex[:12]
    base_dir = MANAGED_ROOT / kb_id
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    record = {
        "id": kb_id,
        "name": root.name,
        "source_path": canonical,
        "source_mode": "local_readonly",
        "storage_path": canonical,
        "index_path": str((base_dir / "index" / "kb_index.db").resolve()),
        "qdrant_path": str((base_dir / "qdrant").resolve()),
        "rag_corpus_path": str((base_dir / "corpus").resolve()),
        "status": "queued",
        "created_at": now,
        "stats": {"markdown_files": 0},
        "format": "正在识别",
        "chunking_config": chunking_config,
        "has_obsidian_dir": (root / ".obsidian").is_dir(),
        "error": None,
    }
    _save_record(record)
    return record, True


def _inspect_index(record, build_stats, vector_stats=None):
    vector_stats = vector_stats or {}
    import sqlite3
    con = sqlite3.connect(record["index_path"])
    try:
        note_count = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        chunk_count = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        link_count = con.execute("SELECT COUNT(*) FROM links").fetchone()[0]
        statuses = dict(con.execute("SELECT status, COUNT(*) FROM links GROUP BY status").fetchall())
    finally:
        con.close()

    wikilinks = link_count
    if wikilinks:
        record["format"] = "Obsidian Wiki（检测到双链）"
    elif record.get("has_obsidian_dir"):
        record["format"] = "Obsidian Vault（未检测到双链）"
    else:
        record["format"] = "普通 Markdown（未检测到 Obsidian 特征）"
    record["stats"] = {
        "markdown_files": note_count,
        "indexed_chunks": chunk_count,
        "obsidian_wikilinks": wikilinks,
        "resolved_links": statuses.get("resolved", 0),
        "broken_links": statuses.get("broken", 0),
        "ambiguous_links": statuses.get("ambiguous", 0),
        "attachments": record.get("stats", {}).get("attachments", 0),
        "vectorized_chunks": vector_stats.get("vectorized_chunks", 0),
        "parse_errors": len(build_stats.get("parse_errors", [])),
        "vector_errors": len(vector_stats.get("errors", [])),
    }


def _get_record(kb_id):
    return next((r for r in list_imported_bases() if r.get("id") == kb_id), None)


def run_index_job(kb_id):
    record = _get_record(kb_id)
    if not record:
        return
    db_path, qdrant_path = _record_index_paths(record, kb_id)
    if db_path is not None:
        record["index_path"] = str(db_path)
        record["qdrant_path"] = str(qdrant_path)
    corpus_dir = _corpus_dir_for(Path(record["qdrant_path"]))
    record["rag_corpus_path"] = str(corpus_dir)
    record["status"] = "indexing"
    record["progress"] = "正在同步 RAG 语料副本（原文件只读）"
    record["error"] = None
    _save_record(record)
    indexer = None
    vector = None
    try:
        # 硬规矩：原始文档只读不改。先把来源镜像同步到 RAG 专属语料副本，
        # 切块与向量化都发生在副本上；来源拿不走时，只要副本还在就继续用副本。
        source_raw = str(record.get("source_path") or "").strip()
        source = Path(source_raw).expanduser() if source_raw else None
        if source is not None and source.is_dir():
            _sync_rag_corpus(source, corpus_dir, CUSTOM_VAULT_EXCLUDED_DIR_NAMES)
        elif not corpus_dir.is_dir():
            raise FileNotFoundError("来源知识库文件夹无法访问，且还没有可用的语料副本。")
        record["progress"] = "正在读取 Markdown 并解析笔记链接"
        _save_record(record)
        indexer = KBIndexer(
            db_path=Path(record["index_path"]),
            vault_root=corpus_dir,
            excluded_dir_paths=set(),
            excluded_dir_names=CUSTOM_VAULT_EXCLUDED_DIR_NAMES,
            chunking_config=record.get("chunking_config"),
        )
        build_stats = indexer.build()
        indexer.close()
        indexer = None
        record["progress"] = "笔记结构已解析，正在生成语义向量"
        _save_record(record)
        _inspect_index(record, build_stats, {})
        vector = KBVectorStore(Path(record["index_path"]), Path(record["qdrant_path"]))
        vector_stats = vector.build(full=True)
        vector.close()
        vector = None
        _inspect_index(record, build_stats, vector_stats)
        has_errors = bool(build_stats.get("parse_errors") or vector_stats.get("errors"))
        record["status"] = "partial" if has_errors else "ready"
        record["progress"] = "索引完成，部分文件存在问题" if has_errors else "索引建立完成"
        record["error"] = "部分笔记解析或向量化失败，请查看统计" if has_errors else None
    except Exception as exc:
        has_text_index = Path(record["index_path"]).exists()
        record["status"] = "partial" if has_text_index else "failed"
        record["progress"] = "全文索引已建，语义索引未完成" if has_text_index else "索引未完成"
        if has_text_index:
            record["error"] = f"全文索引已建立，但语义向量索引失败：{str(exc)[:800]}"
        else:
            record["error"] = str(exc)[:1000]
    finally:
        if indexer:
            indexer.close()
        if vector:
            vector.close()
        _save_record(record)
        with JOBS_LOCK:
            JOBS[kb_id] = {"id": kb_id, "status": record["status"], "progress": record.get("progress"), "error": record.get("error")}


def start_index_job(kb_id):
    with JOBS_LOCK:
        if kb_id in JOBS and JOBS[kb_id].get("status") in ("queued", "indexing"):
            return
        JOBS[kb_id] = {"id": kb_id, "status": "queued", "progress": "等待索引任务", "error": None}
    thread = threading.Thread(target=run_index_job, args=(kb_id,), name=f"kb-index-{kb_id}", daemon=True)
    thread.start()


def get_job(kb_id):
    with JOBS_LOCK:
        job = JOBS.get(kb_id)
    if job:
        return job
    record = _get_record(kb_id)
    if record:
        return {"id": kb_id, "status": record.get("status"), "progress": record.get("progress"), "error": record.get("error")}
    return None

