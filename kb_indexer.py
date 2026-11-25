# -*- coding: utf-8 -*-
# ============== 模块名称：kb_indexer（知识库索引构建与增量更新）==============
# 模块名由来：kb = knowledge base（知识库），indexer = 索引器（建立索引的组件）。
# 本模块负责：
#   1. 扫描 vault 中的 Markdown 文件（排除配置目录与数据目录）；
#   2. 用 kb_parser 解析后写入 SQLite 索引库（files / headings / links 三张表）；
#   3. 增量更新：按「修改时间 + 字节大小」快速判断是否需要重新解析，再用内容哈希确认；
#   4. 双链解析：把 [[链接]] 解析到具体文件，标记 已解析 / 断链 / 多义（多个同名文件无法确定目标）；
#   5. 汇总统计信息，供 kb_cli 生成报告。
# 全程只读 Obsidian 原始笔记，所有生成物只落在 kb_search/data 目录。

import json
import math
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import jieba

from kb_config import (
    DB_PATH,
    EXCLUDED_DIR_NAMES,
    EXCLUDED_DIR_PATHS,
    MARKDOWN_SUFFIXES,
    VAULT_ROOT,
    is_evidence_page,
)
import kb_tables
from kb_chunker import CHUNK_LOGIC_VERSION, CHUNK_SECTION_SPLIT_LEVEL, build_chunks
from kb_migrate import (
    MIGRATION_DDL,
    forget_file,
    migrate_library,
    refresh_anchor_terms,
    refresh_toc_after_changes,
)
from kb_parser import ParsedDoc, build_doc_summary, clean_display_text, parse_markdown


# SCHEMA_VERSION：索引库结构版本号。结构变更时递增，旧库自动删表重建
# （索引是派生数据，可从原始 Markdown 全量重建，删表重建是安全的升级方式）。
SCHEMA_VERSION = 2


def segment_text(text: str) -> str:
    """用 jieba 对文本做中文分词，词与词之间用空格连接（导出函数，供查询模块复用）。

    名称由来：segment = 分词（把连续文本切成词元）。
    为什么要分词：SQLite FTS5 的 unicode61 分词器把连续的中文字符当作一个词元，
    无法按词匹配；先用 jieba 按词切开并用空格连接后，FTS5 才能建立按词的倒排索引。
    查询时也要做同样的分词，两侧词元口径一致才能命中。
    """
    return " ".join(jieba.cut(text))


# ============== 数据库表结构说明 ==============
# files      —— 每篇笔记一行：路径、标题、类型、空页标记、证据资格、修改时间、大小、内容哈希等；
# headings   —— 每个标题一行：所属文件、层级、标题文字、行号（供切片与「标题路径」定位）；
# links      —— 每条双链一行：来源文件、目标名、锚点、别名、行号、解析状态（供 Wiki 关联检索与断链报告）；
# chunks     —— 每个检索单元（片段）一行：所属文件、片段序号、标题路径、原文行号范围、片段原文；
# chunks_fts —— FTS5 全文索引虚拟表（jieba 分词后的文本），行号与 chunks.id 对应，供全文检索。
#
# 增量更新标识设计（用户要求的「文件标识、修改时间或内容哈希」）：
#   - 文件标识 = rel_path（相对路径，移动/改名视为「删除 + 新增」）；
#   - 快速判断 = mtime（修改时间戳）+ size（字节大小）：两者都没变则跳过读取与解析；
#   - 可靠判断 = content_hash（SHA-256）：mtime 变了但内容没变（如 touch 操作）时只更新元数据、不重新解析。

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS files (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path          TEXT UNIQUE NOT NULL,
    abs_path          TEXT NOT NULL,
    title             TEXT,
    note_type         TEXT NOT NULL,
    is_empty          INTEGER NOT NULL DEFAULT 0,
    is_evidence       INTEGER NOT NULL DEFAULT 0,
    mtime             REAL NOT NULL,
    size              INTEGER NOT NULL,
    content_hash      TEXT NOT NULL,
    frontmatter_json  TEXT,
    tags_json         TEXT,
    summary           TEXT,
    frontmatter_end_line INTEGER NOT NULL DEFAULT 0,
    parse_error       TEXT
);
CREATE TABLE IF NOT EXISTS headings (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    seq     INTEGER NOT NULL,
    level   INTEGER NOT NULL,
    text    TEXT NOT NULL,
    line_no INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS links (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id      INTEGER NOT NULL,
    seq          INTEGER NOT NULL,
    raw_target   TEXT NOT NULL,
    target_name  TEXT NOT NULL,
    target_path  TEXT NOT NULL,
    anchor       TEXT,
    alias        TEXT,
    line_no      INTEGER NOT NULL,
    is_embed     INTEGER NOT NULL DEFAULT 0,
    in_frontmatter INTEGER NOT NULL DEFAULT 0,
    resolved_file_id INTEGER,
    status       TEXT NOT NULL,
    anchor_status TEXT NOT NULL DEFAULT 'none',
    candidates_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_headings_file  ON headings(file_id);
CREATE INDEX IF NOT EXISTS idx_links_file     ON links(file_id);
CREATE INDEX IF NOT EXISTS idx_links_target   ON links(target_name);
CREATE INDEX IF NOT EXISTS idx_links_status   ON links(status);
CREATE INDEX IF NOT EXISTS idx_files_type     ON files(note_type);
CREATE TABLE IF NOT EXISTS chunks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id      INTEGER NOT NULL,
    seq          INTEGER NOT NULL,
    heading_path TEXT NOT NULL,
    start_line   INTEGER NOT NULL,
    end_line     INTEGER NOT NULL,
    text         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text_seg, title_seg, tokenize='unicode61'
);
""" + MIGRATION_DDL

DROP_SQL = """
DROP TABLE IF EXISTS chunks_vocab;
DROP TABLE IF EXISTS toc_members;
DROP TABLE IF EXISTS toc_nodes;
DROP TABLE IF EXISTS anchor_terms;
DROP TABLE IF EXISTS links;
DROP TABLE IF EXISTS headings;
DROP TABLE IF EXISTS files;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS chunks_fts;
"""


class KBIndexer:
    """知识库索引器：扫描、解析、写入 SQLite，并处理增量更新与双链解析。

    名称由来：KB = knowledge base（知识库），Indexer = 索引器。
    """

    def __init__(self, db_path: Path = DB_PATH, vault_root: Path = VAULT_ROOT,
                 excluded_dir_paths=None, excluded_dir_names=None, chunking_config=None,
                 vector_store=None):
        # db_path：SQLite 索引库路径；vault_root：Obsidian 知识库根目录
        # vector_store：KBVectorStore 实例（模块 7 即时阶段的向量同步入口）。
        #   默认 None 表示只维护 SQLite 索引（旧调用方行为完全不变）；
        #   传入后每次 build 会在 SQLite 事务提交完成后再同步本次变更文件的向量。
        self.vector_store = vector_store
        self.db_path = Path(db_path)
        self.vault_root = Path(vault_root)
        # 自定义知识库不继承主库专属的目录排除项；默认参数保持旧 CLI 行为不变。
        self.excluded_dir_paths = set(EXCLUDED_DIR_PATHS if excluded_dir_paths is None else excluded_dir_paths)
        self.excluded_dir_names = set(
            EXCLUDED_DIR_NAMES if excluded_dir_names is None else excluded_dir_names
        )
        self.chunking_config = dict(chunking_config or {})
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # sqlite3.connect：打开（不存在则创建）SQLite 数据库文件
        self.conn = sqlite3.connect(str(self.db_path))
        # 先建表（幂等操作，已存在的表不受影响），保证 meta 表可用于版本检查
        self.conn.executescript(SCHEMA_SQL)
        # schema 版本检查：版本不一致（含旧库无版本记录）时删表重建，
        # 保证表结构与代码始终匹配；索引可从原始文件全量重建，删表是安全操作。
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
        if row is None or row[0] != str(SCHEMA_VERSION):
            self.conn.executescript(DROP_SQL)
            self.conn.execute("DELETE FROM meta")
            self.conn.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            self.conn.executescript(SCHEMA_SQL)
        # 幂等迁移（可重复执行）：在现有库上补齐回链索引、files.summary 列、
        # 锚点名词典 anchor_terms、分层目录树 toc_nodes/toc_members 与 FTS5 词表 chunks_vocab。
        # 注意：SCHEMA_VERSION 保持 2 不变，否则旧库会被 DROP_SQL 整体删表重建，就不是原地迁移了。
        # 迁移进度记录在 meta 表的 library_migration 键，重复启动只做廉价检查。
        self.migration = migrate_library(self.conn)
        self.conn.commit()
        # 先把库里原来记着的参数抓下来：下面 _remember_chunking_config 会用本次参数覆盖它，
        # 而 build() 需要知道"改之前是什么"才能判断要不要整体重切。
        self.previous_chunk_config = self._stored_chunk_config()
        # 切片参数落库：meta 里记下这次实际用的参数，下次重建直接沿用，不用再看调用方脸色。
        self._remember_chunking_config()

    def close(self):
        """关闭数据库连接。"""
        self.conn.close()

    def _remember_chunking_config(self):
        """记录本次切片参数；调用方没传参时沿用库里记着的那份。

        为什么要有这一步：target_chars 原来只活在调用方的参数里，库里一个字都没留，
        于是"这个库是按多少字切的"这个问题无法回答，体检推荐值也没法和实际参数对账。
        键名与 tools/chunk_health.py 一致：chunk_target / chunk_merge_min /
        chunk_split_level / chunk_source，另存完整 chunking_config 供旧代码读取。
        """
        stored = dict(self.conn.execute("SELECT key, value FROM meta").fetchall())
        cfg = dict(self.chunking_config or {})
        if not cfg:
            try:
                parsed = json.loads(stored.get("chunking_config") or "{}")
            except ValueError:
                parsed = {}
            cfg = parsed if isinstance(parsed, dict) else {}
        target = int(cfg.get("target_chars", 800) or 800)
        cfg["target_chars"] = max(400, min(1600, target))
        cfg.setdefault("strategy", "auto")
        self.chunking_config = cfg

        pairs = [
            ("chunking_config", json.dumps(cfg, ensure_ascii=False)),
            ("chunk_target", str(cfg["target_chars"])),
        ]
        if cfg.get("merge_min") is not None:
            pairs.append(("chunk_merge_min", str(int(cfg["merge_min"]))))
        if cfg.get("split_level") is not None:
            pairs.append(("chunk_split_level", str(int(cfg["split_level"]))))
        # chunk_source 是"谁定的参数"，已有记录就别覆盖（用户设过 user 不能被启动流程改回 auto）
        if cfg.get("source"):
            pairs.append(("chunk_source", str(cfg["source"])))
        elif "chunk_source" not in stored:
            pairs.append(("chunk_source", "auto"))
        self.conn.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", pairs)
        self.conn.commit()

    def _chunk_signature(self):
        """本次切块实际生效的参数三元组（用于判断"参数改了要不要整体重切"）。

        必须和 kb_chunker.build_chunks 的取值口径一致（同样夹取 400~1600 / 0~600 / 1~3），
        否则会出现"以为参数变了、其实切出来的块一样"或者反过来的假不一致。
        """
        cfg = dict(self.chunking_config or {})
        try:
            target = max(400, min(1600, int(cfg.get("target_chars", 800) or 800)))
        except (TypeError, ValueError):
            target = 800
        try:
            merge_min = max(0, min(600, int(cfg.get("merge_min", 0) or 0)))
        except (TypeError, ValueError):
            merge_min = 0
        try:
            split_level = int(cfg.get("split_level", CHUNK_SECTION_SPLIT_LEVEL) or CHUNK_SECTION_SPLIT_LEVEL)
        except (TypeError, ValueError):
            split_level = CHUNK_SECTION_SPLIT_LEVEL
        return {
            "target_chars": target,
            "merge_min": merge_min,
            "split_level": max(1, min(3, split_level)),
            # 切块代码版本：改了切块逻辑就要整体重切，否则增量逻辑会把老片段原样留着。
            "chunk_logic": CHUNK_LOGIC_VERSION,
        }

    def _stored_built_config(self):
        """读出「上次重建时实际用的参数」；没有记录时返回 None（老库）。"""
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = 'chunk_built_config'").fetchone()
        if not row or not row[0]:
            return None
        try:
            stored = json.loads(row[0])
        except ValueError:
            return None
        if not isinstance(stored, dict):
            return None
        return {key: stored.get(key)
                for key in ("target_chars", "merge_min", "split_level", "chunk_logic")}

    def _stored_chunk_config(self):
        """读出库里记着的切片配置（meta.chunking_config）；没有时返回 None。"""
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = 'chunking_config'").fetchone()
        if not row or not row[0]:
            return None
        try:
            cfg = json.loads(row[0])
        except ValueError:
            return None
        if not isinstance(cfg, dict):
            return None
        return {key: cfg.get(key) for key in ("target_chars", "merge_min", "split_level")}

    def _load_section_map(self) -> dict:
        """读出「每个文件合并前的原始分节长度」：rel_path -> [长度, ...]。

        为什么要按文件存：增量重建只会重切有变化的文件，其余文件的节长必须沿用上次的结果，
        否则一次「只改了一篇笔记」的重建会把体检的分节分布缩成那一篇的样本。
        为什么不用 chunks 反推：merge_min 会把短节并进邻居、target 又改变分组，反推出来量的是
        「块」；节长只由标题结构和 split_level 决定，用它当体检输入，调参不会改变推荐值。
        """
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = 'chunk_section_lens'").fetchone()
        if not row or not row[0]:
            return {}
        try:
            stored = json.loads(row[0])
        except ValueError:
            return {}
        if not isinstance(stored, dict):
            return {}
        return {path: lens for path, lens in stored.items() if isinstance(lens, list)}

    def _stamp_sections(self):
        """把按文件记着的原始节长汇总成分布，写进 meta（体检直接读）。"""
        lens = [n for values in getattr(self, "_section_map", {}).values() for n in values]
        if not lens:
            return
        lens_sorted = sorted(lens)

        def _pct(p):
            # 与 tools/chunk_health.percentile 同口径：nearest-rank（第 ceil(p*n) 个），不插值
            idx = max(0, math.ceil(p * len(lens_sorted)) - 1)
            return lens_sorted[min(idx, len(lens_sorted) - 1)]

        payload = {
            "n": len(lens_sorted),
            "p10": _pct(0.10), "p25": _pct(0.25), "p50": _pct(0.50),
            "p90": _pct(0.90), "max": lens_sorted[-1],
            "files": len(getattr(self, "_section_map", {})),
            "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('chunk_section_stats', ?)",
            (json.dumps(payload, ensure_ascii=False),))
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('chunk_section_lens', ?)",
            (json.dumps(getattr(self, "_section_map", {}), ensure_ascii=False),))
        self.conn.commit()

    def _stamp_build(self):
        """记下「索引里现在装的是按什么参数切的」。

        与 _remember_chunking_config 的分工：那个在 __init__ 就写，表示"配置意图"；
        这个只在切完块之后写，表示"索引事实"。体检靠它回答"参数改了但还没重建"。
        """
        payload = dict(self._chunk_signature())
        payload["blocks"] = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        payload["built_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('chunk_built_config', ?)",
            (json.dumps(payload, ensure_ascii=False),))
        self.conn.commit()

    # ============== 扫描 ==============

    def scan_files(self) -> tuple:
        """扫描 vault 中所有 Markdown 笔记文件（只读遍历）。

        返回：(md_files, non_md_count, excluded_dirs)
          md_files       —— [(abs_path, rel_path), ...] 列表，按相对路径排序保证结果稳定；
          non_md_count   —— 被跳过的非 Markdown 文件数量（如 .json 索引、图片等）；
          excluded_dirs  —— 实际生效的排除目录清单（用于报告说明「哪些被排除」）。
        """
        md_files = []
        non_md_count = 0
        excluded_dirs = set()

        # topdown walk 可在进入子目录前剪掉配置/版本控制目录，避免大型 Vault
        # 中遍历数十万附件文件；Markdown 列表仍按相对路径排序，结果保持稳定。
        for current_root, dirnames, filenames in os.walk(self.vault_root):
            rel_dir = Path(current_root).relative_to(self.vault_root).as_posix()
            if rel_dir == ".":
                rel_dir = ""
            kept_dirs = []
            for dirname in sorted(dirnames):
                rel_child = f"{rel_dir}/{dirname}".strip("/")
                if dirname in self.excluded_dir_names:
                    excluded_dirs.add(dirname)
                    continue
                hit_path = next(
                    (p for p in self.excluded_dir_paths
                     if rel_child == p or rel_child.startswith(p + "/")),
                    None,
                )
                if hit_path:
                    excluded_dirs.add(hit_path)
                    continue
                kept_dirs.append(dirname)
            dirnames[:] = kept_dirs
            for filename in sorted(filenames):
                path = Path(current_root) / filename
                rel = path.relative_to(self.vault_root)
                if path.suffix.lower() in MARKDOWN_SUFFIXES:
                    md_files.append((path, rel.as_posix()))
                else:
                    non_md_count += 1

        md_files.sort(key=lambda item: item[1])

        return md_files, non_md_count, sorted(excluded_dirs)

    # ============== 增量更新写入 ==============

    def build(self) -> dict:
        """构建 / 增量更新索引，返回统计信息字典（供生成报告）。

        增量策略：
          1. 读出 files 表现有记录（rel_path -> (id, mtime, size, content_hash)）；
          2. 逐个扫描到的文件比较：
             - mtime 与 size 都没变 -> 跳过（unchanged）；
             - 都变了但内容哈希一致 -> 只更新 mtime/size（hash_only，例如 touch）；
             - 内容哈希变化或新文件 -> 重新解析并写入（updated / added）；
          3. 扫描不到但库里存在的记录 -> 删除（deleted，文件被删除或移动）；
          4. 最后统一做双链解析。
        """
        md_files, non_md_count, excluded_top = self.scan_files()

        # 切块参数一变，所有文件都得重切：否则"面板把上限从 1000 改成 550、重建"会一个块都不动，
        # 因为文件的 mtime/size/content_hash 全都没变，增量逻辑把它们整批跳过（实测就是 0 块变化）。
        # 判定口径 = 上次重建记下的参数 vs 本次参数，任一不同就整体重切（不删库、复用 file_id）。
        built_sig = self._stored_built_config()
        want_sig = self._chunk_signature()
        # 没有"上次重建参数"记录的老库，退回比较 meta.chunking_config（配置意图）：
        # 只要这次要用的参数和它不同，就整体重切——否则第一次改参数会因为"没记录"而被跳过。
        compare_sig = built_sig if built_sig is not None else self.previous_chunk_config
        force_rechunk = compare_sig is not None and any(
            compare_sig.get(key) != value for key, value in want_sig.items())

        # 现有记录映射：rel_path -> (id, mtime, size, content_hash)
        existing = {}
        for row in self.conn.execute(
            "SELECT id, rel_path, mtime, size, content_hash FROM files"
        ):
            existing[row[1]] = (row[0], row[2], row[3], row[4])

        stats = {
            "scanned_md": len(md_files),
            "non_md_count": non_md_count,
            "excluded_dirs": excluded_top,
            "added": [],
            "updated": [],
            "deleted": [],
            "hash_only": [],
            "unchanged": 0,
            "renamed": [],   # 改名 / 移动：[{"from": 旧路径, "to": 新路径}]（模块 7：沿用原 file_id）
            "parse_errors": [],
            "docs": {},  # rel_path -> ParsedDoc（本次解析/沿用的结果，供报告与后续阶段使用）
        }

        # 分节原始长度按文件记忆（新增/改动的文件重算，其余沿用）。老库没有这份记录时
        # 强制整体重切一次把它补齐——否则体检只能拿到增量那一小撮文件的节长。
        self._section_map = self._load_section_map()
        if not self._section_map:
            force_rechunk = True

        # seen：本次扫描到的相对路径集合；used_renames：已被某次改名认领的旧记录。
        # 名称由来：seen = 已看见的，used renames = 已用掉的改名候选。
        seen = {rel for _, rel in md_files}
        # vanished_by_hash：已消失记录的「内容哈希 -> [(旧相对路径, file_id)]」索引。
        # 用途（模块 7）：新建/移动路径在库里查不到（old is None）时，若内容哈希与某条已消失记录
        # 完全一致，就认定是「改名 / 移动」，沿用原 file_id（双链、锚点、目录成员关系都不会断）。
        vanished_by_hash = {}
        for rel_path, (file_id, _mtime, _size, content_hash) in existing.items():
            if rel_path not in seen:
                vanished_by_hash.setdefault(content_hash, []).append((rel_path, file_id))
        used_renames = set()

        # changed_ids / deleted_ids：本次新增或更新的文件 id、被删除的文件 id。
        # 名称由来：changed = 有变化的，deleted = 已删除的。它们是派生数据（锚点词典、目录树）的增量输入。
        changed_ids = set()
        deleted_ids = set()
        # lost_targets：被删除文件原先指向的目标页 id 集合。
        # 名称由来：lost = 丢失，targets = 目标页。这些目标页的回链数会减少，锚点词典必须重算它们。
        lost_targets = set()

        for abs_path, rel_path in md_files:
            st = abs_path.stat()
            old = existing.get(rel_path)

            if (not force_rechunk and old is not None
                    and old[1] == st.st_mtime and old[2] == st.st_size):
                # 快速路径：修改时间与大小都没变，内容必然没变，直接跳过
                stats["unchanged"] += 1
                continue

            doc = parse_markdown(abs_path, rel_path)

            if not force_rechunk and old is not None and old[3] == doc.content_hash:
                # 内容哈希一致：只有元数据（mtime/size）变了，不重新解析，只更新这两列
                self.conn.execute(
                    "UPDATE files SET mtime = ?, size = ? WHERE id = ?",
                    (st.st_mtime, st.st_size, old[0]),
                )
                stats["hash_only"].append(rel_path)
                continue

            # 改名 / 移动识别（模块 7）：新路径在库里不存在，但内容哈希与某条「已消失记录」相同
            if old is None and doc.content_hash in vanished_by_hash:
                for old_rel, old_id in vanished_by_hash[doc.content_hash]:
                    if old_rel in used_renames:
                        continue
                    used_renames.add(old_rel)
                    self._rename_file(old_id, doc)
                    changed_ids.add(old_id)
                    stats["renamed"].append({"from": old_rel, "to": rel_path})
                    stats["docs"][rel_path] = doc
                    break
                else:
                    # 哈希对不上任何已消失记录（或候选都被认领）：按新增处理
                    changed_ids.add(self._upsert_doc(doc))
                    if doc.parse_error:
                        stats["parse_errors"].append((rel_path, doc.parse_error))
                    stats["added"].append(rel_path)
                    stats["docs"][rel_path] = doc
                continue

            changed_ids.add(self._upsert_doc(doc))
            if doc.parse_error:
                stats["parse_errors"].append((rel_path, doc.parse_error))
            if old is None:
                stats["added"].append(rel_path)
            else:
                stats["updated"].append(rel_path)
            stats["docs"][rel_path] = doc

        # 删除已不存在的记录（文件被删除；改名/移动上面已经按内容哈希认领，这里跳过）
        for rel_path, (file_id, _, _, _) in existing.items():
            if rel_path not in seen and rel_path not in used_renames:
                lost_targets |= self._delete_file(file_id)
                deleted_ids.add(file_id)
                stats["deleted"].append(rel_path)

        self.conn.commit()

        # 批量阶段（模块 2 第 4 点）：整批写入结束后对 FTS5 全文索引执行 optimize。
        # 名称由来：optimize = 优化，是 FTS5 官方提供的整表优化指令
        # （INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')），作用是把多次增量写入
        # 产生的多个段（segment）合并成更紧凑的倒排结构；段数变少后，每次 MATCH 查询
        # 要遍历的段更少，bm25 打分也就更快。它只重写索引结构，不改动任何正文数据。
        # 只在本次确实有增删改时才执行（无变化的定时增量不做无谓的全索引重写）。
        if changed_ids or deleted_ids:
            self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
            self.conn.commit()

        # 双链解析（每次全量重算，链接表规模小，代价可忽略）
        link_stats = self.resolve_links()
        stats["links"] = link_stats

        # 派生数据刷新（必须在双链解析之后）：
        # 1. 锚点词典的 in_degree（入度）来自 links 的解析结果，解析前算出来的数会是旧的；
        # 2. 受影响页面 = 本次变更的文件 + 双链改判涉及的目标 + 被删文件原先指向的目标；
        # 3. 目录树按库规模决定「整树重建」还是「只标 dirty」。
        affected_targets = set(link_stats.get("affected_targets") or ())
        anchor_ids = changed_ids | lost_targets | affected_targets
        stats["derived"] = {
            "anchor": refresh_anchor_terms(self.conn, anchor_ids) if anchor_ids else None,
            "toc": refresh_toc_after_changes(self.conn, changed_ids, deleted_ids),
        }

        # 即时阶段向量同步（模块 7）：SQLite 事务已提交，现在才写 Qdrant。
        # 只同步本次变更 / 删除的文件（KBVectorStore.sync_files 按 rel_path 精确删除与重写），
        # 不做全库遍历，保证单篇新增的即时阶段耗时可控；未传 vector_store 时整段跳过（旧行为）。
        if self.vector_store is not None:
            changed_rels = (list(stats["added"]) + list(stats["updated"])
                            + [item["to"] for item in stats["renamed"]])
            stats["vector"] = self.vector_store.sync_files(changed_rels, list(stats["deleted"]))
        # 记下本次重建实际用的切块参数（体检据此判断"参数改了但还没重建"）
        self._stamp_build()
        self._stamp_sections()
        stats["rechunked"] = force_rechunk
        # 汇总类型/空页/证据统计（从库中聚合，保证与索引记录一致）
        stats["summary"] = self._summarize()
        stats["db_path"] = str(self.db_path)
        return stats

    def _rename_file(self, file_id: int, doc: ParsedDoc):
        """把某个已存在记录改判为「改名 / 移动」：沿用原 file_id，只更新路径类字段（模块 7）。

        名称由来：rename = 改名（含移动，两种操作在库里的差别只有路径）。
        参数 file_id：原记录的 id；doc：新路径解析出的 ParsedDoc（内容哈希与旧记录一致）。
        为什么只更新这些列：正文内容完全相同，chunks / chunks_fts / headings / links 都不必重写
        （它们只按 file_id 关联），双链、锚点、目录成员关系因此全部保持有效。
        必须更新的列：
          - rel_path / abs_path：路径变了；
          - title：标题默认取文件名主干，改名后标题可能变化（frontmatter 显式标题则不变）；
          - note_type：类型由路径前缀决定（如从「原始笔记」移进「WiKi/知识页」会变成知识页）；
          - is_empty / is_evidence：类型变化会改变证据资格；
          - mtime / size：元数据与磁盘一致；
          - summary：标题变了，摘要首段可能含旧标题（重算一次保证展示一致）。
        """
        cur = self.conn.cursor()
        cur.execute(
            "UPDATE files SET rel_path=?, abs_path=?, title=?, note_type=?, is_empty=?, "
            "is_evidence=?, mtime=?, size=?, summary=? WHERE id=?",
            (doc.rel_path, doc.abs_path, doc.title, doc.note_type,
             1 if doc.is_empty else 0,
             1 if is_evidence_page(doc.note_type, doc.is_empty) else 0,
             doc.mtime, doc.size, build_doc_summary(doc), file_id),
        )

    def batch_maintain(self) -> dict:
        """批量阶段维护（模块 7）：孤儿清理 -> df_files 回填 -> 目录树脏节点重算 -> FTS5 optimize。

        名称由来：batch = 批量（与「即时阶段」相对），maintain = 维护。
        何时调用：累计 N 个变更、定时（默认每天一次）或手动触发；不属于每次单篇新增的必要步骤。
        为什么这样分：即时阶段要保证单篇变更 < 2 秒，不能做全库统计（df_files 需要对每条词条跑
        FTS5 匹配，脏目录重算要自底向上汇总 leaf_count，这些都必须放到批量窗口）。
        """
        from kb_migrate import backfill_df_files, cleanup_orphans, _ensure_toc
        result = {
            "orphans": cleanup_orphans(self.conn),
            "df_files": backfill_df_files(self.conn),
            "toc": _ensure_toc(self.conn),
        }
        self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
        self.conn.commit()
        return result

    def _upsert_doc(self, doc: ParsedDoc):
        """把一个 ParsedDoc 写入（或更新）files / headings / links 三张表。

        名称由来：upsert = update + insert（存在则更新、不存在则插入的合并写法）。
        返回：该文件在 files 表中的 id（供调用方做派生数据增量刷新）。
        """
        cur = self.conn.cursor()
        row = cur.execute(
            "SELECT id FROM files WHERE rel_path = ?", (doc.rel_path,)
        ).fetchone()

        values = (
            doc.rel_path,
            doc.abs_path,
            doc.title,
            doc.note_type,
            1 if doc.is_empty else 0,
            1 if is_evidence_page(doc.note_type, doc.is_empty) else 0,
            doc.mtime,
            doc.size,
            doc.content_hash,
            json.dumps(doc.frontmatter, ensure_ascii=False),
            json.dumps(doc.tags, ensure_ascii=False),
            doc.frontmatter_end_line,
            doc.parse_error,
            # summary：摘要列，优先取 frontmatter 描述，否则取正文首段前 120 字（纯代码生成）
            build_doc_summary(doc),
        )

        if row is None:
            cur.execute(
                """INSERT INTO files
                   (rel_path, abs_path, title, note_type, is_empty, is_evidence,
                    mtime, size, content_hash, frontmatter_json, tags_json,
                    frontmatter_end_line, parse_error, summary)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                values,
            )
            file_id = cur.lastrowid
        else:
            file_id = row[0]
            cur.execute(
                """UPDATE files SET
                     abs_path=?, title=?, note_type=?, is_empty=?, is_evidence=?,
                     mtime=?, size=?, content_hash=?, frontmatter_json=?, tags_json=?,
                     frontmatter_end_line=?, parse_error=?, summary=?
                   WHERE id=?""",
                values[1:] + (file_id,),
            )
            # 旧的标题/双链记录作废，按新内容重建
            cur.execute("DELETE FROM headings WHERE file_id = ?", (file_id,))
            cur.execute("DELETE FROM links WHERE file_id = ?", (file_id,))

        for seq, h in enumerate(doc.headings):
            cur.execute(
                "INSERT INTO headings (file_id, seq, level, text, line_no) VALUES (?,?,?,?,?)",
                (file_id, seq, h.level, h.text, h.line_no),
            )
        for seq, link in enumerate(doc.links):
            cur.execute(
                """INSERT INTO links
                   (file_id, seq, raw_target, target_name, target_path, anchor, alias,
                    line_no, is_embed, in_frontmatter, resolved_file_id, status, anchor_status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,NULL,'pending','none')""",
                (
                    file_id, seq, link.raw_target, link.target_name, link.target_path,
                    link.anchor, link.alias, link.line_no,
                    1 if link.is_embed else 0, 1 if link.in_frontmatter else 0,
                ),
            )

        # 片段（检索单元）写入：先清理该文件的旧片段与对应 FTS 行，再写入新片段
        self._delete_chunks(cur, file_id)
        # 顺手把这篇笔记合并前的原始节长交给体检（与 target / merge_min 无关）
        chunk_stats = {}
        for chunk in build_chunks(doc, self.chunking_config, chunk_stats):
            cur.execute(
                """INSERT INTO chunks (file_id, seq, heading_path, start_line, end_line, text)
                   VALUES (?,?,?,?,?,?)""",
                (file_id, chunk.seq, chunk.heading_path, chunk.start_line, chunk.end_line, chunk.text),
            )
            chunk_id = cur.lastrowid
            # FTS 行号与 chunks.id 对应：text_seg = 分词后的片段原文，title_seg = 分词后的标题+标题路径
            cur.execute(
                "INSERT INTO chunks_fts (rowid, text_seg, title_seg) VALUES (?,?,?)",
                (
                    chunk_id,
                    segment_text(kb_tables.strip_tags(chunk.text)),
                    segment_text(f"{doc.title} {chunk.heading_path}"),
                ),
            )
        if getattr(self, "_section_map", None) is not None:
            self._section_map[doc.rel_path] = chunk_stats.get("section_lens", [])
        # 返回该文件在 files 表中的 id：调用方（build）用它增量刷新锚点词典与目录树
        return file_id

    def _delete_chunks(self, cur, file_id: int):
        """删除某文件的全部片段记录及对应的 FTS 行。

        FTS5 虚拟表按 rowid 删除，故先把该文件片段的 id 取出，再逐个删除 FTS 行。
        """
        chunk_ids = [r[0] for r in cur.execute("SELECT id FROM chunks WHERE file_id = ?", (file_id,))]
        for cid in chunk_ids:
            cur.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cid,))
        cur.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))

    def _delete_file(self, file_id: int):
        """删除一条文件记录及其标题、双链、片段记录（显式级联删除）。

        返回：该文件原先指向的目标页 id 集合。
        为什么要返回：被删文件的双链消失后，目标页的入度（in_degree）会下降，
        调用方需要用这些 id 重新计算锚点词典，否则词典里保留着过期的回链数。
        """
        cur = self.conn.cursor()
        # 先记下「该文件指向谁」，再删 links，顺序不能颠倒
        lost_targets = {
            row[0] for row in cur.execute(
                "SELECT DISTINCT resolved_file_id FROM links "
                "WHERE file_id = ? AND resolved_file_id IS NOT NULL",
                (file_id,),
            )
        }
        if getattr(self, "_section_map", None) is not None:
            row = cur.execute("SELECT rel_path FROM files WHERE id = ?", (file_id,)).fetchone()
            if row:
                self._section_map.pop(row[0], None)
        self._delete_chunks(cur, file_id)
        cur.execute("DELETE FROM headings WHERE file_id = ?", (file_id,))
        cur.execute("DELETE FROM links WHERE file_id = ?", (file_id,))
        cur.execute("DELETE FROM files WHERE id = ?", (file_id,))
        # 清理派生数据：锚点词条、目录树叶子与成员关系
        forget_file(self.conn, file_id)
        return lost_targets

    # ============== 双链解析 ==============

    def resolve_links(self) -> dict:
        """把 links 表中的双链解析到 files 表中的具体文件。

        解析规则（参照 Obsidian 的链接解析习惯，并保留多级消歧）：
          1. 先按完整相对路径（不含 .md 后缀）精确匹配；
          2. 再按文件名（不含 .md 后缀）匹配：
             - 唯一命中 -> 已解析（resolved）；
             - 无命中 -> 断链（broken）；
             - 多个同名文件 -> 依次用下面的消歧规则缩小候选：
               a. 别名匹配：[[文件名|页面标题]] 的别名与某候选页标题一致 -> 命中
                 （本知识库的目录页用这种写法指向知识页）；
               b. 同目录兄弟：候选中有与来源文件同目录的（排除来源文件自身）-> 命中；
               c. 最短路径：取相对路径层级最少、长度最短的候选（Obsidian 同名文件解析习惯）；
               仍无法唯一确定 -> 多义（ambiguous），不武断选一个，全部候选记录在 candidates_json；
          3. 自引用（self_link）：唯一候选是来源文件自身。
             本知识库中知识页 frontmatter 的「来源笔记」双链原本指向同名原始笔记，
             原始笔记目录不参加索引后会解析为自身，标记 self_link 不参与关联扩展；
          4. 对已解析的链接校验 # 锚点：目标文件存在同名标题 -> ok，否则 missing
             （Obsidian 也允许块引用 ^id，跳过校验）。

        返回：双链统计字典（总数、各状态数量与明细清单）。
        """
        cur = self.conn.cursor()

        # 建立两个解析映射
        path_map = {}   # 不含后缀的相对路径（小写）-> file_id，用于精确路径匹配
        stem_map = {}   # 文件名主干（小写，不含 .md）-> [file_id, ...]，用于同名匹配
        for file_id, rel_path in cur.execute("SELECT id, rel_path FROM files"):
            p = rel_path.replace("\\", "/")
            stem = p.rsplit("/", 1)[-1]
            if stem.lower().endswith(".md"):
                stem = stem[:-3]
            key = p.lower()
            if key.endswith(".md"):
                key = key[:-3]
            path_map[key] = file_id
            stem_map.setdefault(stem.lower(), []).append(file_id)

        # 文件元信息映射：file_id -> (rel_path, title)，供消歧（别名匹配/路径比较）与候选记录使用
        file_meta = {}
        for file_id, rel_path, title in cur.execute("SELECT id, rel_path, title FROM files"):
            file_meta[file_id] = (rel_path.replace("\\", "/"), title or "")

        # 目标文件的标题集合（小写），用于锚点校验（标题入库时已清洗表情符号与双链标记）
        heading_map = {}
        for file_id, text in cur.execute("SELECT file_id, text FROM headings"):
            heading_map.setdefault(file_id, set()).add(text.strip().lower())

        broken, ambiguous, anchor_missing, self_links = [], [], [], []
        resolved_count = 0
        total = 0
        # affected_targets：解析结果发生变化时涉及的目标页 id（旧目标与新目标都算）。
        # 名称由来：affected = 受影响的。它们的入度数值变了，锚点词典需要重算这些页面。
        affected_targets = set()

        # 注意：必须先 fetchall() 把查询结果全部取出，再逐条 UPDATE。
        # 若在同一个 cursor 迭代 SELECT 结果的过程中执行 UPDATE，cursor 会被复用导致迭代中断（只处理第一条）。
        link_rows = cur.execute(
            "SELECT id, file_id, raw_target, target_name, target_path, anchor, alias, line_no, "
            "in_frontmatter, resolved_file_id FROM links"
        ).fetchall()

        for link_id, file_id, raw_target, target_name, target_path, anchor, alias, line_no, in_fm, old_resolved in link_rows:
            total += 1
            resolved_id = None
            status = "broken"
            anchor_status = "none"

            # 步骤 1/2：确定候选集（完整路径精确匹配优先，其次文件名匹配）
            tp = target_path.lower()
            if tp in path_map:
                cands = [path_map[tp]]
            else:
                cands = list(stem_map.get(target_name.lower(), []))

            if not cands:
                broken.append((raw_target, line_no, bool(in_fm)))
            else:
                src_rel = file_meta.get(file_id, ("", ""))[0]
                src_dir = src_rel.rsplit("/", 1)[0] if "/" in src_rel else ""

                # 消歧规则 a：别名与候选页标题一致（[[文件名|页面标题]] 写法）
                if len(cands) > 1 and alias:
                    alias_clean = clean_display_text(alias)
                    if alias_clean:
                        matched = [
                            fid for fid in cands
                            if clean_display_text(file_meta[fid][1]) == alias_clean
                        ]
                        if len(matched) == 1:
                            cands = matched

                # 消歧规则 b：同目录兄弟文件（排除来源文件自身）
                if len(cands) > 1:
                    siblings = [
                        fid for fid in cands
                        if file_meta[fid][0].rsplit("/", 1)[0] == src_dir and fid != file_id
                    ]
                    if siblings:
                        cands = siblings

                # 消歧规则 c：最短路径（层级最少、路径最短）；并列则保持多义
                if len(cands) > 1:
                    def _depth(fid):
                        # 比较键：路径层级数 -> 路径长度，越小越优先（Obsidian 同名文件取最短路径）
                        p = file_meta[fid][0]
                        return (p.count("/"), len(p))

                    best = min(_depth(f) for f in cands)
                    cands = [f for f in cands if _depth(f) == best]

                if len(cands) == 1:
                    resolved_id = cands[0]
                    if resolved_id == file_id:
                        # 自引用：唯一候选是来源文件自身（原始笔记被排除后「来源笔记」双链的常见形态）
                        status = "self_link"
                        self_links.append((raw_target, line_no, bool(in_fm)))
                    else:
                        status = "resolved"
                        resolved_count += 1
                else:
                    status = "ambiguous"

            if status in ("resolved", "self_link"):
                # 锚点校验（块引用 ^id 形式不在本阶段校验范围内）
                if anchor and not anchor.startswith("^"):
                    heads = heading_map.get(resolved_id, set())
                    if anchor.strip().lower() in heads:
                        anchor_status = "ok"
                    else:
                        anchor_status = "missing"
            elif status == "ambiguous":
                ambiguous.append(
                    (raw_target, line_no, bool(in_fm), [file_meta[f][0] for f in cands])
                )
            if anchor_status == "missing":
                anchor_missing.append((raw_target, anchor, line_no))

            # 解析目标发生变化：旧目标和新目标的入度都要重算（旧目标可能不再是某个概念页）
            if old_resolved != resolved_id:
                if old_resolved is not None:
                    affected_targets.add(old_resolved)
                if resolved_id is not None:
                    affected_targets.add(resolved_id)

            # 候选记录：所有链接都记录候选文件清单（含标题），便于人工核对与后续检索扩展
            candidates_json = json.dumps(
                [{"file_id": f, "rel_path": file_meta[f][0], "title": file_meta[f][1]} for f in cands],
                ensure_ascii=False,
            )

            cur.execute(
                "UPDATE links SET resolved_file_id=?, status=?, anchor_status=?, candidates_json=? WHERE id=?",
                (resolved_id, status, anchor_status, candidates_json, link_id),
            )

        self.conn.commit()
        return {
            "total": total,
            "resolved": resolved_count,
            "broken": broken,
            "ambiguous": ambiguous,
            "anchor_missing": anchor_missing,
            "self_link": self_links,
            # 解析结果变化涉及的目标页 id，供 build 增量刷新锚点词典
            "affected_targets": sorted(affected_targets),
        }

    # ============== 统计汇总 ==============

    def _summarize(self) -> dict:
        """从索引库聚合统计：各类型数量、空页清单、证据页数量（报告的数据来源）。"""
        cur = self.conn.cursor()
        by_type = {}
        for note_type, cnt in cur.execute(
            "SELECT note_type, COUNT(*) FROM files GROUP BY note_type"
        ):
            by_type[note_type] = cnt

        empty_files = [
            r[0] for r in cur.execute(
                "SELECT rel_path FROM files WHERE is_empty = 1 ORDER BY rel_path"
            )
        ]
        evidence_count = cur.execute(
            "SELECT COUNT(*) FROM files WHERE is_evidence = 1"
        ).fetchone()[0]
        chunk_count = cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

        return {
            "by_type": by_type,
            "empty_files": empty_files,
            "evidence_count": evidence_count,
            "chunk_count": chunk_count,
        }


