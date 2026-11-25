# -*- coding: utf-8 -*-
# ============== 模块名称：kb_vector（向量化写入 Qdrant 与语义检索）==============
# 模块名由来：kb = knowledge base（知识库），vector = 向量（文本经 embedding 模型转换成的高维数值）。
# 本模块是阶段 3 的核心，负责：
#   1. 用 fastembed 本地加载 ONNX 中文 embedding 模型（BAAI/bge-small-zh-v1.5），
#      把 SQLite 中的检索单元（chunks）转换成向量；
#   2. 把向量连同可追溯元数据（文件路径、标题、标题路径、行号范围、笔记类型、证据资格）
#      写入 Qdrant 向量数据库（本地嵌入模式，数据落盘 data/qdrant/）；
#   3. 增量更新：按文件内容哈希比对，只向量化新增/变化的文件，删除文件的向量一并清理；
#      全量重建：清空集合后重新向量化所有片段；
#   4. 语义检索：把查询句向量化后做相似度召回，返回结果仍带原文路径与行号，可回链核验。
# 失败文件只记录到 data/向量日志.md 不中断整体流程；全程只读 Obsidian 原始笔记。
#
# 概念说明（名称由来）：
#   embedding（嵌入）—— 把文本映射为一串固定长度浮点数（向量），语义相近的文本向量也相近；
#   Qdrant —— 一个向量数据库产品的名字（读作 "cue-drant"），负责存储向量并按相似度快速检索；
#   collection（集合）—— Qdrant 中存放一组向量的容器，类似关系数据库中的「表」；
#   point（点）—— Qdrant 中的一条记录 = 一个向量 + 附属元数据（payload，有效载荷）。

import sqlite3
from datetime import datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from kb_config import (
    DB_PATH,
    EMBED_MODEL_NAME,
    EMBED_QUERY_PREFIX,
    MODEL_CACHE_DIR,
    QDRANT_COLLECTION,
    QDRANT_PATH,
)

# EMBED_BATCH_SIZE：调用 embedding 模型时每批转换的文本条数。
# 批量推理比逐条推理快；本库片段总量很小，64 是兼顾速度与内存的保守值。
EMBED_BATCH_SIZE = 64


# ============== 共用向量化入口 ==============
# 为什么抽成模块级函数（而不是留在 KBVectorStore 里）：
#   检索侧只需要"把文本变成向量"，不该为了这件事去构造 KBVectorStore——
#   它一构造就会创建 Qdrant 客户端和磁盘目录，而实体向量匹配根本用不到向量库。
#   抽出来之后两个调用方**共用同一份模型实例**，向量空间一致；
#   模型若不同，余弦相似度就没有意义了（这条是硬要求）。
_EMBED_MODEL = None


def embed_texts(texts: list) -> list:
    """把一批文本转成向量列表（本地 ONNX 推理，不调用任何外部 API）。

    参数 texts：字符串列表（片段原文、查询句、实体名都可以）；
    返回：与输入等长的向量列表（每个是独立的 numpy 数组）。

    为什么每个向量要 copy（实测踩到的坑，很隐蔽）：
      fastembed 的 embed() 返回的 ndarray 会**复用同一块内存**，
      直接 list(...) 拿到的是同一数组的多个引用。结果所有文本的向量全都一样，
      余弦相似度清一色 1.00——看起来"每个都匹配"，实际是全都指向最后一条。
      当时查了半小时才发现不是模型坏了，是引用问题。
    """
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        # cache_dir 显式指向项目内目录，避免默认落到系统临时目录被清理后重新下载
        _EMBED_MODEL = TextEmbedding(model_name=EMBED_MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR))
    return [np.array(v, dtype=np.float32, copy=True)
            for v in _EMBED_MODEL.embed(texts, batch_size=EMBED_BATCH_SIZE)]


class KBVectorStore:
    """向量存储：管理 embedding 模型与 Qdrant 集合，提供向量化构建与语义检索。

    名称由来：KB = knowledge base（知识库），VectorStore = 向量存储（向量数据库的常用称呼）。
    """

    def __init__(self, db_path: Path = DB_PATH, qdrant_path: Path = None):
        # db_path：SQLite 索引库路径（片段与元数据的唯一来源，向量只是它的派生数据）
        self.db_path = Path(db_path)
        self.vectorizer_log_path = self.db_path.parent / "向量日志.md"
        # sqlite3.connect：以只读意图打开 SQLite（本模块只查 chunks/files，不写它们）
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row  # 让查询结果可以按列名取值（row["rel_path"]）
        # 模型延迟到首次语义检索/向量构建时再加载；纯关键词查询和目录驱动的 Wiki
        # 可以直接使用本地索引，不必先把 embedding 模型装入内存。
        self.model = None
        # QdrantClient(path=...)：Qdrant 的本地嵌入模式——不启动服务进程，
        # 直接把数据存在 path 指定的目录里（与服务端模式 API 完全一致）。
        self.qdrant_path = Path(qdrant_path) if qdrant_path else QDRANT_PATH
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.qdrant_path))

    def close(self):
        """关闭 Qdrant 客户端与 SQLite 连接（本地模式会持有目录锁，必须显式关闭）。"""
        self.client.close()
        self.conn.close()

    # ============== 工具方法 ==============

    def _point_id(self, rel_path: str, seq: int) -> str:
        """为一个片段生成稳定的 Qdrant 点 ID（UUID5 字符串）。

        名称由来：point id = 向量库记录的唯一标识。
        为什么用 UUID5（uuid5(namespace, name)：由名字确定性生成的 UUID，同一名字永远得到同一 ID）：
        内容不变时重复向量化得到的 ID 不变，天然幂等（重复执行不会产生重复记录）；
        不用 SQLite 的 chunks.id 是因为全量重建索引后自增 ID 会变，而 (rel_path, seq) 是稳定的。
        """
        return str(uuid5(NAMESPACE_URL, f"kb:{rel_path}#{seq}"))

    def _embed(self, texts: list) -> list:
        """把一批文本转换成向量列表。

        参数 texts：字符串列表（片段原文或查询句）。
        返回：与输入等长的向量列表（每个向量是 512 维浮点数组）。
        TextEmbedding.embed(...) 是 fastembed 提供的批量推理方法，内部自动分批、
        在本地 CPU 上跑 ONNX 推理，不调用任何外部 API。
        """
        if self.model is None:
            # 通过模块级入口加载：检索侧和索引侧共用同一份模型实例，
            # 避免各建一个（内存翻倍，且可能用到不同模型导致向量不可比）。
            self.model = True
        return embed_texts(texts)

    def _log_errors(self, errors: list):
        """把失败文件追加写入向量日志（不中断整体流程，事后可人工排查）。

        参数 errors：[(rel_path, 错误信息), ...] 列表。
        """
        if not errors:
            return
        lines = [f"\n## {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} 向量化失败记录", ""]
        for rel_path, err in errors:
            lines.append(f"- `{rel_path}`：{err}")
        # "a" = append（追加模式），保留历史失败记录
        with open(self.vectorizer_log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _load_files_with_chunks(self) -> list:
        """只读取有检索片段的文件元数据；正文切片在处理该文件时再按需读取。"""
        return self.conn.execute(
            "SELECT f.id, f.rel_path, f.abs_path, f.title, f.note_type, f.is_empty, "
            "f.is_evidence, f.content_hash FROM files f "
            "WHERE EXISTS (SELECT 1 FROM chunks c WHERE c.file_id=f.id) "
            "ORDER BY f.rel_path"
        ).fetchall()

    def _load_file_chunks(self, file_id: int) -> list:
        """按需读取单篇笔记的切片，避免把整座大型 Vault 的正文放进内存。"""
        return self.conn.execute(
            "SELECT seq, heading_path, start_line, end_line, text FROM chunks "
            "WHERE file_id=? ORDER BY seq", (file_id,)
        ).fetchall()

    def _existing_state(self) -> dict:
        """读出 Qdrant 中已向量化的文件状态：rel_path -> (content_hash, [point_id, ...])。

        用途：增量更新比对——文件内容哈希一致则跳过，变化则先删旧点再写新点。
        通过 scroll（滚动遍历）方法分页读取全部点的 ID 与少量元数据字段。
        """
        # 集合尚未创建（首次构建）时没有已有状态，直接返回空字典
        names = [c.name for c in self.client.get_collections().collections]
        if QDRANT_COLLECTION not in names:
            return {}
        state = {}
        offset = None
        while True:
            # scroll：分页遍历集合中的点；with_payload 指定只取需要的元数据字段以省流量
            points, offset = self.client.scroll(
                collection_name=QDRANT_COLLECTION,
                limit=1000,
                offset=offset,
                with_payload=["rel_path", "content_hash"],
            )
            for p in points:
                rel = p.payload["rel_path"]
                entry = state.setdefault(rel, (p.payload["content_hash"], []))
                entry[1].append(p.id)
            if offset is None:
                break
        return state

    def _ensure_collection(self, dim: int):
        """确保 Qdrant 集合存在（不存在则创建）。

        参数 dim：向量维度（bge-small-zh-v1.5 为 512）。
        VectorParams(size=dim, distance=Distance.COSINE)：
          size = 向量维度；distance = 相似度度量方式，COSINE（余弦相似度）
          是文本向量检索的常用选择——只看方向不看长度，对文本长度差异不敏感。
        """
        names = [c.name for c in self.client.get_collections().collections]
        if QDRANT_COLLECTION not in names:
            self.client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def _purge_points(self):
        """清空集合里的全部点（保留集合本身与向量维度）。

        用途：全量重建的兜底。Qdrant 本地模式下删除集合并用同名重建，旧点会复活，
        所以重建前必须用"匹配全部"的空过滤器显式删一遍；删完再核对计数，
        万一仍然不为 0 就按 scroll 出来的 ID 逐批删（防御式，正常走不到这里）。
        """
        self.client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector=Filter(must=[]),
        )
        remaining = int(self.client.count(collection_name=QDRANT_COLLECTION, exact=True).count)
        while remaining:
            points, offset = self.client.scroll(
                collection_name=QDRANT_COLLECTION, limit=1000, offset=None, with_payload=False
            )
            if not points:
                break
            self.client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=[p.id for p in points],
            )
            remaining = int(self.client.count(collection_name=QDRANT_COLLECTION, exact=True).count)
        return remaining

    # ============== 向量化构建（增量 / 全量）==============

    def build(self, full: bool = False) -> dict:
        """把 SQLite 中的片段向量化写入 Qdrant，返回统计字典。

        参数 full：True = 全量重建（删除整个集合后重新向量化所有片段）；
                   False = 增量更新（只处理新增/内容变化的文件，并清理已删除文件的向量）。
        增量判断依据 = files.content_hash（阶段 1 记录的 SHA-256 内容哈希）：
          与 Qdrant 中该文件已存的哈希一致 -> 跳过；不一致或不存在 -> 重新向量化。
        """
        stats = {
            "model": EMBED_MODEL_NAME,
            "mode": "全量重建" if full else "增量更新",
            "vectorized_files": 0,
            "vectorized_chunks": 0,
            "skipped_files": 0,
            "deleted_files": 0,
            "errors": [],
        }

        # 全量重建：删除整个集合（连同其中所有向量），下面会重新创建
        if full:
            names = [c.name for c in self.client.get_collections().collections]
            if QDRANT_COLLECTION in names:
                self.client.delete_collection(collection_name=QDRANT_COLLECTION)

        files = self._load_files_with_chunks()

        # 增量比对基准：Qdrant 中已有的 (rel_path -> 哈希, 点 ID 列表)
        existing = self._existing_state() if not full else {}

        # 先清理已删除文件的向量（Qdrant 里有、SQLite 里没有 -> 文件已删除/移动）
        file_paths = {meta["rel_path"] for meta in files}
        stale = [rel for rel in existing if rel not in file_paths]
        for rel in stale:
            self.client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=FilterSelector(
                    filter=Filter(must=[FieldCondition(key="rel_path", match=MatchValue(value=rel))])
                ),
            )
            stats["deleted_files"] += 1

        if not files:
            self._log_errors([])
            return stats

        # 先探测向量维度：嵌入一条短文本，len(向量) 即维度，用于创建集合
        probe = self._embed(["维度探测"])[0]
        self._ensure_collection(len(probe))

        # 全量重建时再显式清空一次：Qdrant 本地模式有个坑——delete_collection 之后
        # 用同名重建集合，旧点会被复活（2026-11-25 实测：删掉 3 个点的集合、重建后
        # 只 upsert 1 个点，count 仍是 3）。换维度重建时旧向量就靠这一步真正清掉。
        if full:
            self._purge_points()

        for meta in files:
            rel_path = meta["rel_path"]
            chunks = self._load_file_chunks(meta["id"])

            if not chunks:
                continue

            # 增量判断：哈希一致则跳过（内容没变无需重新向量化）
            if rel_path in existing and existing[rel_path][0] == meta["content_hash"]:
                stats["skipped_files"] += 1
                continue

            try:
                vectors = self._embed([c["text"] for c in chunks])
            except Exception as exc:
                # 失败文件记录日志后继续处理下一个，不中断整体流程
                stats["errors"].append((rel_path, str(exc)))
                continue

            # 内容变化的文件先删旧点：防止片段数量变少后残留旧片段（按 rel_path 过滤删除）
            if rel_path in existing:
                self.client.delete(
                    collection_name=QDRANT_COLLECTION,
                    points_selector=FilterSelector(
                        filter=Filter(
                            must=[FieldCondition(key="rel_path", match=MatchValue(value=rel_path))]
                        )
                    ),
                )

            # 组装 Qdrant 点（point = 向量 + payload 元数据）。
            # payload 携带全部可追溯字段：回链核验时不需要再查 SQLite。
            points = []
            for c, vec in zip(chunks, vectors):
                points.append(
                    PointStruct(
                        id=self._point_id(rel_path, c["seq"]),
                        vector=list(vec),
                        payload={
                            "rel_path": rel_path,
                            "abs_path": meta["abs_path"],
                            "title": meta["title"],
                            "note_type": meta["note_type"],
                            "is_empty": bool(meta["is_empty"]),
                            "is_evidence": bool(meta["is_evidence"]),
                            # content_hash：文件内容哈希，增量更新时与 files 表比对判断是否需要重新向量化
                            "content_hash": meta["content_hash"],
                            "seq": c["seq"],
                            "heading_path": c["heading_path"],
                            "start_line": c["start_line"],
                            "end_line": c["end_line"],
                            "text": c["text"],
                        },
                    )
                )
            # upsert（update or insert）：存在同 ID 点则覆盖，不存在则插入
            self.client.upsert(collection_name=QDRANT_COLLECTION, points=points)
            stats["vectorized_files"] += 1
            stats["vectorized_chunks"] += len(points)

        self._log_errors(stats["errors"])
        return stats

    # ============== 即时阶段增量同步（模块 7）==============

    def count_points(self, rel_path: str) -> int:
        """统计某个文件在 Qdrant 里的点数（即片段数），供一致性自检与增量同步使用。

        名称由来：count = 计数，points = 向量点（Qdrant 把每条向量叫一个 point）。
        count 接口的 exact=True 走精确统计（近似统计对几十条片段的小集合误差明显）。
        """
        result = self.client.count(
            collection_name=QDRANT_COLLECTION,
            count_filter=Filter(must=[FieldCondition(key="rel_path", match=MatchValue(value=rel_path))]),
            exact=True,
        )
        return int(result.count)

    def sync_files(self, changed_paths, deleted_paths) -> dict:
        """即时阶段：只同步本次变更文件的向量，不做全库扫描。

        名称由来：sync = 同步，files = 按文件的粒度（区别于 build() 的整库增量）。
        参数 changed_paths：本次新增 / 修改 / 改名的文件相对路径列表；
              deleted_paths：本次删除的文件相对路径列表。
        执行顺序（规范：SQLite 事务提交之后才写 Qdrant）：
          1. 删除文件：按 payload.rel_path 过滤删除其全部点；
          2. 变更文件：先删旧点（防止片段变少后残留旧片段），再按当前 chunks 重新嵌入并 upsert。
        返回：{"vectorized_files", "vectorized_chunks", "deleted_files", "errors"}。
        为什么不用 build()：build 会遍历全库文件清单（_load_files_with_chunks），
        百万级库单次增量要几十秒；本函数只碰本次变化的文件，单篇新增在毫秒到秒级完成。
        """
        stats = {"vectorized_files": 0, "vectorized_chunks": 0, "deleted_files": 0, "errors": []}
        cur = self.conn.cursor()

        # 1) 删除：文件已不存在，按 rel_path 删掉其全部向量点
        for rel_path in deleted_paths:
            self.client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=FilterSelector(
                    filter=Filter(must=[FieldCondition(key="rel_path", match=MatchValue(value=rel_path))])
                ),
            )
            stats["deleted_files"] += 1

        # 2) 变更：先删旧点，再嵌入新片段并 upsert
        for rel_path in changed_paths:
            row = cur.execute(
                "SELECT id, abs_path, title, note_type, is_empty, is_evidence, content_hash "
                "FROM files WHERE rel_path = ?", (rel_path,)).fetchone()
            if row is None:
                continue
            file_id = row[0]
            chunks = self._load_file_chunks(file_id)
            if not chunks:
                continue
            self.client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=FilterSelector(
                    filter=Filter(must=[FieldCondition(key="rel_path", match=MatchValue(value=rel_path))])
                ),
            )
            try:
                vectors = self._embed([c["text"] for c in chunks])
            except Exception as exc:
                stats["errors"].append((rel_path, str(exc)))
                continue
            points = []
            for c, vec in zip(chunks, vectors):
                points.append(
                    PointStruct(
                        id=self._point_id(rel_path, c["seq"]),
                        vector=list(vec),
                        payload={
                            "rel_path": rel_path,
                            "abs_path": row[1],
                            "title": row[2],
                            "note_type": row[3],
                            "is_empty": bool(row[4]),
                            "is_evidence": bool(row[5]),
                            "content_hash": row[6],
                            "seq": c["seq"],
                            "heading_path": c["heading_path"],
                            "start_line": c["start_line"],
                            "end_line": c["end_line"],
                            "text": c["text"],
                        },
                    )
                )
            # 集合不存在时先按当前模型维度创建（正常情况下索引链路已经建过集合）
            if QDRANT_COLLECTION not in [c.name for c in self.client.get_collections().collections]:
                self._ensure_collection(len(vectors[0]))
            self.client.upsert(collection_name=QDRANT_COLLECTION, points=points)
            stats["vectorized_files"] += 1
            stats["vectorized_chunks"] += len(points)

        self._log_errors(stats["errors"])
        return stats

    # ============== 语义检索 ==============

    def search(self, query: str, limit: int = 10, note_type: str = None) -> list:
        """语义检索：把查询句向量化后在 Qdrant 中按余弦相似度召回片段。

        参数 query：自然语言查询句（可以与原文没有相同关键词，靠语义相近命中）；
        参数 limit：返回条数上限；
        参数 note_type：可选笔记类型过滤（知识页/概念/实体/目录/原始笔记）。
        返回：[{score, rel_path, title, note_type, is_evidence, heading_path,
                start_line, end_line, text}, ...]，按相似度从高到低。
        """
        # 索引尚未产生任何向量（例如空知识库或仅完成全文索引）时按无语义命中处理，
        # 让关键词检索与 LLM Wiki 的其余流程仍可正常运行。
        collections = self.client.get_collections().collections
        if not any(c.name == QDRANT_COLLECTION for c in collections):
            return []

        # 查询句带 BGE 官方指令前缀（文档句不带），两侧不对称处理是 BGE 的推荐用法
        query_vec = self._embed([EMBED_QUERY_PREFIX + query])[0]

        # query_filter：Qdrant 的元数据过滤条件，这里按笔记类型过滤（可选）
        qfilter = None
        if note_type:
            qfilter = Filter(must=[FieldCondition(key="note_type", match=MatchValue(value=note_type))])

        # query_points：按向量相似度检索，返回带 payload 的点（score = 余弦相似度得分）
        res = self.client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=list(query_vec),
            query_filter=qfilter,
            limit=limit,
            with_payload=True,
        )

        hits = []
        for p in res.points:
            pl = p.payload
            hits.append(
                {
                    "score": p.score,
                    "rel_path": pl["rel_path"],
                    "abs_path": pl["abs_path"],
                    "title": pl["title"],
                    "note_type": pl["note_type"],
                    "is_empty": pl["is_empty"],
                    "is_evidence": pl["is_evidence"],
                    "seq": pl["seq"],
                    "heading_path": pl["heading_path"],
                    "start_line": pl["start_line"],
                    "end_line": pl["end_line"],
                    "text": pl["text"],
                }
            )
        return hits



