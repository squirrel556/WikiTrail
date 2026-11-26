# -*- coding: utf-8 -*-
# ============== 模块名称：kb_wiki_search（Wiki 线的检索与融合）==============
# Wiki 线自有一份检索实现，**不 import kb_search / kb_answer / kb_query**。
#
# 为什么不复用 RAG 的 kb_search：两条线的召回口径本来就不同——
#   RAG   只要「问题词与笔记文本的直接匹配」，恒 hops=0、不做图扩展；
#   Wiki  要「标题/文件名/别名 + 双链扩展（带衰减）+ 向量语义」，还要 page 级候选供决策模型选页。
# 把 Wiki 的口径塞回 RAG 的融合器，就是在 RAG 里长出一堆它不需要的分支（历史债务正是这么来的）。
# 共享的只有底座：kb_indexer 写的索引库表结构，与 kb_vector.KBVectorStore。
#
# 融合口径（Wiki 侧唯一一份）：
#   综合分 = (文本权重 x 命中类型基础分 x 问题词覆盖率 + 向量权重 x 余弦) x 通道衰减
#   同片段多通道命中取各通道最大值、不叠加；来源一旦有「直接命中」就不降级。

import json
import sqlite3
from pathlib import Path

import jieba

from kb_config import DB_PATH
from kb_ingest.index_table import DEFAULT_DB as WIKI_INDEX_DB

# TERM_STOPWORDS：问题里高频但无区分度的词，参与打分只会把泛泛的页面顶上来。
TERM_STOPWORDS = {
    "什么", "怎么", "如何", "为何", "哪些", "哪个", "多少", "是否", "可以", "需要",
    "我们", "他们", "你们", "这个", "那个", "这些", "那些", "其中", "以及", "对于",
    "关于", "根据", "如果", "但是", "而且", "然后", "还是", "一个", "一下", "有没",
    "为什么", "怎么样", "是什么", "有没有", "能不能", "请问", "一下", "时候",
}

# MATCH_TYPE_PRIORITY：命中类型的强弱次序（数字越小越强），用于同片段多路命中时取强的那种。
MATCH_TYPE_PRIORITY = {
    "标题": 0, "文件名": 1, "别名": 2, "全文精确": 3, "全文分词": 4, "双链扩展": 5, "语义": 6,
}

# MATCH_TYPE_SCORE：命中类型基础分（与优先级同序，但保留梯度）。
MATCH_TYPE_SCORE = {
    "标题": 1.0, "文件名": 0.9, "别名": 0.8, "全文精确": 0.7, "全文分词": 0.55,
    "双链扩展": 0.5, "语义": 0.0,
}

# SOURCE_DECAY：来源衰减。双链扩展是「隔了一跳」的证据，打折但不作废。
SOURCE_DECAY = {"直接命中": 1.0, "双链扩展": 0.75}

# W_TEXT / W_VECTOR：两通道权重。向量权重取文本的一半：jina-v3 对无关片段也能给到 0.4 上下余弦。
W_TEXT, W_VECTOR = 1.0, 0.45

# VECTOR_FLOOR：余弦下限，低于它的向量命中按噪声丢弃。
VECTOR_FLOOR = 0.25

# CHUNK_COLUMNS：片段查询的公共 SELECT（过滤条件作用于 files 表 f）。
CHUNK_COLUMNS = """
    SELECT c.id AS chunk_id, c.file_id, c.seq, c.heading_path,
           c.start_line, c.end_line, c.text,
           f.rel_path, f.abs_path, f.title, f.note_type, f.is_empty, f.is_evidence
    FROM chunks c JOIN files f ON f.id = c.file_id
    WHERE 1 = 1
"""


def _escape_like(term: str) -> str:
    """转义 LIKE 通配符，防止查询词里的 % _ 被当成模式。"""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def parse_terms(query: str, limit: int = 12) -> list:
    """问题分词：jieba 搜索模式切词，去掉虚词、单字与纯数字，保序去重。"""
    terms = []
    for word in jieba.lcut_for_search(query or ""):
        w = word.strip().strip("？?！!，,。.、；;：:")
        if len(w) < 2 or w in TERM_STOPWORDS or w.isdigit() or w in terms:
            continue
        terms.append(w)
        if len(terms) >= limit:
            break
    return terms


def _hit(row, match_type: str, rank=None) -> dict:
    """把一行片段查询结果组装成命中字典（字段与既有调用方一致）。"""
    return {
        "file_id": row["file_id"],
        "rel_path": row["rel_path"],
        "abs_path": row["abs_path"],
        "title": row["title"],
        "note_type": row["note_type"],
        "is_empty": bool(row["is_empty"]),
        "is_evidence": bool(row["is_evidence"]),
        "heading_path": row["heading_path"],
        "seq": row["seq"],
        "start_line": row["start_line"],
        "end_line": row["end_line"],
        "text": row["text"],
        "match_type": match_type,
        "expand_via": None,
        "rank": rank,
    }


class WikiSearch:
    """Wiki 线的检索器：全文/标题/别名四路 + 向量一路 + 自己的一份融合打分。"""

    def __init__(self, db_path: Path = DB_PATH, vector=None):
        self.db_path = Path(db_path)
        # vector：KBVectorStore（底座，L1），Wiki 与 RAG 各自持有一个实例，不共享状态
        self.vector = vector

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        return con

    # ============== 召回 ==============

    def text_hits(self, query: str, limit: int = 8) -> list:
        """四路直接命中：FTS 分词 / 原文精确 / 标题与文件名 / 别名。不做任何图遍历。"""
        terms = parse_terms(query)
        if not terms:
            return []
        hits = {}
        con = self._connect()
        try:
            # 1. 全文分词（FTS5 OR + bm25）
            fts = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
            for row in con.execute(
                "SELECT sub.*, bm25(chunks_fts) AS rank FROM chunks_fts "
                "JOIN (" + CHUNK_COLUMNS + ") sub ON sub.chunk_id = chunks_fts.rowid "
                "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?", (fts, limit * 3)).fetchall():
                hits[(row["file_id"], row["start_line"])] = _hit(row, "全文分词", rank=row["rank"])
            # 2. 原文精确子串
            for term in terms:
                if len(term) < 2:
                    continue
                pat = "%" + _escape_like(term) + "%"
                for row in con.execute(
                    CHUNK_COLUMNS + " AND c.text LIKE ? ESCAPE '\\' LIMIT ?",
                    (pat, limit * 2)).fetchall():
                    key = (row["file_id"], row["start_line"])
                    cur = hits.get(key)
                    if cur is None or MATCH_TYPE_PRIORITY["全文精确"] < MATCH_TYPE_PRIORITY[cur["match_type"]]:
                        hits[key] = _hit(row, "全文精确")
            # 3. 标题 / 文件名（页面级，取首片段为代表，保证返回的是有正文的片段）
            for term in terms:
                if len(term) < 2:
                    continue
                pat = "%" + _escape_like(term) + "%"
                for row in con.execute(
                    CHUNK_COLUMNS + " AND (f.title LIKE ? ESCAPE '\\' OR f.rel_path LIKE ? ESCAPE '\\') "
                    "AND c.seq = 0 LIMIT ?", (pat, pat, limit)).fetchall():
                    key = (row["file_id"], row["start_line"])
                    strong = "标题" if term.lower() in (row["title"] or "").lower() else "文件名"
                    cur = hits.get(key)
                    if cur is None or MATCH_TYPE_PRIORITY[strong] < MATCH_TYPE_PRIORITY[cur["match_type"]]:
                        hits[key] = _hit(row, strong)
            # 4. 别名（[[文件名|别名]] 只是同义叫法，仍属直接命中，不是图扩展）
            for term in terms:
                if len(term) < 2:
                    continue
                for row in con.execute(
                    CHUNK_COLUMNS + " AND c.file_id IN (SELECT l.resolved_file_id FROM links l "
                    "WHERE l.alias LIKE ? ESCAPE '\\' AND l.resolved_file_id IS NOT NULL) "
                    "AND c.seq = 0 LIMIT ?", ("%" + _escape_like(term) + "%", limit)).fetchall():
                    key = (row["file_id"], row["start_line"])
                    cur = hits.get(key)
                    if cur is None or MATCH_TYPE_PRIORITY["别名"] < MATCH_TYPE_PRIORITY[cur["match_type"]]:
                        hits[key] = _hit(row, "别名")
        finally:
            con.close()
        return sorted(hits.values(),
                      key=lambda h: (MATCH_TYPE_PRIORITY.get(h["match_type"], 9), h["rank"] or 0))

    def vector_hits(self, query: str, limit: int = 8) -> list:
        """向量语义召回（集合不存在时直接返回空列表，语义通道安静缺席）。"""
        if self.vector is None:
            return []
        out = []
        for h in self.vector.search(query, limit=limit):
            item = dict(h)
            item["match_type"] = "语义"
            item["expand_via"] = None
            out.append(item)
        return out

    # ============== 融合 ==============

    def fuse(self, query: str, text_hits: list, link_hits: list = None,
             vector_hits: list = None) -> list:
        """把「直接命中 / 双链扩展 / 向量语义」三路合并打分排序。

        参数 link_hits：已展开页面的片段命中（来自沿双链读取页面，不带衰减标记的一律按双链扩展处理）。
        """
        terms = [t.lower() for t in parse_terms(query)]
        merged = {}

        def take(hit, kind: str, decay: float, is_vector: bool = False):
            if is_vector and float(hit["score"]) < VECTOR_FLOOR:
                return
            key = (hit["rel_path"], hit["start_line"])
            e = merged.get(key)
            if e is None:
                e = {
                    "rel_path": hit["rel_path"], "abs_path": hit["abs_path"], "title": hit["title"],
                    "note_type": hit["note_type"], "is_empty": bool(hit.get("is_empty")),
                    "is_evidence": bool(hit["is_evidence"]), "heading_path": hit["heading_path"],
                    "seq": hit["seq"], "start_line": hit["start_line"], "end_line": hit["end_line"],
                    "text": hit["text"], "match_type": kind, "source": kind,
                    "channels": [], "expand_via": hit.get("expand_via"),
                    "text_score": 0.0, "vec_score": 0.0, "decay": decay,
                }
                merged[key] = e
            if kind not in e["channels"]:
                e["channels"].append(kind)
            if MATCH_TYPE_PRIORITY.get(kind, 9) < MATCH_TYPE_PRIORITY.get(e["match_type"], 9):
                e["match_type"] = kind
            if kind == "直接命中" or e["source"] == "直接命中":
                e["source"] = "直接命中"
                e["decay"] = 1.0
            if is_vector:
                e["vec_score"] = max(e["vec_score"], float(hit["score"]))
            else:
                e["text_score"] = max(e["text_score"], MATCH_TYPE_SCORE.get(kind, 0.5))

        for h in text_hits or []:
            # 直接命中：按它自己的命中类型（标题/别名/全文…）而不是统一的「直接命中」打分
            kind = h["match_type"]
            key = (h["rel_path"], h["start_line"])
            e = merged.get(key)
            if e is None:
                e = {
                    "rel_path": h["rel_path"], "abs_path": h["abs_path"], "title": h["title"],
                    "note_type": h["note_type"], "is_empty": bool(h.get("is_empty")),
                    "is_evidence": bool(h["is_evidence"]), "heading_path": h["heading_path"],
                    "seq": h["seq"], "start_line": h["start_line"], "end_line": h["end_line"],
                    "text": h["text"], "match_type": kind, "source": "直接命中",
                    "channels": ["全文"], "expand_via": h.get("expand_via"),
                    "text_score": 0.0, "vec_score": 0.0, "decay": 1.0,
                }
                merged[key] = e
            elif "全文" not in e["channels"]:
                e["channels"].append("全文")
            if MATCH_TYPE_PRIORITY.get(kind, 9) < MATCH_TYPE_PRIORITY.get(e["match_type"], 9):
                e["match_type"] = kind
            e["text_score"] = max(e["text_score"], MATCH_TYPE_SCORE.get(kind, 0.5))
        for h in link_hits or []:
            take(h, "双链扩展", SOURCE_DECAY["双链扩展"])
        for h in vector_hits or []:
            take(h, "语义", 1.0, is_vector=True)

        for e in merged.values():
            hay = (e["title"] + "\n" + e["text"]).lower()
            matched = sum(1 for w in terms if w in hay)
            e["coverage"] = round(matched / max(len(terms), 1), 4)
            e["score"] = round(
                (W_TEXT * e["text_score"] * e["coverage"] + W_VECTOR * e["vec_score"]) * e["decay"], 4)
        return sorted(merged.values(),
                      key=lambda e: (-e["score"], MATCH_TYPE_PRIORITY.get(e["match_type"], 9),
                                     e["rel_path"], e["start_line"]))

    # ============== 对外两步 ==============

    def retrieve(self, query: str, limit: int = 8) -> list:
        """一次「直接命中 + 向量」的融合检索（不沿双链走）。"""
        return self.fuse(query, self.text_hits(query, limit=limit),
                         vector_hits=self.vector_hits(query, limit=limit))

    def evidence(self, query: str, evidence_keys: set, per_round: int = 6,
                 limit: int = 8) -> list:
        """回退取证：一次融合检索，只收有证据资格的片段，按 (rel_path, start_line) 全局去重。"""
        out = []
        for h in self.retrieve(query, limit=limit):
            if not h["is_evidence"]:
                continue
            key = (h["rel_path"], h["start_line"])
            if key in evidence_keys:
                continue
            evidence_keys.add(key)
            out.append(h)
            if len(out) >= per_round:
                break
        return out

    def pages(self, query: str, limit: int = 10) -> list:
        """页面级候选（融合后按 rel_path 去重，同页多片段只留排位最前的一条）。"""
        out, seen = [], set()
        for h in self.retrieve(query, limit=max(limit * 3, 12)):
            if not h["is_evidence"] or h["rel_path"] in seen:
                continue
            seen.add(h["rel_path"])
            out.append(h)
            if len(out) >= limit:
                break
        return out


# ============== 起始页候选（T28：navigator 的默认粗筛）==============

def _norm_rel(path) -> str:
    """把 sources 里的 Windows 反斜杠路径归一成与检索结果一致的正斜杠形式。"""
    return str(path or "").replace("\\", "/")


def _decode_sources(value) -> list:
    """pages.sources 容错解码（JSON 字符串或已是 list 都接受）。"""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            loaded = json.loads(value)
            return loaded if isinstance(loaded, list) else []
        except (TypeError, ValueError):
            return []
    return []


def _stem_without_volume(rel: str) -> str:
    """剥掉知识页分卷后缀（…-6a0a7a·01.md 的 ·01），回到原始笔记的文件名主干。"""
    stem = Path(rel).stem
    if "·" in stem and stem.rsplit("·", 1)[-1].isdigit():
        return stem.rsplit("·", 1)[0]
    return stem


def page_candidates(query: str, db_path=None, search_db=None, limit: int = 10) -> list:
    """起始页候选：把 WikiSearch 的文件级命中映射为导航页面（canonical 级）。

    这是 navigator 的默认粗筛（T28 接线第 2 点），两份起始页候选从此收敛为一份：
      1. 直接命中 —— 命中文件是概念/实体页（_wiki/概念|实体/xxx.md），
         canonical = 文件名去扩展名（即 pages 表里的正名）；
      2. 反向命中 —— 命中的是原始笔记或其分卷知识页（…·01.md 剥后缀回到笔记），
         反查 pages.sources 引用该笔记的页面。
    全程只查索引库与检索器，零模型调用。返回形状对齐 navigator 的
    retrieve() 契约：[{canonical, page_path, page_type, definition, via}]，
    definition 供起始页选择题的 criteria 使用。

    两个库各司其职（解耦边界，不共享连接）：
      db_path  —— Wiki 索引库（pages 表：正名/出边/sources），默认 kb_wiki/index.db；
      search_db —— 文件级检索库（chunks_fts/files 等），默认 kb_config.DB_PATH。
    """
    db = db_path or WIKI_INDEX_DB
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        page_rows = {
            row["canonical"]: row
            for row in conn.execute(
                "SELECT canonical, page_path, page_type, definition, sources FROM pages"
            )
        }
    finally:
        conn.close()

    # 反向索引：笔记路径/文件名 -> 引用它的页面正名（sources 用反斜杠，先归一）
    note_to_pages: dict = {}
    basename_to_pages: dict = {}
    for canonical, row in page_rows.items():
        for src in _decode_sources(row["sources"]):
            if not isinstance(src, str):
                continue
            rel = _norm_rel(src)
            if not rel:
                continue
            for key, bucket in ((rel, note_to_pages), (Path(rel).name, basename_to_pages)):
                bucket.setdefault(key, [])
                if canonical not in bucket[key]:
                    bucket[key].append(canonical)

    out, seen = [], set()

    def _add(canonical: str, via: str) -> None:
        row = page_rows.get(canonical)
        if row is None or canonical in seen:
            return
        seen.add(canonical)
        out.append({
            "canonical": canonical,
            "page_path": row["page_path"] or canonical,
            "page_type": row["page_type"] or "",
            "definition": row["definition"] or "",
            "via": via,
        })

    searcher = WikiSearch(search_db) if search_db is not None else WikiSearch()
    for hit in searcher.retrieve(query, limit=max(limit * 3, 12)):
        if len(out) >= limit:
            break
        rel = _norm_rel(hit.get("rel_path") or "")
        if rel.startswith("_wiki/概念/") or rel.startswith("_wiki/实体/"):
            _add(Path(rel).stem, "直接命中")
            continue
        # 原始笔记或其分卷知识页：剥掉 ·NN 后缀回到笔记，再反查引用它的页面
        # （一篇高频笔记可能被几十个页面引用，逐页 _add 前先检查上限，避免单条命中炸破 limit）
        basename = _stem_without_volume(rel) + ".md"
        for canonical in basename_to_pages.get(basename, []):
            if len(out) >= limit:
                break
            _add(canonical, "笔记反向")
        for canonical in note_to_pages.get(rel, []):
            if len(out) >= limit:
                break
            _add(canonical, "笔记反向")
    return out
