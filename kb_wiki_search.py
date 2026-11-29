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
import numpy as np

from kb_config import DB_PATH
from kb_ingest.index_table import DEFAULT_DB as WIKI_INDEX_DB, lookup
from kb_retrieval import vectors
from kb_retrieval.terms import extract_query_terms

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


# ============== 起始页候选（W13：三路粗筛 A 直搜 / C 原文兜底 / B 综述向量）==============

# 路 A 每个词项最多取几页（W13 任务书：别名精确优先于 LIKE，每词取前 3）。
DIRECT_PER_TERM = 3

# 路 B 的相对门槛：Top1 至少比 Top2 高 15% 才算「模型分得清」。
# W20 批 1 修正语义：分不清时**只保留 Top1**（此前整段丢弃，B06 实测
# Top1 crew 0.631 / Top2 CrewAI 0.567 / Top3 多智能体 0.559 三条都过绝对下限、
# 语义也相关，却被整段误杀）。分不清 1 和 2 就取首名，Top3+ 丢掉。
CLAIM_RATIO = 1.15
CLAIM_TOP_K = 3

# claim 文本的停用词：在 TERM_STOPWORDS（打分那份）基础上补疑问框架词。
# 为什么本地再写一份而不是复用 terms 的表：两份口径会各自演化
# （这里管「哪些词不进语义编码文本」），混用反而说不清谁影响了谁。
CLAIM_STOPWORDS = set(TERM_STOPWORDS) | {
    "吗", "呢", "啊", "么", "说说", "讲讲", "聊聊", "介绍", "解释",
    "定义", "指", "是指", "属于", "关系", "区别", "时候",
    "什么", "一种", "什么样", "怎么", "怎样",
}


class _LazyVectorStore:
    """默认检索库的向量底座代理：首次真正 search 才建 KBVectorStore。

    W13 顺手修复：page_candidates 构造 WikiSearch 时从不传 vector，
    fuse 的语义通道（vec_score / W_VECTOR）一直空转。这里只在**默认 RAG 库**
    分支接入（QDRANT_PATH 与 DB_PATH 配对；测试传临时 search_db 时不接，
    保持纯文本、零 qdrant 接触）。
    为什么是代理而不是构造即建：KBVectorStore.__init__ 会打开 Qdrant 本地目录
    （持文件锁），检索词命中充足时根本不需要语义路——推迟到首次 search 才付这个钱。
    """

    def __init__(self):
        self._store = None

    def search(self, query: str, limit: int = 10, note_type=None) -> list:
        if self._store is None:
            from kb_vector import KBVectorStore

            self._store = KBVectorStore()
        return self._store.search(query, limit=limit, note_type=note_type)


# 进程级单例：同一进程内 Wiki 线只开一个底座实例。
# 已知边界（TICKETS W13）：kb_answer 自建实例不共享时，两条线各开一个
# QdrantClient 指向同一本地目录可能触发目录锁冲突；RAG 线收编同一单例后消除。
_LAZY_VECTOR = _LazyVectorStore()


def _claim_text(query: str) -> str:
    """把问句剥掉疑问框架词，剩实词串——路 B 的编码文本（分词用 jieba，与打分同源）。"""
    kept = [w for w in jieba.lcut(query or "")
            if w.strip() and w not in CLAIM_STOPWORDS and not w.isdigit()]
    return "".join(kept)


def claim_hits(query: str, *, db_path=None, vector_path=None,
               top_k: int = CLAIM_TOP_K, min_score=None,
               ratio: float = CLAIM_RATIO) -> list:
    """路 B：查询句（剥疑问词后）与每页综述向量比对，返回 [(canonical, 余弦)]。

    门槛两层（与 vectors 模块三条硬约束同一精神）：
      绝对下限 min_score（缺省 vectors.MIN_SCORE）：低于它说明八竿子打不着；
      相对门槛 ratio（缺省 1.15）：Top1 不足 Top2 的 1.15 倍说明模型分不清
      前两名——**只保留 Top1**（W20 批 1：此前整段丢弃，零信息；现在取首名
      仍比不补强，且 Top3+ 一律丢，不给模糊候选堆里塞噪声）。
    绝对下限仍是硬门：Top1 都低于 min_score 时返回 []。
    向量文件不存在（没跑过建库/向量化）或损坏时安静缺席返回 []，
    不拖垮另外两路。别名不走向量（短文本歧义大，只走路 A）。
    """
    from kb_vector import embed_texts

    text = _claim_text(query)
    if not text:
        return []
    db = db_path or WIKI_INDEX_DB
    vp = Path(vector_path) if vector_path else Path(db).with_name("entity_vectors.npz")
    # W15：综述重写了但页数没变时，老判断（只看文件在不在）会一直用旧向量。
    # 但这里只"刷新已有文件"，不无中生有：查询路径上顺手编码全库会变成一次
    # 沉重且不可预期的副作用（第一次搜索卡十几秒）。没有向量文件就让路 B 缺席，
    # 建向量由建库/retriever 的显式入口负责。
    if not vp.exists():
        return []
    try:
        vectors.ensure_fresh(db, vp)
    except Exception:  # noqa: BLE001 - 路 B 是补位通道，任何异常都只让它缺席
        pass
    if not vp.exists():
        return []
    import pickle

    try:
        names, matrix = vectors.load(vp)
    except (OSError, KeyError, ValueError, pickle.UnpicklingError):
        # 坏 npz（np.load allow_pickle 路径抛 UnpicklingError）安静缺席
        return []
    if not names or matrix is None or len(matrix) == 0:
        return []

    floor = vectors.MIN_SCORE if min_score is None else float(min_score)
    qv = np.asarray(embed_texts([text])[0], dtype=np.float32)
    sims = (matrix @ qv) / (np.linalg.norm(matrix, axis=1) * (np.linalg.norm(qv) + 1e-9) + 1e-9)
    order = np.argsort(-sims)[: max(top_k, 1)]
    top1 = float(sims[order[0]])
    if top1 < floor:
        return []
    if len(order) >= 2 and top1 < ratio * float(sims[order[1]]):
        # W20 批 1：分不清前两名 → 只取首名（绝对下限上面已过），不再整段丢弃。
        return [(names[order[0]], top1)]
    # floor 逐条生效：Top1 过下限只说明「这路有戏」，低分尾巴（< MIN_SCORE）
    # 仍是八竿子打不着，别让它们借 top1 的光混进起始页候选。
    return [(names[i], float(sims[i])) for i in order if float(sims[i]) >= floor]


def page_direct_hits(query: str, *, db_path=None,
                     limit_per_term: int = DIRECT_PER_TERM) -> list:
    """路 A：关键词直搜页面——正名/别名（alias_index）+ 定义前 120 字，全部直接命中页。

    与路 C 的本质区别：A 查 Wiki 页自己的表（pages / alias_index），
    不再绕「搜原始笔记 → 反查引用它的页面」那条路。
    分词复用 kb_retrieval.terms.extract_query_terms（建库同款口径，不重写）。
    正名与别名匹配由 index_table.lookup 的三层完成（整句精确 / 词块精确 /
    双向包含——canonical 本身就在 alias_index 里，页名场景天然覆盖）；
    定义包含是本函数补的一条 LIKE。
    返回 [{canonical, via}]：via 为 "alias-index"（正名/别名精确或包含）或
    "page-name"（定义前 120 字包含）；同一页取更强的来路，别名精确优先于 LIKE。
    """
    db = db_path or WIKI_INDEX_DB
    terms = extract_query_terms(query)
    if not terms:
        return []

    found: dict = {}

    def _keep(canonical: str, via: str) -> None:
        prev = found.get(canonical)
        if prev is None:
            found[canonical] = {"via": via}
        elif via == "alias-index" and prev["via"] != "alias-index":
            prev["via"] = via

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        for term in terms:
            # ① 正名/别名（别名精确优先）
            try:
                alias_rows = lookup(term, db, limit=limit_per_term)
            except sqlite3.Error:
                # 旧库/最小测试库可能没建 alias_index 表：别名路安静缺席，
                # 定义 LIKE 与另外两路照常（路 C 的兜底价值正在这里）。
                alias_rows = []
            for row in alias_rows:
                _keep(row["canonical"], "alias-index")
            # ② 定义前 120 字包含：词没对上名字时，「按用途描述」也能找到页
            remain = limit_per_term - len(alias_rows)
            if remain <= 0:
                continue
            pat = "%" + _escape_like(term) + "%"
            for row in conn.execute(
                "SELECT canonical FROM pages "
                "WHERE substr(definition, 1, 120) LIKE ? ESCAPE '\\' LIMIT ?",
                (pat, remain),
            ).fetchall():
                _keep(row["canonical"], "page-name")
    finally:
        conn.close()
    return [{"canonical": c, "via": v["via"]} for c, v in found.items()]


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
    """起始页候选（navigator 的默认粗筛）：三路合并，全部命中页面（canonical 级）。

    W13 三路，顺序即优先级（字面最可靠在前，语义噪声大排最后补位）：
      路 A 关键词直搜页 —— 页名/别名（alias_index，别名精确优先）+定义前 120 字，
          直接命中页面本身，不再绕「搜笔记→反查引用它的页面」；
      路 C 原文兜底 —— WikiSearch 文件级检索（FTS/LIKE/标题/双链别名），
          命中 _wiki 页直接取正名，命中原始笔记/分卷知识页时保留既有反查逻辑；
      路 B 综述向量 —— 查询句（剥疑问框架词）vs 每页综述向量（claim_hits），
          Top1 不足 Top2 的 1.15 倍整路丢弃（分不清就不交）。
    同名去重取先到者（先到=优先级更高），via 串接记录全部来路（"a+b"）；
    合计不足 limit 三路互相补位，超出按优先级截断。零模型调用
    （路 B 的本地 embed 不是 LLM）。返回形状对齐 navigator 的 retrieve() 契约：
    [{canonical, page_path, page_type, definition, via}]，definition 供起始页
    选择题的 criteria 使用。

    两个库各司其职（解耦边界，不共享连接）：
      db_path  —— Wiki 索引库（pages/alias_index 表），默认 kb_wiki/index.db；
      search_db —— 文件级检索库（chunks_fts/files 等），默认 kb_config.DB_PATH。
      默认检索库分支顺手把向量底座接进 WikiSearch（W13 前 fuse 的语义通道
      一直空转）；传自定义 search_db 时保持纯文本、零 qdrant 接触（测试友好）。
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

    out: list = []
    via_map: dict = {}

    def _add(canonical: str, via: str) -> None:
        row = page_rows.get(canonical)
        if row is None:
            return
        prev = via_map.get(canonical)
        if prev is None:
            via_map[canonical] = via
            out.append({
                "canonical": canonical,
                "page_path": row["page_path"] or canonical,
                "page_type": row["page_type"] or "",
                "definition": row["definition"] or "",
                "via": via,
            })
        elif via and via not in prev.split("+"):
            # 同页被多路命中：条目不重复出现，via 串接记录全部来路
            via_map[canonical] = prev + "+" + via
            for item in out:
                if item["canonical"] == canonical:
                    item["via"] = via_map[canonical]
                    break

    # ---- 路 A：关键词直搜页（页名/别名/定义前 120 字，字面最可靠）----
    for hit in page_direct_hits(query, db_path=db):
        if len(out) >= limit:
            break
        _add(hit["canonical"], hit["via"])

    # ---- 路 C：原文兜底（FTS/LIKE/标题/双链别名；命中笔记时反查引用它的页面）----
    if len(out) < limit:
        searcher = WikiSearch(search_db) if search_db is not None else WikiSearch(vector=_LAZY_VECTOR)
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

    # ---- 路 B：综述向量补位（换说法的问题；Top1 分不清 Top2 就整段丢弃）----
    if len(out) < limit:
        for canonical, _score in claim_hits(query, db_path=db):
            if len(out) >= limit:
                break
            _add(canonical, "语义")

    return out
