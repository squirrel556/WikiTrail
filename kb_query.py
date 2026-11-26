# -*- coding: utf-8 -*-
# ============== 模块名称：kb_query（检索与 Wiki 关联查询）==============
# 模块名由来：kb = knowledge base（知识库），query = 查询。本模块是检索系统的核心查询层：
#   1. 解析用户问题：提取关键词、识别可能的实体名（仅作辅助线索）、判断问题类型；
#   2. 全文检索：SQLite FTS5 分词召回 + 原文精确子串匹配；
#   3. 标题 / 文件名 / 别名检索；
#   4. Wiki 关联检索：出链 / 入链 /「经空节点扩展」——空概念页、空实体页不作证据，
#      但作为图谱节点（枢纽）：通过它索引到其他链向它的知识页，再回到那些页面的正文取证据；
#   5. 过滤：按目录前缀、笔记类型、标签。
# 所有结果保留原始文件路径、标题、标题路径、原文行号与片段，支持回链核验。

import re
import sqlite3
from pathlib import Path

from kb_config import DB_PATH, is_evidence_page
from kb_parser import clean_display_text

# ============== 查询解析参数 ==============

# STOPWORDS：查询停用词（stopword = 无检索意义的虚词/疑问词）。
# 从问题中分词后把这些词剔除，避免「什么是」「如何」等噪声词元主导召回。
STOPWORDS = {
    "的", "了", "是", "什么", "哪些", "如何", "怎么", "怎样", "为什么", "吗", "呢",
    "和", "与", "在", "有", "请", "帮我", "一下", "这个", "那个", "是否", "介绍",
    "说说", "告诉", "我想", "知道", "请问", "或者", "还是", "可以", "应该", "需要",
    "关于", "对于", "以及", "及其", "其中", "相关", "没有", "能不能", "会不会",
}

# 问题类型识别关键词（按优先级判定，命中即返回）：
#   simple    —— 简单问题（定义、术语解释、某篇笔记是否提到某对象）；
#   multi_hop —— 多跳问题（沿「主题—笔记—工具/项目」双链找关联证据）；
#   semantic  —— 语义复杂问题（需要拆成子问题、多路检索后综合）。
QUESTION_TYPE_RULES = [
    ("simple", ("是什么", "什么是", "定义", "含义", "意思", "提到", "有没有", "是否")),
    ("multi_hop", ("关系", "关联", "之间", "联系", "相比", "对比", "区别", "共同", "路径",
                   "哪些", "包括", "涉及", "涵盖", "清单")),
    ("semantic", ("为什么", "如何", "怎么", "怎样", "原理", "原因", "作用", "影响", "建议")),
]

# MATCH_TYPE_PRIORITY：命中类型排序优先级（数字越小越靠前）。
# 标题/文件名/别名命中是「页面主题直接相关」，排在全文命中之前；
# 全文精确（原文子串）比全文分词（同义切分）更可信。
MATCH_TYPE_PRIORITY = {
    "标题": 0,
    "文件名": 1,
    "别名": 2,
    "全文精确": 3,
    "全文分词": 4,
}


def _escape_like(term: str) -> str:
    """转义 SQL LIKE 模式中的特殊字符（% _ \\），防止查询词被当作通配符。"""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class KBSearch:
    """知识库检索器：问题解析、全文检索、标题检索、Wiki 关联检索。

    名称由来：KB = knowledge base，Search = 检索。
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row  # 查询结果按列名访问（row['title'] 等），便于阅读

    def close(self):
        """关闭数据库连接。"""
        self.conn.close()

    # ============== 问题解析 ==============

    def parse_query(self, query: str) -> dict:
        """解析用户问题：提取关键词、实体线索、问题类型。

        参数 query：用户输入的问题/查询词。
        返回：{raw, keywords, exact_terms, entity_hints, question_type}
          keywords     —— jieba 分词后去停用词的关键词列表（全文分词检索用）；
          exact_terms  —— 精确子串检索词（原始问题整体 + 关键词，原文 LIKE 匹配用）；
          entity_hints —— 命中知识库中概念/实体节点名的词（仅作辅助线索，不是检索必经入口）；
          question_type—— simple / multi_hop / semantic。
        """
        raw = query.strip()
        return self._parse_query_impl(raw)

    def _parse_query_impl(self, raw: str) -> dict:
        """parse_query 的实现主体（拆分便于阅读）。

        关键词：jieba 分词 -> 去空白/停用词 -> 保留长度 >= 2 的词或含英数的词。
        """
        import jieba

        tokens = []
        for t in jieba.cut(raw):
            t = t.strip()
            if not t or t in STOPWORDS:
                continue
            # 保留规则：长度 >= 2 的词，或包含英文字母/数字的短词（如 MCP、4j）
            if len(t) >= 2 or re.search(r"[A-Za-z0-9]", t):
                if t not in tokens:
                    tokens.append(t)

        # 精确检索词：原始问题（长度 >= 2 时）+ 关键词，用于原文子串匹配（术语、缩写的精确查找）
        exact_terms = []
        if len(raw) >= 2:
            exact_terms.append(raw)
        for t in tokens:
            if t not in exact_terms:
                exact_terms.append(t)

        # 实体线索：查询词命中知识库空概念/实体节点名（文件名主干，清洗表情符号后比较）。
        # 仅作辅助线索：全文检索与向量检索并行，实体识别不是必经入口。
        entity_hints = []
        for row in self.conn.execute(
            "SELECT rel_path, title, note_type FROM files WHERE is_empty = 1 AND note_type IN ('概念','实体')"
        ):
            stem = clean_display_text(Path(row["rel_path"]).stem)
            if stem and (stem in raw or raw == stem or any(stem == t or stem in t for t in tokens)):
                entity_hints.append({
                    "rel_path": row["rel_path"],
                    "title": row["title"],
                    "note_type": row["note_type"],
                })

        # 问题类型判定
        question_type = "simple"
        for qtype, hints in QUESTION_TYPE_RULES:
            if any(h in raw for h in hints):
                question_type = qtype
                break

        return {
            "raw": raw,
            "keywords": tokens,
            "exact_terms": exact_terms,
            "entity_hints": entity_hints,
            "question_type": question_type,
        }

    # ============== 全文检索 ==============

    def search(self, query: str, note_type: str = None, tag: str = None,
               dir_prefix: str = None, limit: int = 10, hops: int = 1,
               expand_links: bool = True) -> dict:
        """执行检索：全文 + 标题/文件名/别名 + Wiki 关联扩展，返回分类结果。

        参数：
          query      —— 用户问题/查询词；
          note_type  —— 笔记类型过滤（知识页/概念/实体/目录/原始笔记）；
          tag        —— 标签过滤（命中 frontmatter/内联标签）；
          dir_prefix —— 目录前缀过滤（相对路径，如 WiKi/知识页）；
          limit      —— 每类结果的最大条数；
          hops       —— 双链扩展跳数（默认 1 跳；多跳问题由问答层调大，实现动态加深）。
        返回：{query, direct_hits, node_hits, link_expansions}
          direct_hits    —— 直接命中（含证据页与非证据页标注）；
          node_hits      —— 命中的空概念/实体节点（线索，不作证据）+ 经节点扩展的知识页；
          link_expansions—— 从直接命中页经双链（一跳或多跳）扩展出的相关页。
        """
        q = self.parse_query(query)
        filters_sql, filter_params = self._build_filters(note_type, tag, dir_prefix)

        direct_hits = self._search_direct(q, filters_sql, filter_params, limit)
        node_hits = self._search_nodes(q, filters_sql, filter_params, limit) if expand_links else []
        link_expansions = self._expand_by_links(q, filters_sql, filter_params,
                                                direct_hits, node_hits, limit, hops) if expand_links else []

        return {
            "query": q,
            "direct_hits": direct_hits,
            "node_hits": node_hits,
            "link_expansions": link_expansions,
        }

    def _build_filters(self, note_type, tag, dir_prefix) -> tuple:
        """把过滤参数拼成 SQL 条件（作用于 files 表 f）。

        返回：(where_sql 片段, 参数列表)。where_sql 以 ' AND ' 开头或为空串。
        """
        conds = []
        params = []
        if note_type:
            conds.append("AND f.note_type = ?")
            params.append(note_type)
        if dir_prefix:
            # 目录前缀匹配：rel_path 以 dir_prefix 开头（统一 / 分隔符）
            conds.append("AND f.rel_path LIKE ?")
            params.append(_escape_like(dir_prefix.replace("\\", "/").rstrip("/")) + "/%")
        if tag:
            # 标签过滤：tags_json 中包含该标签（JSON 数组文本包含匹配，规模小可接受）
            conds.append("AND f.tags_json LIKE ?")
            params.append('%"' + _escape_like(tag) + '"%')
        return (" ".join(conds), params)

    def _chunk_select_sql(self, filters_sql: str, extra_sql: str = "") -> str:
        """片段查询的公共 SELECT：片段 + 文件元信息联合查询（过滤条件作用于 f）。

        参数 filters_sql：文件级过滤条件（AND 开头）；extra_sql：附加的片段级条件（AND 开头），
        两者都拼进子查询的 WHERE，保证外层可以直接把本函数结果当子查询使用。
        """
        return f"""
            SELECT c.id AS chunk_id, c.file_id, c.seq, c.heading_path,
                   c.start_line, c.end_line, c.text,
                   f.rel_path, f.abs_path, f.title, f.note_type, f.is_evidence
            FROM chunks c
            JOIN files f ON f.id = c.file_id
            WHERE 1 = 1 {filters_sql} {extra_sql}
        """

    def _make_hit(self, row, match_type: str, snippet_terms: list, expand_via=None, rank=None) -> dict:
        """把一行片段查询结果组装成命中结果字典（含原文片段与行号，供回链核验）。"""
        return {
            "file_id": row["file_id"],
            "rel_path": row["rel_path"],
            "abs_path": row["abs_path"],
            "title": row["title"],
            "note_type": row["note_type"],
            "is_evidence": bool(row["is_evidence"]),
            "heading_path": row["heading_path"],
            "seq": row["seq"],
            "start_line": row["start_line"],
            "end_line": row["end_line"],
            "match_type": match_type,
            "expand_via": expand_via,
            "rank": rank,
            # text：片段完整原文。阶段 4 问答层需要从完整原文抽取证据句子（_snippet 只有摘要行）
            "text": row["text"],
            "snippet": self._snippet(row["text"], row["start_line"], snippet_terms),
        }

    @staticmethod
    def _snippet(text: str, start_line: int, terms: list) -> list:
        """从片段原文中截取证据片段：优先取命中关键词的行及其前后各一行（最多 3 行）。

        返回：[(原文行号, 行文本), ...]。行号是原文件的真实行号（片段起始行 + 行内偏移）。
        """
        lines = text.splitlines()
        hit_idx = 0
        lowered = [t.lower() for t in terms if t]
        for i, line in enumerate(lines):
            low = line.lower()
            if any(t in low for t in lowered):
                hit_idx = i
                break
        lo = max(0, hit_idx - 1)
        hi = min(len(lines), hit_idx + 2)
        return [(start_line + i, lines[i].rstrip()) for i in range(lo, hi)]

    def _search_direct(self, q: dict, filters_sql: str, filter_params: list, limit: int) -> list:
        """直接命中检索：全文（分词 + 精确子串）+ 标题 + 文件名 + 别名，融合去重后排序。"""
        cur = self.conn.cursor()
        hits = {}   # 去重键：(file_id, start_line)，保留命中类型优先级更高的一条
        terms = q["exact_terms"] + q["keywords"]

        # --- 全文检索 1：FTS5 分词召回（OR 召回，bm25 排序）---
        if q["keywords"]:
            fts_query = " OR ".join('"' + t.replace('"', '""') + '"' for t in q["keywords"])
            rows = cur.execute(
                f"""
                SELECT sub.*, bm25(chunks_fts) AS rank
                FROM chunks_fts
                JOIN ({self._chunk_select_sql(filters_sql)}) sub
                  ON sub.chunk_id = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY rank LIMIT ?
                """,
                filter_params + [fts_query, limit * 3],
            ).fetchall()
            for row in rows:
                key = (row["file_id"], row["start_line"])
                hits[key] = self._make_hit(row, "全文分词", terms, rank=row["rank"])

        # --- 全文检索 2：精确子串（术语、缩写、原文短语的直接查找）---
        for term in q["exact_terms"]:
            if len(term) < 2:
                continue
            rows = cur.execute(
                self._chunk_select_sql(filters_sql, "AND c.text LIKE ? ESCAPE '\\'") + " LIMIT ?",
                filter_params + ["%" + _escape_like(term) + "%", limit * 2],
            ).fetchall()
            for row in rows:
                key = (row["file_id"], row["start_line"])
                if key not in hits or hits[key]["match_type"] == "全文分词":
                    hits[key] = self._make_hit(row, "全文精确", terms)

        # --- 标题 / 文件名检索：命中页面的第一片段作为代表（页面级命中）---
        for term in q["exact_terms"]:
            if len(term) < 2:
                continue
            like = "%" + _escape_like(term) + "%"
            rows = cur.execute(
                self._chunk_select_sql(
                    filters_sql,
                    "AND (f.title LIKE ? ESCAPE '\\' OR f.rel_path LIKE ? ESCAPE '\\') AND c.seq = 0",
                ) + " LIMIT ?",
                filter_params + [like, like, limit],
            ).fetchall()
            for row in rows:
                key = (row["file_id"], row["start_line"])
                match_type = "标题" if term.lower() in row["title"].lower() else "文件名"
                if key not in hits or MATCH_TYPE_PRIORITY[match_type] < MATCH_TYPE_PRIORITY[hits[key]["match_type"]]:
                    hits[key] = self._make_hit(row, match_type, terms)

        # --- 别名检索：目录页等用 [[文件名|别名]] 写法，别名是标题的另一种叫法 ---
        for term in q["exact_terms"]:
            if len(term) < 2:
                continue
            rows = cur.execute(
                self._chunk_select_sql(
                    filters_sql,
                    """AND c.file_id IN (
                          SELECT l.resolved_file_id FROM links l
                          WHERE l.alias LIKE ? ESCAPE '\\' AND l.resolved_file_id IS NOT NULL
                      ) AND c.seq = 0""",
                ) + " LIMIT ?",
                filter_params + ["%" + _escape_like(term) + "%", limit],
            ).fetchall()
            for row in rows:
                key = (row["file_id"], row["start_line"])
                if key not in hits or MATCH_TYPE_PRIORITY["别名"] < MATCH_TYPE_PRIORITY[hits[key]["match_type"]]:
                    hits[key] = self._make_hit(row, "别名", terms)

        # 排序：命中类型优先级（标题/文件名/别名 > 全文精确 > 全文分词），同类按 bm25（rank 越小越相关）
        result = sorted(
            hits.values(),
            key=lambda h: (MATCH_TYPE_PRIORITY.get(h["match_type"], 9), h["rank"] or 0),
        )
        return result[:limit]

    def _search_nodes(self, q: dict, filters_sql: str, filter_params: list, limit: int) -> list:
        """空节点命中：查询词命中空概念/实体节点名时，返回节点及其经节点扩展的知识页。

        空节点本身无正文，不作证据（标注「线索，不作证据」）；
        通过该节点的入链（其他链向它的页面）索引到有正文的知识页取证据。
        """
        cur = self.conn.cursor()
        node_hits = []
        seen = set()

        # 候选节点名：查询词本身 + 关键词 + 实体线索的节点名（实体线索仅作辅助查询词）
        candidates = list(q["exact_terms"])
        for hint in q["entity_hints"]:
            stem = clean_display_text(Path(hint["rel_path"]).stem)
            if stem and stem not in candidates:
                candidates.append(stem)

        for term in candidates:
            if len(term) < 2:
                continue
            like = "%" + _escape_like(term) + "%"
            rows = cur.execute(
                f"""
                SELECT f.id AS file_id, f.rel_path, f.title, f.note_type, f.is_empty
                FROM files f
                WHERE f.is_empty = 1 AND f.note_type IN ('概念','实体')
                  AND (f.rel_path LIKE ? ESCAPE '\\' OR f.title LIKE ? ESCAPE '\\')
                  {filters_sql}
                LIMIT ?
                """,
                [like, like] + filter_params + [limit],
            ).fetchall()
            for row in rows:
                if row["rel_path"] in seen:
                    continue
                seen.add(row["rel_path"])
                # 经该空节点扩展：找出链向它的有正文（证据）页面。
                # 标注用节点名（文件名主干，去掉表情符号），而不是查询词，方便核对关联路径
                via = clean_display_text(Path(row["rel_path"]).stem)
                expand_hits = self._backlink_hits(row["file_id"], filters_sql, filter_params, via, limit)
                node_hits.append({
                    "file_id": row["file_id"],
                    "rel_path": row["rel_path"],
                    "title": row["title"],
                    "note_type": row["note_type"],
                    "is_evidence": False,   # 空节点一律不作证据
                    "expand_hits": expand_hits,
                })
        return node_hits[:limit]

    def _backlink_hits(self, node_file_id: int, filters_sql: str, filter_params: list,
                       via_name: str, limit: int) -> list:
        """入链扩展：找出链向指定节点（空概念/实体页）的证据页，取其提及该节点的片段。

        这是「通过实体空篇节点索引到另一个 wiki 页」的实现：
        空节点是图谱枢纽，多篇知识页经 [[双链]] 挂到它上面，
        检索命中节点后沿入链找到这些知识页，再从它们的正文取证据。
        """
        cur = self.conn.cursor()
        rows = cur.execute(
            f"""
            SELECT sub.*, l.line_no AS link_line
            FROM links l
            JOIN ({self._chunk_select_sql(filters_sql)}) sub
              ON sub.file_id = l.file_id
                 AND sub.start_line <= l.line_no AND sub.end_line >= l.line_no
            WHERE l.resolved_file_id = ? AND sub.is_evidence = 1
            LIMIT ?
            """,
            filter_params + [node_file_id, limit],
        ).fetchall()
        hits = []
        for row in rows:
            hits.append(self._make_hit(row, "双链扩展", [via_name], expand_via=via_name))
        return hits

    def _expand_by_links(self, q: dict, filters_sql: str, filter_params: list,
                         direct_hits: list, node_hits: list, limit: int, hops: int = 1) -> list:
        """双链一跳扩展：对直接命中的证据页，沿其双链挂到的空节点扩展出其他相关知识页。

        默认最多一跳（页面 -> 空节点 -> 其他页面）；hops > 1 时（多跳问题）在一轮扩展之后，
        把上一轮扩展出的页面作为新前沿再走一轮「页面 -> 空节点 -> 其他页面」，实现动态加深。
        参数 hops：扩展跳数（1 = 默认一跳；2 = 多跳问题加深）。
        """
        cur = self.conn.cursor()
        expansions = {}
        done_nodes = set()

        # 直接命中页的出链 -> 空节点 -> 其他链向该节点的证据页
        for hit in direct_hits[:5]:  # 限制扩展规模：只从前 5 个直接命中页扩展
            rows = cur.execute(
                """
                SELECT l.resolved_file_id AS node_id, f.rel_path AS node_rel
                FROM links l
                JOIN files f ON f.id = l.resolved_file_id
                WHERE l.file_id = ? AND l.status = 'resolved'
                  AND f.is_empty = 1 AND f.note_type IN ('概念','实体')
                """,
                (hit["file_id"],),
            ).fetchall()
            for node in rows:
                if node["node_id"] in done_nodes:
                    continue
                done_nodes.add(node["node_id"])
                via = Path(node["node_rel"]).stem
                for exp in self._backlink_hits(node["node_id"], filters_sql, filter_params, via, limit):
                    # 不与直接命中重复
                    key = (exp["file_id"], exp["start_line"])
                    if exp["file_id"] != hit["file_id"] and key not in expansions:
                        exp["expand_from"] = hit["title"]
                        expansions[key] = exp

        # 空节点命中中已被 _search_nodes 展开的节点不重复处理
        for nh in node_hits:
            done_nodes.add(nh["file_id"])
        for nh in node_hits:
            for exp in nh["expand_hits"]:
                key = (exp["file_id"], exp["start_line"])
                if key not in expansions:
                    exp["expand_from"] = nh["title"]
                    expansions[key] = exp

        # --- 多跳加深（hops > 1）：把上一轮扩展出的页面作为新前沿，再走一轮
        #     「页面 -> 空节点 -> 其他页面」。只有多跳问题会走到这里（hops 由问答层按问题类型传入）。
        frontier = list(expansions.values())
        for _ in range(hops - 1):
            next_frontier = []   # 本轮新扩展出的页面，作为下一轮的前沿
            for hit in frontier[:5]:
                # 与一轮扩展相同的逻辑：找该页面出链指向的空节点，再沿节点入链找其他证据页
                rows = cur.execute(
                    """
                    SELECT l.resolved_file_id AS node_id, f.rel_path AS node_rel
                    FROM links l
                    JOIN files f ON f.id = l.resolved_file_id
                    WHERE l.file_id = ? AND l.status = 'resolved'
                      AND f.is_empty = 1 AND f.note_type IN ('概念','实体')
                    """,
                    (hit["file_id"],),
                ).fetchall()
                for node in rows:
                    if node["node_id"] in done_nodes:
                        continue
                    done_nodes.add(node["node_id"])
                    via = Path(node["node_rel"]).stem
                    for exp in self._backlink_hits(node["node_id"], filters_sql, filter_params, via, limit):
                        key = (exp["file_id"], exp["start_line"])
                        if exp["file_id"] != hit["file_id"] and key not in expansions:
                            exp["expand_from"] = hit["title"]
                            expansions[key] = exp
                            next_frontier.append(exp)
            frontier = next_frontier
            if not frontier:
                break   # 没有新页面可继续扩展，提前结束（图谱扩展自然终止）

        return sorted(
            expansions.values(),
            key=lambda h: (MATCH_TYPE_PRIORITY.get(h["match_type"], 9), h["rank"] or 0),
        )[:limit]

    # ============== Wiki 关联检索 ==============

    def related_pages(self, file_id: int) -> dict:
        """给定一篇笔记，返回它的 Wiki 关联信息（图结构，不做树形约束）。

        返回：{out_links, in_links, co_pages}
          out_links —— 本页链向的目标（概念/实体/页面），标注目标是否为空节点；
          in_links  —— 链向本页的来源页面；
          co_pages  —— 经同一个空节点关联的其他知识页（本页与它们共同挂在同一节点上）。
        """
        cur = self.conn.cursor()

        # 出链：本页双链的解析目标
        out_links = []
        for row in cur.execute(
            """
            SELECT l.raw_target, l.anchor, l.alias, l.line_no, l.status,
                   f.rel_path AS target_rel, f.title AS target_title,
                   f.note_type AS target_type, f.is_empty AS target_is_empty
            FROM links l
            LEFT JOIN files f ON f.id = l.resolved_file_id
            WHERE l.file_id = ?
            ORDER BY l.line_no
            """,
            (file_id,),
        ):
            out_links.append({
                "raw_target": row["raw_target"],
                "anchor": row["anchor"],
                "alias": row["alias"],
                "line_no": row["line_no"],
                "status": row["status"],
                "target_rel": row["target_rel"],
                "target_title": row["target_title"],
                "target_type": row["target_type"],
                "target_is_empty": bool(row["target_is_empty"]) if row["target_rel"] else None,
            })

        # 入链：其他页面链向本页
        in_links = []
        for row in cur.execute(
            """
            SELECT f.rel_path, f.title, f.note_type, f.is_empty, l.line_no
            FROM links l
            JOIN files f ON f.id = l.file_id
            WHERE l.resolved_file_id = ?
            ORDER BY f.rel_path
            """,
            (file_id,),
        ):
            in_links.append({
                "rel_path": row["rel_path"],
                "title": row["title"],
                "note_type": row["note_type"],
                "is_evidence": is_evidence_page(row["note_type"], bool(row["is_empty"])),
                "line_no": row["line_no"],
            })

        # 共现页：本页挂到的空节点，其他也挂到同一节点的页面
        co_pages = []
        seen = set()
        for row in cur.execute(
            """
            SELECT n.id AS node_id, n.rel_path AS node_rel, n.note_type AS node_type,
                   f.rel_path, f.title, f.note_type, f.is_empty
            FROM links l
            JOIN files n ON n.id = l.resolved_file_id
            JOIN links l2 ON l2.resolved_file_id = n.id AND l2.file_id != l.file_id
            JOIN files f ON f.id = l2.file_id
            WHERE l.file_id = ? AND n.is_empty = 1 AND n.note_type IN ('概念','实体')
            """,
            (file_id,),
        ):
            key = (row["node_rel"], row["rel_path"])
            if key in seen:
                continue
            seen.add(key)
            co_pages.append({
                "via_node": row["node_rel"],
                "via_node_type": row["node_type"],
                "rel_path": row["rel_path"],
                "title": row["title"],
                "note_type": row["note_type"],
                "is_evidence": is_evidence_page(row["note_type"], bool(row["is_empty"])),
            })

        return {"out_links": out_links, "in_links": in_links, "co_pages": co_pages}
