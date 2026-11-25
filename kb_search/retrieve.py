# -*- coding: utf-8 -*-
# ============== 模块名称：kb_search.retrieve（直接命中召回）==============
# RAG 线的唯一保证：**只做直接检索**。四路召回全部是「问题词与笔记文本/名字的直接匹配」：
#   1. 全文分词：FTS5 分词索引（bm25 排序）；
#   2. 全文精确：原文子串（术语、缩写、原句片段）；
#   3. 标题 / 文件名：页面级命中，取该页第一片段作代表；
#   4. 别名：笔记用 [[文件名|别名]] 写法时，别名是同义叫法。
# 这里没有「沿双链跳、经空节点找入链、按目录页选页」——那些是 Wiki 循环负责的导航，
# 需要图结构就去找 Wiki 线（kb_wiki / kb_graph），不要往这里加。

import re
from pathlib import Path

import kb_tables
from kb_parser import clean_display_text  # noqa: F401  （保留给调用方做显示清洗）
from kb_search.query import MATCH_TYPE_PRIORITY, ParsedQuery


def _escape_like(term: str) -> str:
    """转义 SQL LIKE 模式中的特殊字符（% _ \\），防止查询词被当作通配符。"""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# TITLE_TERM_MAX_DF_RATIO：标题/文件名/别名匹配的文档频率上限（占全库页面数的比例）。
# 一个词出现在超过 3% 的页面标题里，它描述的是「整库」而不是「某一篇」（企业库实测：
# 「项目」106/332、「文档」25/332），拿它去匹配标题只会把无关页顶到最前面，
# 真正被问到的正文页反而挤不进来（定义类问题命中率被压到 40% 的原因）。
# 阈值校准（企业库 332 页实测）：清单/统计类问题要的词本身就会命中十几篇
# （技术架构设计 15、技术方案 12、项目人员清单 12、需求规格说明书 11），这些必须保留；
# 而「项目」106 这类描述整库的词要挡掉。
# 定 20%（332 页 -> 66 篇）不是拍脑袋：37 条用例上扫过 0.03/0.05/0.08/0.10/0.15/0.20/关闭，
# 只有 0.20 同时不伤对照类（87.5% 保持）又让定义类从 50% 升到 60%，hit@10 78.4% 为最高；
# 更严的 0.05 会把「文档」「技术方案」这类中等泛词一起挡掉，对照类掉到 50%、hit@10 只剩 70.3%。
TITLE_TERM_MAX_DF_RATIO = 0.20
TITLE_TERM_MIN_DF_LIMIT = 2
# EXACT_TERM_MAX_DF_RATIO：原文子串匹配的同理上限——一个词出现在 20% 以上的片段里，
# 用 LIKE 扫它只是把召回额度浪费在人人都有的一般性文字上。
EXACT_TERM_MAX_DF_RATIO = 0.20
# EXACT_TERM_MAX_LEN：整句塞进 LIKE 既扫全表又几乎匹配不到，超过这个长度只用于分词召回。
EXACT_TERM_MAX_LEN = 40


# CORE_TERM_MIN_DF：关键词的「语料支撑度」门槛。问题里常混着提问结构词（一共 / 多少 / 前几 /
# 给出 / 汇总），它们在语料里只出现 0~1 次，FTS 的 OR 却会把含有它们的片段当成稀有命中顶上来，
# 覆盖率分母也被这些词撑大。只保留在语料里真的出现过的词（>= 2 个片段），锚点词与含字母数字
# 的专有名词（docker / MCP / 4j）例外保留。
CORE_TERM_MIN_DF = 2


def core_terms(conn, parsed):
    """按语料支撑度过滤关键词，返回新的 ParsedQuery（语言层解析不动，这里只做语料层筛选）。

    参数 conn：已打开的索引连接；parsed：kb_search.query.parse 的结果。
    返回：keywords/exact_terms 只留「在语料里真的出现过」的词；若全部被筛掉则原样返回（避免空检索）。
    """
    from dataclasses import replace as _replace

    try:
        cur = conn.cursor()
    except Exception:  # noqa: BLE001 —— 连不上库/桩连接：这只是优化，检索照常走原关键词
        return parsed
    cache = {}
    anchors = set(getattr(parsed, "anchors", ()) or ())
    kept = []
    for kw in parsed.keywords:
        try:
            dense = _term_density(cur, kw, cache)[1]
        except Exception:  # noqa: BLE001 —— 索引还没建好/表缺失：同样退回原关键词
            return parsed
        if kw in anchors or re.search(r"[A-Za-z0-9]", kw) or dense >= CORE_TERM_MIN_DF:
            kept.append(kw)
    if not kept:
        return parsed
    kept_set = set(kept)
    exact = tuple(t for t in parsed.exact_terms if t in kept_set or t == parsed.raw)
    return _replace(parsed, keywords=tuple(kept), exact_terms=exact)


def _term_density(cur, term: str, cache: dict) -> tuple:
    """返回该词的 (标题页数, 片段数)，带一次调用内的缓存（df = document frequency）。"""
    if term in cache:
        return cache[term]
    like = "%" + _escape_like(term) + "%"
    title_df = cur.execute(
        "SELECT COUNT(*) FROM files WHERE title LIKE ? ESCAPE '\\' "
        "OR rel_path LIKE ? ESCAPE '\\'", (like, like)).fetchone()[0]
    chunk_df = cur.execute(
        "SELECT COUNT(*) FROM chunks WHERE text LIKE ? ESCAPE '\\'", (like,)).fetchone()[0]
    cache[term] = (title_df, chunk_df)
    return cache[term]


def _filters(note_type=None, tag=None, dir_prefix=None) -> tuple:
    """把过滤参数拼成 SQL 条件（作用于 files 表 f）。返回 (where_sql, params)。"""
    conds = []
    params = []
    if note_type:
        conds.append("AND f.note_type = ?")
        params.append(note_type)
    if dir_prefix:
        conds.append("AND f.rel_path LIKE ?")
        params.append(_escape_like(dir_prefix.replace("\\", "/").rstrip("/")) + "/%")
    if tag:
        conds.append("AND f.tags_json LIKE ?")
        params.append('%"' + _escape_like(tag) + '"%')
    return (" ".join(conds), params)


def _chunk_select_sql(filters_sql: str, extra_sql: str = "") -> str:
    """片段查询的公共 SELECT：片段 + 文件元信息联表（过滤条件作用于 f）。"""
    return f"""
        SELECT c.id AS chunk_id, c.file_id, c.seq, c.heading_path,
               c.start_line, c.end_line, c.text,
               f.rel_path, f.abs_path, f.title, f.note_type, f.is_evidence
        FROM chunks c
        JOIN files f ON f.id = c.file_id
        WHERE 1 = 1 {filters_sql} {extra_sql}
    """


def _snippet(text: str, start_line: int, terms) -> list:
    """截取命中的行及其前后各一行（最多 3 行），行号是原文件真实行号。"""
    lines = text.splitlines()
    lowered = [t.lower() for t in terms if t]
    hit_idx = 0
    for i, line in enumerate(lines):
        low = line.lower()
        if any(t in low for t in lowered):
            hit_idx = i
            break
    lo = max(0, hit_idx - 1)
    hi = min(len(lines), hit_idx + 2)
    return [(start_line + i, lines[i].rstrip()) for i in range(lo, hi)]


def _make_hit(row, match_type: str, terms, rank=None) -> dict:
    """把一行片段查询结果组装成命中字典（字段名与历史 API 保持一致，便于前端复用）。"""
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
        "expand_via": None,
        "rank": rank,
        "text": row["text"],
        "snippet": _snippet(kb_tables.strip_tags(row["text"]), row["start_line"], terms),
    }


def direct_hits(conn, parsed: ParsedQuery, limit: int = 10, note_type: str = None,
                tag: str = None, dir_prefix: str = None) -> list:
    """执行直接命中召回（四路），按命中类型 + bm25 排序后截断到 limit。

    参数 conn：已打开的 SQLite 连接（row_factory 需为 sqlite3.Row）；
    参数 parsed：kb_search.query.parse 的解析结果；其余为可选过滤条件。
    返回：命中字典列表（含原文片段、真实行号、命中类型、是否证据页）。
    """
    cur = conn.cursor()
    filters_sql, filter_params = _filters(note_type, tag, dir_prefix)
    terms = list(parsed.exact_terms) + list(parsed.keywords)
    hits = {}
    # 文档频率门槛（见文件头常量）：只让「能指向具体页面」的词去匹配标题/原文，
    # 泛词交给 FTS5 的 bm25 自己按 IDF 降权，不在 LIKE 通道里抢额度。
    total_files = cur.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    total_chunks = cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    title_df_limit = max(TITLE_TERM_MIN_DF_LIMIT, int(total_files * TITLE_TERM_MAX_DF_RATIO))
    exact_df_limit = int(total_chunks * EXACT_TERM_MAX_DF_RATIO)
    density = {}

    # --- 全文分词：FTS5 OR 召回，bm25 排序 ---
    if parsed.keywords:
        fts_query = " OR ".join('"' + t.replace('"', '""') + '"' for t in parsed.keywords)
        rows = cur.execute(
            f"""
            SELECT sub.*, bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN ({_chunk_select_sql(filters_sql)}) sub
              ON sub.chunk_id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY rank LIMIT ?
            """,
            filter_params + [fts_query, limit * 3],
        ).fetchall()
        for row in rows:
            hits[(row["file_id"], row["start_line"])] = _make_hit(row, "全文分词", terms, rank=row["rank"])

    # --- 全文精确：原文子串匹配 ---
    for term in parsed.exact_terms:
        if len(term) < 2 or len(term) > EXACT_TERM_MAX_LEN:
            continue
        if _term_density(cur, term, density)[1] > exact_df_limit:
            continue  # 泛词：交给 FTS5 的 bm25，不在这里扫全表
        rows = cur.execute(
            _chunk_select_sql(filters_sql, "AND c.text LIKE ? ESCAPE '\\'") + " LIMIT ?",
            filter_params + ["%" + _escape_like(term) + "%", limit * 2],
        ).fetchall()
        for row in rows:
            key = (row["file_id"], row["start_line"])
            if key not in hits or hits[key]["match_type"] == "全文分词":
                hits[key] = _make_hit(row, "全文精确", terms)

    # --- 标题 / 文件名：页面级命中，取第一片段作代表 ---
    for term in parsed.exact_terms:
        if len(term) < 2 or len(term) > EXACT_TERM_MAX_LEN:
            continue
        title_df = _term_density(cur, term, density)[0]
        if title_df == 0 or title_df > title_df_limit:
            continue  # 标题里没有这个词，或它太泛（几十个页面共有的词不指向任何一页）
        like = "%" + _escape_like(term) + "%"
        rows = cur.execute(
            _chunk_select_sql(
                filters_sql,
                "AND (f.title LIKE ? ESCAPE '\\' OR f.rel_path LIKE ? ESCAPE '\\') AND c.seq = 0",
            ) + " LIMIT ?",
            filter_params + [like, like, limit],
        ).fetchall()
        for row in rows:
            key = (row["file_id"], row["start_line"])
            match_type = "标题" if term.lower() in row["title"].lower() else "文件名"
            if key not in hits or MATCH_TYPE_PRIORITY[match_type] < MATCH_TYPE_PRIORITY[hits[key]["match_type"]]:
                # rank 用该词的标题文档频率：越稀有越可能就是这个页面的主题，排越前
                hit = _make_hit(row, match_type, terms, rank=title_df)
                hit["term"] = term
                hits[key] = hit

    # --- 别名：[[文件名|别名]] 里的别名是同义叫法（只用名字列，不做图遍历）---
    for term in parsed.exact_terms:
        if len(term) < 2 or len(term) > EXACT_TERM_MAX_LEN:
            continue
        alias_df = _term_density(cur, term, density)[0]
        if alias_df == 0 or alias_df > title_df_limit:
            continue
        rows = cur.execute(
            _chunk_select_sql(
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
                hits[key] = _make_hit(row, "别名", terms)

    result = sorted(
        hits.values(),
        key=lambda h: (MATCH_TYPE_PRIORITY.get(h["match_type"], 9), h["rank"] or 0),
    )
    return result[:limit]
