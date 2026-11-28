# -*- coding: utf-8 -*-
# ============== 模块名称：kb_search.expand（证据回补 / small-to-big）==============
# 检索的粒度小、作答的粒度大：命中是一个片段（约 360 字），但一段定义、一个结论常常跨好几段，
# 甚至被表格切成两半。只把命中片段喂给作答层，就会出现「明明检索到了，答案却是半句」。
#
# 回补规则（按代价从低到高，逐条尝试）：
#   1. 所属章节：同一篇笔记、同一标题路径下的全部片段拼起来——章节边界就是天然的父块；
#   2. 长度上限：拼完超过 SECTION_EXPAND_MAX_CHARS 就退回「命中片段 + 前后各一段」，
#      避免把整篇文档塞进上下文（企业库平均一篇 18 段、约 6000 字，整篇一定不行）；
#   3. 表格例外：章节里有表格时整节保留、不截断，否则半张表比不补更糟。
#
# 只对「最终进入证据池的 5 条」回补，其余候选保持原片段——上下文不会整体膨胀。

import kb_tables

# SECTION_EXPAND_MAX_CHARS：整节回补的字数上限（实测企业库章节中位 393 字、98.3% 不超过 1500 字）。
SECTION_EXPAND_MAX_CHARS = 1500

# NEIGHBOR_EXPAND_MAX_CHARS：超大章节退回「前后各一段」时的字数上限。
NEIGHBOR_EXPAND_MAX_CHARS = 900

# EXPAND_MODES：回补结果标记（供界面与统计区分证据是怎么来的）。
EXPAND_MODES = ("section", "neighbors", "none")


def _section_rows(conn, rel_path: str, heading_path: str) -> list:
    """取同一篇笔记、同一标题路径下的全部片段（按片段序号）。"""
    try:
        return conn.execute(
            "SELECT c.seq, c.text, c.start_line, c.end_line FROM chunks c "
            "JOIN files f ON f.id = c.file_id "
            "WHERE f.rel_path = ? AND c.heading_path = ? ORDER BY c.seq",
            (rel_path, heading_path or ""),
        ).fetchall()
    except Exception:
        return []


def _neighbor_rows(conn, rel_path: str, seq: int) -> list:
    """取命中片段自身 + 前一段 + 后一段（同一篇笔记内，按片段序号就近）。"""
    try:
        prev = conn.execute(
            "SELECT c.seq, c.text, c.start_line, c.end_line FROM chunks c "
            "JOIN files f ON f.id = c.file_id "
            "WHERE f.rel_path = ? AND c.seq < ? ORDER BY c.seq DESC LIMIT 1",
            (rel_path, seq),
        ).fetchall()
        nxt = conn.execute(
            "SELECT c.seq, c.text, c.start_line, c.end_line FROM chunks c "
            "JOIN files f ON f.id = c.file_id "
            "WHERE f.rel_path = ? AND c.seq > ? ORDER BY c.seq ASC LIMIT 1",
            (rel_path, seq),
        ).fetchall()
        cur = conn.execute(
            "SELECT c.seq, c.text, c.start_line, c.end_line FROM chunks c "
            "JOIN files f ON f.id = c.file_id "
            "WHERE f.rel_path = ? AND c.seq = ? LIMIT 1",
            (rel_path, seq),
        ).fetchall()
    except Exception:
        return []
    rows = prev + cur + nxt
    return sorted({r[0]: r for r in rows}.values(), key=lambda r: r[0])


def _join(rows) -> str:
    return "\n".join(str(r[1]) for r in rows if r[1])


def expand_hit(conn, hit: dict, max_chars: int = SECTION_EXPAND_MAX_CHARS,
               neighbor_chars: int = NEIGHBOR_EXPAND_MAX_CHARS) -> dict:
    """把一条证据从「命中片段」补成「所属章节」（超长则退回前后段）。

    返回新字典（不改动入参）：text / start_line / end_line 换成回补后的内容，
    另加 expand_mode（section / neighbors / none）与 expand_chars（回补后字数）。
    """
    out = dict(hit)
    out["expand_mode"] = "none"
    out["expand_chars"] = len(str(hit.get("text") or ""))
    rel_path = hit.get("rel_path")
    if not rel_path:
        return out

    rows = _section_rows(conn, rel_path, hit.get("heading_path") or "")
    if rows:
        text = _join(rows)
        # 表格章节整节保留（哪怕超过上限）：半张表比不补更糟
        if len(text) <= max_chars or kb_tables.has_table(text):
            out.update({
                "text": text,
                "start_line": min(int(r[2]) for r in rows),
                "end_line": max(int(r[3]) for r in rows),
                "expand_mode": "section",
                "expand_chars": len(text),
            })
            return out

    seq = hit.get("seq")
    if seq is not None:
        nb = _neighbor_rows(conn, rel_path, int(seq))
        cur = [r for r in nb if int(r[0]) == int(seq)]
        picked = list(cur)
        budget = neighbor_chars - len(_join(picked))
        # 预算有限：优先带后一段，再带前一段，放不下的就不带（不为凑数而截断半句）
        for cand in [r for r in nb if int(r[0]) > int(seq)] + [r for r in nb if int(r[0]) < int(seq)]:
            piece = str(cand[1] or "")
            if piece and len(piece) <= budget:
                picked.append(cand)
                budget -= len(piece)
        if len(picked) > len(cur):
            picked.sort(key=lambda r: int(r[0]))
            text = _join(picked)
            out.update({
                "text": text,
                "start_line": min(int(r[2]) for r in picked),
                "end_line": max(int(r[3]) for r in picked),
                "expand_mode": "neighbors",
                "expand_chars": len(text),
            })
    return out


def expand_evidence(conn, evidence: list, max_chars: int = SECTION_EXPAND_MAX_CHARS,
                    neighbor_chars: int = NEIGHBOR_EXPAND_MAX_CHARS) -> list:
    """对证据池逐条回补（small-to-big），返回新的证据列表。"""
    return [expand_hit(conn, ev, max_chars=max_chars, neighbor_chars=neighbor_chars)
            for ev in (evidence or [])]
