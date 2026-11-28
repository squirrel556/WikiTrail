# -*- coding: utf-8 -*-
# ============== 模块名称：kb_retrieval.evidence_expand（证据按节回补 / W14）==============
# 检索的粒度小、作答的粒度大：命中是一个片段，但一段定义、一个结论常常跨好几段，
# 甚至被表格切成两半。W12 遗留的 e.text[:600] 段头硬切会把证据拦腰截断，
# W14 落地「按节回补」替换它。
#
# 与 kb_search.expand 同规则，有意双份（W14 任务书二选一里的路径 2）：
# V2 红线规定 Wiki 线模块不得 import kb_search/ 包，而 expand 落在 kb_search/ 里。
# 本文件复制同一套规则（整节 <=SECTION_EXPAND_MAX_CHARS / 邻段 <=NEIGHBOR_EXPAND_MAX_CHARS /
# 表格整节保留），kb_tables 是共享模块两线都可用。两份规则需同步演进时，
# 改一处必须看另一处（kb_search/expand.py 同名常量）。
#
# W14 新增：EVIDENCE_CONTEXT_BUDGET 总预算——超出按证据顺序退回未回补
# 原文块并标注（已截断至节内），防上下文整体膨胀。

import kb_tables

# 与 kb_search.expand.SECTION_EXPAND_MAX_CHARS 同值同义（有意双份，见模块头）
SECTION_EXPAND_MAX_CHARS = 1500

# 与 kb_search.expand.NEIGHBOR_EXPAND_MAX_CHARS 同值同义
NEIGHBOR_EXPAND_MAX_CHARS = 900

# W14：作答证据总预算（字）。超出按证据顺序退回未回补原文块并标注。
EVIDENCE_CONTEXT_BUDGET = 6000

# 回补结果标记（供界面与统计区分证据是怎么来的；budget-cut 为 W14 新增）
EXPAND_MODES = ("section", "neighbors", "none", "budget-cut")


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
    无 seq / heading_path 的条目（如 nav 线材料化的整篇证据）自然走 none 原样返回。
    """
    out = dict(hit)
    out["expand_mode"] = "none"
    out["expand_chars"] = len(str(hit.get("text") or ""))
    rel_path = hit.get("rel_path")
    if not rel_path:
        return out

    # W14 守卫：整篇/行号级证据（nav 线材料化，heading_path 为空且无 seq）
    # 没有节标识可回补——原样返回，防止被「空标题的顶层片段」误替换成开头几段。
    heading = str(hit.get("heading_path") or "").strip()
    seq = hit.get("seq")
    if not heading and seq is None:
        return out

    rows = _section_rows(conn, rel_path, heading)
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


def expand_evidence(conn, evidence: list, *, budget: int = EVIDENCE_CONTEXT_BUDGET,
                    max_chars: int = SECTION_EXPAND_MAX_CHARS,
                    neighbor_chars: int = NEIGHBOR_EXPAND_MAX_CHARS) -> list:
    """W14：对证据池逐条按节回补 + 总预算控制。

    逐条回补（规则同 kb_search.expand），累计字数超过 budget 的条目
    退回未回补原文块并在 text 尾部标注「（已截断至节内）」。
    综述条目（source="wiki-summary"）不回补，但占预算。
    """
    out, used = [], 0
    for ev in (evidence or []):
        if not isinstance(ev, dict):
            out.append(ev)
            continue
        if ev.get("source") == "wiki-summary":
            item = dict(ev)
            out.append(item)
            used += len(item.get("text") or "")
            continue
        hit = expand_hit(conn, ev, max_chars=max_chars, neighbor_chars=neighbor_chars)
        text_len = len(hit.get("text") or "")
        if used + text_len <= budget:
            out.append(hit)
            used += text_len
            continue
        # 超预算：退回未回补原文块，尾部标注（已截断至节内）
        fallback = dict(ev)
        fallback["expand_mode"] = "budget-cut"
        fallback["expand_chars"] = len(fallback.get("text") or "")
        fallback["text"] = (fallback.get("text") or "") + "\n（已截断至节内）"
        out.append(fallback)
        used += len(fallback.get("text") or "")
    return out