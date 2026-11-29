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

import math
import re

import kb_tables

# 与 kb_search.expand.SECTION_EXPAND_MAX_CHARS 同值同义（有意双份，见模块头）
SECTION_EXPAND_MAX_CHARS = 1500

# 与 kb_search.expand.NEIGHBOR_EXPAND_MAX_CHARS 同值同义
NEIGHBOR_EXPAND_MAX_CHARS = 900

# W14：作答证据总预算（字）。超出按证据顺序退回未回补原文块并标注。
EVIDENCE_CONTEXT_BUDGET = 6000

# 回补结果标记（供界面与统计区分证据是怎么来的；budget-cut 为 W14 新增，
# whole-note 为 W20 批 3 新增：整篇证据按节扫描后只取相关块）
EXPAND_MODES = ("section", "neighbors", "none", "budget-cut", "whole-note")

# W20 批 3：整篇证据（nav 线材料化的 wiki 页/整篇笔记）按节扫描的切块尺寸与取块数。
# 为什么需要这条：整篇证据没有 heading_path/seq，W14 的守卫让它原样返回，
# 于是 E01（序列）只把开头 600 字（引言）送进上下文，正文 92-106 行全被 text_limit 切掉。
WHOLE_NOTE_BLOCK_CHARS = 600
WHOLE_NOTE_PICK = 2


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


def _split_blocks(text: str, base_line: int = 1) -> list:
    """把整篇文本切成 (起始行, 结束行, 文本) 块：按 Markdown 标题切，超长再按行切。

    行号是真实行号（base_line + 累计行数），因为下游 citation 要用它反查原文；
    所以只在**行边界**切，绝不按字符数硬截（截半句的块行号会说谎）。
    """
    lines = str(text or "").split("\n")
    blocks, cur, cur_start = [], [], base_line

    def _flush(end_line: int) -> None:
        # 行号必须落在真有字的行上：块尾常带空行（标题前、段落间），
        # 若把 end_line 留在空行，引用区间会以空行结尾——证据看着没错，
        # 行号却指向空白，人工核对时以为漏了一段。
        body_lines = list(cur)
        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        while body_lines and not body_lines[-1].strip():
            body_lines.pop()
            end_line -= 1
        body = "\n".join(body_lines).strip()
        if body:
            start = end_line - len(body_lines) + 1
            blocks.append((max(start, base_line), end_line, body))

    for idx, line in enumerate(lines):
        line_no = base_line + idx
        is_heading = bool(re.match(r"^#{1,6}\s", line.strip()))
        # 标题开始新块；或当前块已经够长（切点落在行边界）
        too_long = sum(len(x) + 1 for x in cur) >= WHOLE_NOTE_BLOCK_CHARS
        if cur and (is_heading or too_long):
            _flush(line_no - 1)
            cur, cur_start = [], line_no
        cur.append(line)
    _flush(base_line + len(lines) - 1)
    return blocks


def _expand_whole_note(hit: dict, query: str, max_chars: int) -> dict | None:
    """W20 批 3：整篇证据按节扫描，选与查询词字面重叠最高的 1-2 块补进证据。

    纯字面重叠、零模型调用。返回 None 表示「没有比原文更值得给的块」——
    调用方保持原样（不给空泛标题块把真正的正文挤掉）。
    """
    text = str(hit.get("text") or "")
    if len(text) <= max_chars:
        return None                      # 本来就短，回补无意义
    from kb_retrieval.terms import extract_query_terms

    terms = [t for t in (extract_query_terms(query) or []) if t]
    if not terms:
        return None
    base = int(hit.get("start_line") or 1)
    blocks = _split_blocks(text, base)
    if len(blocks) <= 1:
        return None
    scored = []
    for start, end, body in blocks:
        # 按出现次数计分（不是"命中几个不同的词"）：标题块只出现一次词条名，
        # 正文块把它讲了两遍——按次数才分得出"这块在讲它"与"这块只是提了它"。
        score = sum(body.count(t) for t in terms)
        if score:
            scored.append((score, start, end, body))
    if not scored:
        return None                      # 一个字面命中都没有：别乱换
    scored.sort(key=lambda x: (-x[0], x[1]))
    # 只留与最强块同量级的（>= 60%）：引言里顺口提一句的块不该挤进上下文，
    # 否则整篇扫描退化成"把开头换了个顺序"。
    best = scored[0][0]
    floor = max(1, math.ceil(best * 0.6))
    scored = [s for s in scored if s[0] >= floor]
    picked = sorted(scored[:WHOLE_NOTE_PICK], key=lambda x: x[1])
    joined = "\n\n".join(b for _s, _a, _b, b in picked)
    if len(joined) > max_chars:
        # 单块也超预算时只留命中最强的那块（整块保留：截半句会让行号说谎）
        best = scored[0]
        picked = [best]
        joined = best[3]
    return {
        **hit,
        "text": joined,
        "start_line": picked[0][1],
        "end_line": picked[-1][2],
        "expand_mode": "whole-note",
        "expand_chars": len(joined),
    }


def expand_hit(conn, hit: dict, max_chars: int = SECTION_EXPAND_MAX_CHARS,
               neighbor_chars: int = NEIGHBOR_EXPAND_MAX_CHARS,
               query: str | None = None) -> dict:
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
        # W20 批 3：这类整篇证据改走「整篇按节扫描」——按标题切块，挑与查询词
        # 字面重叠最高的 1-2 块（纯字面，零模型）。拿不到更好的块就保持原样。
        if query:
            improved = _expand_whole_note(hit, query, max_chars)
            if improved:
                return improved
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
                    neighbor_chars: int = NEIGHBOR_EXPAND_MAX_CHARS,
                    query: str | None = None) -> list:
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
        hit = expand_hit(conn, ev, max_chars=max_chars, neighbor_chars=neighbor_chars,
                         query=query)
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