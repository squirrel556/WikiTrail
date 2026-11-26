# -*- coding: utf-8 -*-
# ============== 模块名称：cards（卡片层：Wiki 页当路由卡片，原始笔记当证据）==============
# 模块名由来：card = 卡片。一张卡片 = 一个实体/概念页的名字 + 一句话定义 + 被引次数 + 别名。
#
# 它在整条链路里的位置（企业库，T12 前置）：
#   问句 → ①决策模型在卡片池里挑"用户问的是哪几个东西"（choice 多选，20 项一批）
#        → ②顺着双链反查：谁引用过这张卡 → 那些原始笔记（is_evidence=1）
#        → ③从这些笔记的 chunks 里取**带行号的原文**当证据 → 作答 → 引用回原文
#
# 为什么证据不是卡片本身：红线（docs/ENTERPRISE-SCALE-PLAN.md 第 0 节）
# "枢纽页摘要永不作为证据"。卡片只负责路由，证据永远回到原文笔记的行号上。
#
# 与 kb_retrieval/terms.py 的分工：
#   terms  —— 小红书那套 pages/alias_index 索引（223 页 wiki 自建的库）
#   cards  —— 企业库那套 files/links/chunks（原生 RAG 索引，没有 pages 表）
#   两边都是"先定到少数几个名字，再回原文取证据"，但读的表不同，所以不硬合一个模块。
#
# 定位固化（W7，docs/WIKI-LINE-REFACTOR-V2.md §W7）：本模块是**企业库（无拓扑库）
# 的专用检索路线**。企业库的"卡片页"之间没有双链（索引表 topology 的出链总数=0），
# 多跳导航（navigator）没有图可走，卡片选择就是它的全部检索形态。kb_web 的
# /api/wiki 引擎选择按 topology 自动路由：有出链 → navigator，无出链 → cards；
# 也可以显式传 engine=cards 强制走本层（对照/评测用）。本模块保留不删。

from __future__ import annotations

from dataclasses import dataclass, field

from kb_core.decision.fallback import switch_note as _switch_note
# 2026-11-25 解耦修复：原 DEFAULT_DB 来自 kb_ingest.index_table（指 Wiki 线索引库
# %LOCALAPPDATA%\kb_wiki\index.db），但 cards 查询的 files/links/chunks 是 RAG 线表，
# 默认库应对齐 kb_config.DB_PATH（data/kb_index.db），与 kb_answer/kb_query 同源。
from kb_config import DB_PATH as DEFAULT_DB
from kb_ingest.index_table import connect
from kb_core.decision.provider import MAX_QUESTIONS_PER_REQUEST  # W9：问题数上限唯一定义
from kb_retrieval.terms import (  # 复用同一条题面，避免两处慢慢漂移
    MATCH_INSTRUCTIONS,
    entity_criteria,
    extract_query_terms,
)

# 哪些文件类型算"卡片"：实体页与概念页是 Wiki 线建出来的名字层，原始笔记是证据层。
CARD_TYPES = ("实体", "概念")

# 一句话定义截断：与 terms.entity_criteria 同口径（60 字），但这里读的是 files.summary。
SUMMARY_CHARS = 60

# 一次挑几张卡：企业库 227 张卡，选多了证据会散（实测选 6 张以内收敛最好）。
DEFAULT_MAX_SELECT = 6

# 每张卡最多从一条笔记里取几段原文；总证据上限 8 段。
CHUNK_PER_NOTE = 1
EVIDENCE_LIMIT = 10


@dataclass
class Card:
    """一张路由卡片。"""

    key: str = ""            # files.rel_path，卡片的稳定标识（也等于渲染后的页路径）
    file_id: int = 0
    title: str = ""          # 页面名（已去掉双链残留的 ]]
    kind: str = ""           # 实体 / 概念
    mentions: int = 0        # 被引用次数（links 里指向它的条数）
    summary: str = ""        # 一句话定义
    aliases: list[str] = field(default_factory=list)


@dataclass
class CardPick:
    """一次卡片挑选的结果。"""

    cards: list[Card] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    used: bool = False
    degraded: bool = False
    reason: str = ""
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


def _clean_name(text: str) -> str:
    """去掉标题里残留的双链符号与首尾空白。

    实测企业库的 files.title 有一部分是 「华润置地微服务架构改造]]项目技术架构设计文档」——
    渲染时 [[X]]Y 被截成了 X]]Y。卡片名是递给模型的唯一标识，带 ]] 会让它以为
    这是某种语法而不敢选，所以统一清掉。
    """
    return (text or "").replace("[[", "").replace("]]", "").strip()


def load_cards(db_path=DEFAULT_DB) -> list[Card]:
    """读出全部卡片（实体页 + 概念页），带被引次数与别名。

    参数 db_path：企业库索引库（files/links/anchor_terms 表所在处）。
    返回：Card 列表，按被引次数从高到低。
    """
    conn = connect(db_path)
    try:
        files = conn.execute(
            "SELECT id, rel_path, title, note_type, summary FROM files "
            "WHERE note_type IN (?, ?)", CARD_TYPES).fetchall()
        # 被引次数：links 里有多少条指向这张卡（= 双链的入度）
        mention_rows = conn.execute(
            "SELECT resolved_file_id AS fid, COUNT(*) AS n FROM links "
            "WHERE resolved_file_id IS NOT NULL GROUP BY resolved_file_id").fetchall()
        mentions = {int(r["fid"]): int(r["n"]) for r in mention_rows}
        # 别名：anchor_terms 里挂在这个文件上的词，按入度从高到低取前几个
        alias_rows = conn.execute(
            "SELECT file_id, term_norm, in_degree FROM anchor_terms "
            "ORDER BY in_degree DESC").fetchall()
    finally:
        conn.close()

    by_file: dict[int, list[str]] = {}
    for r in alias_rows:
        by_file.setdefault(int(r["file_id"]), []).append(str(r["term_norm"]))

    out: list[Card] = []
    for r in files:
        title = _clean_name(r["title"])
        fid = int(r["id"])
        aliases: list[str] = []
        for term in by_file.get(fid, []):
            term = term.strip()
            if not term or term.lower() == title.lower() or term in aliases:
                continue
            aliases.append(term)
            if len(aliases) >= 5:
                break
        out.append(Card(
            key=str(r["rel_path"]),
            file_id=fid,
            title=title,
            kind=str(r["note_type"]),
            mentions=mentions.get(fid, 0),
            summary=(r["summary"] or "").strip(),
            aliases=aliases,
        ))
    # 卡片描述兜底：库里 summary 全空时，从原文笔记里抠一句（build_snippets）。
    snippets = build_snippets(out, db_path)
    for card in out:
        if not card.summary:
            card.summary = snippets.get(card.title, "")
    out.sort(key=lambda c: (-c.mentions, c.title))
    return out


def _clean_prose(text: str) -> str:
    """去掉双链括号，便于按自然句切开（[[微服务]] 与 微服务 在判断"这句在讲它"时等价）。"""
    return (text or "").replace("[[", "").replace("]]", "")


def _pick_sentence(text: str, name: str, limit: int = SUMMARY_CHARS) -> str:
    """在片段里找第一句"真的在讲这个名字"的话。

    为什么不能直接取名字所在的那一行：企业文档里一半的行是表格（"| 初验[[验收]]款（50%） |
    640,000.00 |"）或小标题（"### 1.1 测试目的"），抠出来当卡片描述等于给模型一串钱数或一个
    章节名。所以逐行逐句过滤：先按句号/换行切开，再剥掉 markdown 记号，含表格竖线、
    过短、几乎全是符号的句子都跳过，取第一句像人话的。
    """
    import re

    prose = _clean_prose(text)
    for raw in re.split("[" + "。！？" + "\\n" + "]", prose):
        seg = raw.strip()
        seg = seg.lstrip("#->*·0123456789.、) 　").strip()
        if name not in seg:
            continue
        if "|" in seg or len(seg) < 10:
            continue
        letters = sum(1 for ch in seg if ch.isalnum())
        if letters < len(seg) * 0.6:
            continue
        return seg[:limit]
    return ""


def build_snippets(cards: list[Card], db_path=DEFAULT_DB) -> dict[str, str]:
    """扫描全部证据笔记的片段，给每张卡抠一句"原文里怎么讲它"。

    参数 cards：卡片池；参数 db_path：企业库索引库。
    返回：{卡片名: 一句话}。只填空 summary 的卡，已有 summary 的不覆盖。

    为什么在本地抠而不是让模型写：227 张卡让模型写一遍是一笔固定开销，而且
    模型写的定义无法回溯原文；原文里抠出来的那句天然带出处，与"证据可核对"一致。
    """
    want = {c.title: c for c in cards if c.title and not c.summary}
    if not want:
        return {}
    names = sorted(want, key=len, reverse=True)  # 长名优先，免得"微服务"抢走"微服务架构"的句子
    out: dict[str, str] = {}
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT c.text FROM chunks c JOIN files f ON f.id = c.file_id "
            "WHERE f.is_evidence = 1").fetchall()
    finally:
        conn.close()
    for row in rows:
        text = row["text"] or ""
        if not text:
            continue
        pristine = _clean_prose(text)
        for name in names:
            if name in out or name not in pristine:
                continue
            seg = _pick_sentence(text, name)
            if seg:
                out[name] = seg
    return out

def card_criteria(cards: list[Card]) -> dict[str, str]:
    """把一批卡片渲染成决策模型的选项描述（p0/p1/...）。

    每项：页面名 + 类型 + 被引次数 + 定义前 60 字 + 别名前 40 字。
    与 terms.entity_criteria 保持同一形状——同一套题面喂给同一个模型，只换数据源。
    """
    ents = [{
        "canonical": c.title,
        "page_type": "entity" if c.kind == "实体" else "concept",
        "degree": c.mentions,
        "definition": c.summary,
        "aliases": c.aliases,
    } for c in cards]
    return entity_criteria(ents)


def select_cards(
    query: str,
    *,
    provider=None,
    db_path=DEFAULT_DB,
    cards: list[Card] | None = None,
    batch: int = 20,
    max_select: int = DEFAULT_MAX_SELECT,
    max_batches: int | None = None,
) -> CardPick:
    """把全库卡片分批交给决策模型，问"用户问的是其中哪些"。

    参数 query：用户原话；
    参数 provider：决策 provider；不传则按配置构造，构造失败算降级；
    参数 cards：直接给定卡片池（测试用）；不传则读全库；
    参数 batch：每批选项数（20，实测安全上限）；
    参数 max_select：最多选几张卡；
    参数 max_batches：只跑前几批（调试/省钱用）。
    返回：CardPick（used=True 表示真的调了模型；degraded=True 表示模型不可用）。
    """
    pool = cards if cards is not None else load_cards(db_path)
    terms = extract_query_terms(query)
    if not pool:
        return CardPick(terms=terms, reason="卡片池为空（库里没有实体页/概念页）")

    if provider is None:
        from kb_core.config import try_build_provider

        provider, err = try_build_provider()
        if provider is None:
            return CardPick(terms=terms, degraded=True,
                            reason=f"决策模型不可用，卡片层未启用：{err}")

    from kb_core.decision.provider import MULTI_CHOICE

    batches = [pool[i:i + batch] for i in range(0, len(pool), batch)]
    if max_batches is not None:
        batches = batches[:max_batches]
    groups = [batches[i:i + MAX_QUESTIONS_PER_REQUEST]
              for i in range(0, len(batches), MAX_QUESTIONS_PER_REQUEST)]

    picked: list[tuple[float, Card]] = []
    usage = {"input_tokens": 0, "output_tokens": 0}
    done = 0
    for g, group in enumerate(groups, 1):
        questions = {}
        for j, chunk in enumerate(group):
            questions["b" + str(j)] = {
                "type": MULTI_CHOICE,
                "instructions": MATCH_INSTRUCTIONS,
                "criteria": card_criteria(chunk),
            }
        state = {"situation": query,
                 "batch": "第 " + str(done + 1) + "-" + str(done + len(group)) + " 批，共 " + str(len(batches)) + " 批"}
        if terms:
            state["terms"] = terms[:8]
        try:
            resp = provider.decide(state, questions, None)
        except Exception as exc:  # 决策失败一律降级，不静默
            note = _switch_note(provider)
            cards_so_far = [c for _, c in sorted(picked, key=lambda x: -x[0])][:max_select]
            return CardPick(cards=cards_so_far, terms=terms, used=True, degraded=True,
                            reason=("第 " + str(g) + " 次调用决策失败，已降级："
                                    + type(exc).__name__ + ": " + str(exc)
                                    + ("（" + note + "）" if note else "")),
                            usage=usage)
        for key, val in (resp.get("usage") or {}).items():
            try:
                usage[key] = usage.get(key, 0) + int(val)
            except (TypeError, ValueError):
                continue
        answers = resp.get("answers") or {}
        for j, chunk in enumerate(group):
            answer = answers.get("b" + str(j)) or {}
            probs = answer.get("probabilities") or {}
            for key in answer.get("choices") or []:
                try:
                    idx = int(str(key)[1:])
                except ValueError:
                    continue
                if not 0 <= idx < len(chunk):
                    continue
                card = chunk[idx]
                try:
                    conf = float(probs.get(key, 1.0))
                except (TypeError, ValueError):
                    conf = 1.0
                # 用 confidence 参与排序：同样被选中的卡，模型更确信的排前面
                picked.append((conf, card))
        done += len(group)

    picked.sort(key=lambda x: -x[0])
    cards_out = [c for _, c in picked]
    reason = ("卡片层：" + str(len(batches)) + " 批 / " + str(len(pool)) + " 张卡 → 选中 "
              + str(len(cards_out)) + " 张") if cards_out else "卡片层：全库精筛未选中任何卡片"
    note = _switch_note(provider)
    if note:
        reason += "（" + note + "）"
    return CardPick(cards=cards_out[:max_select], terms=terms, used=True,
                    reason=reason, usage=usage)


def _chunk_rows(conn, file_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT seq, heading_path, start_line, end_line, text FROM chunks "
        "WHERE file_id = ? ORDER BY seq", (file_id,)).fetchall()
    return [{"seq": int(r["seq"]), "heading_path": r["heading_path"] or "",
             "start_line": int(r["start_line"]), "end_line": int(r["end_line"]),
             "text": r["text"] or ""} for r in rows]


def _score_chunk(text: str, needles: list[str]) -> float:
    """片段打分：卡片名命中权重最高，其次是问句词项。

    为什么不用向量：这一层要的是"这段原文真的在讲这个东西"，字面命中就够了，
    而且零成本、可解释（评测里能一眼看出证据为什么被挑中）。
    """
    if not text:
        return 0.0
    haystack = text.lower()
    score = 0.0
    for i, needle in enumerate(needles):
        if not needle:
            continue
        # 两侧都转小写再比：用户常把专有名词写成小写（D05 问「uat」，原文写 UAT），
        # 大小写敏感的子串匹配会让这类题的证据池整体跑偏。
        if needle.lower() in haystack:
            score += 2.0 if i == 0 else 1.0
    return score


def evidence_for_cards(
    picked: list[Card],
    *,
    query: str,
    db_path=DEFAULT_DB,
    per_note: int = CHUNK_PER_NOTE,
    limit: int = EVIDENCE_LIMIT,
) -> tuple[list[dict], str]:
    """从选中的卡片反查原始笔记，取带行号的原文片段当证据。

    参数 picked：select_cards 选出的卡片；
    参数 query：用户原话（用来给片段打分）；
    参数 per_note：每条笔记最多取几段；
    参数 limit：证据总条数上限。
    返回：(证据字典列表, 说明文字)。证据字典字段与 kb_answer 的 evidence 同形，
    所以可以直接喂 kb_retrieval.answerer.build_evidence。

    为什么先反查再取片段：企业库的 gold 是「提到这个概念的那些原始笔记」，
    卡片页本身没有正文（is_empty=1）。顺着 links 的反向边找到那几条笔记，
    才是用户真正要的证据；片段打分只决定"取笔记的哪几段"。
    """
    if not picked:
        return [], "没有选中卡片，无证据可取"

    needles = [c.title for c in picked[:3]] + [t for t in extract_query_terms(query)]
    conn = connect(db_path)
    try:
        # ① 反查：谁的双链里写了这些卡（入边）
        ids = [c.file_id for c in picked]
        marks = ",".join("?" * len(ids))
        rows = conn.execute(
            "SELECT f.id AS fid, f.rel_path, f.abs_path, f.title, "
            "       COUNT(l.id) AS hits "
            "FROM links l JOIN files f ON f.id = l.file_id "
            "WHERE l.resolved_file_id IN (" + marks + ") AND f.is_evidence = 1 "
            "GROUP BY f.id ORDER BY hits DESC", ids).fetchall()
        notes = [dict(r) for r in rows]

        # ② 兜底：完全没被双链引用的卡（冷启动笔记），用名字在标题/摘要里找笔记
        if not notes:
            for card in picked[:3]:
                like = "%" + card.title + "%"
                more = conn.execute(
                    "SELECT id AS fid, rel_path, abs_path, title, 0 AS hits FROM files "
                    "WHERE is_evidence = 1 AND (title LIKE ? OR summary LIKE ?) LIMIT 3",
                    (like, like)).fetchall()
                notes.extend(dict(r) for r in more)

        # ③ 先给每条笔记打分，再只取分数最高的几条笔记里的片段。
        # 为什么不能直接按双链命中数取前几条：一个高频概念（微服务入度 189）会有几十条
        # 入边笔记，按入边条数排前几名的往往是"链接写得最多"的笔记，未必是用户想问的那几篇。
        # 实测 D01 按入边排序只命中 1/3 gold；改成先算"笔记里有没有这个词、片段分多高"再排，
        # 才能把真正讲这个概念的笔记捞上来。
        ranked: list[tuple[float, int, dict, list[dict]]] = []
        for note in notes:
            chunks = _chunk_rows(conn, int(note["fid"]))
            scored = sorted(((_score_chunk(ch["text"], needles), ch) for ch in chunks),
                            key=lambda x: -x[0])
            best = scored[0][0] if scored else 0.0
            # 「最高分」只说明笔记里出现过一次这个词；真正讲这个概念的笔记会反复提到它。
            # 所以排序分 = 最高分 + 提到次数的折算，避免只沾一次边的长笔记挤掉正主。
            freq = sum(s for s, _ch in scored)
            rank_score = best + 0.3 * min(freq, 10.0)
            ranked.append((rank_score, int(note.get("hits") or 0), note, scored))
        # 排序分高的笔记优先；同分时双链命中多的优先
        ranked.sort(key=lambda x: (-x[0], -x[1]))

        out: list[dict] = []
        seen: set[tuple[str, int]] = set()
        for best, _hits, note, scored in ranked:
            if not scored:
                continue
            taken = 0
            for score, ch in scored:
                if taken >= per_note:
                    break
                if score <= 0:
                    break
                key = (str(note["rel_path"]), ch["start_line"])
                if key in seen:
                    continue
                seen.add(key)
                out.append({
                    "rel_path": note["rel_path"],
                    "abs_path": note["abs_path"],
                    "title": _clean_name(note["title"]),
                    "heading_path": ch["heading_path"],
                    "start_line": ch["start_line"],
                    "end_line": ch["end_line"],
                    "text": ch["text"],
                    "score": float(score),
                    "source": "card",
                })
                taken += 1
                if len(out) >= limit:
                    break
            if len(out) >= limit:
                break
    finally:
        conn.close()

    for i, ev in enumerate(out, start=1):
        ev["n"] = i
    return out, ("卡片反查：" + str(len(picked)) + " 张卡 → " + str(len(notes))
                 + " 条笔记 → " + str(len(out)) + " 段证据")