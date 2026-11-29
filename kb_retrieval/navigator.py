from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from kb_core.decision.provider import DecisionProvider, MULTI_CHOICE, NOUL
from kb_ingest.index_table import connect, _norm
from kb_retrieval.retriever import PageRef


@dataclass
class NavHop:
    round: int
    read_pages: list[str]
    decision: dict
    usage: dict


@dataclass
class NavState:
    query: str
    start_pages: list[PageRef]
    visited: dict
    evidence: list[dict]
    hops: list[NavHop]
    stop_reason: str
    degraded: bool
    usage: dict
    # T28：起始页粗筛快照（候选 canonical 清单，供响应层与评测做「起始页选对率」等路径指标）
    start_candidates: list = field(default_factory=list)


def navigate(
    query: str,
    *,
    provider: DecisionProvider,
    retriever=None,
    db_path,
    max_hops: int = 3,
    max_pages: int = 8,
    pages_per_hop: int = 1,
    answer_threshold: float = 0.35,
    expand_threshold: float = 0.3,
) -> NavState:
    """
    执行真·多跳导航：模型只做“下一步读什么/证据是否足够”的决策，
    程序负责查页、校验候选、限制预算、登记证据占位。

    这样设计的原因是：把可验证、可复现的边界交给程序，把需要语义判断的
    部分交给模型；同时 evidence 只登记来源位置，绝不把 definition 当证据，
    避免导航上下文污染最终答案。

    T19 标定（2026-11-29，36 题强制轨迹离线重放 + 真模型验收）：
    - answer_threshold 0.5 → 0.35：0.5 时 19/36 收敛（0.528），0.4 时 22/36（0.611），
      0.35 时 24/36（0.667，达标 ≥0.62）。阈值再往下（0.30 → 26/36）会把 A06（0.326）
      这类「模型自己都觉得证据不足」的题记成收敛，收益失真，故取 0.35。
    - expand_threshold 保持 0.3：网格重放里 0.2/0.25/0.3/0.35 四档结果完全一致
      （q2 达标的那些跳 q1 早一步已经过了 answer_threshold，判断顺序让 expand 不起作用）。
    - pages_per_hop 2 → 1：10 题 A/B 实测 citation 无损、读页 −43%。
    """
    conn = connect(db_path)

    usage_total: dict[str, Any] = {}
    visited: dict[str, dict] = {}
    evidence: list[dict] = []
    hops: list[NavHop] = []
    start_pages: list[PageRef] = []
    degraded = False
    stop_reason = ""
    visited_summaries: dict[str, str] = {}
    candidate_pool: dict[str, dict] = {}  # W14：{canonical: {via, hop, missed}}
    last_judgment: dict | None = None
    missed_terms: list[str] = []
    last_q1_prob: float | None = None

    try:
        # 1. 粗筛起始候选，再让模型在 MULTI_CHOICE 里选 1-2 个起点。
        try:
            refs = (retriever or _default_retriever(db_path))(query)
        except Exception:
            refs = []

        start_candidates: list[dict] = []
        for ref in (refs or [])[:10]:
            canonical = ref.get("canonical") if isinstance(ref, dict) else getattr(ref, "canonical", None)
            if not canonical:
                continue
            page = _load_page(conn, canonical)
            if not page:
                page = {
                    "canonical": canonical,
                    "page_path": canonical,
                    "page_type": "",
                    "aliases": [],
                    "definition": "",
                    "body": "",
                    "links": [],
                    "sources": [],
                }
            page = dict(page)
            via = (ref.get("via") if isinstance(ref, dict) else getattr(ref, "via", "")) or "retrieve"
            page["via"] = via
            start_candidates.append(
                {
                    "canonical": canonical,
                    "page": page,
                    "definition": page.get("definition", ""),
                    "via": via,
                    "ref": ref,
                }
            )

        # T28：起始候选快照（供响应层与 T11 评测做「起始页选对率」等路径指标）
        start_snapshot = [
            {
                "canonical": c["canonical"],
                "via": c.get("via", ""),
                "definition": c.get("definition", ""),
            }
            for c in start_candidates
        ]

        if not start_candidates:
            return NavState(
                query=query,
                start_pages=[],
                visited=visited,
                evidence=evidence,
                hops=hops,
                stop_reason="起始页无法确定",
                degraded=True,
                usage=usage_total,
                start_candidates=start_snapshot,
            )

        start_questions = {
            "start_pages": {
                "type": MULTI_CHOICE,
                "instructions": (
                    "从检索候选中选择 1-2 个最可能作为导航起点的页面。"
                    "只根据 canonical 与 definition 摘要判断，不要臆测未给出的内容。"
                ),
                # 协议要求 criteria 是 {候选id: 中文说明} 字典，不是 options 列表。
                "criteria": {
                    f"p{i}": _candidate_option_text(c)
                    for i, c in enumerate(start_candidates)
                },
            }
        }
        start_state = {
            "query": query,
            "stage": "start_page_selection",
            "candidates": [
                {
                    "canonical": c["canonical"],
                    "definition": _summarize_definition(c.get("definition", ""), 60),
                }
                for c in start_candidates
            ],
        }

        try:
            start_resp = provider.decide(start_state, start_questions, {})
        except Exception:
            return NavState(
                query=query,
                start_pages=[],
                visited=visited,
                evidence=evidence,
                hops=hops,
                stop_reason="起始页无法确定",
                degraded=True,
                usage=usage_total,
            )

        if not isinstance(start_resp, dict):
            start_resp = {}
        _merge_usage(usage_total, start_resp.get("usage", {}) or {})
        start_answers = start_resp.get("answers", {}) or {}
        start_answer = start_answers.get("start_pages", {})
        if not start_answer:
            # 兼容 FakeProvider 只按题型返回、不按 key 返回的情况。
            for value in start_answers.values():
                if isinstance(value, dict) and "choices" in value:
                    start_answer = value
                    break

        legal_start, _rejected_start = _validate_choices(
            start_answer,
            start_candidates,
            visited,
            budget_left=min(2, max(0, max_pages)),
        )
        if not legal_start:
            return NavState(
                query=query,
                start_pages=[],
                visited=visited,
                evidence=evidence,
                hops=hops,
                stop_reason="起始页无法确定",
                degraded=True,
                usage=usage_total,
                start_candidates=start_snapshot,
            )

        start_pages = [_as_page_ref(c) for c in legal_start]
        start_page_dicts = [c["page"] for c in legal_start]
        summaries = _read_pages(conn, start_page_dicts, visited, evidence, hop=0)
        for item in summaries:
            visited_summaries[item["canonical"]] = item["summary"]
            for link in item.get("links", []):
                target = _link_target(link)
                if target and target not in visited and target not in candidate_pool:
                    candidate_pool[target] = {"via": item["canonical"], "hop": 0, "missed": 0}

        # 2. 逐跳导航。一次 decide 带 Q1/Q2/Q3，Q3 依赖 Q1、Q2。
        if max_hops <= 0:
            stop_reason = "跳数耗尽"

        for round_no in range(1, max_hops + 1):
            if len(visited) >= max_pages:
                stop_reason = "页数预算耗尽"
                break

            candidates = _collect_candidates(
                conn,
                candidate_pool=candidate_pool,
                visited=visited,
                missed_terms=missed_terms,
                limit=16,
                cur_hop=round_no,
                query=query,
            )
            # W16 修复 2：第 1 跳不选页（程序直读），第 2 跳起恢复 q3
            first_hop = round_no == 1
            questions = _build_questions(candidates, with_choices=not first_hop)
            state = _assemble_state(query, visited_summaries, last_judgment)
            edges = {"q3": ["q1", "q2"]}

            try:
                resp = provider.decide(state, questions, edges)
            except Exception as exc:
                degraded = True
                stop_reason = f"决策异常：{exc}"
                break

            if not isinstance(resp, dict):
                resp = {}
            hop_usage = resp.get("usage", {}) or {}
            _merge_usage(usage_total, hop_usage)

            answers = resp.get("answers", {}) or {}
            q1 = answers.get("q1", {}) or {}
            q2 = answers.get("q2", {}) or {}
            q3 = answers.get("q3", {}) or {}

            p_answer = _get_probability(q1)
            p_expand = _get_probability(q2)
            last_q1_prob = p_answer

            budget_left = max(0, min(max_pages - len(visited), pages_per_hop))
            if first_hop:
                legal, rejected = _first_hop_choices(candidates, visited, budget_left)
            else:
                legal, rejected = _validate_choices(q3, candidates, visited, budget_left)
            _age_pool_candidates(candidate_pool, legal)

            selected_pages = [c["page"] for c in legal]
            summaries = _read_pages(conn, selected_pages, visited, evidence, hop=round_no)
            read_canonicals = [item["canonical"] for item in summaries]

            for item in summaries:
                visited_summaries[item["canonical"]] = item["summary"]
                for link in item.get("links", []):
                    target = _link_target(link)
                    if target and target not in visited and target not in candidate_pool:
                        candidate_pool[target] = {"via": item["canonical"], "hop": round_no, "missed": 0}

            decision = dict(answers)
            if first_hop:
                # 供 trace/rounds 标注：这一跳的页不是模型选的
                decision["_program"] = "第 1 跳：程序直读候选头名（不发 q3）"
            if rejected:
                decision["_rejected"] = rejected
            hops.append(
                NavHop(
                    round=round_no,
                    read_pages=read_canonicals,
                    decision=decision,
                    usage=hop_usage,
                )
            )

            last_judgment = {"q1": q1, "q2": q2, "q3": q3}
            if rejected:
                last_judgment["_rejected"] = rejected
            missed_terms = _extract_missed_terms(q3)

            # 停止条件按“先判断证据、再判断扩展、再看预算/跳数”的顺序检查。
            if p_answer >= answer_threshold:
                stop_reason = "证据足够"
                break
            if p_expand < expand_threshold:
                stop_reason = "无值得跳转页"
                break
            if len(visited) >= max_pages:
                stop_reason = "页数预算耗尽"
                break
            if round_no >= max_hops:
                stop_reason = "跳数耗尽"
                break
            if not selected_pages:
                # 模型想扩展但没有任何合法可读页，继续原地打转没有意义。
                stop_reason = "无合法候选页"
                break

        if not stop_reason:
            stop_reason = "跳数耗尽"

        # 3. 循环结束仍不足，则降级，让调用方走 RAG 原文。
        if stop_reason.startswith("决策异常") or stop_reason == "起始页无法确定":
            pass
        elif last_q1_prob is None or last_q1_prob < answer_threshold:
            degraded = True
            if stop_reason in ("跳数耗尽", "页数预算耗尽", "无合法候选页"):
                stop_reason = "多跳后证据仍不足"

        return NavState(
            query=query,
            start_pages=start_pages,
            visited=visited,
            evidence=evidence,
            hops=hops,
            stop_reason=stop_reason,
            degraded=degraded,
            usage=usage_total,
            start_candidates=start_snapshot,
        )
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _load_page(conn, canonical: str) -> dict:
    """
    按 canonical 读取页面导航信息。

    只取 definition/links/sources/aliases 等页面元信息；definition 仅用于
    导航判断，后续 evidence 只登记来源位置，不把 definition 写入证据。
    """
    if not canonical:
        return {}

    # W5：pages 表新增 summary（页面综述，W4 generate 产出）。旧库（T6 时代
    # 全量重建之前）没有这一列，PRAGMA 探测一次缺列就退回 definition-only，
    # 不让导航因为一次升库直接炸掉。
    has_summary = False
    try:
        has_summary = any(
            r[1] == "summary" for r in conn.execute("PRAGMA table_info(pages)")
        )
    except Exception:
        has_summary = False
    row = conn.execute(
        """
        SELECT canonical, page_path, page_type, aliases, definition, links, sources
               {extra}
        FROM pages
        WHERE canonical = ?
        """.format(extra=", summary" if has_summary else ""),
        (canonical,),
    ).fetchone()
    if row is None:
        # W18：知识页不在 pages 表里，去 blocks 表按块标题找
        return _load_knowledge_page(conn, canonical)

    aliases_raw = row["aliases"]
    aliases = _decode_json(aliases_raw, None)
    if aliases is None:
        if isinstance(aliases_raw, str) and aliases_raw.strip():
            aliases = [x.strip() for x in re.split(r"[,，;；]", aliases_raw) if x.strip()]
        else:
            aliases = []
    if not isinstance(aliases, list):
        aliases = [aliases] if aliases else []

    links = _decode_json(row["links"], [])
    if not isinstance(links, list):
        links = [links] if links else []

    sources = _decode_json(row["sources"], [])
    if not isinstance(sources, list):
        sources = [sources] if sources else []

    return {
        "canonical": row["canonical"],
        "page_path": row["page_path"],
        "page_type": row["page_type"],
        "aliases": aliases,
        "definition": row["definition"] or "",
        # W5：页面综述（正文首段）。缺列/空值时为空串，_read_pages 自动退回
        # definition-only 摘要。
        "body": (row["summary"] or "") if has_summary else "",
        "links": links,
        "sources": sources,
    }


def _load_knowledge_page(conn, title: str) -> dict:
    """W18：把知识页的块（blocks 表里的片段）当成可读页面返回。

    为什么需要：W18 把知识页登记进了枢纽页的 links（谁在讲我 → 从我这里能跳到
    讲我的原文片段），候选池因此会出现形如「微调·03」的块标题。这些页不在 pages
    表里，_load_page 原样返回 {} 就会让候选被当成死链丢掉，孤儿页照旧孤儿。
    这里按块标题回读 blocks 记录的来源位置：读的是源笔记行号，证据仍然回原文块
    （证据红线不动）；definition 用块摘要顶上，决策模型才看得懂这段讲什么。
    旧库没有 blocks 表时安静返回 {}。
    """
    if not title:
        return {}
    try:
        row = conn.execute(
            "SELECT page_path, source_file, start_line, end_line, heading_path, "
            "links, digest FROM blocks "
            "WHERE page_path = ? OR page_path LIKE ? ORDER BY page_path LIMIT 1",
            (title, f"%/{title}.md"),
        ).fetchone()
    except Exception:
        return {}
    if row is None:
        return {}
    links = _decode_json(row["links"], [])
    if not isinstance(links, list):
        links = [links] if links else []
    source = (row["source_file"] or "").strip()
    sources = [
        {
            "rel_path": source,
            "start_line": int(row["start_line"] or 1),
            "end_line": int(row["end_line"] or 0),
        }
    ] if source else []
    return {
        "canonical": title,
        "page_path": row["page_path"],
        "page_type": "knowledge",
        "aliases": [],
        "definition": (row["digest"] or row["heading_path"] or "知识页片段"),
        "body": "",
        "links": links,
        "sources": sources,
    }


def _read_pages(conn, pages: list[dict], visited: dict, evidence: list[dict], hop: int) -> list[dict]:
    """
    登记本跳访问过的页面，并写入证据占位。

    设计原因：检索层只负责导航，不负责截取最终证据文本；这里只登记
    rel_path + 行号范围占位和来源页 via，调用方后续再按位置取原文。
    """
    summaries: list[dict] = []
    for page in pages:
        canonical = page.get("canonical")
        if not canonical or canonical in visited:
            continue

        via = page.get("via", "unknown")
        visited[canonical] = {"hop": hop, "via": via}

        definition = page.get("definition", "") or ""
        summaries.append(
            {
                "canonical": canonical,
                "summary": _page_digest(definition, page.get("body")),
                "links": page.get("links", []) or [],
            }
        )

        rel_path = page.get("page_path") or canonical
        start_line = 0
        end_line = 0
        sources = page.get("sources", []) or []
        if isinstance(sources, list) and sources:
            first = sources[0]
            if isinstance(first, dict):
                rel_path = (
                    first.get("rel_path")
                    or first.get("path")
                    or first.get("page_path")
                    or rel_path
                )
                start_line = first.get("start_line", first.get("line_start", 0)) or 0
                end_line = first.get("end_line", first.get("line_end", start_line)) or start_line

        evidence.append(
            {
                "canonical": canonical,
                "rel_path": rel_path,
                "start_line": start_line,
                "end_line": end_line,
                "via": via,
                "hop": hop,
            }
        )

    return summaries


def _assemble_state(
    query: str,
    visited_summaries: dict[str, str],
    last_judgment: dict | None,
) -> dict:
    """
    组装给决策模型的 state。

    每页只给一句截断后的已读要点，防止 state 过长；同时带上一轮判断，
    让模型能基于上一跳结果决定是否需要关键词补跳。
    """
    return {
        "query": query,
        "read_pages": [
            {"canonical": canonical, "summary": summary}
            for canonical, summary in visited_summaries.items()
        ],
        "visited": list(visited_summaries.keys()),
        "last_judgment": last_judgment or {},
    }


def _build_questions(candidates: list[dict], *, with_choices: bool = True) -> dict:
    """
    构造 DAG 三问。

    Q1/Q2 是 NOUL 概率题，Q3 是下一跳页选择题。三问放在一次 decide 里，
    省请求数；Q3 对 Q1、Q2 的依赖由 navigate 中的 edges 表达。

    候选为空时省略 q3：MULTI_CHOICE 的 criteria 为空字典时 provider 的
    check_request 拦不住（只查“是不是 dict”），发出去模型也没得选，
    不如不发——上层循环会在“无合法候选页”停步。

    W16 修复 2：with_choices=False 用于第 1 跳。第 1 跳的选页由程序按候选池
    相关度直接决定（见 _first_hop_choices），不发 q3 既省 token，也避免
    「模型把起始页出链整体拒掉、直接把题判成证据不足」的 A06 型误判。
    """
    if not candidates or not with_choices:
        return {
            "q1": {
                "type": NOUL,
                "instructions": (
                    "以已读页面要点为限，判断证据是否已经足够回答问题。"
                    "不要使用未读页面的定义，也不要把导航摘要当成最终证据。"
                ),
                "criteria": {
                    "true": "已读页面的信息足以归纳出可靠回答",
                    "false": "已读内容仍缺少关键部分，直接作答会有臆测风险",
                },
            },
            "q2": {
                "type": NOUL,
                "instructions": (
                    "判断是否还有值得继续跳转阅读的页面。"
                    "考虑候选页是否可能补充缺失信息；若候选明显无关则给低概率。"
                ),
                "criteria": {
                    "true": "候选里还有可能补齐缺失信息的页面",
                    "false": "候选与问题无关，继续跳转只是浪费预算",
                },
            },
        }
    return {
        "q1": {
            "type": NOUL,
            "instructions": (
                "以已读页面要点为限，判断证据是否已经足够回答问题。"
                "不要使用未读页面的定义，也不要把导航摘要当成最终证据。"
            ),
            # 协议要求 NOUL 题给出 true/false 两侧判断标准。
            "criteria": {
                "true": "已读页面的信息足以归纳出可靠回答",
                "false": "已读内容仍缺少关键部分，直接作答会有臆测风险",
            },
        },
        "q2": {
            "type": NOUL,
            "instructions": (
                "判断是否还有值得继续跳转阅读的页面。"
                "考虑候选页是否可能补充缺失信息；若候选明显无关则给低概率。"
            ),
            "criteria": {
                "true": "候选里还有可能补齐缺失信息的页面",
                "false": "候选与问题无关，继续跳转只是浪费预算",
            },
        },
        "q3": {
            "type": MULTI_CHOICE,
            "instructions": (
                "从候选页中选择下一跳要读的页面，可多选但最多读 pages_per_hop 个。"
                "只能选择候选集中且尚未访问的页面。"
            ),
            # 协议要求 criteria 是 {候选id: 中文说明} 字典，不是 options 列表。
            "criteria": {
                f"p{i}": _candidate_option_text(candidate)
                for i, candidate in enumerate(candidates)
            },
        },
    }


def _first_hop_choices(
    candidates: list[dict],
    visited: dict,
    budget_left: int,
) -> tuple[list[dict], list[dict]]:
    """W16 修复 2：第 1 跳的程序选页——按候选池相关度顺序取未访问页。

    为什么第 1 跳不问模型：候选池此时只有起始页的出链，模型只看到几句定义，
    实测会整体给低分（A06：q1=0.33、q2=0.06）而停步，起始页读到的证据白读。
    候选顺序已由 _collect_candidates 按 _pool_score 排好（W14），程序取头名即可。
    第二个返回值与 _validate_choices 同形（本路径没有模型选择，故无拒绝项）。
    """
    legal: list[dict] = []
    rejected: list[dict] = []
    for candidate in candidates:
        canonical = candidate.get("canonical")
        if not canonical or canonical in visited:
            continue
        if len(legal) >= max(0, budget_left):
            break
        legal.append(candidate)
    return legal, rejected


def _validate_choices(
    answer: dict,
    candidates: list[dict],
    visited: dict,
    budget_left: int,
) -> tuple[list[dict], list[dict]]:
    """
    校验模型选页结果。

    设计原因：模型输出不能直接信任。必须保证选中页在候选内、未访问、
    且不超过剩余预算；违规项不读，只记 trace，避免错误输入污染 visited。
    """
    by_id = {f"p{i}": c for i, c in enumerate(candidates)}
    by_canonical = {c.get("canonical"): c for c in candidates if c.get("canonical")}

    legal: list[dict] = []
    rejected: list[dict] = []
    seen: set[str] = set()

    for choice in _extract_choices(answer):
        candidate = by_id.get(choice) or by_canonical.get(choice)
        if candidate is None:
            rejected.append({"choice": choice, "reason": "不在候选集"})
            continue

        canonical = candidate.get("canonical")
        if not canonical:
            rejected.append({"choice": choice, "reason": "候选缺少 canonical"})
            continue
        if canonical in visited:
            rejected.append({"choice": choice, "reason": "已访问"})
            continue
        if canonical in seen:
            rejected.append({"choice": choice, "reason": "重复选择"})
            continue
        if len(legal) >= max(0, budget_left):
            rejected.append({"choice": choice, "reason": "预算不足"})
            continue

        legal.append(candidate)
        seen.add(canonical)

    return legal, rejected


def _page_digest(definition: str, body: str | None) -> str:
    """definition + 正文首段合成一页摘要（W5）。

    设计原因：q1（证据是否足够）此前只能看到 100 字定义摘要，模型对
    「这页到底讲清了没有」的判断力不足；W4 之后页面有真实综述
    （WikiPage.summary 建库时写进 pages.summary），把它按句截
    BODY_SUMMARY_CHARS 拼进摘要，决策从「猜」变成「读过」。
    body 为空（旧库 / 无正文页）时返回值与升级前完全一致。
    """
    head = _summarize_definition(definition)
    body_text = (body or "").strip()
    if not body_text:
        return head
    tail = _summarize_definition(body_text, limit=BODY_SUMMARY_CHARS)
    if not tail:
        return head
    return f"{head} {tail}".strip() if head else tail


# 正文首段进摘要的字数上限：综述本身 ≤150 字（schema MAX_SUMMARY），
# 留 200 上限是给按句截断留余量，不额外膨胀 state。
BODY_SUMMARY_CHARS = 200


def _summarize_definition(definition: str, limit: int = 100) -> str:
    """
    把页面定义压成一句导航摘要。

    设计原因：state 里只需要足够判断“这页大概讲什么”，不需要完整定义；
    同时严格限制长度，避免多跳后 state 膨胀。
    """
    text = re.sub(r"\s+", " ", (definition or "")).strip()
    if not text:
        return ""
    parts = re.split(r"(?<=[。！？.!?])\s*", text, maxsplit=1)
    if parts and parts[0]:
        text = parts[0]
    return text[:limit]


def _pool_score(query_norm: str, page: dict, entry: dict, cur_hop: int) -> float:
    """W14 候选排序分：距离分（入池跳数近的出链优先）+ 相关分（字面重叠）。

    相关分 = 查询与「页名+定义」的 _norm 字符集重叠数（零模型）；
    距离分 = -(cur_hop - hop)。滞留衰减（连续 2 跳未被选中）分数 ×0.6。
    """
    name_def = _norm(f"{page.get('canonical', '')}{page.get('definition', '')}")
    overlap = len(set(query_norm) & set(name_def)) if query_norm else 0
    score = float(overlap) - 0.5 * (cur_hop - entry.get("hop", 0))
    if entry.get("missed", 0) >= 2:
        score *= 0.6
    return score


def _age_pool_candidates(candidate_pool: dict, legal: list) -> None:
    """W14 滞留治理：本跳未被选中的池内候选 missed+1；连续 3 跳移出池。

    选中（进 legal 将被读取）的候选 missed 归零；被拒页不进 legal，
    视同未选中。移出防池子无限膨胀（合并候选池的配套约束）。
    """
    chosen = {c["canonical"] for c in (legal or [])}
    for canonical in list(candidate_pool):
        entry = candidate_pool[canonical]
        if canonical in chosen:
            entry["missed"] = 0
            continue
        entry["missed"] = entry.get("missed", 0) + 1
        if entry["missed"] >= 3:
            del candidate_pool[canonical]


def _collect_candidates(
    conn,
    candidate_pool: dict,
    visited: dict,
    missed_terms: list[str],
    limit: int = 16,
    cur_hop: int = 0,
    query: str = "",
) -> list[dict]:
    """
    合并“当前出链池中未访问页”和“上一轮 missed 词补跳页”，去重截断。

    设计原因：导航不应只看当前页出链，否则容易困在局部；但关键词补跳
    必须受控，所以只在上轮模型给出 missed 词时使用，并严格去重限量。

    W14 池治理（用户拍板的合并候选池）：
    - 候选排序 = 距离分（跳数近的出链优先）+ 相关分（页名/定义与查询词
      的 _norm 字面重叠，零模型）；
    - 上跳未选中的候选带滞留衰减：连续 2 跳未选中分数 ×0.6（_pool_score），
      连续 3 跳未选中移出池（_age_pool_candidates，防池子无限膨胀）；
    - limit 16：选项仍按 pages_per_hop 控制实际读取量，选项卡不因池变大而膨胀。
    """
    query_norm = _norm(query or "")
    pool_items: list[dict] = []

    for canonical, entry in candidate_pool.items():
        if not canonical or canonical in visited:
            continue
        entry = entry if isinstance(entry, dict) else {"via": entry, "hop": 0, "missed": 0}
        page = _load_page(conn, canonical)
        if not page:
            page = {
                "canonical": canonical,
                "page_path": canonical,
                "page_type": "",
                "aliases": [],
                "definition": "",
                "body": "",
                "links": [],
                "sources": [],
            }
        page = dict(page)
        page["via"] = entry.get("via", "")
        pool_items.append(
            {
                "canonical": canonical,
                "page": page,
                "definition": page.get("definition", ""),
                "via": page["via"],
                "_score": _pool_score(query_norm, page, entry, cur_hop),
            }
        )

    # 距离+相关分排序：上跳未选页仍留在候选里参与下一跳比选，但排序管住不让它淹没新出链
    pool_items.sort(key=lambda c: -c["_score"])
    candidates = [{k: v for k, v in item.items() if k != "_score"} for item in pool_items[:limit]]

    for canonical, via in _keyword_candidates(conn, missed_terms, visited, limit=limit):
        if len(candidates) >= limit:
            break
        if not canonical or canonical in visited or any(c["canonical"] == canonical for c in candidates):
            continue

        page = _load_page(conn, canonical)
        if not page:
            continue
        page = dict(page)
        page["via"] = via
        candidates.append(
            {
                "canonical": canonical,
                "page": page,
                "definition": page.get("definition", ""),
                "via": via,
            }
        )

    return candidates[:limit]


def _keyword_candidates(conn, missed_terms: list[str], visited: dict, limit: int = 4) -> list[tuple[str, str]]:
    """
    用上一轮 missed 词在 pages 表里做关键词补跳。

    设计原因：多跳导航需要一点“跳出去”的能力，但补跳页仍必须回到 pages
    表中真实存在的页面，因此这里只查 canonical/aliases/definition。
    """
    result: list[tuple[str, str]] = []
    seen: set[str] = set()

    for term in (missed_terms or [])[:6]:
        term = str(term).strip()
        if len(term) < 2:
            continue
        like = f"%{term}%"
        rows = conn.execute(
            """
            SELECT canonical
            FROM pages
            WHERE canonical LIKE ? OR aliases LIKE ? OR definition LIKE ?
            LIMIT 20
            """,
            (like, like, like),
        ).fetchall()

        for row in rows:
            try:
                canonical = row["canonical"]
            except Exception:
                canonical = row[0] if row else None
            if not canonical or canonical in visited or canonical in seen:
                continue
            result.append((canonical, f"keyword:{term}"))
            seen.add(canonical)
            if len(result) >= limit:
                return result

    return result


def _extract_missed_terms(answer: dict) -> list[str]:
    """
    从 Q3 答案中提取 missed 词。

    设计原因：模型可选择输出 missed_terms/missed/keywords，用于下一跳关键词
    补跳；若没输出则不补跳，避免程序臆造关键词。
    """
    if not isinstance(answer, dict):
        return []

    raw = answer.get("missed_terms") or answer.get("missed") or answer.get("keywords") or []
    if isinstance(raw, str):
        raw = re.split(r"[,，;；\s]+", raw)
    if not isinstance(raw, list):
        raw = [raw]

    terms: list[str] = []
    seen: set[str] = set()
    for item in raw:
        term = str(item).strip()
        if not term or term in seen:
            continue
        terms.append(term)
        seen.add(term)
        if len(terms) >= 8:
            break
    return terms


def _extract_choices(answer: dict) -> list[str]:
    """
    从 MULTI_CHOICE 答案中取出 choices。

    设计原因：导航层只信任协议里的 choices 字段；不在 choices 里的概率项
    不会自动变成下一跳选择，避免模型概率输出被误读成显式选择。
    """
    if isinstance(answer, list):
        raw = answer
    elif isinstance(answer, dict):
        raw = answer.get("choices", [])
    else:
        raw = []

    if not isinstance(raw, list):
        raw = [raw]

    choices: list[str] = []
    for item in raw:
        text = str(item).strip()
        if text:
            choices.append(text)
    return choices


def _get_probability(answer: dict) -> float:
    """
    读取 NOUL 答案的概率（P(yes)，0~1）。

    真实接口（2026-11-26 实测 lingdt /v1/systemone）noul 题的答案形状是
    {"type": "noul", "noul": 0.8838}——概率就放在 noul 字段里，与
    kb_wiki / kb_agent / confirm 的读法一致。probability 键作为兼容
    路径保留（历史契约测试用它）。

    设计原因：缺失或异常时按 0 处理，这样调用方会自然走降级路径，
    而不是把异常当成“证据足够”。
    """
    if not isinstance(answer, dict):
        return 0.0

    value = answer.get("noul", answer.get("probability", 0.0))
    try:
        return max(0.0, min(1.0, float(value)))
    except Exception:
        return 0.0


def _merge_usage(total: dict, usage: dict) -> dict:
    """
    递归累加 usage。

    设计原因：不同 provider 的 usage 可能是扁平 token 计数，也可能带子结构；
    递归合并可以在不假设字段名的情况下保留全部用量信息。
    """
    if not isinstance(usage, dict):
        return total

    for key, value in usage.items():
        if isinstance(value, bool):
            total[key] = value
        elif isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value
        elif isinstance(value, dict):
            sub = total.get(key)
            if not isinstance(sub, dict):
                sub = {}
                total[key] = sub
            _merge_usage(sub, value)
        else:
            total[key] = value
    return total


def _candidate_option_text(candidate: dict) -> str:
    """
    生成 MULTI_CHOICE 选项文本：canonical + 定义前 60 字。

    设计原因：模型只需要区分候选页大致主题，不需要完整定义；截断可控制
    prompt 长度，也避免定义文本被误当作证据。
    """
    canonical = candidate.get("canonical", "")
    definition = candidate.get("definition", "") or candidate.get("page", {}).get("definition", "")
    summary = _summarize_definition(definition, 60)
    return f"{canonical}：{summary}" if summary else str(canonical)


def _as_page_ref(candidate: dict) -> PageRef:
    """
    把起始候选还原成 PageRef。

    设计原因：NavState.start_pages 保持与 retriever 一致的 PageRef 类型；
    若注入的 retriever 返回了自定义对象则原样保留，否则用候选信息补一个。
    """
    ref = candidate.get("ref")
    if ref is not None:
        return ref

    page = candidate.get("page", {}) or {}
    return PageRef(
        canonical=candidate.get("canonical", ""),
        page_path=page.get("page_path", candidate.get("canonical", "")),
        page_type=page.get("page_type", ""),
        score=0.0,
        via=candidate.get("via", "retrieve"),
        confidence=1.0,
    )


def _link_target(link: Any) -> str | None:
    """
    把 links 数组中的一项规范成 canonical。

    设计原因：索引表 links 约定为 JSON 数组，但兼容 dict 形式可降低旧数据
    或不同导入器的摩擦；无法识别时返回 None，由调用方忽略。
    """
    if isinstance(link, str):
        return link.strip() or None
    if isinstance(link, dict):
        value = link.get("canonical") or link.get("target") or link.get("page") or link.get("path")
        return str(value).strip() if value else None
    return None


def _decode_json(value: Any, default: Any) -> Any:
    """
    稳健解析 JSON 字段。

    设计原因：pages 表里的 aliases/links/sources 可能是 JSON 字符串，也可能
    已经是 list/dict；解析失败时返回 default，不让单个坏字段中断整次导航。
    """
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return value
    if not isinstance(value, str):
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def _default_retriever(db_path):
    """navigator 的默认起始页粗筛（T28 接线第 2 点）。

    接 kb_wiki_search.page_candidates：文件级命中 -> 导航页面候选
    （直接命中 _wiki/概念|实体 页 + 笔记反向到引用它的页面），零模型调用。
    惰性 import 是为了不让 kb_wiki_search（带 jieba）成为本模块契约测试的硬依赖；
    retriever 参数保留，供评测注入可控候选。
    """
    from kb_wiki_search import page_candidates

    def _retrieve(query: str, limit: int = 10) -> list:
        return page_candidates(query, db_path=db_path, limit=limit)

    return _retrieve