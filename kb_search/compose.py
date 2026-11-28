# -*- coding: utf-8 -*-
# ============== 模块名称：kb_search.compose（抽取式证据回答）==============
# 只从证据片段原文里抽句子拼答案，不改写、不生成、不掺模型常识：
#   1. 按句末标点切句，优先取命中问题词的句子，保持原文语序，每片段最多 2 句；
#   2. 每条证据一个引用编号 [n]，附来源笔记、标题路径、行号，可回链核验；
#   3. 证据不足时明确说「知识库未找到足够依据」，不用常识补白；
#   4. 多篇笔记各有侧重时并列展示，不强行合并成单一结论。

import re

import kb_tables

# EVIDENCE_TOP_N：回答引用的证据片段条数上限（引用太多会让答案冗长且稀释重点）。
EVIDENCE_TOP_N = 5

# EVIDENCE_SAME_TERM_MAX：同一个「页面级命中词」最多占几个证据位。
# 页面级命中（标题/文件名/别名）一次就能带进十几页同分条目，且这些页常常是同一个泛词撞出来的
# （企业库：「文档」命中 25 个标题，都是「…技术架构设计文档」这类 H1 后缀）。证据池只有
# EVIDENCE_TOP_N 个位子，一旦被同词命中占满，真正答得上来的片段即使排在 fused 第 6~10 也被截掉。
# 每个词只给 1 个位子，其余位子留给正文/向量通道自己争。
EVIDENCE_SAME_TERM_MAX = 1

# TITLE_GENERIC_RATIO：与 kb_search.fuse 保持同一定义（词占标题比例低于它算类别词）。
TITLE_GENERIC_RATIO = 0.34


def _is_generic_term(term, title) -> bool:
    """该词是不是「类别词命中的概率高」（词只占标题一小截，如「文档」之于「…技术架构设计文档」）。"""
    if not term or not title:
        return False
    return (len(term) / max(len(title), 1)) < TITLE_GENERIC_RATIO


def select_evidence(fused, limit: int = EVIDENCE_TOP_N) -> list:
    """从融合结果里挑证据：只收证据页，且同一页面级命中词最多占 EVIDENCE_SAME_TERM_MAX 个位子。

    参数 fused：fuse() 的结果（已按综合分排序）；limit：证据条数上限。
    返回：证据条目列表（保持 fused 的相对顺序）。
    """
    picked = []
    seen = {}
    for hit in fused:
        if not hit.get("is_evidence"):
            continue
        terms = list(hit.get("generic_terms") or ())
        if not terms and hit.get("match_type") in ("标题", "文件名", "别名"):
            # 兜底：老结构（没有 generic_terms）时按「词占标题比例」现算，避免类别词霸池
            for t in (hit.get("terms") or []):
                if _is_generic_term(t, hit.get("title")):
                    terms.append(t)
        if terms and hit.get("match_type") in ("标题", "文件名", "别名"):
            keys = [(hit["match_type"], t) for t in terms]
            # 只有当它的每个类别词都已经占满位子时才让位（多词命中的页仍然算独立证据）
            if all(seen.get(k, 0) >= EVIDENCE_SAME_TERM_MAX for k in keys):
                continue
            for k in keys:
                seen[k] = seen.get(k, 0) + 1
        picked.append(hit)
        if len(picked) >= limit:
            break
    return picked

# BOILERPLATE_MARKERS：文档模板行标记。这类行几乎不含答案内容，却因为列名齐全、格式规整
# 很容易被抽句挑中（回补成整节后表格更多，风险更大），进引用后答案就变成一串对问题无用的清单。
BOILERPLATE_MARKERS = ("文档元信息", "文档修订记录", "文档审批栏", "文档版本记录", "修订记录", "审批栏")

# CONTRAST_MARKERS：转折/限定标记词。证据句子含这些词说明原文带条件，需提示读者核对原文。
CONTRAST_MARKERS = ("并非", "不是", "而不是", "注意", "误区", "误解", "慎用", "避免", "但是", "然而", "除非")

# EVIDENCE_SENTENCES：每条证据默认抽几句（片段小，两句足够说清一个点）。
EVIDENCE_SENTENCES = 2

# EVIDENCE_SENTENCES_SECTION：证据被回补成整节时可抽的句数上限。
# 章节比片段大得多（中位 393 字），只给两句容易漏掉定义的后半句或表格结论。
EVIDENCE_SENTENCES_SECTION = 3

# SENTENCE_SPLIT_RE：句子切分正则（正向后行断言，标点保留在前一句句尾）。
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；])")


def _terms_of(parsed) -> list:
    """取抽取用的问题词（关键词 + 精确词，兼容 ParsedQuery 与历史字典形态）。"""
    kw = list(getattr(parsed, "keywords", None) or parsed["keywords"])
    ex = list(getattr(parsed, "exact_terms", None) or parsed["exact_terms"])
    return kw + ex


def _table_sentences(text: str, max_rows: int = 12) -> list:
    """把 HTML 表格逐行还原成「列：值；列：值」的句子（整张表拼成一句没人读得下去）。"""
    rows = kb_tables.table_rows(text)
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    out = []
    for row in body[:max_rows]:
        pairs = []
        for idx, cell in enumerate(row):
            if not cell:
                continue
            key = header[idx] if idx < len(header) else ""
            pairs.append(f"{key}：{cell}" if key else cell)
        if pairs:
            out.append("；".join(pairs))
    return out


def extract_sentences(text: str, terms, max_sentences: int = 2) -> list:
    """从片段原文中抽取证据句子（抽取式，不改写原文）。

    规则：按句末标点切句；行首的 Markdown 标题标记与引用标记去掉后正文照常参与抽取；
    列表符号与表格竖线等行首标记去掉；优先取包含问题词的句子，不足时取片段开头句；
    输出保持原文语序，每片段最多 max_sentences 句。

    表格与模板行的处理（回补成整节后才真正重要）：
      - 表格行排在正文句之后：同样命中时优先用正文，表格行只在正文不足或自己命中问题词时补位；
      - 「文档元信息 / 修订记录 / 审批栏」这类模板行默认不参与抽句（除非问题词正好在里面），
        否则答案会变成「项目名称：…；内容详情：…」这种对问题无用的清单。
    """
    lowered = [t.lower() for t in terms if t and len(t) >= 2]

    def is_noise(sent: str) -> bool:
        if not any(m in sent for m in BOILERPLATE_MARKERS):
            return False
        low = sent.lower()
        return not any(t in low for t in lowered)

    sentences = []
    seen = set()
    table_sents = []
    if kb_tables.has_table(text):
        table_sents = [s for s in _table_sentences(text) if s and not is_noise(s)]
        text = kb_tables.HTML_TABLE_RE.sub("\n", text)
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        s = s.lstrip("#> ").strip()
        for sent in SENTENCE_SPLIT_RE.split(s):
            sent = re.sub(r"<[^>]+>", " ", sent.strip().lstrip("-*• |")).strip()
            if len(sent) >= 8 and sent not in seen and not is_noise(sent):
                seen.add(sent)
                sentences.append(sent)
    # 表格行放最后：正文句先占位，表格行只补位（同分时按出现顺序取，正文自然在前）
    for sent in table_sents:
        if sent not in seen:
            seen.add(sent)
            sentences.append(sent)
    if not sentences:
        return []

    scored = []
    for idx, sent in enumerate(sentences):
        low = sent.lower()
        hits = sum(1 for t in lowered if t in low)
        scored.append((hits, idx, sent))
    top = sorted(scored, key=lambda x: (-x[0], x[1]))[:max_sentences]
    top.sort(key=lambda x: x[1])
    return [sent for _, _, sent in top]


def compose_answer(parsed, evidence: list) -> dict:
    """基于证据片段拼装回答。

    返回：{answer_type, text, citations, notes}
      answer_type —— 直接命中 / 跨笔记归纳（综合 N 篇笔记） / 证据不足；
      text        —— 拼装的回答文本（每句带 [n] 引用编号）；
      citations   —— 引用列表（句子 + 来源路径 + 标题路径 + 行号 + 得分）；
      notes       —— 提示（多来源并列、来源含转折/限定表述等）。
    """
    if not evidence:
        return {
            "answer_type": "证据不足",
            "text": "知识库未找到足够依据：检索未找到与问题相关的证据片段"
                    "（空概念页/空实体页与目录页不作证据）。可尝试更换关键词后重试。",
            "citations": [],
            "notes": [],
        }

    terms = _terms_of(parsed)
    citations = []
    pages = set()
    has_contrast = False
    for ev in evidence:
        # 回补成整节的证据多给一句额度；片段证据保持两句（避免答案被一段话占满）
        max_sents = (EVIDENCE_SENTENCES_SECTION if ev.get("expand_mode") == "section"
                     else EVIDENCE_SENTENCES)
        sents = extract_sentences(ev["text"], terms, max_sentences=max_sents)
        if not sents:
            continue
        citations.append({
            "n": len(citations) + 1,
            "evidence_type": ev["source"],
            "expand_mode": ev.get("expand_mode"),
            "expand_via": ev.get("expand_via"),
            "expand_from": ev.get("expand_from"),
            "title": ev["title"],
            "rel_path": ev["rel_path"],
            "abs_path": ev["abs_path"],
            "heading_path": ev["heading_path"],
            "start_line": ev["start_line"],
            "end_line": ev["end_line"],
            "score": ev["score"],
            "sentences": sents,
        })
        pages.add(ev["rel_path"])
        if any(m in " ".join(sents) for m in CONTRAST_MARKERS):
            has_contrast = True

    if not citations:
        return {
            "answer_type": "证据不足",
            "text": "知识库未找到足够依据：检索到的片段中没有可抽取的证据句子（多为表格/代码等非陈述内容），"
                    "请打开来源笔记原文核对。",
            "citations": [],
            "notes": [],
        }

    if len(pages) >= 2:
        answer_type = f"跨笔记归纳（综合 {len(pages)} 篇笔记）"
    else:
        answer_type = "直接命中"

    notes = []
    if len(pages) >= 2:
        notes.append("多篇笔记各有侧重，引用按来源并列展示，未强行合并为单一结论。")
    if has_contrast:
        notes.append("来源含转折/限定表述（如「并非」「注意」），请结合原文核对，避免断章取义。")

    lines = [f"[{c['n']}] " + " ".join(c["sentences"]) for c in citations]
    return {"answer_type": answer_type, "text": "\n".join(lines), "citations": citations, "notes": notes}
