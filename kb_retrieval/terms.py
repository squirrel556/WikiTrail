# -*- coding: utf-8 -*-
# ============== 模块名称：terms（词项初筛：本地分词 → 关键词/向量两路并行 → 全库兜底精筛）==============
# 模块名由来：term = 词项。用户问句里先抽出"像名称的词"，拿这些词去库里找页面。
#
# 它在整条链路里的位置：
#   问句 → ①本地分词抽名词（不调模型）
#        → ②关键词路（索引/别名精确匹配）与 ③向量路（语义相近）**并行**
#        → 两路合起来就是初筛候选
#        → ④初筛落空/不到位时，才把**全库页面**分批交给决策模型精筛（每批 ≤20 个选项）
#
# 为什么抽词用本地方法而不是问大模型（用户 2026-11-25 明确要求）：
#   项目里本来就有两套本地分词，并且是全库建库时用的同一套：
#     · kb_ingest.candidates.extract_terms —— jieba.posseg + 词性白名单，只留名词性词
#     · kb_ingest.newterms.discover_terms —— 无监督新词发现（内聚度 + 邻接熵）
#   建库时用什么切词，查询时就用什么切——两边口径一致，用户说的词才和页名对得上。
#   让大模型拆词不但慢（每次 10 秒以上）、花钱、还会拆出不存在的词（自造术语），
#   而且和建库口径不一致：库里的页名是 jieba 切的，查询词是模型编的。
#
# 之前的版本叫 mentions（"mention 路"），走的是"让大模型拆 mention"那条路，已废弃：
#   同一个概念出现两种叫法只会让后来的人以为是两条链路。现在统一叫"词项"。

from __future__ import annotations

import json
from dataclasses import dataclass, field

from kb_core.decision.fallback import switch_note as _switch_note
from kb_core.decision.provider import MAX_QUESTIONS_PER_REQUEST, MULTI_CHOICE
from kb_ingest.candidates import extract_terms as extract_nouns
from kb_ingest.index_table import DEFAULT_DB, connect, lookup
from kb_retrieval import vectors
from kb_retrieval.retriever import PageRef, SCORE_INDEX, SCORE_INDEX_WEAK

# 一句话里最多认几个词项：超过这个数量的后半段基本是疑问框架词（怎么/为什么/区别），
# 交给它们去匹配只会引入噪声。
MAX_TERMS = 16

# 每个词项在关键词路上最多取几页（第一页满分，后面降一档）。
TERM_TOP_K = 3

# 向量路的候选分：给 0.6，低于关键词路的满分 1.0、高于图扩展的 0.4。
# 语义相近确实不如字面对上可靠，但比"只是相邻"可信。
SCORE_TERM_VECTOR = 0.6

# 全库精筛时每批多少个选项：决策模型 choice 类题型安全上限 20（SPEC 11.2.1 实测）。
ENTITY_BATCH = 20
# 单次请求最多打包几个问题：引用决策层唯一定义 MAX_QUESTIONS_PER_REQUEST
# （W9 定数 32，证据链见 kb_core.decision.provider 常量注释）；整库 223 页 = 12 批，一次发完。

# 精筛时最多选几页。
DEFAULT_MAX_SELECT = 10

# 候选描述里定义与别名各截多少字：太短模型认不出（定义里常有关键词），太长稀释判断。
DEFINITION_CHARS = 60
ALIAS_CHARS = 40

# 全库精筛的题面。写成"怎么判断"而不是"选最像的"，是因为实测模型在含糊指了下会
# 硬挑一个沾边的（B03 只剩两个错选项时它照样选了其中一个）。
MATCH_INSTRUCTIONS = (
    "下面每一页是知识库里的一个概念或实体。用户这句话想找的，是其中哪一个（或哪几个）？"
    "判断依据：用户通常不写页面原名，而是用别名、用它的用途、或按定义来描述。"
    "只选真正指同一个东西的；只是字面沾边、或者属于同一话题但不是一个概念，都不要选。"
    "确实都不对应就选空集，不要为了凑数硬选。"
)


@dataclass
class TermCandidates:
    """一次词项初筛（或全库精筛）的结果。

    属性：
      terms     —— 从问句里抽出来的词项（本地分词产出，按出现顺序）；
      refs      —— 命中的候选页面（PageRef 列表，已按可信度从高到低）；
      missed    —— 两路都没能对上的词项，供上层显示"这些话库里没找到"；
      used      —— 是否真的调用了决策模型（全库精筛才会是 True）；
      degraded  —— 是否降级（模型不可用时为 True，refs 保留本地两路的结果）；
      reason    —— 降级/跳过原因，供日志与前端显示；
      usage     —— token 用量，没调模型时全 0。
    """

    terms: list[str] = field(default_factory=list)
    refs: list[PageRef] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    used: bool = False
    degraded: bool = False
    reason: str = ""
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


def _loose_tokens(text: str):
    """第二层抽词：jieba 基础分词 + 停用词过滤（WIKI_STOPWORDS 口径，W1 前与 kb_query.parse_query 同源）。

    只留长度 ≥2 的中文词，或含英文字母/数字的短词（MCP、4j）。
    为什么要这一层，而不是只靠词性白名单：
      白名单只收名词，遇到"相似度"这种被切成「相似 + 度」的词就整段丢掉——
      可它恰恰是用户描述 Embedding 时最常说的词。宽松层不判词性，
      只做停用词与长度过滤，把这类词捡回来；代价是偶尔混进动词，
      但初筛本来就要宽进严出（收益见 tests/test_terms.py 的口径）。
    """
    import re

    import jieba

    from kb_wiki_config import WIKI_STOPWORDS

    for token in jieba.cut(text):
        token = token.strip()
        if not token or token in WIKI_STOPWORDS:
            continue
        if len(token) >= 2 or re.search(r"[A-Za-z0-9]", token):
            yield token


def extract_query_terms(query: str, *, limit: int = MAX_TERMS) -> list[str]:
    """从问句里抽词项（本地分词，不调模型），两层叠加。

    参数 query：用户原话；
    参数 limit：最多几个；
    返回：词项列表，保持问句中的顺序、已去重。

    主路 kb_ingest.candidates.extract_terms —— jieba.posseg + 词性白名单 + 用户词典，
      与建库抽词是同一套：用户说的词才可能和页名逐字对上。词典没收录的词
      （「相似度」以前会被切成「相似 + 度」）按项目既定做法补进 domain_terms.txt，
      而不是在代码里放宽词性——放宽词性会把「变成」「好算」这类动词一起吃进来，
      它们在向量路上能匹配到任何东西。
    兜底 _loose_tokens —— 只有当主路一个名词都没抽到时才用（整句是生僻词、
      纯符号夹杂、或用户词典缺失的情况）。宁可先给空，也不要默认塞噪声。
    """
    if not query or not query.strip():
        return []
    nouns = extract_nouns(query)
    source = nouns if nouns else list(_loose_tokens(query))
    out: list[str] = []
    for term in source:
        term = term.strip()
        if term and term not in out:
            out.append(term)
        if len(out) >= limit:
            break
    return out


def keyword_hits(terms: list[str], *, db_path=DEFAULT_DB, limit: int = TERM_TOP_K) -> list[PageRef]:
    """第 1 路：拿每个词项去索引表做名字匹配（正名 + 别名 + 包含）。

    参数 terms：词项列表；
    参数 limit：每个词项最多取几页；
    返回：PageRef 列表（同一页被多个词命中时取最高分）。

    打分：每个词项的第一条命中给满分（词和页名/别名完全对上），其余降一档。
    """
    best: dict[str, PageRef] = {}
    for term in terms:
        rows = lookup(term, db_path, limit=limit)
        for i, row in enumerate(rows):
            score = SCORE_INDEX if i == 0 else SCORE_INDEX_WEAK
            ref = PageRef(
                canonical=row["canonical"],
                page_path=row["page_path"],
                page_type=row["page_type"],
                score=score,
                via="term-index",
            )
            prev = best.get(ref.canonical)
            if prev is None or ref.score > prev.score:
                best[ref.canonical] = ref
    return sorted(best.values(), key=lambda r: (-r.score, r.canonical))


def vector_hits(terms: list[str], names: list, matrix, *, top_k: int = 2, search=None) -> list[PageRef]:
    """第 2 路：拿每个词项去实体向量里找语义相近的页面。

    参数 terms：词项列表；
    参数 names / matrix：vectors.load() 的产出（页面名 + 向量矩阵）；
    参数 top_k：每个词项最多取几个；
    参数 search：编码+检索函数，默认 vectors.search_batch（测试可注入，避免真跑模型）；
    返回：PageRef 列表，via="term-vector"。

    为什么用批量接口：单条编码要跑一次前向（约 430ms），十几个词项就是好几秒，
    批量编码一次就够（实测 12 条 715ms）。
    """
    if not terms or not names:
        return []
    fn = search or vectors.search_batch
    groups = fn(terms, names, matrix, top_k=top_k)
    best: dict[str, PageRef] = {}
    for per_term in groups:
        for canonical, score in per_term:
            ref = PageRef(
                canonical=canonical,
                page_path="",
                page_type="",
                score=round(SCORE_TERM_VECTOR * float(score), 4),
                via="term-vector",
            )
            prev = best.get(canonical)
            if prev is None or ref.score > prev.score:
                best[canonical] = ref
    return sorted(best.values(), key=lambda r: (-r.score, r.canonical))


def merge_hits(groups: list[list[PageRef]]) -> list[PageRef]:
    """把几路的候选合并成一列：同一页取最高分，按分数从高到低。

    合并而不是"关键词路优先、向量路补空"的理由：两路是并行的独立证据，
    关键词路命中不等于向量路没有更好的候选（换个说法的问题恰恰相反）。
    """
    best: dict[str, PageRef] = {}
    for group in groups:
        for ref in group:
            prev = best.get(ref.canonical)
            if prev is None or ref.score > prev.score:
                best[ref.canonical] = ref
            elif prev.page_path == "" and ref.page_path:
                # 向量路不知道路径，关键词路知道：补上，别让后面的读取环节踩空
                prev.page_path = ref.page_path
                prev.page_type = ref.page_type
    return sorted(best.values(), key=lambda r: (-r.score, r.canonical))


def initial_candidates(
    query: str,
    *,
    db_path=DEFAULT_DB,
    vector_path=None,
    top_k: int = 2,
    search=None,
) -> TermCandidates:
    """初筛：本地分词 → 关键词路 + 向量路并行 → 合并。全程不调决策模型。

    参数 query：用户原话；
    参数 db_path：索引库；
    参数 vector_path：实体向量文件（entity_vectors.npz）；不传或读不到就只走关键词路；
    参数 top_k：向量路每个词项取几个；
    参数 search：注入的检索函数（测试用）。
    返回：TermCandidates（used=False，零 token）。

    向量文件缺失时**降级但不报错**：关键词路本身就能兜住大多数精确说法，
    少了向量只是召回窄一点，不该让整个问答失败。理由写在 reason 里，不静默。
    """
    terms = extract_query_terms(query)
    kw = keyword_hits(terms, db_path=db_path)

    vec: list[PageRef] = []
    reason = ""
    if vector_path is not None:
        try:
            names, matrix = vectors.load(vector_path)
            vec = vector_hits(terms, names, matrix, top_k=top_k, search=search)
        except (OSError, KeyError, ValueError) as exc:
            reason = f"实体向量不可用，已降级为只走关键词路：{type(exc).__name__}: {exc}"

    refs = merge_hits([kw, vec])
    hit_names = {r.canonical for r in refs}
    matched_terms = [t for t in terms if any(t in n or n in t for n in hit_names)]
    missed = [t for t in terms if t not in matched_terms]
    return TermCandidates(terms=terms, refs=refs, missed=missed, reason=reason)


def load_entities(db_path=DEFAULT_DB) -> list[dict]:
    """读出全库页面（精筛时当选项池用），带别名与连接数。

    返回：[{canonical, page_path, page_type, degree, definition, aliases}, ...]
    为什么连连接数一起取：作为选项描述里的附加线索——被很多页引用的概念，
    往往是用户真正想找的那个（B06 的"多智能体"就是高连接页）。
    """
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT canonical, page_path, page_type, degree, definition, aliases FROM pages"
        ).fetchall()
    finally:
        conn.close()
    out: list[dict] = []
    for row in rows:
        aliases = row["aliases"]
        if isinstance(aliases, str):
            try:
                aliases = json.loads(aliases or "[]")
            except ValueError:
                aliases = []
        out.append({
            "canonical": row["canonical"],
            "page_path": row["page_path"],
            "page_type": row["page_type"],
            "degree": row["degree"],
            "definition": (row["definition"] or "").strip(),
            "aliases": list(aliases or []),
        })
    return out


def entity_criteria(entities: list[dict]) -> dict[str, str]:
    """把一批页面渲染成决策模型的选项描述（p0/p1/...）。

    每项：页面名 + 类型 + 连接数 + 定义前 60 字 + 别名前 40 字。
    为什么给类型：概念与实体是两类东西，模型能据此排除"把动作当成实体"的误判。
    为什么给连接数：见 load_entities 的注释。
    """
    out: dict[str, str] = {}
    for i, ent in enumerate(entities):
        kind = "实体" if ent.get("page_type") == "entity" else "概念"
        desc = f"《{ent['canonical']}》（{kind}，连接 {ent.get('degree') or 0}）"
        definition = (ent.get("definition") or "").strip()
        if definition:
            desc += f"：{definition[:DEFINITION_CHARS]}"
        alias_str = "、".join(str(a) for a in (ent.get("aliases") or [])[:5])
        if alias_str:
            desc += f"；也叫：{alias_str[:ALIAS_CHARS]}"
        out[f"p{i}"] = desc
    return out


def refine_all_entities(
    query: str,
    *,
    provider=None,
    db_path=DEFAULT_DB,
    batch: int = ENTITY_BATCH,
    max_select: int = DEFAULT_MAX_SELECT,
    terms: list[str] | None = None,
    entities: list[dict] | None = None,
    max_batches: int | None = None,
) -> TermCandidates:
    """兜底精筛：把**全库页面**分批交给决策模型，问"用户问的是其中哪些"。

    参数 query：用户原话（放进 state 的 situation）；
    参数 provider：决策 provider；不传则按配置构造，构造失败算降级；
    参数 batch：每批选项数（默认 20，官方 choice 题型上限）；
    参数 max_select：总最多选几页；
    参数 terms：已知词项，作为附加线索放进 state；
    参数 entities：直接给定选项池（测试用）；不传则读全库；
    参数 max_batches：只跑前几批（调试/省钱用，None = 全跑）。
    返回：TermCandidates（used=True 表示真的调了模型）。

    为什么分批而不是一次全给：223 页远超单次选项上限，而且一次给几百项时模型会
    开始"按字面相似度抽签"。分批后每批只有 20 项，判断质量稳定。
    为什么用 multi-choice 而不是 noul 逐页打分：逐页打分要 223 次判断，模型没有
    跨页比较能力；multi-choice 让它在一小撮同类里挑，符合它的训练方式。
    """
    ents = entities if entities is not None else load_entities(db_path)
    terms = list(terms or [])
    if not ents:
        return TermCandidates(terms=terms, reason="索引库为空，无页面可筛")

    if provider is None:
        from kb_core.config import try_build_provider

        provider, err = try_build_provider()
        if provider is None:
            return TermCandidates(terms=terms, degraded=True,
                                  reason=f"决策模型不可用，已降级为本地两路结果：{err}")

    batches = [ents[i:i + batch] for i in range(0, len(ents), batch)]
    if max_batches is not None:
        batches = batches[:max_batches]

    picked: list[PageRef] = []
    usage = {"input_tokens": 0, "output_tokens": 0}
    provider_name = getattr(provider, "name", "")

    # 一批 20 个选项，但**不逐批发请求**：官方接口单次最多 32 个问题
    # （MAX_QUESTIONS_PER_REQUEST，W9 实测定数），把 12 批当成同一次请求里的
    # 12 个问题，state 只传一遍。
    # 2026-11-25 实测（223 页 / 12 批 / 同一 state）：逐批 6.34 秒、合一 1.36 秒，
    # input_tokens 都是 10,745，选中的页逐项一致。所以只影响延迟，不影响判断。
    groups = [batches[i:i + MAX_QUESTIONS_PER_REQUEST]
              for i in range(0, len(batches), MAX_QUESTIONS_PER_REQUEST)]

    done = 0
    for g, group in enumerate(groups, 1):
        questions = {}
        for j, chunk in enumerate(group):
            questions[f"b{j}"] = {
                "type": MULTI_CHOICE,
                "instructions": MATCH_INSTRUCTIONS,
                "criteria": entity_criteria(chunk),
            }
        state = {"situation": query,
                 "batch": f"第 {done + 1}-{done + len(group)} 批，共 {len(batches)} 批"}
        if terms:
            state["terms"] = terms[:8]
        try:
            resp = provider.decide(state, questions, None)
        except Exception as exc:  # DecisionError 及网络异常统一降级
            note = _switch_note(provider)
            return TermCandidates(terms=terms, refs=picked[:max_select], used=True,
                                  degraded=True,
                                  reason=(f"第 {g} 次调用决策失败，已降级：{type(exc).__name__}: {exc}"
                                          + (f"（{note}）" if note else "")),
                                  usage=usage)
        for key, val in (resp.get("usage") or {}).items():
            try:
                usage[key] = usage.get(key, 0) + int(val)
            except (TypeError, ValueError):
                continue
        answers = resp.get("answers") or {}
        for j, chunk in enumerate(group):
            answer = answers.get(f"b{j}") or {}
            probs = answer.get("probabilities") or {}
            for key in answer.get("choices") or []:
                try:
                    idx = int(str(key)[1:])
                except ValueError:
                    continue
                if not 0 <= idx < len(chunk):
                    continue
                ent = chunk[idx]
                try:
                    conf = float(probs.get(key, 1.0))
                except (TypeError, ValueError):
                    conf = 1.0
                picked.append(PageRef(
                    canonical=ent["canonical"],
                    page_path=ent.get("page_path") or "",
                    page_type=ent.get("page_type") or "",
                    score=1.0,
                    via="term-all",
                    confidence=conf,
                ))
        done += len(group)

    reason = (f"全库精筛：{len(batches)} 批 / {len(ents)} 页"
              if picked else "全库精筛未选中任何页面")
    note = _switch_note(provider)
    if note:
        reason += f"（{note}）"
    return TermCandidates(terms=terms, refs=picked[:max_select], used=True,
                          reason=reason, usage=usage)


def _union(primary: list[PageRef], secondary: list[PageRef]) -> list[PageRef]:
    """按 primary 顺序在前、secondary 补后去重（同页只留第一次出现的）。"""
    seen: set[str] = set()
    out: list[PageRef] = []
    for ref in list(primary) + list(secondary):
        if ref.canonical in seen:
            continue
        seen.add(ref.canonical)
        out.append(ref)
    return out


def resolve_candidates(
    query: str,
    *,
    provider=None,
    db_path=DEFAULT_DB,
    vector_path=None,
    use_model: bool = True,
    use_confirm: bool = False,
    top_k: int = 2,
    max_batches: int | None = None,
) -> TermCandidates:
    """候选页决议：本地两路初筛 →（可选）决策确认 → 全库分批精筛，最后合并。

    用户 2026-11-25 描述的目标流程是三级：本地猜词做关键词/向量初筛 → 没对上的交给决策模型
    → 仍不行就把全库实体分批给决策模型。这个函数就是那条流水线，但**第二级默认关**，
    因为实测它弊大于利（2026-11-25，36 道 Wiki 题、28 道有答案）：

    | 配置 | top1 | 含 gold | 说明 |
    | 本地两路初筛（0 token） | 53.6% | 60.7% | 基线，约 0.4~0.5 秒 |
    | 初筛 + 全库精筛（默认） | 78.6% | 96.4% | 落进精筛的题约 1.1 万 token、6~8 秒 |
    | 初筛 + 决策确认 + 精筛 | 71.4% | 75.0% | 模型在 2~4 个弱候选里几乎总挑一个错页，精筛不再触发 |
    | 初筛 + 确认(仅认字面命中) + 精筛 | 64.3% | 71.4% | 换短路的判据也没救，反而更差 |

    结论：把「确认」当过滤器会**抢答**，把第三级该救的题压住；它只配当省钱的快路，
    且只有模型选中项本身是索引字面命中（正名/别名精确，score=1.0）时才可信。
    所以默认走「初筛 → 精筛 → 合并」，use_confirm=True 可开回三级（留给以后有概率阈值时再评）。

    合并顺序：精筛/确认选中的页在前（模型判过的优先），本地初筛的其余候选补在后面，
    既拿到精筛的召回，也不丢初筛给的线索。

    参数 use_model：False 时只跑第一级（离线/省钱），一次模型都不调。
    返回 TermCandidates；reason 写明停在哪一级、合并了多少候选。
    """
    got = initial_candidates(query, db_path=db_path, vector_path=vector_path, top_k=top_k)
    if not use_model:
        got.reason = got.reason or "只跑本地两路（use_model=False）"
        return got

    usage = {"input_tokens": 0, "output_tokens": 0}
    picked: list[PageRef] = []
    if use_confirm and got.refs:
        from kb_retrieval import confirm as C

        ents = {e["canonical"]: e for e in load_entities(db_path)}
        definitions = {k: (v.get("definition") or "") for k, v in ents.items()}
        aliases = {k: "、".join(str(a) for a in (v.get("aliases") or [])[:5])
                   for k, v in ents.items()}
        res = C.confirm(query, got.refs, provider=provider, enabled=True,
                        definitions=definitions, aliases=aliases,
                        max_candidates=max(2, min(len(got.refs), C.DEFAULT_CANDIDATES)),
                        missed_terms=got.missed)
        if res.degraded:
            # 决策不可用不是「没匹配上」：保留本地结果、如实标降级，不白烧精筛的钱。
            return TermCandidates(terms=got.terms, refs=got.refs, missed=got.missed,
                                  used=True, degraded=True,
                                  reason=f"决策确认降级，保留本地两路结果：{res.reason}",
                                  usage=dict(res.usage))
        for key in usage:
            usage[key] += int((res.usage or {}).get(key, 0) or 0)
        strong = [r for r in res.pages if r.via.endswith("index") and r.score >= 1.0]
        if strong:
            return TermCandidates(terms=got.terms, refs=strong, missed=got.missed,
                                  used=True,
                                  reason=f"初筛 {len(got.refs)} 个候选 → 决策确认字面命中 {len(strong)} 页",
                                  usage=usage)
        # 弱候选上的选择一律不信：只当"模型看过但没把握"，交给精筛重判。
        # 若把它排在精筛结果前面，就会出现"模型挑错页 → 错页排第一"（实测 B06/B07/B08）。
        picked = []

    ref = refine_all_entities(query, provider=provider, db_path=db_path,
                              terms=got.terms, max_batches=max_batches)
    for key in usage:
        usage[key] += int((ref.usage or {}).get(key, 0) or 0)
    merged = _union(picked + list(ref.refs), got.refs)
    missed = got.missed or ref.missed
    if not merged:
        return TermCandidates(terms=got.terms, refs=[], missed=missed,
                              used=True, degraded=ref.degraded,
                              reason=ref.reason or "初筛与全库精筛都没选中页面",
                              usage=usage)
    note = _switch_note(provider)
    return TermCandidates(terms=got.terms, refs=merged, missed=missed,
                          used=True, degraded=ref.degraded,
                          reason=f"本地初筛 {len(got.refs)} 候选 + 全库精筛 {len(ref.refs)} 页"
                                 f" → 合并 {len(merged)} 候选"
                                 + (f"（{note}）" if note else ""),
                          usage=usage)
