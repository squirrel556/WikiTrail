# -*- coding: utf-8 -*-
# ============== 模块名称：retriever（三路召回：名字、语义、链接各找一遍）==============
# 模块名由来：retrieve = 召回。把一个说法变成"可能是它"的一批页面。
#
# 为什么是三路（用户定的分层，每层补另一种的漏）：
#   1. 索引：名字对得上就命中。零成本、最可靠，但只认字面。
#   2. 向量：说法不一样也能撞上（「检索增强」→「RAG」）。但只找候选，不当证据。
#   3. 链接：从命中的页顺着一跳，找到"它旁边的东西"。这一步是图谱独有的——
#      原文检索永远给不出"这两页相邻"这种信息。
#
# 这一层**不判断哪个是对的**：三路合起来去重、按分排序，最后交给决策模型确认。
# 这一点很关键——向量误匹配时，决策模型是最后一道闸；如果这里就替它拍板，
# 误匹配会直接变成错误答案。
#
# 与 kb_query.py 的分工（两者不重复）：
#   kb_query.py   —— 问题 → 原文片段（回答要的证据）
#   本模块        —— 说法 → 枢纽页（导航）
#   T9 的路由会在两者之间做选择。

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kb_ingest.index_table import DEFAULT_DB, _norm, connect, lookup
from kb_retrieval import vectors


@dataclass
class PageRef:
    """一个候选页面。名称由来：page reference，页面引用。

    属性：
      canonical  —— 页面标题（也是双链目标）
      page_path  —— 相对产物根目录的路径（概念/RAG.md）
      page_type  —— concept / entity
      score      —— 0~1，越大越可能是用户要的那页
      via        —— 哪一路找到的：index / vector / graph（排查时用）
      confidence —— 决策模型给该选项的概率（只有 term-all 这一路有；本地召回恒 1.0）
    """

    canonical: str
    page_path: str
    page_type: str
    score: float = 1.0
    via: str = "index"
    confidence: float = 1.0


# 各路的基础分。数字不是精确刻度，只用来表达"谁更可信"：
# 字面对上 > 语义相近 > 只是相邻。
SCORE_INDEX = 1.0
SCORE_INDEX_WEAK = 0.75
SCORE_GRAPH = 0.4


def _rows(db_path) -> dict:
    """把 pages 表读成 {canonical: row}，供图扩展查 links。"""
    conn = connect(db_path)
    try:
        return {r["canonical"]: r for r in conn.execute("SELECT * FROM pages")}
    finally:
        conn.close()


def from_index(query: str, db_path=DEFAULT_DB, *, limit: int = 8) -> list:
    """第 1 路：按名字查索引表。

    第一条给满分（命名完全对得上），后面几条降一档——包含匹配不如精确匹配可靠，
    但也不能不给机会（「检索增强」确实指向 RAG）。
    """
    hits = lookup(query, db_path, limit=limit)
    # 2026-11-21：只有"整句精确命中别名/正名"才给满分（才有资格短路决策）。
    # 长句里抽到一个词块（如「一群 AI 分工协作完成任务」的 AI）也会被 lookup 命中，
    # 但那不是用户整句话要找的东西——给弱分，让它进候选池交决策模型判断。
    q = _norm(query)
    out = []
    for h in hits:
        whole = _norm(h["canonical"]) == q or any(_norm(a) == q for a in h["aliases"])
        out.append(PageRef(
            canonical=h["canonical"],
            page_path=h["page_path"],
            page_type=h["page_type"],
            score=SCORE_INDEX if whole else SCORE_INDEX_WEAK,
            via="index",
        ))
    return out


def from_vector(query: str, names: list, matrix, *, top_k: int = 6,
                min_score: float | None = None, relative: float | None = None) -> list:
    """第 2 路：语义相似度。

    分数直接用余弦值，不额外加权——这一路的可信度本来就由分数本身表达。

    min_score / relative 默认 None（用 vectors 的严格门槛）。决策确认层会显式传 0.0
    拿一个"宽松候选池"：换说法题的正确答案相似度只有 0.4 上下，严格门槛会把它滤光，
    决策模型就没有候选可挑了——而"匹配不了"正是要交给决策的场景。
    """
    out = []
    kw = {}
    if min_score is not None:
        kw["min_score"] = min_score
    if relative is not None:
        kw["relative"] = relative
    for name, score in vectors.search(query, names, matrix, top_k=top_k, **kw):
        out.append(PageRef(canonical=name, page_path="", page_type="", score=score, via="vector"))
    return out


def from_graph(seeds: list, db_path=DEFAULT_DB, *, limit: int = 12) -> list:
    """第 3 路：从命中的页出发，顺着双链走一跳（出链 + 入链）。

    参数 seeds：已经找到的页面（通常取索引路的前几个）；
    参数 limit：最多带回几个邻居。

    为什么只走一跳：两跳之后关系已经松到"同一个知识库"这种程度，
    带回来只会稀释候选。一跳刚好是"直接相关"。
    """
    if not seeds:
        return []

    table = _rows(db_path)
    wanted = []
    for ref in seeds:
        row = table.get(ref.canonical)
        if row is None:
            continue
        # 出链
        import json
        for link in json.loads(row["links"] or "[]"):
            if link in table and link not in wanted:
                wanted.append(link)

    # 入链：谁的双链里写了这些页
    seed_names = {r.canonical for r in seeds}
    for name, row in table.items():
        if name in wanted or name in seed_names:
            continue
        import json
        links = set(json.loads(row["links"] or "[]"))
        if links & seed_names:
            wanted.append(name)

    out = []
    for name in wanted[:limit]:
        row = table[name]
        out.append(PageRef(canonical=name, page_path=row["page_path"],
                           page_type=row["page_type"], score=SCORE_GRAPH, via="graph"))
    return out


def from_terms(
    terms,
    *,
    db_path=DEFAULT_DB,
    vector_path=None,
    top_k: int = 3,
    search=None,
) -> list:
    """第 2b 路：把问句里抽出的**词项**（本地分词产出）两路并行对齐到枢纽页。

    与 from_vector 的区别：from_vector 拿**整句问题**去编码，问句里的问法结构
    （"有什么区别""什么时候用"）会把语义稀释掉；这里每条词项单独走关键词路与向量路，
    送进模型的文本短而干净。实测 B03「让每个词按重要程度分配权重」靠词项「权重」
    字面命中《参数更新》，整句向量反而更低。

    参数 terms：词项列表（kb_retrieval.terms.extract_query_terms 产出）；
    参数 search：可注入的检索函数（测试用）。

    返回 PageRef（via="term-index" / "term-vector"）。仍然只是候选：
    导航结果永不进证据池。
    """
    if not terms:
        return []

    # 延迟导入：terms 模块反过来要 import 本模块的 PageRef，模块级互import 会成环。
    from kb_retrieval.terms import keyword_hits, merge_hits, vector_hits

    hits = keyword_hits(terms, db_path=db_path)
    vp = Path(vector_path) if vector_path else Path(db_path).with_name("entity_vectors.npz")
    if vp.exists():
        try:
            names, matrix = vectors.load(vp)
            hits = merge_hits([hits, vector_hits(terms, names, matrix, top_k=top_k, search=search)])
        except (OSError, KeyError, ValueError):
            # 向量文件损坏不该拖垮整条召回：关键词路已经有候选，如实少一路即可。
            pass
    return hits


def merge(groups: list) -> list:
    """合并多路结果：同名页面只留一条，取最高分，但保留所有来路。

    W3② 修正两件事：
      - confidence 必须带过来（决策模型给的概率，丢了一路就白算了）；
        分数被顶替时 confidence 跟着赢家走——它描述「赢家那个来路」的把握。
      - page_path / page_type 的补齐不依赖「分数上涨」：低分来路（如 term-index）
        也带着元数据，只在字段为空时填，不覆盖已有值。
    """
    best: dict[str, PageRef] = {}
    order: list[str] = []
    for refs in groups:
        for ref in refs:
            cur = best.get(ref.canonical)
            if cur is None:
                best[ref.canonical] = PageRef(ref.canonical, ref.page_path, ref.page_type,
                                              ref.score, ref.via, ref.confidence)
                order.append(ref.canonical)
            else:
                if ref.score > cur.score:
                    cur.score = ref.score
                    cur.confidence = ref.confidence
                if not cur.page_path and ref.page_path:
                    cur.page_path = ref.page_path
                if not cur.page_type and ref.page_type:
                    cur.page_type = ref.page_type
                if ref.via not in cur.via.split("+"):
                    cur.via = f"{cur.via}+{ref.via}"
    return [best[n] for n in order]


def retrieve(
    query: str,
    *,
    db_path=DEFAULT_DB,
    vector_path=None,
    top_k: int = 50,
    use_vector: bool = True,
    auto_build_vectors: bool = True,
    loose: bool = False,
    terms: list | None = None,
) -> list:
    """三路召回主入口，返回按可信度排序的候选页。

    参数 query：用户说法或抽出来的实体词；
    参数 db_path：索引库（库外）；
    参数 vector_path：实体向量文件，默认与索引库同目录；
    参数 top_k：最多返回几个（决策模型的候选上限是 50）；
    参数 use_vector：关掉向量路（调试或没装模型时）；
    参数 auto_build_vectors：向量文件不存在时是否自动生成（首次会慢几秒）；
    参数 loose：宽松模式——放宽向量门槛取满 top_k，供决策确认层挑候选用。
                严格模式下低分候选被滤光，决策模型就没有判断对象了。
    参数 terms：问句抽出的词项（kb_retrieval.terms.extract_query_terms 产出）。
                给了就多跑一路"词项对齐"（from_terms：关键词 + 向量并行）；
                为 None 时行为与旧版完全一致（不额外读向量、不多查索引）。
    """
    r1 = from_index(query, db_path)

    r2 = []
    if use_vector:
        vp = Path(vector_path) if vector_path else Path(db_path).with_name("entity_vectors.npz")
        # W15：不能只判「文件在不在」——综述重写后页数不变，npz 会一直是旧编码，
        # 路 B 拿旧向量对新问题还看不出问题。ensure_fresh 比对内容指纹，变了才重建。
        if auto_build_vectors:
            vectors.ensure_fresh(db_path, vp)
        if vp.exists():
            names, matrix = vectors.load(vp)
            if loose:
                r2 = from_vector(query, names, matrix, top_k=top_k,
                                 min_score=-1.0, relative=0.0)
            else:
                r2 = from_vector(query, names, matrix)

    r3 = from_graph(r1[:5], db_path)

    # 第 2b 路：按词项对齐（只在调用方已经抽过词时启用）。
    r4 = from_terms(terms, db_path=db_path, vector_path=vector_path) if terms else []

    merged = merge([r1, r2, r3, r4])
    merged.sort(key=lambda r: -r.score)
    return merged[:top_k]
