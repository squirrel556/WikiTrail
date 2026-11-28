# -*- coding: utf-8 -*-
# ============== 模块名称：kb_answer（RAG 问答编排）==============
# 本模块只做「编排」，检索与打分的实现全在 kb_search 包里：
#   1. 解析问题        -> kb_search.parse
#   2. 直接命中召回    -> kb_search.direct_hits（全文分词/原文精确/标题/文件名/别名四路，无图扩展）
#   3. 向量语义召回    -> kb_vector.KBVectorStore
#   4. 融合排序        -> kb_search.fuse（通道由这里声明）
#   5. 挑选证据        -> kb_search.rerank（重排模型从候选里挑 5 条；缺模型回退规则选择）
#   6. 证据回补        -> kb_search.expand（small-to-big：命中片段补成整节/前后段）
#   7. 抽取式作答      -> kb_search.compose.compose_answer
#
# 边界（与 LLM Wiki 线互不 import）：
#   - RAG 只做直接检索，**恒 hops=0、不做双链扩展**：「沿双链跳」「空节点枢纽」「目录页选页」
#     是 Wiki 循环的职责（kb_wiki），需要图结构就去找 Wiki 线；
#   - 本模块不 import kb_wiki / kb_agent；kb_search 也不 import kb_query。
#
import sqlite3
from pathlib import Path

from kb_config import DB_PATH, QDRANT_PATH, VAULT_ROOT
from kb_vector import KBVectorStore

from kb_search import Channel, compose_answer, direct_hits, fuse, parse, resolve_tuning
from kb_search.retrieve import core_terms
from kb_search.compose import EVIDENCE_TOP_N, select_evidence
from kb_search.expand import expand_evidence
from kb_search.rerank import Reranker, select_by_rerank
from kb_search.fuse import (  # noqa: F401  （原样转出，供既有调用方/测试继续 import）
    MATCH_TYPE_SCORE,
    MATCH_TYPE_SHOW_PRIORITY,
    SOURCE_DECAY,
    VECTOR_SCORE_FLOOR,
    W_TEXT_BY_TYPE,
    W_VECTOR_BY_TYPE,
)

# QUESTION_TYPE_LABEL：问题类型的中文展示名（输出给用户看）。
QUESTION_TYPE_LABEL = {
    "simple": "简单",
    "multi_hop": "多跳",
    "semantic": "语义复杂",
}

# RETRIEVAL_MODES：支持的检索通道组合（hybrid 双通道 / keyword 只全文 / semantic 只向量）。
RETRIEVAL_MODES = ("hybrid", "keyword", "semantic")


class KBAnswer:
    """RAG 问答编排器：直接检索 + 向量召回 + 融合 + 抽取式作答。"""

    def __init__(self, db_path: Path = DB_PATH, qdrant_path: Path = None,
                 vault_root: Path = VAULT_ROOT):
        self.db_path = Path(db_path)
        self.qdrant_path = Path(qdrant_path) if qdrant_path else QDRANT_PATH
        self.vault_root = Path(vault_root)
        # vector：向量检索器（embedding 与 Qdrant 语义检索）
        self.vector = KBVectorStore(self.db_path, self.qdrant_path)
        # rerank：重排模型（交叉编码器，懒加载——构造不碰模型，第一次打分才建推理会话）
        self.rerank = Reranker()

    def close(self):
        """关闭底层检索器（Qdrant 本地模式持有目录锁，必须显式关闭）。"""
        self.vector.close()

    def _connect(self) -> sqlite3.Connection:
        """打开只读用的 SQLite 连接（按列名取值的 Row 工厂，直接命中召回需要）。"""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    # ============== 问答主流程 ==============

    def ask(self, query: str, limit: int = 10, tuning: dict = None,
            retrieval_mode: str = "hybrid", final_limit: int = 10) -> dict:
        """执行「直接检索 -> 融合排序 -> 证据型回答」。

        参数 query：用户问题；limit：每路召回条数上限；final_limit：最终保留的文章数。
        参数 tuning：调参覆盖项（w_text / w_vector / weight_text / weight_vector / vector_floor）。
           注意：hops、decay_link 这类「扩展」参数在 RAG 线已无意义（恒不扩展），传入会被忽略。
        返回字典（键与历史版本保持一致，界面与命令行无需改动）：
          query / hops（恒 0）/ path / text_result / vec_hits / fused / evidence / answer。
        """
        # 第 1 步：问题解析（关键词、精确词、问题类型；不做实体线索，那是 Wiki 的图谱概念）
        parsed = parse(query)
        # 第 2 步：解析调参覆盖项（权重与向量下限可被界面覆盖）
        t = resolve_tuning(parsed.question_type, tuning)

        # 第 3 步：直接召回——全文四路 + 向量语义；二者互不依赖，可各自单独启用
        mode = retrieval_mode if retrieval_mode in RETRIEVAL_MODES else "hybrid"
        direct = []
        if mode in ("hybrid", "keyword"):
            conn = self._connect()
            try:
                # 语料支撑度过滤：丢掉「一共/前几/给出」这类语料里几乎不出现的提问结构词，
                # 否则 FTS 会把含这些词的片段当稀有命中顶到前面（定义类问题实测被压到 40%）
                parsed = core_terms(conn, parsed)
                direct = direct_hits(conn, parsed, limit=limit)
            finally:
                conn.close()
        vec_hits = self.vector.search(query, limit=limit) if mode in ("hybrid", "semantic") else []

        # 旧信封：node_hits / link_expansions 恒为空列表，只为界面与命令行兼容而保留
        text_result = {
            "query": parsed.as_dict(),
            "direct_hits": direct,
            "node_hits": [],
            "link_expansions": [],
        }

        # 第 4 步：融合去重排序（通道只有「全文」与「向量语义」两条）
        channels = [
            Channel("全文", direct),
            Channel("向量语义", vec_hits, match_type="语义", vector=True),
        ]
        fused = fuse(parsed, channels, tuning)

        # 第 5 步：同一文章的多个片段合并成一个名额；证据限定在展示的文章中
        selected_paths = []
        for hit in fused:
            if hit["is_evidence"] and hit["rel_path"] not in selected_paths:
                selected_paths.append(hit["rel_path"])
            if len(selected_paths) >= max(1, int(final_limit)):
                break
        fused = [h for h in fused if h["rel_path"] in selected_paths]

        # 第 6 步：挑证据。默认走重排模型（用户拍板 2026-11-26：融合候选前 RERANK_POOL 条
        # 逐对打分，取分数前 EVIDENCE_TOP_N 条）；模型缺席、tuning 显式关闭（rerank=False）
        # 或打分失败时，回退规则选择（kb_search.compose.select_evidence：类别词最多占 1 个证据位）。
        rerank_used = False
        evidence = None
        reranker = getattr(self, "rerank", None)
        if reranker is not None and getattr(reranker, "available", False) \
                and (tuning or {}).get("rerank") is not False:
            try:
                evidence = select_by_rerank(query, fused, reranker)
                rerank_used = True
            except Exception:
                evidence = None  # 模型炸了不连累请求：走规则选择
        if evidence is None:
            evidence = select_evidence(fused, EVIDENCE_TOP_N)

        # 第 6.5 步：证据回补（small-to-big）——命中是片段，作答要整节：
        # 把每条证据补成「所属章节」，超长退回「前后各一段」，表格整节不截断。
        # 只回补证据池这 5 条，其余候选保持原片段，上下文只在这一层变大。
        conn = self._connect()
        try:
            evidence = expand_evidence(conn, evidence)
        finally:
            conn.close()

        # 第 7 步：抽取式证据型回答（句子取自原文，带 [n] 引用编号）
        answer = compose_answer(parsed, evidence)

        # 检索路径摘要（字段名与历史版本一致，检索路径展示由界面/命令行层排版）
        path = {
            "question_type": parsed.question_type,
            "question_type_label": QUESTION_TYPE_LABEL[parsed.question_type],
            "hops": 0,
            "retrieval_mode": mode,
            "final_limit": max(1, int(final_limit)),
            "candidate_limit": limit,
            "weight_text": t["w_text"],
            "weight_vector": t["w_vector"],
            "text_direct": len(direct),
            "text_nodes": 0,
            "text_expansions": 0,
            "vector_hits": len(vec_hits),
            "vector_effective": len([h for h in vec_hits if h["score"] >= t["vector_floor"]]),
            "fused": len(fused),
            "article_count": len(selected_paths),
            "evidence_used": len(evidence),
            "evidence_chars": sum(len(str(e.get("text") or "")) for e in evidence),
            "evidence_expanded": sum(1 for e in evidence
                                     if e.get("expand_mode") in ("section", "neighbors")),
            "rerank_used": rerank_used,
        }

        return {
            "query": parsed.as_dict(),
            "hops": 0,
            "path": path,
            "text_result": text_result,
            "vec_hits": vec_hits,
            "fused": fused,
            "hits": fused,  # 界面「其他检索结果」面板读这个键（与 fused 同一份数据）
            "evidence": evidence,
            "answer": answer,
        }


    # ============== 对外检索入口 ==============

    def search_direct(self, query: str, limit: int = 10, note_type: str = None,
                      tag: str = None, dir_prefix: str = None) -> dict:
        """只做直接命中召回（供界面的「全文检索」面板调用，不带图扩展）。

        参数 query：查询词；limit：每类结果上限；note_type/tag/dir_prefix：过滤条件。
        返回：{query, direct_hits, node_hits, link_expansions}——后两项恒为空，仅为界面兼容保留。
        """
        parsed = parse(query)
        conn = self._connect()
        try:
            parsed = core_terms(conn, parsed)
            hits = direct_hits(conn, parsed, limit=limit, note_type=note_type, tag=tag,
                               dir_prefix=dir_prefix)
        finally:
            conn.close()
        return {
            "query": parsed.as_dict(),
            "direct_hits": hits,
            "node_hits": [],
            "link_expansions": [],
        }

