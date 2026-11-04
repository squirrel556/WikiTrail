# -*- coding: utf-8 -*-
# ============== 模块名称：kb_answer（混合检索融合与证据型问答）==============
# 模块名由来：kb = knowledge base（知识库），answer = 回答。本模块是阶段 4 的核心，
# 把阶段 2 的全文检索（KBSearch）与阶段 3 的向量语义检索（KBVectorStore）融合成
# 「混合检索 + 证据型问答」：
#   1. 混合检索编排：并行执行全文检索与向量检索两路召回；
#   2. 融合排序：把两路候选片段按统一评分去重融合——匹配类型得分 + 语义相似度得分 + 来源衰减，
#      权重集中在下方常量区（可调整的排序策略），不让单一通道（链接数或相似度）单独决定排序；
#   3. 证据型回答：从证据片段原文抽取句子拼装答案（抽取式，不生成库外内容），
#      附来源笔记、标题路径、行号与引用编号，可回链核验；
#   4. 证据标注：区分「直接命中 / 双链扩展 / 跨笔记归纳 / 模型推断」四类；
#      证据不足时明确说明「知识库未找到足够依据」；多来源各有侧重时并列展示，不强行合并结论。
# 全程只读 Obsidian 原始笔记，回答只引用库内片段，不掺入模型常识冒充库内事实。
#
# 概念说明（名称由来）：
#   fusion / 融合 —— 把多个检索通道（全文、向量）的候选结果合并去重并统一排序；
#   citation / 引用 —— 回答中每条证据的出处标注（笔记标题、路径、标题路径、行号）；
#   extractive / 抽取式 —— 答案句子直接从原文片段中抽取，不改写不生成，保证可回链核验。

import re
from pathlib import Path

from kb_config import DB_PATH, QDRANT_PATH, VAULT_ROOT
from kb_query import MATCH_TYPE_PRIORITY, KBSearch
from kb_vector import KBVectorStore

# ============== 融合排序权重（可调整的排序策略）==============

# MATCH_TYPE_SCORE：命中类型基础得分（0~1）。
# 标题/文件名/别名命中说明「页面主题直接相关」，得分高于正文命中；
# 全文精确（原文子串）高于全文分词（同义切分）；「双链扩展」是关系推断出的命中，给较低基础分；
# 「语义」命中不靠文本得分（它的得分来自 vec_score）。
MATCH_TYPE_SCORE = {
    "标题": 1.0,
    "文件名": 0.9,
    "别名": 0.8,
    "全文精确": 0.7,
    "全文分词": 0.55,
    "双链扩展": 0.5,
    "语义": 0.0,
}

# W_TEXT_BY_TYPE / W_VECTOR_BY_TYPE：两个检索通道的得分权重，按问题类型区分（可调整的排序策略）。
# 全文通道得分 = MATCH_TYPE_SCORE x 问题词覆盖率（0~1），向量通道得分 = 余弦相似度（0~1），
# 两路加权求和，任何一路都不能单独决定最终排序。
# 简单问题（术语定义类）关键词精确、全文命中可信度高，文本权重占优；
# 语义复杂问题措辞与原文差异大、关键词命中弱（常只命中「AI」等泛化词），向量通道权重占优；
# 多跳问题居中。
W_TEXT_BY_TYPE = {"simple": 1.0, "multi_hop": 1.0, "semantic": 0.8}
W_VECTOR_BY_TYPE = {"simple": 0.8, "multi_hop": 0.9, "semantic": 1.0}

# SOURCE_DECAY：证据来源衰减系数。
# 「双链扩展」得到的证据经过了「页面 -> 空节点 -> 页面」的关系推断（链接是关系线索不是事实证据），
# 打一定折扣，防止关联广（链接多）的页面仅凭扩展量压过直接命中的证据。
SOURCE_DECAY = {
    "直接命中": 1.0,
    "双链扩展": 0.75,
}

# MATCH_TYPE_SHOW_PRIORITY：融合条目「命中类型」的展示优先级（数字越小越优先保留）。
# 在 kb_query.MATCH_TYPE_PRIORITY（标题0/文件名1/别名2/全文精确3/全文分词4）基础上补充
# 「语义」「双链扩展」两类：语义直接命中比双链扩展更接近问题本体，展示时优先。
MATCH_TYPE_SHOW_PRIORITY = {**MATCH_TYPE_PRIORITY, "语义": 5, "双链扩展": 6}

# VECTOR_SCORE_FLOOR：向量命中得分下限（余弦相似度）。
# 低于该值的语义命中视为噪声，不参与融合（bge 模型下无关文本相似度通常在 0.3 以下）。
VECTOR_SCORE_FLOOR = 0.35

# HOPS_BY_QUESTION_TYPE：问题类型 -> 双链扩展跳数。
# 简单问题默认一跳；多跳问题（需要跨多篇笔记找关联）自动加深到两跳（动态扩展，仅多跳问题加深）。
HOPS_BY_QUESTION_TYPE = {
    "simple": 1,
    "multi_hop": 2,
    "semantic": 1,
}

# EVIDENCE_TOP_N：回答引用的证据片段条数上限（引用太多会让答案冗长且稀释重点）。
EVIDENCE_TOP_N = 5

# LLM_ENABLED：LLM 增强开关（默认关，不接付费外部服务）。
# 关闭时回答为纯抽取式；开启后才可能出现「模型推断」类内容。
LLM_ENABLED = False

# CONTRAST_MARKERS：转折/限定标记词（marker = 标记）。
# 证据句子中出现这些词说明原文带条件或提醒，抽取拼装后需提示读者核对原文，避免断章取义。
CONTRAST_MARKERS = ("并非", "不是", "而不是", "注意", "误区", "误解", "慎用", "避免", "但是", "然而", "除非")

# SENTENCE_SPLIT_RE：句子切分正则。名称由来：RE = regular expression（正则表达式）。
# 在中文句末标点（。！？；）后切分句子，(?<=...) 是「后行断言」，标点保留在前一句句尾。
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；])")

# QUESTION_TYPE_LABEL：问题类型的中文展示名（输出给用户看）。
QUESTION_TYPE_LABEL = {
    "simple": "简单",
    "multi_hop": "多跳",
    "semantic": "语义复杂",
}


class KBAnswer:
    """混合检索与证据型问答器。

    名称由来：KB = knowledge base（知识库），Answer = 回答。
    组合两个检索器：KBSearch（全文 + Wiki 关联）与 KBVectorStore（向量语义），
    融合两路结果后从证据片段原文抽取句子作答。
    """

    def __init__(self, db_path: Path = DB_PATH, qdrant_path: Path = None,
                 vault_root: Path = VAULT_ROOT):
        self.db_path = Path(db_path)
        self.qdrant_path = Path(qdrant_path) if qdrant_path else QDRANT_PATH
        self.vault_root = Path(vault_root)
        # searcher：全文检索器（KBSearch 实例，负责问题解析、全文/标题/双链检索）
        self.searcher = KBSearch(self.db_path)
        # vector：向量检索器（KBVectorStore 实例，负责 embedding 与 Qdrant 语义检索）
        self.vector = KBVectorStore(self.db_path, self.qdrant_path)

    def close(self):
        """关闭底层检索器（Qdrant 本地模式持有目录锁，必须显式关闭）。"""
        self.searcher.close()
        self.vector.close()

    # ============== 问答主流程 ==============

    def ask(self, query: str, limit: int = 10, tuning: dict = None,
            retrieval_mode: str = "hybrid", final_limit: int = 10) -> dict:
        """执行「混合检索 -> 融合排序 -> 证据型回答」完整流程。

        参数 query：用户问题；参数 limit：每路检索的召回条数上限。
        参数 tuning：调参覆盖项（来自可视化界面的调参面板），可选，不传（None）时行为不变。
          支持的键（缺项或值为 None 时自动回落到常量区默认值）：
            w_text       —— 覆盖文本通道权重（默认按问题类型取 W_TEXT_BY_TYPE）；
            w_vector     —— 覆盖向量通道权重（默认按问题类型取 W_VECTOR_BY_TYPE）；
            decay_link   —— 覆盖「双链扩展」来源衰减系数（默认 SOURCE_DECAY）；
            vector_floor —— 覆盖向量命中相似度下限（默认 VECTOR_SCORE_FLOOR）；
            hops         —— 覆盖双链扩展跳数（默认按问题类型取 HOPS_BY_QUESTION_TYPE，1 或 2）。
        返回字典：
          query      —— 问题解析结果（关键词、实体线索、问题类型）；
          hops       —— 本次使用的双链扩展跳数；
          path       —— 检索路径摘要（各通道召回条数，用于展示完整检索路径）；
          text_result—— 全文检索原始结果（direct_hits / node_hits / link_expansions）；
          vec_hits   —— 向量检索原始结果；
          fused      —— 融合去重排序后的全部候选（含非证据条目，带得分构成）；
          evidence   —— 用于回答的证据片段（仅证据资格页，前 EVIDENCE_TOP_N 条）；
          answer     —— 证据型回答（句子、引用、回答类型、提示）。
        """
        # 第 1 步：问题解析（复用 KBSearch.parse_query：关键词/精确词/实体线索/问题类型）
        q = self.searcher.parse_query(query)
        # 第 2 步：解析调参覆盖项（tuning 传入时优先用覆盖值），再决定双链扩展跳数（多跳问题自动加深）
        t = self._resolve_tuning(q, tuning)

        # 检索通道由用户选择；每路按候选上限召回，最终结果按文章数截取。
        retrieval_mode = retrieval_mode if retrieval_mode in ("hybrid", "keyword", "semantic") else "hybrid"
        hops = 0  # RAG 只做直接检索；沿笔记链接扩展属于 LLM Wiki 流程。
        text_result = self.searcher.search(query, limit=limit, hops=hops, expand_links=False) if retrieval_mode in ("hybrid", "keyword") else {"direct_hits": [], "node_hits": [], "link_expansions": []}
        vec_hits = self.vector.search(query, limit=limit) if retrieval_mode in ("hybrid", "semantic") else []

        # 第 4 步：融合去重排序（传入调参覆盖项，_fuse 内部按覆盖值加权）
        fused = self._fuse(q, text_result, vec_hits, tuning)
        # 同一文章的多个片段合并成一个最终结果名额；回答证据限定在展示的文章中。
        selected_paths = []
        for hit in fused:
            if hit["is_evidence"] and hit["rel_path"] not in selected_paths:
                selected_paths.append(hit["rel_path"])
            if len(selected_paths) >= max(1, int(final_limit)):
                break
        fused = [h for h in fused if h["rel_path"] in selected_paths]

        # 第 5 步：筛选证据（空节点/目录页等非证据条目保留在 fused 中展示检索路径，但不进回答）
        evidence = [h for h in fused if h["is_evidence"]][:EVIDENCE_TOP_N]

        # 第 6 步：抽取式证据型回答
        answer = self._compose_answer(q, evidence)

        # 检索路径摘要：各通道召回条数（完整路径展示由命令行层负责排版）
        path = {
            "question_type": q["question_type"],
            "question_type_label": QUESTION_TYPE_LABEL[q["question_type"]],
            "hops": hops,
            "retrieval_mode": retrieval_mode,
            "final_limit": max(1, int(final_limit)),
            "candidate_limit": limit,
            "weight_text": t["w_text"],
            "weight_vector": t["w_vector"],
            "text_direct": len(text_result["direct_hits"]),
            "text_nodes": len(text_result["node_hits"]),
            "text_expansions": len(text_result["link_expansions"]),
            "vector_hits": len(vec_hits),
            "vector_effective": len([h for h in vec_hits if h["score"] >= t["vector_floor"]]),
            "fused": len(fused),
            "article_count": len(selected_paths),
            "evidence_used": len(evidence),
        }

        return {
            "query": q,
            "hops": hops,
            "path": path,
            "text_result": text_result,
            "vec_hits": vec_hits,
            "fused": fused,
            "evidence": evidence,
            "answer": answer,
        }

    # ============== 融合排序 ==============

    def _resolve_tuning(self, q: dict, tuning: dict) -> dict:
        """解析调参覆盖项，返回全部生效值（覆盖值优先，缺项回落常量区默认值）。

        名称由来：resolve = 解析/确定，tuning = 调参。把「界面传来的部分覆盖项」
        补全成一套完整的生效参数，后续打分逻辑只看这套生效值，不关心哪些是覆盖的。
        参数 q：问题解析结果（用于按问题类型取默认权重与跳数）；tuning：调参覆盖项（可为 None）。
        返回字典：w_text / w_vector / decay_link / vector_floor / hops 五个生效值。
        """
        # tuning 为 None（命令行调用）或缺项时，逐项回落到常量区默认值
        t = tuning or {}
        # UI 的百分比权重归一化为 0..1；只选单通道时仍以单通道独立排序。
        weight_text = t.get("weight_text")
        weight_vector = t.get("weight_vector")
        if weight_text is not None and weight_vector is not None:
            total = max(float(weight_text) + float(weight_vector), 1.0)
            weight_text, weight_vector = float(weight_text) / total, float(weight_vector) / total
        return {
            # w_text / w_vector：两通道权重，默认按问题类型取 W_TEXT_BY_TYPE / W_VECTOR_BY_TYPE
            "w_text": weight_text if weight_text is not None else (
                float(t["w_text"]) if t.get("w_text") is not None else W_TEXT_BY_TYPE[q["question_type"]]),
            "w_vector": weight_vector if weight_vector is not None else (
                float(t["w_vector"]) if t.get("w_vector") is not None else W_VECTOR_BY_TYPE[q["question_type"]]),
            # decay_link：「双链扩展」来源衰减系数，默认取 SOURCE_DECAY 中的 0.75
            "decay_link": float(t["decay_link"]) if t.get("decay_link") is not None
                          else SOURCE_DECAY["双链扩展"],
            # vector_floor：向量命中相似度下限，默认取 VECTOR_SCORE_FLOOR（0.35）
            "vector_floor": float(t["vector_floor"]) if t.get("vector_floor") is not None
                            else VECTOR_SCORE_FLOOR,
            # hops：双链扩展跳数，默认按问题类型取 HOPS_BY_QUESTION_TYPE（多跳问题自动 2 跳）
            "hops": int(t["hops"]) if t.get("hops") is not None
                    else HOPS_BY_QUESTION_TYPE[q["question_type"]],
        }

    def _fuse(self, q: dict, text_result: dict, vec_hits: list, tuning: dict = None) -> list:
        """把全文检索与向量检索的候选片段融合去重并统一打分排序。

        去重键：(rel_path, start_line)——同一片段被多路命中时合并得分（取各通道最高分），
        同时记录命中通道列表，便于展示检索路径。
        综合得分 = (文本权重 x 文本得分 x 问题词覆盖率 + 语义权重 x 语义得分) x 来源衰减系数。
        问题词覆盖率 = 片段（标题+正文）命中的问题关键词数 / 问题关键词总数——
        只命中「AI」等单个泛化词的文本命中得分被压低，防止泛词标题命中挤掉语义相关证据。
        参数 q：问题解析结果（用其 keywords 与 question_type）；
        参数 text_result：KBSearch.search 的返回值；vec_hits：KBVectorStore.search 的返回值；
        参数 tuning：调参覆盖项（可选，语义同 ask 的 tuning 参数，None 时用常量区默认值）。
        """
        # 解析本次融合使用的生效参数（权重/衰减/相似度下限，覆盖值优先）
        t = self._resolve_tuning(q, tuning)
        merged = {}  # (rel_path, start_line) -> 融合条目

        def absorb(hit: dict, channel: str, source: str, match_type: str, text_score: float, vec_score: float):
            """把一条候选吸收进融合字典（内部函数：channel = 命中通道名，source = 直接命中/双链扩展）。"""
            key = (hit["rel_path"], hit["start_line"])
            entry = merged.get(key)
            if entry is None:
                entry = {
                    "rel_path": hit["rel_path"],
                    "abs_path": hit["abs_path"],
                    "title": hit["title"],
                    "note_type": hit["note_type"],
                    "is_evidence": bool(hit["is_evidence"]),
                    "heading_path": hit["heading_path"],
                    "seq": hit["seq"],
                    "start_line": hit["start_line"],
                    "end_line": hit["end_line"],
                    "text": hit["text"],
                    "match_type": match_type,
                    "source": source,
                    "channels": [],
                    "expand_via": hit.get("expand_via"),
                    "expand_from": hit.get("expand_from"),
                    "text_score": 0.0,
                    "vec_score": 0.0,
                }
                merged[key] = entry
            entry["channels"].append(channel)
            # 命中类型取优先级更高（数字更小）的一种：直接命中永远优先于扩展命中
            if MATCH_TYPE_SHOW_PRIORITY.get(match_type, 9) < MATCH_TYPE_SHOW_PRIORITY.get(entry["match_type"], 9):
                entry["match_type"] = match_type
            # 来源升级：任一通道是直接命中，则整条证据算直接命中（扩展命中不降级直接命中）
            if source == "直接命中":
                entry["source"] = "直接命中"
                entry["expand_via"] = hit.get("expand_via")
            # 各通道得分取最大值（同一片段多次命中不叠加，避免重复计分）
            entry["text_score"] = max(entry["text_score"], text_score)
            entry["vec_score"] = max(entry["vec_score"], vec_score)

        # --- 全文通道：直接命中（match_type = 标题/文件名/别名/全文精确/全文分词）---
        for hit in text_result["direct_hits"]:
            absorb(hit, "全文", "直接命中", hit["match_type"],
                   MATCH_TYPE_SCORE.get(hit["match_type"], 0.5), 0.0)

        # --- 全文通道：空节点扩展命中（经空概念/实体节点入链找到的知识页）---
        for node in text_result["node_hits"]:
            for hit in node["expand_hits"]:
                absorb(hit, "节点扩展", "双链扩展", hit["match_type"],
                       MATCH_TYPE_SCORE.get(hit["match_type"], 0.5), 0.0)

        # --- 全文通道：双链扩展命中（直接命中页沿双链扩展出的相关页）---
        for hit in text_result["link_expansions"]:
            absorb(hit, "双链扩展", "双链扩展", hit["match_type"],
                   MATCH_TYPE_SCORE.get(hit["match_type"], 0.5), 0.0)

        # --- 向量通道：语义命中（相似度低于生效下限的视为噪声丢弃，下限可被 tuning 覆盖）---
        for hit in vec_hits:
            if hit["score"] < t["vector_floor"]:
                continue
            absorb(hit, "向量语义", "直接命中", "语义", 0.0, float(hit["score"]))

        # --- 综合打分：文本得分按问题词覆盖率折算，与语义得分按生效权重加权求和，再乘来源衰减 ---
        w_text = t["w_text"]      # 文本通道生效权重（默认按问题类型，可被 tuning 覆盖）
        w_vector = t["w_vector"]  # 向量通道生效权重（同上）
        terms = q["keywords"]   # 问题内容词（jieba 分词去停用词后），覆盖率的分母
        for entry in merged.values():
            # 问题词覆盖率：片段标题+正文中命中了问题的多少个内容词（0~1）
            hay = (entry["title"] + "\n" + entry["text"]).lower()
            matched = sum(1 for t2 in terms if t2.lower() in hay)
            entry["coverage"] = matched / max(len(terms), 1)
            # 来源衰减：直接命中固定 1.0；双链扩展用生效衰减系数（默认 0.75，可被 tuning 覆盖）
            decay = t["decay_link"] if entry["source"] == "双链扩展" else SOURCE_DECAY["直接命中"]
            entry["score"] = round(
                (w_text * entry["text_score"] * entry["coverage"] + w_vector * entry["vec_score"])
                * decay,
                4,
            )

        # 按综合得分降序；得分相同按命中类型优先级、再按路径稳定排序（保证输出顺序可复现）
        return sorted(
            merged.values(),
            key=lambda e: (-e["score"], MATCH_TYPE_SHOW_PRIORITY.get(e["match_type"], 9),
                           e["rel_path"], e["start_line"]),
        )

    # ============== 证据型回答（抽取式）==============

    @staticmethod
    def _extract_sentences(text: str, terms: list, max_sentences: int = 2) -> list:
        """从片段原文中抽取证据句子（抽取式，不改写原文）。

        规则：按句末标点切句；标题行只去掉行首标题标记后继续抽取（抓取笔记常见
        「标题与正文写在同一行」的情况，不能整行丢弃）；去掉列表符号与表格竖线等行首标记；
        优先取包含查询关键词的句子（关键词命中多的优先），不足时取片段开头句；
        输出保持原文语序，每片段最多 max_sentences 句。
        参数 text：片段完整原文；terms：查询关键词列表；max_sentences：每片段最多抽取句数。
        """
        lowered = [t.lower() for t in terms if t and len(t) >= 2]
        sentences = []
        seen = set()
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            # 去掉行首 Markdown 标题标记（# ~ ######）与引用标记（>）：
            # 若是「标题+正文」同行，正文部分得以保留参与抽取
            s = s.lstrip("#> ").strip()
            for sent in SENTENCE_SPLIT_RE.split(s):
                # 去掉列表符号（- / * ）与表格行首竖线（|）等行首标记，保留句子文字本身
                sent = sent.strip().lstrip("-*• |").strip()
                if len(sent) >= 8 and sent not in seen:
                    seen.add(sent)
                    sentences.append(sent)
        if not sentences:
            return []

        # 按「关键词命中数降序、原文语序升序」取前 max_sentences 句，再还原原文语序输出
        scored = []
        for idx, sent in enumerate(sentences):
            low = sent.lower()
            hits = sum(1 for t in lowered if t in low)
            scored.append((hits, idx, sent))
        top = sorted(scored, key=lambda x: (-x[0], x[1]))[:max_sentences]
        top.sort(key=lambda x: x[1])
        return [sent for _, _, sent in top]

    def _compose_answer(self, q: dict, evidence: list) -> dict:
        """基于证据片段拼装抽取式回答，标注证据类型与引用出处。

        参数 q：问题解析结果；evidence：融合排序后的证据片段列表（仅证据资格页）。
        返回：{answer_type, text, citations, notes}
          answer_type —— 直接命中 / 双链扩展 / 跨笔记归纳 / 证据不足；
          text        —— 拼装的回答文本（每条句子带 [n] 引用编号）；
          citations   —— 引用列表（句子 + 证据类型 + 来源路径 + 标题路径 + 行号 + 得分）；
          notes       —— 提示（多来源并列、来源含转折/限定表述等）。
        """
        # 证据不足：明确说明，不用模型常识冒充库内事实
        if not evidence:
            return {
                "answer_type": "证据不足",
                "text": "知识库未找到足够依据：融合检索未找到与问题相关的证据片段"
                        "（空概念页/空实体页与目录页不作证据）。可尝试更换关键词后重试。",
                "citations": [],
                "notes": [],
            }

        citations = []
        pages = set()        # 引用涉及的不同笔记（跨笔记归纳判定用）
        has_contrast = False  # 是否有证据句子含转折/限定表述
        for ev in evidence:
            sents = self._extract_sentences(ev["text"], q["keywords"] + q["exact_terms"])
            if not sents:
                continue   # 片段无可用句子（如纯表格/代码）则不引用
            # 证据类型：直接命中 / 双链扩展（经空节点或双链关联找到）
            if ev["source"] == "直接命中":
                ev_type = "直接命中"
            else:
                ev_type = "双链扩展"
            citations.append({
                "n": len(citations) + 1,
                "evidence_type": ev_type,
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

        # 回答类型判定（对应红线的四类标注；「模型推断」仅 LLM 开启时出现，当前为抽取式不产生）：
        #   引用 >= 2 篇笔记 -> 跨笔记归纳（多来源综合，不强行合并为单一结论）；
        #   单篇且经扩展找到 -> 双链扩展；否则 -> 直接命中。
        if len(pages) >= 2:
            answer_type = f"跨笔记归纳（综合 {len(pages)} 篇笔记）"
        elif citations[0]["evidence_type"] == "双链扩展":
            answer_type = "双链扩展（经空节点/双链关联找到证据）"
        else:
            answer_type = "直接命中"

        notes = []
        if len(pages) >= 2:
            notes.append("多篇笔记各有侧重，引用按来源并列展示，未强行合并为单一结论。")
        if has_contrast:
            notes.append("来源含转折/限定表述（如「并非」「注意」），请结合原文核对，避免断章取义。")

        # 回答文本：每条引用的句子拼接，句首带 [n] 引用编号
        lines = []
        for c in citations:
            lines.append(f"[{c['n']}] " + " ".join(c["sentences"]))

        return {
            "answer_type": answer_type,
            "text": "\n".join(lines),
            "citations": citations,
            "notes": notes,
        }
