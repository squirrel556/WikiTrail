# -*- coding: utf-8 -*-
# ============== 模块名称：kb_search.fuse（多通道融合打分）==============
# 融合算法本身**不认识 Wiki**：它只知道「有几个召回通道，每个通道的命中带什么分」。
# 通道由调用方声明（Channel）：
#       全文通道   -> Channel("全文", direct_hits)
#       向量通道   -> Channel("向量语义", vec_hits, match_type="语义", vector=True)
#       （Wiki 侧若也想复用，自行声明一个带衰减的通道，算法不用改一行）
# 这样 RAG 不需要知道「双链扩展」是什么，Wiki 也不需要改融合代码。
#
# 综合得分 = (文本权重 x 文本得分 x 问题词覆盖率 + 语义权重 x 语义得分) x 通道衰减系数
#   - 文本得分来自命中类型（标题 > 文件名 > 别名 > 全文精确 > 全文分词）；
#   - 问题词覆盖率 = 片段里命中的问题词数 / 问题词总数，压掉只命中「AI」这类泛词的高分；
#   - 两路权重按问题类型取值，任何一路都不能单独决定排序。

from dataclasses import dataclass

from kb_search.query import MATCH_TYPE_PRIORITY

# MATCH_TYPE_SCORE：命中类型基础得分（0~1）。
MATCH_TYPE_SCORE = {
    "标题": 1.0,
    "文件名": 0.9,
    "别名": 0.8,
    "全文精确": 0.7,
    "全文分词": 0.55,
    "双链扩展": 0.5,
    "语义": 0.0,
}

# W_TEXT_BY_TYPE / W_VECTOR_BY_TYPE：两通道权重，按问题类型区分（可调整的排序策略）。
# 向量权重是「原值的一半」：jina-v3 对无关片段也能给到 0.4 左右余弦，
# 同量级会把语义略相关但答非所问的片段顶到证据位（37 题企业库复算 26/37 -> 30/37，两折都涨）。
W_TEXT_BY_TYPE = {"simple": 1.0, "multi_hop": 1.0, "semantic": 0.8}
W_VECTOR_BY_TYPE = {"simple": 0.4, "multi_hop": 0.45, "semantic": 0.5}

# SOURCE_DECAY：来源衰减的默认值（通道可用 Channel.decay 单独覆盖）。
SOURCE_DECAY = {
    "直接命中": 1.0,
    "双链扩展": 0.75,
}

# MATCH_TYPE_SHOW_PRIORITY：融合条目「命中类型」的展示优先级（数字越小越优先保留）。
MATCH_TYPE_SHOW_PRIORITY = {**MATCH_TYPE_PRIORITY, "语义": 5, "双链扩展": 6}

# VECTOR_SCORE_FLOOR：向量命中相似度下限，低于该值视为噪声（jina-v3 命中 gold 片段最低 0.222）。
VECTOR_SCORE_FLOOR = 0.25

# TITLE_SPECIFICITY_FLOOR：页面级命中（标题/文件名/别名）的「词在名字里的占比」下限。
# 「标题」类型给的是满分 1.0，但企业库里标题是文档 H1，末尾常带「文档」「项目」这类类别后缀：
# 用「文档」命中「中国中车ERP系统项目技术架构设计文档」和用「开票」命中「开票」不该同分。
# 占比 = 词长 / 标题长，压到 [0.25, 1.0]；占比 0.25 时标题命中约等于「全文精确」。
TITLE_SPECIFICITY_FLOOR = 0.25


def _specificity(term, title) -> float:
    """页面级命中的特异度：词占标题的比例（越接近 1 越说明这个词就是这一页的名字）。"""
    if not term or not title:
        return 1.0
    return max(TITLE_SPECIFICITY_FLOOR, min(1.0, len(term) / max(len(title), 1)))


# TITLE_GENERIC_RATIO：低于这个特异度的页面级命中算「类别词命中」（企业库「文档」在
# 「中国中车ERP系统项目技术架构设计文档」里占 2/17 = 0.12），证据池只给它留一个位子；
# 「项目人员清单」占「中国航天项目人员清单」= 6/11 = 0.55，属于主题词命中，不限制条数
# （清单类问题本来就要一次列好几篇同主题的页）。
TITLE_GENERIC_RATIO = 0.34


@dataclass(frozen=True)
class Channel:
    """一个召回通道：标签 + 命中列表 + 打分口径（融合算法只按这里的声明办事）。"""

    label: str
    hits: object
    match_type: str = None      # 覆盖命中类型（向量通道用「语义」；None = 用命中自带的）
    source: str = "直接命中"      # 来源标签（决定默认衰减）
    decay: float = None         # 通道衰减系数（None = 按 source 取 SOURCE_DECAY）
    vector: bool = False        # 是否为向量通道（决定用 hit["score"] 当语义得分）


def _qtype(parsed) -> str:
    """取问题类型（兼容 ParsedQuery 与历史字典形态）。"""
    return getattr(parsed, "question_type", None) or parsed["question_type"]


def _keywords(parsed) -> list:
    """取问题关键词（兼容 ParsedQuery 与历史字典形态）。"""
    return list(getattr(parsed, "keywords", None) or parsed["keywords"])


def resolve_tuning(question_type: str, tuning: dict = None) -> dict:
    """解析调参覆盖项，返回生效值（覆盖值优先，缺项回落常量区默认值）。

    支持的键：weight_text / weight_vector（界面百分比，二者同时给出时归一化到 0~1）、
    w_text / w_vector（直接给权重）、vector_floor（向量相似度下限）。
    """
    t = tuning or {}
    weight_text = t.get("weight_text")
    weight_vector = t.get("weight_vector")
    if weight_text is not None and weight_vector is not None:
        total = max(float(weight_text) + float(weight_vector), 1.0)
        weight_text, weight_vector = float(weight_text) / total, float(weight_vector) / total
    return {
        "w_text": weight_text if weight_text is not None else (
            float(t["w_text"]) if t.get("w_text") is not None else W_TEXT_BY_TYPE[question_type]),
        "w_vector": weight_vector if weight_vector is not None else (
            float(t["w_vector"]) if t.get("w_vector") is not None else W_VECTOR_BY_TYPE[question_type]),
        "vector_floor": float(t["vector_floor"]) if t.get("vector_floor") is not None
                        else VECTOR_SCORE_FLOOR,
    }


def fuse(parsed, channels, tuning: dict = None) -> list:
    """把各通道候选按 (rel_path, start_line) 去重合并、统一打分排序。

    去重规则：同一片段被多路命中时合并为一条，各通道得分取最大值（不叠加），
    并记录命中通道列表；命中类型取展示优先级更高的一种；来源一旦有「直接命中」就不降级。
    """
    t = resolve_tuning(_qtype(parsed), tuning)
    merged = {}

    for ch in channels:
        decay = ch.decay if ch.decay is not None else SOURCE_DECAY.get(ch.source, 1.0)
        for hit in ch.hits:
            if ch.vector and float(hit["score"]) < t["vector_floor"]:
                continue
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
                    "match_type": ch.match_type or hit["match_type"],
                    "source": ch.source,
                    "channels": [],
                    "expand_via": hit.get("expand_via"),
                    "expand_from": hit.get("expand_from"),
                    "term": hit.get("term"),
                    "terms": [],
                    "generic_terms": [],
                    "text_score": 0.0,
                    "vec_score": 0.0,
                    "decay": 1.0,
                }
                merged[key] = entry
            if ch.label not in entry["channels"]:
                entry["channels"].append(ch.label)
            if MATCH_TYPE_SHOW_PRIORITY.get(ch.match_type or hit["match_type"], 9) < \
                    MATCH_TYPE_SHOW_PRIORITY.get(entry["match_type"], 9):
                entry["match_type"] = ch.match_type or hit["match_type"]
            # 来源升级：任一通道是直接命中，整条算直接命中（扩展命中不降级直接命中）
            if ch.source == "直接命中":
                entry["source"] = "直接命中"
                entry["expand_via"] = hit.get("expand_via")
                entry["decay"] = 1.0
            elif entry["source"] != "直接命中":
                entry["decay"] = decay
            term = hit.get("term")
            if term and term not in entry["terms"]:
                entry["terms"].append(term)
                if _specificity(term, hit["title"]) < TITLE_GENERIC_RATIO:
                    entry["generic_terms"].append(term)
            if ch.vector:
                entry["vec_score"] = max(entry["vec_score"], float(hit["score"]))
            else:
                entry["text_score"] = max(entry["text_score"], MATCH_TYPE_SCORE.get(
                    ch.match_type or hit["match_type"], 0.5))

    terms = _keywords(parsed)
    for entry in merged.values():
        hay = (entry["title"] + "\n" + entry["text"]).lower()
        matched = sum(1 for w in terms if w.lower() in hay)
        entry["coverage"] = round(matched / max(len(terms), 1), 4)
        entry["score"] = round(
            (t["w_text"] * entry["text_score"] * entry["coverage"] + t["w_vector"] * entry["vec_score"])
            * entry["decay"],
            4,
        )

    return sorted(
        merged.values(),
        key=lambda e: (-e["score"], MATCH_TYPE_SHOW_PRIORITY.get(e["match_type"], 9),
                       e["rel_path"], e["start_line"]),
    )
