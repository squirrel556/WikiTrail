# -*- coding: utf-8 -*-
# ============== 模块名称：kb_search.query（问题解析）==============
# 只做一件纯文本的事：把用户问题切成检索用得上的三种东西——
#   keywords     —— jieba 分词去停用词后的内容词（FTS5 分词召回用）；
#   exact_terms  —— 精确子串检索词（原问题整体 + 关键词，原文 LIKE 用）；
#   question_type—— simple / multi_hop / semantic（只用于选融合权重，不触发任何图扩展）。
# 不查库、不认识「概念页 / 实体页 / 目录页」——那是 Wiki 侧的图谱概念。

import re
from dataclasses import dataclass

# STOPWORDS：查询停用词（stopword = 无检索意义的虚词/疑问词）。
# 从问题中分词后把这些词剔除，避免「什么是」「如何」等噪声词元主导召回。
STOPWORDS = {
    "的", "了", "是", "什么", "哪些", "如何", "怎么", "怎样", "为什么", "吗", "呢",
    "和", "与", "在", "有", "请", "帮我", "一下", "这个", "那个", "是否", "介绍",
    "说说", "告诉", "我想", "知道", "请问", "或者", "还是", "可以", "应该", "需要",
    "关于", "对于", "以及", "及其", "其中", "相关", "没有", "能不能", "会不会",
    # 作答指令词：在「请结合……说明……并注明出处」这类长问句里高频出现却毫无检索意义。
    # 只收「提问腔 + 指令动词」，不收「项目/文档」这类可能真的是主题的词——那种词由
    # retrieve 的文档频率过滤处理（df 过高的词不拿去做标题/文件名匹配）。
    "意思", "含义", "定义", "结合", "说明", "解释", "注明", "出处", "依据",
    "根据", "典型", "做法", "举例", "简述", "概述",
}

# QUOTED_RE：问题里被引号括起来的词（「告警」、"微服务"）——用户明确指出的检索锚点。
# 这类词优先当精确检索词，并在关键词里排最前（FTS5 里最先被考虑）。
QUOTED_RE = re.compile(r"[「“\"']([^」”\"']{1,40})[」”\"']")

# 问题类型识别关键词（按优先级判定，命中即返回）。
# 注意：multi_hop 只影响「文本/向量两路权重怎么配」，不改变「RAG 只做一跳直接检索」这个事实。
QUESTION_TYPE_RULES = [
    ("simple", ("是什么", "什么是", "定义", "含义", "意思", "提到", "有没有", "是否")),
    ("multi_hop", ("关系", "关联", "之间", "联系", "相比", "对比", "区别", "共同", "路径",
                   "哪些", "包括", "涉及", "涵盖", "清单")),
    ("semantic", ("为什么", "如何", "怎么", "怎样", "原理", "原因", "作用", "影响", "建议")),
]

# MATCH_TYPE_PRIORITY：命中类型优先级（数字越小越靠前）。
# 标题/文件名/别名 = 页面主题直接相关；全文精确（原文子串）比全文分词更可信。
MATCH_TYPE_PRIORITY = {
    "标题": 0,
    "文件名": 1,
    "别名": 2,
    "全文精确": 3,
    "全文分词": 4,
}


@dataclass(frozen=True)
class ParsedQuery:
    """问题解析结果（不可变，可安全地在多个检索通道之间传递）。"""

    raw: str
    keywords: tuple
    exact_terms: tuple
    question_type: str
    # anchors：问题里被引号括起来的词（用户明确指出的检索锚点）。检索层用它兜底——
    # 语料支撑度过滤（kb_search.retrieve.core_terms）不删锚点词。
    anchors: tuple = ()

    def as_dict(self) -> dict:
        """转成对外输出的字典形态（命令行/Web 的历史字段名保持不变）。"""
        return {
            "raw": self.raw,
            "keywords": list(self.keywords),
            "exact_terms": list(self.exact_terms),
            "question_type": self.question_type,
        }


def parse(query: str) -> ParsedQuery:
    """解析用户问题（见模块头注释）。参数 query：用户输入的问题或查询词。"""
    import jieba

    raw = query.strip()
    tokens = []
    for t in jieba.cut(raw):
        t = t.strip()
        if not t or t in STOPWORDS:
            continue
        # 保留规则：长度 >= 2 的词，或含英文字母/数字的短词（如 MCP、4j）
        if len(t) >= 2 or re.search(r"[A-Za-z0-9]", t):
            if t not in tokens:
                tokens.append(t)

    # 引号里的锚点词优先（用户已经指明要找什么）
    anchors = []
    for m in QUOTED_RE.finditer(raw):
        a = m.group(1).strip()
        if len(a) >= 1 and a not in anchors:
            anchors.append(a)
    # 锚点词也参与分词召回，排在最前（FTS5 OR 查询里权重最高的是最稀有的词，锚点通常最稀有）
    for a in reversed(anchors):
        if a not in tokens:
            tokens.insert(0, a)

    # 精确检索词：锚点 + 原问题（长度 >= 2）+ 关键词，用于原文子串匹配（术语、缩写的精确查找）
    exact_terms = []
    for a in anchors:
        if a not in exact_terms:
            exact_terms.append(a)
    if len(raw) >= 2:
        exact_terms.append(raw)
    for t in tokens:
        if t not in exact_terms:
            exact_terms.append(t)

    question_type = "simple"
    for qtype, hints in QUESTION_TYPE_RULES:
        if any(h in raw for h in hints):
            question_type = qtype
            break

    return ParsedQuery(
        raw=raw,
        keywords=tuple(tokens),
        exact_terms=tuple(exact_terms),
        question_type=question_type,
        anchors=tuple(anchors),
    )
