# -*- coding: utf-8 -*-
# ============== 包名称：kb_search（RAG 线自己的检索底座）==============
# 为什么单独成一个包：RAG 这条线只做「直接检索」——
#   解析问题 -> 全文/标题/文件名/别名召回 -> 与向量召回融合排序 -> 抽取式作答。
# 「沿双链扩展」「空节点（概念/实体）枢纽」「目录页选页」是 LLM Wiki 循环的职责，
# 一行都不进这里（边界说明见 docs/notes/rag-wiki-decoupling.md）。
#
# 依赖方向（单向）：本包不 import kb_query / kb_wiki / kb_agent，也不依赖任何模型；
# 只依赖 kb_config（路径与证据资格）与 sqlite3。谁想用检索能力，就 import 本包，
# 而不是反过来伸手进 kb_answer / kb_query 的私有方法。
#
# 模块分工：
#   query.py    —— 问题解析（关键词 / 精确词 / 问题类型），纯文本，不碰数据库；
#   retrieve.py —— 直接命中召回（FTS5 分词 + 原文精确 + 标题/文件名/别名），无图扩展；
#   fuse.py     —— 多通道融合打分（通道由调用方声明，融合算法本身不认识 Wiki）；
#   compose.py  —— 抽取式证据回答（句子直接取自原文，不改写、不生成）。

from kb_search.query import ParsedQuery, parse
from kb_search.retrieve import direct_hits
from kb_search.fuse import Channel, fuse, resolve_tuning
from kb_search.compose import EVIDENCE_TOP_N, compose_answer, extract_sentences

__all__ = [
    "ParsedQuery", "parse",
    "direct_hits",
    "Channel", "fuse", "resolve_tuning",
    "EVIDENCE_TOP_N", "compose_answer", "extract_sentences",
]
