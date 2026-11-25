# -*- coding: utf-8 -*-
# 检索包：把"用户说法"变成"候选枢纽页"。
#
# 为什么叫 kb_retrieval 而不是 kb_query：
#   项目根目录已经有 kb_query.py（现在的检索主入口，服务于"问题 → 原文片段"）。
#   Python 不允许同名模块与包并存，所以新包另起名字，老文件一个字节都不用改。
#
# 与 kb_query.py 的分工：
#   kb_query.py    —— 问题 → 原文证据（回答用）
#   kb_retrieval   —— 说法 → 枢纽页（导航用）
#   两者在 T9 的路由里汇合。

from kb_retrieval.retriever import PageRef, retrieve
from kb_retrieval.confirm import ConfirmResult, has_exact_match
from kb_retrieval.router import RouteResult

# 不在这里 re-export confirm / route 函数：它们与同名子模块冲突，
# 顶层导出会让 `import kb_retrieval.confirm` / `import kb_retrieval.router`
# 拿到函数而不是模块（命名空间遮蔽）。
# 需要函数时用 `from kb_retrieval.confirm import confirm` /
# `from kb_retrieval.router import route`（走 sys.modules，不受影响）。
__all__ = ["PageRef", "retrieve", "ConfirmResult", "has_exact_match", "RouteResult"]
