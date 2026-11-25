# -*- coding: utf-8 -*-
# ============== 模块名称：kb_wiki（LLM Wiki 目录驱动检索问答）==============
# 模块名由来：kb = knowledge base（知识库），wiki = 维基（相互链接的网状知识库，本项目指
# Obsidian 双链知识库）。本模块实现「LLM Wiki」入口的完整流程——与普通 RAG 的区别在于：
# 普通 RAG 是「检索 -> 一次性回答」；LLM Wiki 是「目录选页 -> 读取正文 -> 决策模型按需
# 沿双链扩展 -> 直到证据充分或触顶 -> 回答」的研究式循环，绝不遍历全库正文。
#
# 流程（对应产品需求「LLM Wiki」页面）：
#   1. 读取并解析 Wiki 目录（WiKi/目录.md），把目录条目作为导航入口（标题/路径/类型/摘要）；
#   1.5 概念/实体锚点直达：问题里出现概念/实体名词（纯代码匹配，不调用模型）时，直接从
#       对应的空概念/实体页起步沿双链查找（空页只作导航不作证据），锚点扩展候选排最前，
#       目录候选保留作补充池（见 _match_anchor_pages 与主流程第 2.5 步）；
#   1.6 混合检索旁路：非覆盖性问题额外做一次「全文 + 向量融合检索」（与 RAG 检索同一融合
#       口径），把命中页面作为补充候选并入候选池，弥补目录标题/摘要字面匹配的词汇鸿沟
#       （见 _hybrid_supplement_pages 与主流程第 2.6 步，候选数上限见
#       kb_config.WIKI_HYBRID_SUPPLEMENT_LIMIT）；
#   2. 对「问题 + 精简后的目录候选」调用 LingDT-Decision 决策模型（multi-choice 多选题型），
#      选择相关 Wiki 页面（候选使用稳定页面 ID p1..pN，返回后校验 ID 确在候选集内）；
#   3. 读取所选页面的实际 Markdown 正文（kb_parser.parse_markdown + kb_chunker.build_chunks）；
#   4. 每轮读取正文后调用 LingDT 判断「证据够不够（noul）/ 是否值得继续扩展（noul）/
#      下一批读哪些候选页（multi-choice，DAG 依赖前两问）」；
#   5. 只在需要时沿双链扩展，每个扩展页面记录「由哪个页面、哪条链接（行号）触发」；
#   6. 满足停止条件或达到硬上限后，把已读正文证据交给回答模型（DeepSeek）作答并附引用。
#
# 分工（对应产品需求「回答模型与证据」）：
#   决策模型（LingDT）只做「选页 / 扩展 / 充分性」的结构化决策，不写一个字的回答；
#   回答模型（DeepSeek）只根据已读取的非空正文组织回答，标注 [原文明示]/[跨笔记归纳]/[推断]。
#
# 硬性规则（程序执行，模型判断不能越过）：
#   - 最大跳数 / 每轮页数 / 总页数上限（kb_config.WIKI_* 常量，可按次覆盖）；
#   - 扩展候选必须来自已读页面实际解析出的双链，已访问页面不重复读取；
#   - 候选 ID 与文件路径由程序校验，不允许模型自由生成路径；
#   - 原文证据必须来自实际读取且非空的 Markdown 正文；空概念/实体页只作导航候选，不作证据。
#
# 决策接口协议（/v1/systemone，与厂商无关；地址与模型名在 kb_settings.json / 环境变量里配）：
#   POST {base_url}/v1/systemone，请求体 {model, state, questions, options.dag.edges}；
#   题型四种：choice 单选 / noul 判断（0~1 概率）/ score 打分 / multi-choice 多选（返回 choices 数组）；
#   DAG：edges 的 key 是下游问题 id，depends 是其依赖的上游问题 id，上游答案自动注入下游判断；
#   响应：answers 平铺 + usage（input_tokens/output_tokens）+ errorCode（0 成功，非 0 业务错误
#   带 errorDesc）+ warnings + layers（DAG 分层执行证据）；
#   约束（云端免费期间）：单请求 16K 上下文、32 个问题、255 个选项、DAG 深度 4 层。
# 实现与厂商隔离见 kb_core/decision/；本文件只调 kb_core.decision.calls.lingdt_decide（2026-11-25 迁自 kb_agent）。
#
# 覆盖性问题（「有多少篇 / 全部有哪些 / 所有笔记中」）单独走全量枚举 + 全文扫描核验，
# 不让决策模型抽样选页，也不只取向量 Top-K（见 run_coverage）。

import math
import re
import sqlite3
import time
from pathlib import Path

from kb_config import EVIDENCE_TEXT_LIMIT, is_evidence_page
from kb_wiki_config import (
    WIKI_AGG_EXPAND_PAGES,
    WIKI_AGG_MIN_PAGES,
    WIKI_ANCHOR_BACKLINK_LIMIT,
    WIKI_ANCHOR_DEDUPE_RATIO,
    WIKI_ANCHOR_MAX,
    WIKI_ANCHOR_MAX_TERM_LEN,
    WIKI_ANCHOR_SAME_NAME_MAX,
    WIKI_CANDIDATE_LIMIT,
    WIKI_CHUNK_MAX_CHARS,
    WIKI_CHUNK_VECTOR_RECALL,
    WIKI_CHUNK_WEIGHTS,
    WIKI_COVERAGE_EXCERPT_CHARS,
    WIKI_COVERAGE_EXCERPT_FILES,
    WIKI_COVERAGE_LIST_LIMIT,
    WIKI_EVIDENCE_MAX_CHARS,
    WIKI_EVIDENCE_TOTAL_LIMIT,
    WIKI_EXPAND_PER_PAGE_LIMIT,
    WIKI_EXPAND_POOL_LIMIT,
    WIKI_FTS_FILE_LIMIT,
    WIKI_FTS_PER_TERM_LIMIT,
    WIKI_HYBRID_SUPPLEMENT_LIMIT,
    WIKI_MAX_HOPS,
    WIKI_MAX_PAGES,
    WIKI_MAX_ROUNDS,
    WIKI_NARROW_FULL_SCAN_LIMIT,
    WIKI_NOISE_ABS_MAX,
    WIKI_PAGES_PER_ROUND,
    WIKI_PAGE_MAX_CHARS,
    WIKI_PAGE_MAX_CHUNKS,
    WIKI_OPTION_ANCHOR_MAX,
    WIKI_OPTION_DIR_MIN,
    WIKI_OPTION_FUSION_MIN,
    WIKI_OPTION_ORDER_LIMIT,
    WIKI_BATCH_MAX,
    WIKI_BATCH_SIZE,
    WIKI_RECALL_FTS_LIMIT,
    WIKI_RECALL_VECTOR_LIMIT,
    WIKI_RERANK_WEIGHTS,
    WIKI_RERANK_WEIGHTS_DEFINITION,
    WIKI_RERANK_WEIGHTS_PROPER,
    WIKI_RRF_K,
    WIKI_TOC_DRILL_CHOICES,
    WIKI_TOC_DRILL_MAX_DEPTH,
    WIKI_TOC_FULL_EXPAND_MAX_FILES,
    WIKI_TOC_LEAF_EXPAND_MAX,
    WIKI_TOC_PAGE_LIMIT,
)
from kb_indexer import segment_text
from kb_migrate import MIN_ANCHOR_TERM_LEN
from kb_parser import clean_display_text, parse_markdown, strip_wikilink_markup
from kb_chunker import build_chunks
from kb_citation import compose_with_citations
from kb_graph import LinkGraph
from kb_wiki_search import WikiSearch, parse_terms
from kb_core.decision.calls import lingdt_decide, load_dt_config
from kb_llm import chat_completion, load_llm_config


# ============== 回答模型提示词 ==============

# WIKI_ANSWER_SYSTEM_PROMPT：回答模型（DeepSeek）的系统提示词。
# 沿用 kb_agent.SYSTEM_PROMPT 的动作协议（输出 action=answer 的 JSON、[n] 引用编号），
# 增补「证据依据类型标注」铁律：每条结论标注 [原文明示] / [跨笔记归纳]，确需推断时
# 标注 [推断] 并注明推断依据——对应产品需求「区分原文明示、跨笔记归纳和推断」。
WIKI_ANSWER_SYSTEM_PROMPT = """你是用户 Obsidian 知识库（LLM Wiki）的研究员。你只根据给定的证据原文回答问题。

输出一个 JSON 动作（不要输出 JSON 以外的任何文字）：
{"action":"answer","answer":"基于证据的中文回答","used_evidence":[1,3],"insufficient":false}

铁律：
- 只能使用给定证据的原文内容作答，绝对禁止使用常识或库外知识补充；
- 每条结论句末尾标注证据编号，如 [1][3]；
- 每条结论句必须标注证据依据类型：[原文明示]（单条证据直接支持）或 [跨笔记归纳]（多条证据合并得出）；
- 若不做推断就无法回答，可做最小推断，但必须标注 [推断] 并写明基于哪些证据编号推断，禁止引入库外事实；
- 证据之间有矛盾时并列展示各自说法，不强行合并；
- 若问题指向的名词在知识库里有多个同名实体（证据里出现不同页面的同一名称），
  必须按实体分别列出各自结论并标明所属页面，不得把多个实体的信息合并成一条结论；
- 若证据确实不足，insufficient 设为 true，answer 开头必须写「知识库未找到足够依据」。"""

# 覆盖性问题触发词（统计 / 穷尽类问题不能靠决策模型抽样）。
# 名称由来：coverage = 覆盖率/覆盖性，指需要覆盖全库完整候选集的问题。
COVERAGE_TRIGGER_RE = re.compile(
    r"(多少篇|多少个|共有多少|一共有多少|总共有|总数|全部有?哪些|列出(?:全部|所有)|"
    r"所有(?:的)?(?:笔记|页面|文件|概念|实体|知识页|文章)|都有哪些|统计|清单|"
    r"哪些(?:的)?(?:笔记|页面|文件|概念|实体|知识页|文章)|(?:有哪些|找出|找找|查找|检索|搜索).{0,30}(?:相关|有关|涉及|提及|包含|出现).{0,15}(?:笔记|文章|页面|文件)|"
    r"(?:笔记|页面|文件|概念|实体|知识页|文章)(?:中|里)?有哪些)"
)

# COVERAGE_TERM_RE：从问题中提取「需要核验提及的主题词」（如「提到 RAG 的笔记有哪些」取 RAG）。
COVERAGE_TERM_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9 _-]{0,19}|[\u4e00-\u9fff]{1,10})(?:相关|有关|关联)(?:的)?(?:笔记|文章|页面|文件)?|"
    r"(?:提到|关于|涉及|包含|出现)(?:了)?(.{1,20}?)(?:的|有哪些|多少|[，。；：！？?]|$)|"
    r"(?:与|和)(.{1,20}?)(?:相关|有关|关联)(?:的)?(?:笔记|文章|页面|文件)?"
)

# COVERAGE_MENTION_RE：提及动词门槛（mention = 提及）。
# 只有问题在问「提到/关于某主题」时才需要扫描正文核验提及；
# 纯计数/清单问题（如「有多少篇知识页」）没有核验主题词，
# 不应把整句误当主题词（否则会拿整句去做字面匹配，产生无意义的核验结果）。
COVERAGE_MENTION_RE = re.compile(r"(提到|关于|涉及|包含|出现|讲了|讲到|介绍|谈到|提及|相关|有关|关联)")

# COVERAGE_STOPWORDS：提取主题词时的停用词（无实义的功能词，名称由来：stopword = 停用词）。
COVERAGE_STOPWORDS = {
    "多少", "多少篇", "多少个", "几个", "全部", "所有", "哪些", "什么", "统计", "清单",
    "笔记", "页面", "文件", "概念", "实体", "知识页", "文章", "提到", "关于", "涉及",
    "包含", "出现", "一", "有", "个", "篇", "中", "的", "列举", "出", "有几",
}

# ANCHOR_QUERY_MAX_CHARS：参与锚点匹配的问题文本最大字符数（超出部分直接截断）。
# 名称由来：anchor = 锚点（检索起点），query = 用户提问，max_chars = 最大字符数。
# 为什么需要上限：锚点匹配的做法是「枚举问题文本的全部子串，再逐个查词典」，
# 子串数量随问题长度按平方增长（200 字约 2 万个），真实提问远短于 200 字，
# 设上限可避免极端长文本（如整段粘贴的正文）把一次匹配拖成几秒。
ANCHOR_QUERY_MAX_CHARS = 200

# ANCHOR_LOOKUP_BATCH：查锚点词典时，一条 SQL 的 IN 列表最多带多少个候选子串。
# 名称由来：anchor = 锚点，lookup = 查词典，batch = 一批。
# 为什么要分批：候选子串可能有上千个（问题越长越多），一次 SQL 全带上会撞上
# SQLite 的绑定参数上限（老版本 999，新版本 32766）；分批还能让 SQLite 在一次调用里
# 连续做多次主键查找，比「一个子串一次 Python 往返」快一个数量级。
ANCHOR_LOOKUP_BATCH = 400

# ANCHOR_BACKLINK_FETCH：单个锚点一次最多取回多少条「回链记录」参与排序，默认 200。
# 名称由来：anchor = 锚点，backlink = 回链，fetch = 取回条数。
# 为什么要先取一批再排序：回链排序依赖「正文关键词命中数」和「来源页入度」两个只能在程序里算出的
# 信号；枢纽锚点（如 Agent 实测回链 46 条，百万级库中可达上千条）若全量拉回再排序，代价随规模增长。
# 取前 200 条做排序、再按 WIKI_ANCHOR_BACKLINK_LIMIT（12）入池，使单个锚点的开销恒定。
ANCHOR_BACKLINK_FETCH = 200

# HYBRID_SUPPLEMENT_RECALL：混合检索旁路「单通道」召回的片段条数上限（全文、向量各取这么多）。
# 名称由来：hybrid = 混合检索，supplement = 补充候选，recall = 召回条数。
# 为什么要比最终候选数（WIKI_HYBRID_SUPPLEMENT_LIMIT）大很多：融合结果是「片段级」，
# 同一页面可能有多个片段命中，页面级去重后会缩水，多召回一些片段才能凑够页面级候选。
HYBRID_SUPPLEMENT_RECALL = 20

# DEFINITION_QUERY_RE：定义型问题的识别正则（模块 5 页内位置打分的调节依据）。
# 名称由来：definition = 定义，query = 提问。命中时说明用户问的是「某词是什么意思」，
# 这类问题的答案通常落在页面靠前、带「是指 / 指的是 / 定义为 / 是一种」句式的片段里，
# 因此页内位置信号（WIKI_CHUNK_WEIGHTS["position"]）要给这类片段加分。
DEFINITION_QUERY_RE = re.compile(r"(是什么|什么叫|何谓|定义|含义|指的是|指什么|怎么理解|如何理解)")

# DEFINITION_SENTENCE_MARKS：定义句式的标志短语，用于给「像定义句」的片段加位置分。
# 名称由来：definition sentence marks = 定义句标志。
DEFINITION_SENTENCE_MARKS = ("是指", "指的是", "定义为", "是一种", "是指的", "即指")


def _is_ascii_short_term(term: str) -> bool:
    """判断词条是否为「ASCII 短词」（模块 1 第 2 点的特殊校验对象）。

    名称由来：ascii = ASCII 字符集，short term = 短词条。
    判定口径：长度 ≤ 3 且每一个字符都是 ASCII 字母或数字（如 AI、OA、RAG、GPT）。
    为什么单独对待：中文子串匹配天然精确，而「AI」这样的两个字母会命中大量包含
    这两个字母的无关长词（如 AIManager、persAI），必须叠加「词边界 + 原样大小写」校验。
    """
    return len(term) <= 3 and all(ch.isascii() and ch.isalnum() for ch in term)


def _has_word_boundary(raw: str, word: str) -> bool:
    """在问题原文中按「原样大小写」查找 word，并要求命中位置前后都不是 ASCII 字母/数字。

    名称由来：word boundary = 词边界（正则里的 \\b 概念，手写实现避免额外转义）。
    参数 raw：问题原文；word：词典里的原始写法（如页面标题里的「AI」，保留大小写）。
    返回：True 表示存在一处「前后都是中文/标点/空格或文本首尾」的合法命中。
    为什么要区分大小写：问题里写「ai」通常指拼音或缩写误写，与知识库中的「AI」不是同一个
    实体；只认原样大小写可以避免把「AI」锚点错配到包含「ai」字母的无关位置。
    """
    if not word:
        return False
    pos = raw.find(word)
    while pos >= 0:
        before = raw[pos - 1] if pos > 0 else ""
        after = raw[pos + len(word)] if pos + len(word) < len(raw) else ""
        before_ok = not (before and before.isascii() and before.isalnum())
        after_ok = not (after and after.isascii() and after.isalnum())
        if before_ok and after_ok:
            return True
        pos = raw.find(word, pos + 1)
    return False


def detect_coverage(query: str):
    """判断问题是否为覆盖性问题（统计/穷尽类），并解析统计口径。

    参数 query：用户问题。
    返回：None 表示非覆盖性问题；
          {"kind": "count"|"enum", "note_type": str|None, "term": str|None}
          kind    —— count=问数量，enum=问清单；
          note_type —— 问题限定的笔记类型（概念/实体/知识页），无则统计全库；
          term    —— 需要核验「是否真的提及」的主题词，无则只做文件级枚举。
    """
    if not COVERAGE_TRIGGER_RE.search(query):
        return None
    kind = "count" if re.search(r"(多少|几个|总数|一共有|共有)", query) else "enum"
    note_type = None
    for t in ("知识页", "概念", "实体"):
        if t in query:
            note_type = t
            break
    term = None
    # 只有「提到/关于某主题」类问题才做提及核验；纯计数/清单问题（如「有多少篇知识页」）
    # 没有核验主题词，跳过提及核验，只做文件级枚举（需求第六节）
    if COVERAGE_MENTION_RE.search(query):
        m = COVERAGE_TERM_RE.search(query)
        if m:
            term = next((g for g in m.groups() if g), None)
            if term:
                term = term.strip(" \t\r\n的了，。；：！？?、")
        if term is None:
            # 兜底提取：先把问题里的停用词整段剔除（防止整句连续中文被当成一个词），
            # 再从剩余文本里提取名词性片段，取最长者作为核验主题词
            residual = query
            for w in sorted(COVERAGE_STOPWORDS, key=len, reverse=True):
                residual = residual.replace(w, " ")
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]*|[\u4e00-\u9fff]{2,}", residual)
                     if w not in COVERAGE_STOPWORDS]
            if words:
                term = max(words, key=len)
    return {"kind": kind, "note_type": note_type, "term": (term or "").strip() or None}


# ============== LingDT 决策答案校验 ==============

def validate_dt_answers(questions: dict, answers: dict) -> tuple:
    """按官方文档 4.2 节校验决策答案的完整性与合法性（防止无效候选 ID 混入执行）。

    校验规则：
      1. 每个问题都有对应答案，且 answer.type 与请求一致；
      2. choice：choice 值必须在 criteria 的 key 集合内；
      3. multi-choice：choices 必须是已声明 key 组成的数组（无效项剔除并记录）；
      4. noul：概率必须落在 [0,1]；score：分数落在 [0, 等级数-1]。
    参数 questions：请求中的问题组；answers：响应中的答案平铺。
    返回：(valid_answers, problems)——valid 是剔除无效项后的答案，problems 是问题描述列表。
    """
    valid = {}
    problems = []
    for qid, q in questions.items():
        ans = answers.get(qid)
        if not isinstance(ans, dict):
            problems.append(f"问题 {qid} 缺少答案")
            continue
        if ans.get("type") != q.get("type"):
            problems.append(f"问题 {qid} 答案类型 {ans.get('type')} 与请求 {q.get('type')} 不一致")
            continue
        qtype = q.get("type")
        if qtype == "choice":
            choice = ans.get("choice")
            if isinstance(choice, str) and choice in (q.get("criteria") or {}):
                valid[qid] = ans
            else:
                problems.append(f"问题 {qid} 的 choice 值 {choice!r} 不在候选集内（无效候选 ID，已丢弃）")
        elif qtype == "multi-choice":
            allowed = set((q.get("criteria") or {}).keys())
            choices = [c for c in (ans.get("choices") or []) if c in allowed]
            dropped = [c for c in (ans.get("choices") or []) if c not in allowed]
            if dropped:
                problems.append(f"问题 {qid} 含无效候选 ID {dropped}（已丢弃）")
            valid[qid] = {**ans, "choices": choices}
        elif qtype == "noul":
            prob = ans.get("noul")
            if isinstance(prob, (int, float)) and 0 <= prob <= 1:
                valid[qid] = ans
            else:
                problems.append(f"问题 {qid} 的 noul 概率 {prob!r} 越界")
        elif qtype == "score":
            score = ans.get("score")
            levels = len(q.get("criteria") or [])
            if isinstance(score, (int, float)) and 0 <= score <= max(levels - 1, 0):
                valid[qid] = ans
            else:
                problems.append(f"问题 {qid} 的 score 分数 {score!r} 越界")
        else:
            problems.append(f"问题 {qid} 类型 {qtype!r} 不受支持")
    return valid, problems


# ============== LLM Wiki 主流程 ==============

class KBWikiAgent:
    """LLM Wiki 目录驱动检索问答器。

    名称由来：KB = knowledge base（知识库），Wiki = 双链维基知识库。
    组合三个角色：目录（导航入口）+ LingDT（选页/扩展/充分性决策）+ DeepSeek（回答）。
    复用 KBAnswer 的混合检索（仅用于目录缺失回退与覆盖性核验辅助），不改动其现有逻辑。
    """

    def __init__(self, engine):
        # engine 只提供底座资源：索引库路径 + 向量检索器（KBVectorStore）。
        # 检索/融合/图结构/引用校验全部由 Wiki 线自己的模块承担：
        #   kb_wiki_search.WikiSearch —— 四路直接命中 + 向量 + 自带融合打分
        #   kb_graph.LinkGraph        —— 出链 / 回链 / 入度
        #   kb_citation               —— 引用校验（与 RAG 线同一套红线，各自调用）
        self.engine = engine
        self.db_path = Path(engine.db_path)
        self.retrieval = WikiSearch(self.db_path, getattr(engine, "vector", None))
        self.graph = LinkGraph(self.db_path)
        # _vec_chunk_cache：本次问答的「片段向量相似度」缓存，结构 (rel_path, seq) -> 余弦分。
        # 名称由来：vec = vector（向量），chunk = 片段，cache = 缓存。
        # 作用：页内片段打分（_score_chunk）要用「问题向量与该片段的相似度」这项信号，
        # 一次问答只做一次向量检索（_chunk_vector_scores），多轮读页共用同一张查找表，
        # 避免每页、每轮都重新嵌入问题。None 表示本次问答还没算过。
        self._vec_chunk_cache = None
        # _anchor_notes：同名实体消歧的轨迹提示（由 _match_anchor_pages 填充、run_events 读出）。
        # 名称由来：anchor notes = 锚点提示。每次调用 _match_anchor_pages 都会重置。
        self._anchor_notes = []
        # _content_hits_cache：正文命中统计的问答内缓存，结构 (query, {rel_path: (n, ks)})。
        # 名称由来：content hits = 正文命中，cache = 缓存。作用：模块 2 要求一次问答内
        # 只算一次正文命中——决策循环最多 5 轮，每轮都会调 _content_hits，缓存后第 2~5 轮不再查库。
        self._content_hits_cache = None

    # ============== 覆盖性问题：全量枚举 + 全文扫描核验 ==============

    @staticmethod
    def _match_line_excerpt(text: str, term: str, first_line: int) -> tuple:
        """从片段原文中取出「命中行」并截成摘录（模块 5 第 5 点）。

        名称由来：match line = 命中行（片段里出现主题词的那一行），excerpt = 摘录。
        为什么统计型问题用命中行而不是整段正文：统计问题的价值是「哪几篇提到了这个词」，
        一行摘录就足以让用户回链核对；整段正文只会把证据体量放大十倍却无额外信息。
        参数 text：片段原文（索引库 chunks 表的 text 列）；term：主题词；
              first_line：该片段首行在原文件中的行号（未裁剪片段的行号是精确值）。
        做法：先按换行逐行找第一处包含 term 的行；一行都没有时（FTS 按词元匹配，
              与子串匹配口径不同，可能整段都找不到肉眼可见的该词），取第一处非空行作代表行。
        返回 (摘录文字, 原文件行号)：摘录去掉首尾空白，超过 WIKI_COVERAGE_EXCERPT_CHARS（120）字截断。
        """
        lines = text.splitlines()
        idx, raw = 0, ""
        for i, ln in enumerate(lines):
            if term and term in ln:
                idx, raw = i, ln
                break
        else:
            # 没找到字面命中行：取片段第一处非空行（行号仍精确，正文内容可回链核对）
            for i, ln in enumerate(lines):
                if ln.strip():
                    idx, raw = i, ln
                    break
        excerpt = raw.strip()
        if len(excerpt) > WIKI_COVERAGE_EXCERPT_CHARS:
            # 保留 119 字 + 1 个省略号，保证单条严格不超过 120 字
            excerpt = excerpt[:WIKI_COVERAGE_EXCERPT_CHARS - 1] + "…"
        return excerpt, first_line + idx

    def run_coverage(self, query: str, detect: dict) -> dict:
        """覆盖性问题专用流程：完整枚举候选集并核验提及，不经决策模型抽样。

        流程（对应产品需求第六节）：
          1. 用索引库 files 表全量枚举（可从 Markdown 重建 -> 完整可核验）；
          2. 若问题要求确认「正文是否真的提到某主题」，扫描全部候选正文（chunks.text）核验；
          3. 区分四类提及：正文提及 / 标题提及 / 双链提及 / 目录摘要提及，分别列来源；
          4. 报告统计口径；字面匹配无法证明语义完整性时，明确标注「当前检索到的结果」。
        答案文本由程序基于枚举事实拼装（计数/清单不需要生成式归纳，避免模型数错数）。
        """
        trace = [{"stage": "入口", "items": ["LLM Wiki（覆盖性问题：全量枚举核验，不经决策模型抽样）"]}]
        con = sqlite3.connect(str(self.engine.db_path))
        con.row_factory = sqlite3.Row

        note_type = detect["note_type"]
        term = detect["term"]
        names_only = bool(re.search(r"(只要|只需|只用|仅需|仅要).{0,8}(名字|名称|标题)", query))

        # ---- 第 1 步：文件级全量枚举（统计类问题预聚合）----
        # 预聚合改造说明：旧版无条件把 files 全表行拉进内存（rows = 全表 fetchall），
        # 百万级库下一次统计就要构造上百万个 Row 对象。现改为：
        #   1) 计数一律走 COUNT 聚合（库内完成，内存与全库规模无关）；
        #   2) 只有「无主题词的清单枚举」才取逐条明细，且受 WIKI_COVERAGE_LIST_LIMIT 截断
        #      （截断只影响文本展示，统计数字始终来自全量聚合值）。
        # 证据资格判定口径与 kb_config.is_evidence_page 一致：
        #   有正文（is_empty=0）且不是目录页（note_type<>'目录'）。
        if note_type:
            scope_txt = f"仅「{note_type}」类型"
            total = con.execute(
                "SELECT COUNT(1) FROM files WHERE note_type=?", (note_type,)).fetchone()[0]
            evidence_total = con.execute(
                "SELECT COUNT(1) FROM files WHERE note_type=? AND is_empty=0 AND note_type<>'目录'",
                (note_type,)).fetchone()[0]
        else:
            scope_txt = "全部笔记"
            total = con.execute("SELECT COUNT(1) FROM files").fetchone()[0]
            evidence_total = con.execute(
                "SELECT COUNT(1) FROM files WHERE is_empty=0 AND note_type<>'目录'").fetchone()[0]
        # 清单明细行：仅「无主题词 + 清单枚举」需要；LIMIT 直接写在 SQL 里，
        # 百万级库也只返回前 WIKI_COVERAGE_LIST_LIMIT 行
        list_rows = []
        if not term and detect["kind"] == "enum":
            list_sql = ("SELECT rel_path, abs_path, title, note_type, is_empty FROM files "
                        "WHERE note_type=? ORDER BY rel_path LIMIT ?" if note_type
                        else "SELECT rel_path, abs_path, title, note_type, is_empty FROM files "
                             "ORDER BY rel_path LIMIT ?")
            list_params = ((note_type, WIKI_COVERAGE_LIST_LIMIT) if note_type
                           else (WIKI_COVERAGE_LIST_LIMIT,))
            list_rows = con.execute(list_sql, list_params).fetchall()
        trace.append({"stage": "文件级枚举", "items": [
            f"范围：{scope_txt}；枚举来源：索引库 files 表全量聚合（可从 Markdown 重建，完整可核验）",
            f"共 {total} 个文件，其中有正文证据资格 {evidence_total} 篇（空概念/实体页与目录页无证据资格）",
        ]})

        # ---- 第 2 步：主题词提及核验（四类提及分开统计）----
        body_hits, title_hits, link_hits, dir_hits = [], [], [], []
        matched_pages = {}
        if term:
            like = f"%{term}%"
            # 正文提及核验改走 chunks_fts（FTS5 分词倒排索引），与 _content_hits 同一查询口径：
            # text_seg: 列限定只算正文命中 + segment_text 分词短语（与建库写入 text_seg 的口径一致）。
            # 旧写法 chunks.text LIKE '%term%' 在百万级库上是全表扫描，而统计类问题必然触发一次。
            # 证据资格条件（is_empty=0 且非目录页）直接下推到 SQL，避免 Python 侧
            # 再建一张百万级的 eligible 字典做二次过滤。
            phrase = 'text_seg:"' + segment_text(term).replace('"', "") + '"'
            # 窗口函数取「每个文件的第一处命中行原文」：模块 5 第 5 点要求统计/穷尽型问题的证据
            # 用「命中行摘录」而不是整段正文。这里用 ROW_NUMBER() OVER (PARTITION BY f.id
            # ORDER BY c.start_line) 给每个文件的命中片段按行号编号，外层只取 rn=1（第一处），
            # COUNT(*) OVER (PARTITION BY f.id) 同时算出该文件的命中片段总数 n——
            # 两者与旧版 MIN(c.start_line)/COUNT(*) 的口径完全一致，只是顺带把首处命中的 c.text 取回来，
            # 不需要再对每个文件补一次「按文件查首行」的单行查询（避免 N+1）。
            body_hits = con.execute(
                "SELECT rel_path, abs_path, title, note_type, first_line, n, text FROM ("
                "  SELECT f.rel_path, f.abs_path, f.title, f.note_type, c.start_line AS first_line,"
                "         c.text AS text,"
                "         COUNT(*) OVER (PARTITION BY f.id) AS n,"
                "         ROW_NUMBER() OVER (PARTITION BY f.id ORDER BY c.start_line) AS rn"
                "  FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                "  JOIN files f ON f.id = c.file_id "
                "  WHERE chunks_fts MATCH ? AND f.is_empty = 0 AND f.note_type <> '目录'"
                ") WHERE rn = 1 ORDER BY rel_path", (phrase,)).fetchall()
            title_hits = con.execute(
                "SELECT rel_path, abs_path, title, note_type FROM files "
                "WHERE (title LIKE ? OR rel_path LIKE ?) AND is_empty = 0 AND note_type <> '目录' "
                "ORDER BY rel_path", (like, like)).fetchall()
            link_hits = con.execute(
                "SELECT sf.rel_path AS src_path, sf.abs_path AS src_abs, sf.title AS src_title, "
                "l.target_name, l.line_no FROM links l JOIN files sf ON sf.id=l.file_id "
                "WHERE (l.target_name LIKE ? OR IFNULL(l.alias, '') LIKE ?) "
                "AND sf.is_empty = 0 AND sf.note_type <> '目录' "
                "ORDER BY sf.rel_path, l.line_no", (like, like)).fetchall()
            # 目录摘要提及：直接扫描目录页原文行（摘要写在目录条目里）
            dir_row = con.execute(
                "SELECT rel_path, abs_path FROM files WHERE note_type='目录' LIMIT 1").fetchone()
            if dir_row:
                try:
                    dir_lines = Path(dir_row["abs_path"]).read_text(encoding="utf-8").splitlines()
                    dir_hits = [(dir_row["rel_path"], i, ln.strip())
                                for i, ln in enumerate(dir_lines, 1) if term in ln]
                except OSError:
                    pass
            # 主题检索只返回有正文证据的文章（上述 SQL 已过滤），并把正文、标题、双链的重复命中合并；
            # 行信息直接取命中行自带字段，不再依赖「全量文件行字典」做过滤
            for h in body_hits:
                matched_pages.setdefault(h["rel_path"], {"row": h, "types": [], "line": h["first_line"]})
                matched_pages[h["rel_path"]]["types"].append("正文提及")
            for h in title_hits:
                matched_pages.setdefault(h["rel_path"], {"row": h, "types": [], "line": 1})
                matched_pages[h["rel_path"]]["types"].append("标题提及")
            for h in link_hits:
                # 双链命中行的列名与文件行不同（src_path/src_abs/src_title），
                # 这里拼一个与文件行同形的字典，供后续统一读取 title/rel_path/abs_path
                row = {"title": h["src_title"], "rel_path": h["src_path"], "abs_path": h["src_abs"]}
                matched_pages.setdefault(h["src_path"], {"row": row, "types": [], "line": h["line_no"]})
                matched_pages[h["src_path"]]["types"].append("双链提及")
            trace.append({"stage": "提及核验", "items": [
                f"核验主题词：「{term}」（字面匹配，同义说法未计入——属当前检索到的结果）",
                f"正文提及 {len(body_hits)} 篇 | 标题提及 {len(title_hits)} 篇 | "
                f"双链提及 {len(link_hits)} 处 | 目录摘要提及 {len(dir_hits)} 处",
            ]})
        con.close()

        # ---- 第 2.5 步：统计型问题的证据形态（命中行摘录，模块 5 第 5 点）----
        # 每个命中文件取 1 行（首处命中的那一行），单条截到 WIKI_COVERAGE_EXCERPT_CHARS（120）字，
        # 最多取 WIKI_COVERAGE_EXCERPT_FILES（50）个文件——这样统计型问题的证据体量有固定上界
        # （50 x 120 = 6000 字），不会因为命中文件成千上万而把回答提示词撑爆；
        # 统计数字仍来自上面的全量聚合值，摘录只是「可回链核对」的样本。
        excerpt_evidence = []
        if term:
            for h in body_hits[:WIKI_COVERAGE_EXCERPT_FILES]:
                excerpt, line_no = self._match_line_excerpt(h["text"], term, h["first_line"])
                excerpt_evidence.append({
                    "n": len(excerpt_evidence) + 1,
                    "title": h["title"] or h["rel_path"],
                    "rel_path": h["rel_path"],
                    "abs_path": h["abs_path"],
                    "note_type": h["note_type"],
                    "is_evidence": True,
                    "heading_path": "（正文命中行摘录）",
                    "seq": 0,
                    "start_line": line_no,
                    "end_line": line_no,
                    "text": excerpt,
                    "match_type": "正文提及",
                    "source": "全量枚举",
                    "expand_via": None,
                    "score": 1.0,
                })

        # ---- 第 3 步：程序拼装统计答案（每条结论带可追溯来源）----
        lines = []
        kind_txt = "数量统计" if detect["kind"] == "count" else "清单枚举"
        if not (term and names_only):
            lines.append(f"（全库枚举统计：{kind_txt}；范围：{scope_txt}）")
            lines.append("")
        if term:
            match_rows = list(matched_pages.values())
            if detect["kind"] == "count":
                lines.append(f"在当前已索引范围内，标题、正文或双链字面提及「{term}」的文章共 {len(match_rows)} 篇。")
            else:
                if not names_only:
                    lines.append(f"与「{term}」匹配的文章共 {len(match_rows)} 篇：")
                # 逐条清单受 WIKI_COVERAGE_LIST_LIMIT 截断（上面的「共 M 篇」仍是全量值）
                for item in match_rows[:WIKI_COVERAGE_LIST_LIMIT]:
                    r = item["row"]
                    label = r["title"] or r["rel_path"]
                    lines.append(f"- 《{label}》" if names_only else
                                 f"- 《{label}》（{r['rel_path']}；{'、'.join(dict.fromkeys(item['types']))}）")
                if len(match_rows) > WIKI_COVERAGE_LIST_LIMIT:
                    lines.append(f"…… 清单仅列前 {WIKI_COVERAGE_LIST_LIMIT} 条，共 {len(match_rows)} 条")
            if not match_rows:
                lines.append("没有找到匹配文章。")
        elif detect["kind"] == "count":
            lines.append(f"文件级完整枚举结果：共 {total} 个文件"
                         + (f"（「{note_type}」类型）" if note_type else "") + "；"
                         f"其中有正文、可作证据的 {evidence_total} 篇。")
        else:
            lines.append(f"文件级完整枚举清单（共 {total} 个）：")
            for r in list_rows:
                mark = "" if is_evidence_page(r["note_type"], bool(r["is_empty"])) else "（空节点/目录页，无正文）"
                lines.append(f"- {r['title'] or r['rel_path']}{mark}（{r['rel_path']}）")
            if total > len(list_rows):
                # 明细已按 WIKI_COVERAGE_LIST_LIMIT 截断，但上面的「共 M 个」始终是全量聚合值
                lines.append(f"…… 清单仅列前 {len(list_rows)} 条，共 {total} 条（完整集合可直接查索引库 files 表）")
        if term and not names_only:
            lines.append("")
            lines.append(f"主题词「{term}」提及核验（区分四类提及，字面匹配）：")
            if body_hits:
                lines.append(f"正文提及 {len(body_hits)} 篇：")
                # 正文/标题明细同样受清单上限约束（只截断展示，统计数字保持全量）
                for h in body_hits[:WIKI_COVERAGE_LIST_LIMIT]:
                    lines.append(f"- 《{h['title']}》 {h['rel_path']}（正文首见第 {h['first_line']} 行，共 {h['n']} 处）")
                if len(body_hits) > WIKI_COVERAGE_LIST_LIMIT:
                    lines.append(f"…… 仅列前 {WIKI_COVERAGE_LIST_LIMIT} 篇，共 {len(body_hits)} 篇")
            else:
                lines.append("正文提及 0 篇：没有候选正文实际出现该词。")
            if title_hits:
                shown_titles = title_hits[:WIKI_COVERAGE_LIST_LIMIT]
                lines.append(f"标题/文件名提及 {len(title_hits)} 篇：" +
                             "、".join(f"《{h['title']}》" for h in shown_titles)
                             + (f" …… 仅列前 {len(shown_titles)} 篇，共 {len(title_hits)} 篇"
                                if len(title_hits) > len(shown_titles) else ""))
            if link_hits:
                lines.append(f"双链提及 {len(link_hits)} 处：" +
                             "；".join(f"《{h['src_title']}》第 {h['line_no']} 行 [[{h['target_name']}]]"
                                       for h in link_hits[:10]) + (" ..." if len(link_hits) > 10 else ""))
            if dir_hits:
                lines.append(f"目录摘要提及 {len(dir_hits)} 处：" +
                             "；".join(f"{p} 第 {ln} 行" for p, ln, _ in dir_hits[:10]))
            lines.append("")
            lines.append("统计口径：主题范围基于当前已索引笔记的标题、正文和 Wiki 双链字面匹配；"
                         "未做同义词扩展，语义相关但未出现该词的文章可能遗漏。")
        elif not term:
            lines.append("")
            lines.append("统计口径：基于索引库 files 表全量文件级枚举（索引可随时从 Markdown 重建，完整可核验）；"
                         "空概念页/空实体页/目录页无正文，不计入证据篇数。")

        # 引用来源：正文提及页 + 枚举页（截断展示），全部带可回链路径；
        # 主题匹配页在百万级库下也可能很多，同样按 WIKI_COVERAGE_LIST_LIMIT 截断引用列表
        citations = []
        cite_sources = (list(matched_pages.values())[:WIKI_COVERAGE_LIST_LIMIT] if term
                        else list(list_rows)[:10])
        for i, item in enumerate(cite_sources, 1):
            h = item["row"] if term else item
            citations.append({
                "n": i, "title": h["title"] or h["rel_path"], "rel_path": h["rel_path"],
                "abs_path": h["abs_path"], "heading_path": "（主题提及匹配）" if term else "（文件级枚举）",
                "start_line": item["line"] if term else 1, "end_line": item["line"] if term else 1,
                "match_type": "、".join(dict.fromkeys(item["types"])) if term else "文件级枚举",
                "source": "全量枚举", "expand_via": None, "score": 1.0,
                "sentences": [f"匹配类型：{'、'.join(dict.fromkeys(item['types']))}" if term else h["rel_path"]],
            })

        trace.append({"stage": "停止原因", "items": ["覆盖性问题一次枚举完成（不进入选页/扩展循环）"]})
        coverage_stats = {
            "total_files": total,
            "evidence_candidates": evidence_total,
            "matched_articles": len(matched_pages) if term else 0,
            "body_pages": len(body_hits),
            "title_pages": len({h["rel_path"] for h in title_hits}),
            "wikilink_mentions": len(link_hits),
            "directory_mentions": len(dir_hits),
            "term": term,
        }
        return {
            "query": query,
            "mode": "wiki",
            "coverage": coverage_stats,
            "directory": {"status": "未使用", "recall_source": "全量枚举（不经决策模型抽样）"},
            "rounds": [],
            "stop_reason": "覆盖性问题：全量枚举 + 提及核验完成",
            "completeness": "完整（文件级枚举）" if not term else "完整（枚举）/ 提及为字面匹配（当前检索到的结果）",
            "evidence": excerpt_evidence,
            "answer": {"text": "\n".join(lines), "insufficient": False,
                       "used_evidence": [], "citations": citations},
            "trace": trace,
            "decision_api": {"status": "未调用（覆盖性问题不经决策模型抽样）", "model": None,
                             "calls": 0, "usage": None, "error": None},
        }

    # ============== 主流程：目录驱动循环 ==============

    def run(self, query: str,
            max_rounds: int = WIKI_MAX_ROUNDS,
            pages_per_round: int = WIKI_PAGES_PER_ROUND,
            max_pages: int = WIKI_MAX_PAGES,
            max_hops: int = WIKI_MAX_HOPS) -> dict:
        """兼容原有同步调用：消费实时事件流并返回最终结果。"""
        result = None
        for event in self.run_events(query, max_rounds, pages_per_round, max_pages, max_hops):
            if event.get("type") == "result":
                result = event["data"]
        return result

    def run_events(self, query: str,
                   max_rounds: int = WIKI_MAX_ROUNDS,
                   pages_per_round: int = WIKI_PAGES_PER_ROUND,
                   max_pages: int = WIKI_MAX_PAGES,
                   max_hops: int = WIKI_MAX_HOPS):
        """执行目录选页到作答的完整流程，并逐步产出进度事件供网页实时展示。

        参数 query：用户问题；max_rounds：最大决策轮数（不含作答轮）；
              pages_per_round：每轮最多读取页面数；max_pages：累计读取页面数硬上限；
              max_hops：双链扩展最大跳数（目录选页 = 第 0 跳）。
        返回字典：query/mode/coverage/directory/rounds/stop_reason/completeness/
                  evidence/answer/trace/decision_api（结构见各处注释）。
        """
        trace = [{"stage": "入口", "items": ["LLM Wiki（目录选页 -> 读取正文 -> 按需双链扩展 -> 回答）"]}]
        dt_calls = []   # 每次决策调用的状态记录（模型名/耗时/token/错误，不记录密钥）

        # ---- 第 0 步：覆盖性问题分流 ----
        detect = detect_coverage(query)
        if detect:
            yield {"type": "progress", "stage": "完整清单查找", "detail": "正在检查索引中的笔记并核对提及。", "status": "active"}
            result = self.run_coverage(query, detect)
            yield {"type": "progress", "stage": "清单核对完成", "detail": result.get("stop_reason", "全量核对完成"), "status": "done"}
            yield {"type": "result", "data": result}
            return

        # ---- 第 1 步：解析 Wiki 目录，得到导航候选 ----
        # 传入问题：大库（页面数超过 WIKI_TOC_FULL_EXPAND_MAX_FILES）时目录解析会按层下钻，
        # 用问题关键词判断命中最集中的目录分支（小库仍整树全量展开，query 不起作用）
        entries, dir_rel, dir_err = self._parse_directory(query)
        fallback_reason = None
        all_dir_entries = []   # 目录全量候选（预筛前），后续轮次允许继续从这里补候选
        if entries is None:
            # 目录缺失/无法解析 -> 回退到全文+向量检索取初始页（明确显示回退原因）
            fallback_reason = dir_err
            trace.append({"stage": "目录解析", "items": [f"失败：{dir_err}", "已回退为全文+向量检索选取初始页面"]})
            entries = self._fallback_initial_pages(query)
            all_dir_entries = list(entries)
            recall_source = "全文+向量回退"
        else:
            # 记录预筛前的原始候选数，召回来源按「是否发生过预筛」如实标注
            total_entries = len(entries)
            all_dir_entries = list(entries)
            entries = self._narrow_candidates(query, entries)
            recall_source = ("目录全量" if total_entries <= WIKI_CANDIDATE_LIMIT else "目录+文本预筛")
            body_hit_n = sum(1 for e in entries if e.get("recall_source"))
            trace.append({"stage": "目录解析", "items": [
                f"目录页：{dir_rel}；解析出导航候选 {total_entries} 个，收窄后送决策模型 {len(entries)} 个"
                f"（召回来源：{recall_source}）",
                (f"其中 {body_hit_n} 个靠正文关键词命中召回（人名/工号等正文词，标题层匹配不到）"
                 if body_hit_n else "候选按标题/摘要/路径关键词排序（本次无正文层命中）"),
                "候选含空概念/实体页（仅导航，无正文不作证据），选页后由程序校验证据资格",
            ]})
        yield {"type": "progress", "stage": "读取 Wiki 目录", "detail": (
            f"目录候选 {len(all_dir_entries)} 篇，筛选后 {len(entries)} 篇待判断。"
            if fallback_reason is None else f"目录不可用，正在使用备用检索：{fallback_reason}"
        ), "status": "done"}

        # ---- 第 2 步：决策模型配置（失败时走回退，不假装模型已调用）----
        dt_cfg = None
        try:
            dt_cfg = load_dt_config()
        except Exception as exc:
            fallback_reason = f"决策模型配置失败：{exc}"

        evidence = []            # 全局证据池（编号 1..N，与回答引用对应）
        evidence_keys = set()    # 去重键 (rel_path, start_line)
        visited = {}             # 已访问页面 rel_path -> {"title", "hop", "via"}
        excluded = set()         # 空选换批：多选为空时被移出后续候选池的 rel_path（防止每轮重复同一批候选）
        rounds = []              # 每轮过程记录
        # 每轮真正送给决策模型的候选快照（评测口径的唯一来源）：
        # 以前评测脚本自己复现一遍候选构造逻辑（_parse_directory + _rank_options），
        # 复现永远会和生产漂移——实测就漂了：评测把空锚点页当候选塞进去，生产不收，
        # 于是 recall@24 报 89% 而真实命中 86%，两个数根本不是同一批候选上算的。
        # 现在生产流程自己把候选记下来，评测只读这份快照，不再复现。
        candidate_snapshot = []
        expansions_all = []      # 双链扩展溯源记录（来源页 -> 链接行号 -> 目标页）
        stop_reason = None
        total_usage = {"input_tokens": 0, "output_tokens": 0}

        # ---- 第 2.5 步：概念/实体锚点直达（问题命中锚点名 -> 从空页起步沿双链查）----
        # 锚点（anchor，航海「锚」，引申为固定起点）= 问题里用纯代码匹配直接命中名字的概念/
        # 实体空页。命中时不靠目录排序被动等选中，而是程序直接「读取」空页提取出链，以其
        # 双链目标作为起步候选排最前；目录候选保留作补充池（锚点出链不足时兜底，用户确认）。
        anchors = self._match_anchor_pages(query)
        anchor_read_n = 0        # 预读空锚点页数（空页无正文不作证据，不应挤占读页预算，计数后从预算扣除）
        if anchors:
            trace.append({"stage": "概念/实体锚点", "items": [
                "问题命中概念/实体名词（纯代码匹配）：" + "、".join(a["hit_name"] for a in anchors),
                "锚点起点页：" + "；".join(f"《{a['title']}》（{a['note_type']}节点）" for a in anchors),
            ]})
            # 同名实体消歧提示（模块 1 第 3 点）：_match_anchor_pages 在遇到「一个词条对应多个
            # 实体页」时把处理结论写进 self._anchor_notes，这里如实写进检索轨迹，让用户看到
            # 选了哪个实体 / 为什么全部检索，以及可以怎样补充限定条件
            if self._anchor_notes:
                trace.append({"stage": "同名实体消歧", "items": list(self._anchor_notes)})
            # 1) 空锚点页程序直接读取：_read_pages 对空页只登记访问、不作证据（证据红线），
            #    登记进 visited 后 _expand_candidates 才能提取它们的双链出链
            empty_anchors = [a for a in anchors if a["is_empty"]]
            if empty_anchors:
                _read_desc, _new_items, _exp = self._read_pages(
                    [dict(a, hop=0, via=None) for a in empty_anchors],
                    visited, evidence, evidence_keys, query)
                anchor_read_n = len(empty_anchors)
                evidence.extend(_new_items)   # 空页正常不产生证据；合并仅为防御（索引陈旧误标为空时保留证据）
            # 2) 提取锚点页的「回链」作为起步候选（hop=1）：空枢纽页自身无出链，与其他页的
            #    连接方向是「知识页 --[[锚点名]]--> 概念页」，必须沿回链反向走才能到达相关知识页；
            #    anchor_pinned 标记保证候选排序时固定排最前（用户确认的产品行为）
            anchor_cands = self._expand_anchor_backlinks(anchors, visited, query)
            for c in anchor_cands:
                c["anchor_pinned"] = True
                c["recall_source"] = f"锚点直达：{c['via']['via_title']}"
            # 3) 非空锚点页（少见：概念/实体页被人工补了正文）本身可作证据，前置进候选池正常选页
            for a in anchors:
                if not a["is_empty"]:
                    anchor_cands.append(dict(a, anchor_pinned=True))
            # 4) 初始候选 = 锚点候选排最前 + 目录候选作补充池，按 rel_path 去重
            have = {c["rel_path"] for c in anchor_cands}
            merged = list(anchor_cands)
            for e in entries:
                if e["rel_path"] in have or e["rel_path"] in visited:
                    continue
                have.add(e["rel_path"])
                merged.append(e)
            entries = merged
            trace.append({"stage": "概念/实体锚点", "items": [
                f"空锚点页 {anchor_read_n} 个已程序读取（无正文不作证据，仅提取回链），"
                f"锚点直达起步候选 {len(anchor_cands)} 个（排最前），目录候选保留作补充池",
                # 回链溯源明细（红线：扩展路径记录来源页与触发链接，可回链核验）；
                # 回链可能很多（实测 Agent 锚点回链 46 条），轨迹只列前 10 条防刷屏
                *[f"回链：《{c['title']}》第 {c['via']['link_line']} 行 [[{c['via']['target_name']}]]"
                  f" 提及锚点《{c['via']['via_title']}》" for c in anchor_cands[:10] if c.get("via")],
                *(["…… 其余回链来源见候选列表"] if len(anchor_cands) > 10 else []),
            ]})
            yield {"type": "progress", "stage": "概念/实体锚点直达", "detail": (
                f"问题命中「{'、'.join(a['hit_name'] for a in anchors)}」，"
                f"已从 {anchor_read_n} 个锚点空页起步沿双链查找。"
            ), "status": "done"}
        # ---- 第 2.6 步：混合检索旁路（目录之外的第二条召回通道）----
        # 背景：目录候选的排序依据是「标题 / 摘要 / 路径」字面命中，问题问法与目录标题
        # 用词不同（词汇鸿沟）时，或者关键信息只出现在正文深处（人名、工号、数字）时，
        # 正确页面会被候选上限截断挤出，决策模型再聪明也选不到它。
        # 做法：额外跑一次全文 + 向量融合检索（与「RAG 检索」同一融合打分口径），
        # 命中页面按 rel_path 去重后并入候选池，并打上 hybrid_pinned 标记——固定排在
        # 锚点直达候选（anchor_pinned）之后、普通目录候选之前，既不抢锚点优先级，
        # 也不会被关键词排序挤出候选上限（详见主流程第 3.1 步的分组排序）。
        # 跳过条件：目录缺失回退 / 决策模型配置失败时，后续流程本来就会走一次性
        # 混合检索取证（fallback），这里再召一次是重复劳动。
        hybrid_pool = []   # 混合检索补充候选（后续轮次继续作为未读补充池，见第 3.8 步）
        if WIKI_HYBRID_SUPPLEMENT_LIMIT > 0 and fallback_reason is None:
            hybrid_entries = self._hybrid_supplement_pages(query)
            if hybrid_entries:
                have = {c["rel_path"] for c in entries}
                for c in hybrid_entries:
                    if c["rel_path"] in have:
                        continue   # 与锚点直达 / 目录候选重复，不重复入池
                    have.add(c["rel_path"])
                    entries.append(c)
                    hybrid_pool.append(c)
            if hybrid_pool:
                trace.append({"stage": "混合检索旁路", "items": [
                    f"全文+向量融合检索补充候选 {len(hybrid_pool)} 个（来源=混合检索补充，"
                    "排序位置在锚点直达候选之后、目录候选之前）",
                    "补充候选：" + "、".join(f"《{c['title']}》" for c in hybrid_pool),
                ]})
                yield {"type": "progress", "stage": "混合检索旁路补充候选", "detail": (
                    f"目录之外用全文+向量融合检索补充 {len(hybrid_pool)} 个候选页面。"
                ), "status": "done"}

        if not entries:
            trace.append({"stage": "停止原因", "items": ["没有可用的导航候选，无法开始选页"]})
            yield {"type": "result", "data": self._empty_result(query, trace, dt_calls, "没有可用的导航候选（目录与回退检索均无结果）")}
            return
        candidate_state = {"items": entries, "hop": 0, "via": None}   # 当前轮候选（初始=锚点直达+混合检索+目录候选）

        # ---- 第 3 步：目录驱动循环 ----
        # batch_no：模块 4 的「分批送选」批次号（0 起，每批 WIKI_BATCH_SIZE 个选项）；
        # relaxed：是否已进入「放宽召回」批次（向量优先重排一次，仍为空才判定未找到）。
        batch_no = 0
        relaxed = False
        for round_no in range(1, max_rounds + 1):
            # 3.1 程序硬规则：本轮候选（排除已读、空选换批排除、超出跳数的页面），按每轮/总量上限截取
            cands = [c for c in candidate_state["items"]
                     if c["rel_path"] not in visited and c["rel_path"] not in excluded and c["hop"] <= max_hops]
            if not cands:
                stop_reason = "无有效未访问出链候选，证据可能不完整"
                trace.append({"stage": "停止原因", "items": [stop_reason]})
                yield {"type": "progress", "stage": "已无未读候选", "detail": stop_reason, "status": "done"}
                break
            # 候选池按问题关键词相关度排序后收窄到 WIKI_CANDIDATE_LIMIT
            # （决策选项过多会稀释选择准确率；排序保证最相关的候选优先进入决策）；
            # 三组候选按固定优先级拼接（Python 列表拼接，不改动 _rank_candidates 的组内排序）：
            #   1) 锚点直达候选（anchor_pinned，来自锚点空页的双链出链）最前；
            #   2) 混合检索补充候选（hybrid_pinned，全文+向量融合召回）其次；
            #   3) 其余候选（目录 / 双链扩展）最后。
            # 为什么混合检索候选要单独成组：它们靠语义相似度召回，标题层关键词常常 0 命中，
            # 若混进普通候选一起按关键词打分，会被候选上限截断直接挤出，旁路就形同虚设。
            # 3.1 模块 4：两阶段召回与重排，组装本批决策选项
            # 第一层仍是旧的关键词粗排（_rank_candidates），它同时充当「结构路」的候选顺序：
            #   1) 锚点直达候选最前；2) 混合检索补充候选其次；3) 其余（目录 / 双链扩展）最后。
            # 第二层新增 _rank_options：三路召回（FTS5 正文 / Qdrant 向量 / 上述结构路）
            # 先做 RRF(k=60) 融合，再用六项归一化信号按问题类型加权重排，
            # 最后按配额（锚点 ≤ 8、融合 ≥ 12、目录 ≥ 4）组装成 WIKI_BATCH_SIZE(24) 个选项；
            # 同一目录分区命中 ≥ 3 页时合并为一个聚合选项（选中后展开得分最高的 4 页）。
            ranked = self._rank_candidates(query, cands)
            ordered, batch_options = self._rank_options(query, ranked, batch_no=batch_no,
                                                        relaxed=relaxed)
            cands = batch_options
            if not cands:
                stop_reason = (f"候选分批已全部用尽（已送 {batch_no + 1} 批、共 "
                               f"{len(ordered)} 个排序候选，均未选出可读页面），未能找到相关证据")
                trace.append({"stage": "停止原因", "items": [stop_reason]})
                yield {"type": "progress", "stage": "未找到相关页面",
                       "detail": stop_reason, "status": "done"}
                break
            trace.append({"stage": "两阶段召回", "items": [
                f"第 {round_no} 轮：排序候选 {len(ordered)} 个（截断上限 {WIKI_OPTION_ORDER_LIMIT}），"
                f"本批选项 {len(cands)} 个（批次 {batch_no + 1}"
                f"{'，放宽召回' if relaxed else ''}）",
                f"问题类型 = {cands[0].get('query_type')}，权重 = "
                + "、".join(f"{k}:{v:.2f}" for k, v in (
                    WIKI_RERANK_WEIGHTS_DEFINITION if cands[0].get("query_type") == "definition"
                    else WIKI_RERANK_WEIGHTS_PROPER if cands[0].get("query_type") == "proper"
                    else WIKI_RERANK_WEIGHTS).items()),
                f"聚合选项 {sum(1 for c in cands if c.get('aggregate'))} 个"
                f"（同一目录分区命中 ≥ {WIKI_AGG_MIN_PAGES} 页合并）",
            ]})
            # 稳定页面 ID（p1..pN）-> 候选映射；同时把 pid 写回候选字典，供轨迹展示选中页
            pid_map = {}
            for i, c in enumerate(cands):
                c["pid"] = f"p{i + 1}"
                pid_map[c["pid"]] = c
            # 记录本批候选（决策模型本轮实际看到的选项）。聚合选项按其成员展开：决策模型
            # 在选项描述里看得到成员标题，选中后程序就展开读这几个成员页，成员都算「已送达」。
            candidate_snapshot.append({
                "round": round_no,
                "batch": batch_no,
                "paths": sorted({
                    m["rel_path"]
                    for c in cands
                    for m in (c["aggregate"]["members"] if c.get("aggregate") else [c])
                }),
            })
            remaining_pages = max_pages - (len(visited) - anchor_read_n)   # 预读的空锚点页不占读页预算

            # 3.2 调用 LingDT 决策（enough 判断 / expand 判断 / select_pages 多选，DAG 依赖）
            decision = None
            if dt_cfg is not None and fallback_reason is None:
                yield {"type": "progress", "stage": f"第 {round_no} 轮：决策模型选页", "detail": f"正在从 {len(cands)} 篇候选笔记中挑选值得阅读的页面。", "status": "active"}
                decision, err = self._decide_round(query, round_no, evidence, pid_map, dt_calls, dt_cfg)
                if err is None:
                    # 累计决策 token 用量（接口返回 usage 时按原值累加，供轨迹汇总展示）
                    u = decision.get("usage") or {}
                    total_usage["input_tokens"] += u.get("input_tokens", 0)
                    total_usage["output_tokens"] += u.get("output_tokens", 0)
                if err:
                    fallback_reason = f"决策 API 调用失败：{err}"
                    trace.append({"stage": "决策 API", "items": [
                        f"第 {round_no} 轮调用失败：{err}",
                        "按设计回退为一次性全文+向量混合检索取证（决策模型未参与，已如实标注）",
                    ]})
            if fallback_reason is not None:
                yield {"type": "progress", "stage": "切换备用检索", "detail": f"决策模型不可用，正在用关键词和语义检索补充证据：{fallback_reason}", "status": "active"}
                # 回退流程：一次性混合检索取证（不再选页/扩展），答案标记证据可能不完整
                new_items = self._fallback_retrieve(query, evidence_keys)
                for h in new_items:
                    h["n"] = len(evidence) + 1
                    evidence.append(h)
                rounds.append({"round": round_no, "action": "fallback", "query": query,
                               "selected": [], "read": [], "expansions": [],
                               "decision": None, "new_evidence": [h["n"] for h in new_items],
                               "reason": fallback_reason})
                stop_reason = fallback_reason
                break

            # 3.3 解读决策答案（校验后的有效答案）
            enough_prob = float(decision["answers"].get("enough", {}).get("noul", 0.0))
            expand_prob = float(decision["answers"].get("expand", {}).get("noul", 0.0))
            sel = decision["answers"].get("select_pages", {})
            chosen_pids = sel.get("choices") or []
            selected = [pid_map[p] for p in chosen_pids if p in pid_map][:min(pages_per_round, remaining_pages)]
            # 聚合选项展开（模块 4）：被选中的「目录分区聚合」不是一个真实页面，
            # 需要展开成它内部得分最高的 WIKI_AGG_EXPAND_PAGES(4) 个真实页面，
            # 再按每轮读页上限截断（剩余页预算 remaining_pages 一并遵守）。
            expanded_selected = []
            for c in selected:
                if c.get("aggregate"):
                    trace.append({"stage": "聚合选项展开", "items": [
                        f"《{c['title']}》展开为 {len(c['aggregate']['members'])} 篇："
                        + "、".join(f"《{m['title']}》" for m in c["aggregate"]["members"]),
                    ]})
                    # 展开出来的成员是「全序候选」里的普通页面字典，本身没有 pid（pid 只在上面的
                    # 「批次选项」组装时写过一次，见 pid_map）。轨迹文案与 rounds 记录都要按 pid
                    # 展示被选中的页面，因此这里给展开成员派生 pid：形如 p5.1、p5.2
                    # （前缀是它所属聚合选项的 pid，后缀是组内序，保证同一轮内不重复）。
                    for k, m in enumerate(c["aggregate"]["members"], start=1):
                        m["pid"] = f"{c.get('pid', 'p')}.{k}"
                        expanded_selected.append(m)
                else:
                    expanded_selected.append(c)
            if expanded_selected != selected:
                selected = expanded_selected[:max(1, min(pages_per_round, remaining_pages))]
            yield {"type": "progress", "stage": f"第 {round_no} 轮：选页完成", "detail": (
                f"从 {len(cands)} 篇候选中选中 " + ("、".join(f"《{c['title']}》" for c in selected) or "暂未选中页面") +
                f"；证据足够概率 {enough_prob:.0%}，继续查找概率 {expand_prob:.0%}。"
            ), "status": "done"}

            # 3.3.1 空选换批重试（程序规则，模块 4 分批策略）：多选返回空集但模型仍判断值得继续时，
            # 说明这批候选质量不佳（实测曾出现 24 个无关候选被模型集体跳过、每轮原样重复空转），
            # 把这批候选移出后续候选池，批次号 +1，下一轮取全序候选的下一段（每段 24 个）。
            # 规范的分批上限：常规批次最多 WIKI_BATCH_MAX(3) 批；3 批都空选后进入「放宽召回」批次
            # （向量优先 RRF，重排后重试 1 批）；放宽批次仍空选 -> 判定「未找到」，直接停止检索。
            if not selected and expand_prob >= 0.5:
                excluded.update(c["rel_path"] for c in cands)
                batch_no += 1
                if batch_no >= WIKI_BATCH_MAX and not relaxed:
                    relaxed = True
                    batch_no = 0
                    excluded.clear()
                    trace.append({"stage": "选页决策", "items": [
                        f"第 {round_no} 轮：已连续空选 {WIKI_BATCH_MAX} 批，进入放宽召回批次"
                        "（改为向量优先的 RRF 重排，并清空换批排除集合重试 1 批）",
                    ]})
                elif batch_no >= WIKI_BATCH_MAX and relaxed:
                    stop_reason = "候选分批全部空选，放宽召回批次仍无命中，已按规范判定「未找到」"
                    trace.append({"stage": "停止原因", "items": [stop_reason]})
                    yield {"type": "progress", "stage": "未找到相关证据",
                           "detail": stop_reason, "status": "done"}
                    break
                trace.append({"stage": "选页决策", "items": [
                    f"第 {round_no} 轮 multi-choice 选中 0 页但继续查找概率 {expand_prob:.2f}，"
                    f"已把这批 {len(cands)} 个候选移出后续候选池（换下一批候选重试）",
                ]})

            # 3.4 程序硬规则：证据充分判定（模型说充分但证据池为空 -> 不算充分，继续检索）
            if enough_prob >= 0.8 and evidence:
                stop_reason = f"决策模型判断证据充分（足够概率 {enough_prob:.2f}），程序校验存在正文证据"
                rounds.append({"round": round_no, "action": "answer", "reason": stop_reason,
                               "selected": [], "read": [], "expansions": [], "new_evidence": [],
                               "decision": self._decision_brief(decision)})
                trace.append({"stage": "充分性判断", "items": [
                    f"第 {round_no} 轮：证据足够概率 {enough_prob:.2f}（阈值 0.8），证据池 {len(evidence)} 条非空正文片段",
                    "程序校验：存在正文证据 -> 停止扩展，交给回答模型",
                ]})
                yield {"type": "progress", "stage": "证据已经足够", "detail": "程序确认已有正文证据，停止扩展并交给回答模型。", "status": "done"}
                break

            # 3.5 读取所选页面的实际 Markdown 正文（不把整库塞给决策模型）
            yield {"type": "progress", "stage": f"第 {round_no} 轮：读取笔记", "detail": f"正在打开 {len(selected)} 篇笔记并提取正文证据。", "status": "active"}
            read_desc, new_items, exp = self._read_pages(selected, visited, evidence, evidence_keys, query)
            evidence.extend(new_items)   # 新增证据并入全局证据池（编号已按池内总数连续分配）
            expansions_all.extend(exp)
            trace.append({"stage": "选页决策", "items": [
                f"第 {round_no} 轮：multi-choice 选中 {len(selected)} 页（候选 {len(cands)} 个）：" +
                "；".join(f"{c['pid']}《{c['title']}》" for c in selected) or "（无）",
                f"证据足够概率 {enough_prob:.2f}，值得继续扩展概率 {expand_prob:.2f}",
            ]})
            trace.append({"stage": "读取页面", "items": read_desc})
            if exp:
                trace.append({"stage": "双链扩展", "items": [
                    # 回链触发的页面：链接在来源页（target_title）里、提及锚点（via_title），
                    # 与「来源页出链指向目标页」的常规扩展方向相反，渲染文案如实区分
                    (f"《{e['target_title']}》第 {e['link_line']} 行 [[{e['target_name']}]]"
                     f" 提及锚点《{e['via_title']}》（回链触发，第 {e['hop']} 跳）"
                     if e.get("backlink") else
                     f"《{e['via_title']}》第 {e['link_line']} 行 [[{e['target_name']}]] -> 《{e['target_title']}》（第 {e['hop']} 跳）")
                    for e in exp
                ]})
            yield {"type": "progress", "stage": f"第 {round_no} 轮：笔记读取完成", "detail": f"新增 {len(new_items)} 段正文证据，已读取 {len(visited)} 篇笔记。", "status": "done"}

            rounds.append({"round": round_no, "action": "select", "query": None,
                           "candidate_count": len(cands),
                           "selected": [{"pid": c["pid"], "title": c["title"], "rel_path": c["rel_path"],
                                         "note_type": c["note_type"], "is_evidence": c["is_evidence"]} for c in selected],
                           "read": read_desc, "expansions": exp,
                           "decision": self._decision_brief(decision),
                           "new_evidence": [h["n"] for h in new_items],
                           "reason": f"选页 {len(selected)} 个，新增证据 {len(new_items)} 条"})

            # 3.6 程序硬规则：总量上限（达到上限不等于证据充分，标记可能不完整）
            # 预读的空锚点页不计入读页预算（空页无正文，强制读取不应挤占证据额度）
            if len(visited) - anchor_read_n >= max_pages:
                stop_reason = f"达到读取页面数上限（{max_pages} 页），证据可能不完整"
                trace.append({"stage": "停止原因", "items": [stop_reason]})
                yield {"type": "progress", "stage": "达到阅读上限", "detail": stop_reason, "status": "done"}
                break

            # 3.7 语义停止判断：模型认为不值得继续扩展（但证据不足 -> 标记可能不完整）
            if expand_prob < 0.5:
                stop_reason = f"决策模型判断不值得继续扩展（概率 {expand_prob:.2f}），证据可能不完整"
                trace.append({"stage": "充分性判断", "items": [
                    f"第 {round_no} 轮：足够概率 {enough_prob:.2f}（未达阈值），继续扩展概率 {expand_prob:.2f}",
                    "决策模型判断不值得继续扩展 -> 停止并交给回答模型，标记证据可能不完整",
                ]})
                yield {"type": "progress", "stage": "停止继续查找", "detail": stop_reason, "status": "done"}
                break

            # 3.8 组装下一轮候选：已读页面的实际出链（带来源页与链接行号溯源）
            nxt = self._expand_candidates(visited, max_hops)
            # 双链扩展候选溯源进轨迹（来源页 -> 链接行号 -> 目标页，对应需求「双链扩展路径」展示）；
            # 轨迹逐条渲染，故同样按 WIKI_EXPAND_PER_PAGE_LIMIT 截断展示条数，
            # 防止枢纽页把轨迹撑爆（真实库单页最大 337 条 <= 400，现有展示完全不变）
            if nxt:
                via_items = [
                    f"《{c['via']['via_title']}》第 {c['via']['link_line']} 行 [[{c['via']['target_name']}]]"
                    f" -> 《{c['title']}》（第 {c['hop']} 跳，触发方式：双链出链）"
                    for c in nxt if c.get("via")
                ]
                if len(via_items) > WIKI_EXPAND_PER_PAGE_LIMIT:
                    via_items = via_items[:WIKI_EXPAND_PER_PAGE_LIMIT] + [
                        f"…… 另有 {len(via_items) - WIKI_EXPAND_PER_PAGE_LIMIT} 个双链候选未逐条展示"
                    ]
                trace.append({"stage": "双链扩展候选", "items": via_items})
            have = {c["rel_path"] for c in nxt}
            # 混合检索补充候选同样保留为后续轮次的补充池：第 1 轮候选上限只有
            # WIKI_CANDIDATE_LIMIT 个，语义相关但未被选中的页面若不留存，第 2 轮起就
            # 再也无法被选中（目录条目能靠 all_dir_entries 回流，混合检索候选也必须回流）。
            # 扇出控制：混合检索候选数量固定（WIKI_HYBRID_SUPPLEMENT_LIMIT，默认 6），
            # 故先于目录候选无条件并入（只占几个名额），保证它不会在候选池额度竞争中被挤掉；
            # 决策可见顺序仍由 3.1 步「锚点直达 -> 混合检索 -> 其余」的分组排序决定，与旧版一致。
            added_hybrid = 0
            for c in hybrid_pool:
                if c["rel_path"] in have or c["rel_path"] in visited or c["rel_path"] in excluded:
                    continue
                have.add(c["rel_path"])
                nxt.append(dict(c))   # 浅拷贝，避免 pid 等字段写回 hybrid_pool 原对象
                added_hybrid += 1
            if added_hybrid:
                trace.append({"stage": "混合检索旁路", "items": [
                    f"另合并混合检索未读候选 {added_hybrid} 个（来源=混合检索补充，非双链触发）",
                ]})
            # 合并目录未读条目作为补充候选（需求第四节「允许后续扩展候选」）：
            # 目录候选标注来源=Wiki目录、hop=0、via=None，与双链扩展候选按 rel_path 去重，
            # 保证后续轮次既能沿双链扩展，也能回到目录继续选未读页面（本库知识页间无直接双链时尤其重要）
            # 扇出控制：目录全量条目在百万级知识库下可达几十万条，故按候选池剩余额度
            # （WIKI_EXPAND_POOL_LIMIT - 当前池长度）并入，额度用尽即停止追加，
            # 避免先把几十万个候选字典建出来再截断（真实库目录 266/293 条，额度充裕不触发）
            added_dir = 0
            dir_room = max(0, WIKI_EXPAND_POOL_LIMIT - len(nxt))
            for c in all_dir_entries:
                if added_dir >= dir_room:
                    break
                if c["rel_path"] in have or c["rel_path"] in visited:
                    continue
                have.add(c["rel_path"])
                nxt.append(dict(c))   # 浅拷贝，避免 pid 等字段写回 all_dir_entries 原对象
                added_dir += 1
            if added_dir:
                trace.append({"stage": "双链扩展候选", "items": [
                    f"另合并目录未读条目 {added_dir} 个作为补充候选（来源=Wiki目录，非双链触发）",
                ]})
            # 全局候选池硬上限：若双链候选本身就吃满额度（如多个枢纽页叠加），
            # 从双链扩展候选的尾部截断，保留混合检索与目录补充候选（补充候选优先级
            # 由 3.1 步分组排序保证，截断只影响当轮可见候选，不影响已收集的证据）
            if len(nxt) > WIKI_EXPAND_POOL_LIMIT:
                over = len(nxt) - WIKI_EXPAND_POOL_LIMIT
                kept, dropped = [], 0
                for c in nxt:
                    if dropped < over and c.get("via"):
                        dropped += 1
                        continue
                    kept.append(c)
                trace.append({"stage": "双链扩展候选", "items": [
                    f"候选池共 {len(nxt)} 个，超过硬上限 {WIKI_EXPAND_POOL_LIMIT}，"
                    f"丢弃双链候选尾部 {dropped} 个（混合检索与目录补充候选优先保留）",
                ]})
                nxt = kept
            if expand_prob >= 0.5 and len(visited) - anchor_read_n < max_pages:
                yield {"type": "progress", "stage": f"第 {round_no} 轮：检查关联笔记", "detail": f"沿笔记链接找到 {len(nxt) - added_dir - added_hybrid} 个候选，并补入 {added_dir} 篇目录中的未读笔记、{added_hybrid} 篇混合检索未读候选。", "status": "done"}
            if not nxt:
                stop_reason = "无有效未访问出链候选，证据可能不完整"
                trace.append({"stage": "停止原因", "items": [stop_reason]})
                yield {"type": "progress", "stage": "已无关联笔记可读", "detail": stop_reason, "status": "done"}
                break
            candidate_state = {"items": nxt, "hop": max(c["hop"] for c in nxt)}
            batch_no = 0   # 候选池换成了新一批扩展候选，分批从第 1 批重新开始（relaxed 状态保留）
            trace.append({"stage": "充分性判断", "items": [
                f"第 {round_no} 轮：足够概率 {enough_prob:.2f}（未达阈值 0.8），继续扩展概率 {expand_prob:.2f} -> 沿双链继续",
            ]})
        else:
            # for/else：轮数耗尽仍未停止
            stop_reason = f"达到最大决策轮数（{max_rounds} 轮），证据可能不完整"
            trace.append({"stage": "停止原因", "items": [stop_reason]})
            yield {"type": "progress", "stage": "达到检索轮数上限", "detail": stop_reason, "status": "done"}

        # ---- 第 4 步：回答模型（DeepSeek）基于已读正文证据作答 ----
        yield {"type": "progress", "stage": "整理答案", "detail": f"已收集 {len(evidence)} 段原文证据，正在生成带出处的回答。", "status": "active"}
        answer = self._compose(query, evidence, budget=True)

        # 引用证据清单进轨迹
        if evidence:
            trace.append({"stage": "引用证据", "items": [
                f"[{h['n']}] 《{h['title']}》 {h['heading_path']}（第 {h['start_line']}-{h['end_line']} 行） {h['rel_path']}"
                for h in evidence
            ]})
        trace.append({"stage": "停止原因", "items": [stop_reason]})

        # 完整性标注：模型充分 + 程序校验通过才算完整；触顶/回退/无候选均标记可能不完整
        complete = stop_reason.startswith("决策模型判断证据充分") and bool(evidence)
        result = {
            "query": query,
            "mode": "wiki",
            "coverage": False,
            "directory": {
                "status": "ok" if fallback_reason is None else "回退",
                "recall_source": recall_source,
                "fallback_reason": fallback_reason,
            },
            "rounds": rounds,
            "candidate_snapshot": candidate_snapshot,
            "stop_reason": stop_reason,
            "completeness": "完整" if complete else "证据可能不完整",
            "evidence": evidence,
            "answer": answer,
            "trace": trace,
            "decision_api": {
                "status": "ok" if not any(c.get("error") for c in dt_calls) else "有失败调用（已回退/已标注）",
                "model": (dt_cfg or {}).get("model"),
                "calls": len(dt_calls),
                "usage": total_usage if dt_calls else None,
                "error": fallback_reason if fallback_reason and fallback_reason.startswith("决策") else None,
                "call_log": dt_calls,
            },
        }
        yield {"type": "progress", "stage": "检索完成", "detail": f"{stop_reason}；回答和引用已生成。", "status": "done"}
        yield {"type": "result", "data": result}

    # ============== 目录解析与候选 ==============

    def _parse_directory(self, query: str = ""):
        """解析 Wiki 目录页为导航候选列表（模块 3：分层目录树「整树展开 / 按层下钻」两种读法）。

        改造说明（百万级扩展，改造前是 O(全库)）：
          改造前先 `SELECT ... FROM files ORDER BY rel_path` 读 files 全表来认出目录页，
          再对目录每条双链逐个查 files 取页面元信息（N+1 查询），
          库一大这两步都随文件总数线性膨胀。
          改造后直接读索引库预建的分层目录树（迁移时 kb_migrate.build_toc 从目录页解析写入）：
            第 1 层 root    —— 目录页节点（toc_nodes.kind='root'，path 即目录相对路径，
                               如 "/1/"；目录页的认定规则在建树时已完成，与原来的目录名规则一致）；
            第 2 层 group   —— 分区超过 24 个时自动插入的分组节点（kind='group'，每层宽度 ≤ 24）；
            第 3 层 section —— 目录里的分区标题（如「知识页 / 概念节点 / 实体节点」，kind='section'）；
            第 4 层 leaf    —— 分区下页面超过 100 个时切出的分段节点（kind='leaf'，每段 ≤ 100 页）；
            第 5 层 page    —— 真正的条目页面（toc_members 登记归属节点与顺序 ord）。
          每层只发一条带 parent_id 的小查询（走 idx_toc_nodes_parent 索引），逐层下钻取页面，
          既不扫 files 全表，也不再逐条查 files（页面多少只影响返回行数，不放大查询次数）。
        名称由来：toc = table of contents（目录/目录树）；root / group / section / leaf / page = 树的五种节点。
        两种读法（规范模块 3 第 4 点）：
          - 小库（root 的 leaf_count ≤ WIKI_TOC_FULL_EXPAND_MAX_FILES）：整树全量展开，
            返回结果与改造前的 entries 列表逐条一致（顺序、摘要、field 口径都不变）；
          - 大库：按层下钻，先试「词面信号」纯代码下钻（问题关键词经模块 2 的正文命中文件，
            沿 toc_members 的 path 向上聚合命中数，每层取命中最集中的 1~2 个子目录，直达叶目录，
            全程不调用决策模型）；问题没有任何词面信号时（概念类问题、模块 2 结果为空），
            改由 LingDT 决策模型对「子目录标题 + 摘要」做多选（每层最多选 2 个，最多下钻 3 次）。
          - 停止条件（规范第 4 点 c）：到达叶目录（没有子目录），或子树 leaf_count ≤ 60 时
            直接展开为页面候选，不再继续分层。
        顺序与去重口径（与改造前完全一致）：
          建树按目录行号顺序写入，所以整树展开的顺序为
          「根下直属条目 -> 各子目录条目（子目录按建树序 id、目录内条目按 toc_members.ord）」，
          等同于改造前按 links.line_no, seq 的遍历顺序；同名页面仍取首次出现、后续出现跳过（seen 集合）。
          自引用（链向目录页自身）在建树时就不登记为叶子节点，这里无需再过滤。
        条目内容口径：
          - summary（整树展开）= 目录条目行去掉双链标记后的说明文字（形如「—— 这篇笔记用大白话解释...」）。
            目录树不存目录行原文，故先一次批量查回「每个页面首次出现的目录行号」
            （links 表 GROUP BY resolved_file_id 取 MIN(line_no)），再按行号取目录原文提取，
            与改造前「同页多处出现取首现行注释」的结果一致；
          - summary（下钻模式）= files.summary（索引时由 kb_parser.build_doc_summary 生成的首段摘要），
            原因：下钻模式为了不动「目录页原文」不做逐条目录行定位，规范第 5 点的 SQL 也直接取 f.summary；
          - section = 条目所属目录节点标题（根下直属条目为空串）；
          - dir_line = 页面在目录页里的行号（即首次出现行 MIN(line_no)，取不到时为 0）。
        参数 query：用户问题（下钻模式用来判断「有没有词面信号、命中最集中在哪些分支」）。
        只做只读解析，不改目录原文件。返回：(entries, dir_rel_path, error)——解析失败时 entries 为 None，error 说明原因。
        """
        con = sqlite3.connect(str(self.engine.db_path))
        con.row_factory = sqlite3.Row
        try:
            # ---- 第 1 层：根节点即目录页（join files 取绝对路径，用来读目录行原文）----
            root = con.execute(
                "SELECT n.id AS node_id, n.file_id, n.path, n.leaf_count, f.abs_path "
                "FROM toc_nodes n JOIN files f ON f.id = n.file_id "
                "WHERE n.kind='root' ORDER BY n.id LIMIT 1").fetchone()
            if root is None:
                return None, None, "没有发现可识别的目录页（如目录、索引、首页或 MOC），将从本库检索结果选择初始笔记"
            root_id, dir_file_id, dir_rel = root["node_id"], root["file_id"], root["path"]
            try:
                lines = Path(root["abs_path"]).read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                return None, dir_rel, f"目录无法读取：{exc}"

            # 每个页面首次出现的目录行号（resolved_file_id -> MIN(line_no)），一次批量查回。
            # 用途有二：定位条目注释所在的目录行原文；作为条目的 dir_line（与改造前取值一致）。
            # 过滤口径同改造前：只算非嵌入、已解析成功的双链（![[...]] 嵌入不算目录条目）。
            first_line_at = {}
            for r in con.execute(
                    "SELECT resolved_file_id, MIN(line_no) AS ln FROM links "
                    "WHERE file_id=? AND is_embed=0 AND status='resolved' AND resolved_file_id IS NOT NULL "
                    "GROUP BY resolved_file_id", (dir_file_id,)):
                first_line_at[r["resolved_file_id"]] = r["ln"]

            # ---- 读法分流：小库整树全量展开（保持改造前 entries 完全一致）----
            if int(root["leaf_count"] or 0) <= WIKI_TOC_FULL_EXPAND_MAX_FILES:
                entries = []
                self._toc_full_entries(con, root_id, "", entries, set(), lines, first_line_at)
            else:
                # 大库：分层下钻（词面信号优先，无信号时才让 LingDT 选子目录）
                entries, drill_err = self._toc_drill_entries(
                    con, root_id, query, lines, first_line_at)
                if drill_err:
                    return None, dir_rel, drill_err
        finally:
            con.close()
        if not entries:
            return None, dir_rel, "目录页没有可解析的双向链接，将从本库检索结果选择初始笔记"
        return entries, dir_rel, None

    # ============== 目录树下钻的三个基元操作 ==============

    @staticmethod
    def _toc_dir_children(con, node_id: int) -> list:
        """取某目录节点下的「子目录」行（不包含页面节点）。

        名称由来：dir = directory（子目录），children = 子节点。
        查询走 idx_toc_nodes_parent 索引；kind<>'page' 是并行条件，因为页面节点同样挂在
        parent_id 上（建树时页面也是父节点的子节点，父子关系与成员关系同时存在）。
        返回 sqlite3.Row 列表：id（节点 id）、kind（group/section/leaf）、title（标题）、
         summary（分区摘要）、leaf_count（子树页面总数）。
        """
        return con.execute(
            "SELECT id, kind, title, summary, leaf_count FROM toc_nodes "
            "WHERE parent_id=? AND kind<>'page' ORDER BY id", (node_id,)).fetchall()

    def _toc_append_pages(self, con, node_id: int, section_title: str, entries: list, seen: set,
                          lines: list, first_line_at: dict, use_dir_line: bool):
        """把某个目录节点下挂的页面追加进 entries（规范模块 3 第 5 点指定的 SQL）。

        名称由来：append = 追加，pages = 页面候选。
        SQL 说明：toc_members.member 关系里 node_id 是「挂页面的目录节点」，file_id 是页面文件 id，
        ord 是建树时按目录行号分配的位序（决定候选顺序）。
        参数 use_dir_line：True 表示摘要取目录行原文（整树展开模式，与改造前一致，
                          取不到目录行号的页面直接跳过，同样是改造前的口径）；
                          False 表示摘要取 files.summary（下钻模式，规范第 5 点的 SQL 口径）。
        """
        rows = con.execute(
            "SELECT f.id, f.title, f.rel_path, f.abs_path, f.note_type, f.is_empty, f.is_evidence, "
            "       f.summary FROM toc_members m JOIN files f ON f.id = m.file_id "
            "WHERE m.node_id = ? ORDER BY m.ord LIMIT ?",
            (node_id, WIKI_TOC_PAGE_LIMIT)).fetchall()
        for r in rows:
            rel = r["rel_path"]
            line_no = first_line_at.get(r["id"], 0)
            # 同名页面多处出现只取首现（seen 集合与改造前的去重口径相同）
            if rel in seen:
                continue
            if use_dir_line:
                # 整树展开：没有目录行号的页面不是目录条目（改造前就跳过，这里保持）
                if line_no == 0:
                    continue
                line_text = lines[line_no - 1] if 0 < line_no <= len(lines) else ""
                # 摘要 = 目录条目行去掉双链标记后的说明文字（形如「—— 这篇笔记用大白话解释...」）
                summary = strip_wikilink_markup(line_text)
                summary = re.sub(r"^[\s\-\*\d]+[\.、)]\s*", "", summary).strip()
                summary = summary.split("——")[-1].strip() if "——" in summary else summary
                summary = summary[:80]
            else:
                # 下钻模式：目录树不存目录行原文，摘要直接用索引阶段生成的文件摘要
                summary = (r["summary"] or "")[:80]
            seen.add(rel)
            entries.append({
                "title": r["title"] or r["rel_path"],
                "rel_path": rel,
                "abs_path": r["abs_path"],
                "note_type": r["note_type"],
                "is_empty": bool(r["is_empty"]),
                "is_evidence": is_evidence_page(r["note_type"], bool(r["is_empty"])),
                "summary": summary,
                "section": section_title,
                "dir_line": line_no,
                "hop": 0,
                "via": None,
            })

    def _toc_full_entries(self, con, node_id: int, section_title: str, entries: list, seen: set,
                          lines: list, first_line_at: dict):
        """小库读法：递归走完整棵目录树，按「先本节点页面、再子目录」的顺序填 entries。

        名称由来：full = 全量，entries = 候选列表。
        递归顺序与改造前一致：先取本节点下挂页面（toc_members.ord 顺序），再按节点 id 顺序
        逐个钻进子目录（分区 / 分组 / 分段叶节点都按 id 序，等价于目录页行号顺序）。
        对真实库（root.leaf_count = 267 / 332）来说，走的就是改造前那条「根 -> 各分区 -> 页面」路径。
        """
        self._toc_append_pages(con, node_id, section_title, entries, seen, lines, first_line_at,
                               use_dir_line=True)
        for child in self._toc_dir_children(con, node_id):
            # 子目录标题建树时已用 clean_display_text 清洗过，这里直接使用
            self._toc_full_entries(con, child["id"], child["title"] or "", entries, seen,
                                   lines, first_line_at)

    def _toc_node_hit_counts(self, con, query: str) -> dict:
        """把「正文命中文件」沿目录树的 path 向上聚合，得到每个目录节点的命中页数。

        名称由来：hit counts = 命中计数（子树里有多少个页面被问题关键词命中）。
        做法（规范模块 3 第 4 点 a 的「经 toc_members 沿 path 向上聚合」）：
          1. 取模块 2 的 _content_hits(query)：{rel_path: (片段命中数, 命中词集合)}，
             它已经走 FTS5 索引，代价与全库规模无关；
          2. rel_path 分批（每批 400，避免 SQLite 单语句变量上限）点查 files.id；
          3. 用 toc_members.file_id 找到页面节点 id 与其物化路径 path（形如 /1/9/12/）；
          4. 把 path 按 "/" 拆成祖先链，每个祖先节点累加命中数——这样根节点得到全树命中总数，
             分区节点得到本分区命中总数，直接用于「每层取命中最集中的子目录」。
        返回：{节点 id: 命中页数}；问题没有任何正文命中时返回空字典（调用方据此进入弱信号路径）。
        为什么不用一条 JOIN 聚合 SQL：toc_members 只记录「页面直挂节点」，父节点的命中数需要
        沿 path 前缀累加，SQL 侧要么用 LIKE 前缀全表扫（O(节点数 x 命中数)），要么逐节点递归；
        命中文件数本身被 WIKI_FTS_FILE_LIMIT 限制在 300 以内，Python 侧按路径累加的规模是
        O(命中数 x 树深)，与全库规模无关，是目前最省的做法（与规范给出的 SQL 口径等价）。
        """
        hits = self._content_hits(query)
        if not hits:
            return {}
        cur = con.cursor()
        file_ids = []
        rel_list = list(hits)
        batch = 400    # 与 kb_migrate.TOC_BATCH 同量级：SQLite 单语句变量上限 999，留一半余量
        for i in range(0, len(rel_list), batch):
            chunk = rel_list[i:i + batch]
            placeholders = ",".join("?" for _ in chunk)
            rows = cur.execute(
                f"SELECT id FROM files WHERE rel_path IN ({placeholders})", tuple(chunk)).fetchall()
            file_ids.extend(r[0] for r in rows)
        counts = {}
        for i in range(0, len(file_ids), batch):
            chunk = file_ids[i:i + batch]
            placeholders = ",".join("?" for _ in chunk)
            rows = cur.execute(
                "SELECT n.path FROM toc_members m JOIN toc_nodes n ON n.id = m.node_id "
                f"WHERE m.file_id IN ({placeholders})", tuple(chunk)).fetchall()
            for (path,) in rows:
                # path 物化形式 /1/9/12/：拆成祖先 id 链，逐级累加
                for part in path.strip("/").split("/"):
                    if part.isdigit():
                        node_id = int(part)
                        counts[node_id] = counts.get(node_id, 0) + 1
        return counts

    def _toc_drill_entries(self, con, root_id: int, query: str, lines: list, first_line_at: dict):
        """大库读法：分层下钻，返回 (entries, error)。

        名称由来：drill = 下钻，entries = 候选列表。
        两条下钻策略（规范模块 3 第 4 点 a / b）：
          a. 词面信号存在（模块 2 的正文命中文件非空）：纯代码下钻。每层只看「子目录命中数」，
             取命中最集中的前 WIKI_TOC_DRILL_CHOICES（2）个分支；某个分支的子树没有命中时
             自然被排除；到达叶目录或 leaf_count ≤ WIKI_TOC_LEAF_EXPAND_MAX（60）时展开页面。
             全程零 token、零模型调用。
          b. 词面信号弱（正文命中为空）：从根起把「子目录标题 + 摘要 + 子树页数」交给 LingDT
             做 multi-choice 多选（最多选 2 个），最多下钻 WIKI_TOC_DRILL_MAX_DEPTH（3）次。
             模型调用失败时返回错误原因，由调用方（run_events）走「目录不可用 -> 混合检索选初始页」
             的既有路径，不在这里偷偷兜底。
        """
        entries, seen = [], set()
        counts = self._toc_node_hit_counts(con, query)
        if counts:
            # ---- 策略 a：词面信号下钻（零模型调用）----
            frontier = [(root_id, "")]
            # 树的物理深度最多 5 层（root/group/section/leaf/page），下钻最多走 4 步到达叶节点
            max_levels = 4
            for _level in range(max_levels):
                next_frontier = []
                for node_id, section_title in frontier:
                    children = self._toc_dir_children(con, node_id)
                    if not children or self._toc_leaf_count(con, node_id) <= WIKI_TOC_LEAF_EXPAND_MAX:
                        # 停止条件 c：叶目录或子树页面数已足够小，直接展开页面
                        self._toc_append_pages(con, node_id, section_title, entries, seen,
                                               lines, first_line_at, use_dir_line=False)
                        continue
                    # 按「命中页数降序、节点 id 升序」排序，只保留有命中的分支，取前 2 个
                    scored = sorted(
                        ((counts.get(c["id"], 0), c["id"], c) for c in children),
                        key=lambda item: (-item[0], item[1]))
                    chosen = [(c["id"], c["title"] or "") for n, _cid, c in scored
                              if n > 0][:WIKI_TOC_DRILL_CHOICES]
                    if not chosen:
                        # 本节点的子目录全都没有命中：问题信号落在本节点自身（页数已超上限），
                        # 直接把本节点页面展开作为候选，不再往没有命中的分支里钻
                        self._toc_append_pages(con, node_id, section_title, entries, seen,
                                               lines, first_line_at, use_dir_line=False)
                        continue
                    next_frontier.extend(chosen)
                frontier = next_frontier
                if not frontier:
                    break
            # 下钻层数用完仍未到叶目录：把剩余节点整棵子树按整树展开补齐
            for node_id, section_title in frontier:
                self._toc_full_entries(con, node_id, section_title, entries, seen,
                                       lines, first_line_at)
            return entries, None

        # ---- 策略 b：弱信号（概念类问题 / 正文命中为空）交给 LingDT 选子目录 ----
        return self._toc_drill_by_model(con, root_id, query, lines, first_line_at)

    @staticmethod
    def _toc_leaf_count(con, node_id: int) -> int:
        """取某目录节点的 leaf_count（子树页面总数）。

        名称由来：leaf count = 叶子页面计数（建树时自底向上统计并写在 toc_nodes 列上）。
        走主键点查；没有该节点时返回 0（按「页面数足够小」处理）。
        """
        row = con.execute("SELECT leaf_count FROM toc_nodes WHERE id=?", (node_id,)).fetchone()
        return int(row[0]) if row else 0

    def _toc_drill_by_model(self, con, root_id: int, query: str, lines: list, first_line_at: dict):
        """弱信号下钻：每层把子目录（标题 + 摘要）交给 LingDT 多选，最多选 2 个、最多钻 3 层。

        名称由来：by model = 由决策模型来选（对应规范模块 3 第 4 点 b）。
        题型说明：multi-choice（官方文档四种题型之一）返回 choices 数组，这里把子目录节点 id
        编成稳定的选项键 c1..cN（每层重新编号），模型返回后逐层校验键是否真在候选集内，
        不允许模型自由生成节点 id（与主流程选页的校验口径一致）。
        返回：(entries, error)；模型配置或调用失败时 entries 为 None、error 说明原因。
        """
        try:
            dt_cfg = load_dt_config()
        except Exception as exc:
            return None, f"决策模型配置失败：{exc}"
        entries, seen = [], set()
        frontier = [(root_id, "")]
        for depth in range(WIKI_TOC_DRILL_MAX_DEPTH):
            next_frontier = []
            for node_id, section_title in frontier:
                children = self._toc_dir_children(con, node_id)
                if not children or self._toc_leaf_count(con, node_id) <= WIKI_TOC_LEAF_EXPAND_MAX:
                    # 停止条件 c：已经到叶目录，直接展开页面
                    self._toc_append_pages(con, node_id, section_title, entries, seen,
                                           lines, first_line_at, use_dir_line=False)
                    continue
                # 选项文案：标题 + 类型 + 摘要 + 子树页数，供模型判断「哪个分支最可能回答该问题」
                key_map = {}
                criteria = {}
                for idx, c in enumerate(children, start=1):
                    key = f"c{idx}"
                    key_map[key] = c
                    criteria[key] = (f"《{c['title'] or '未命名分区'}》（{c['kind']}）"
                                     f"{(c['summary'] or '')[:60]}（{c['leaf_count']} 篇）")
                state = {"situation": query, "level": depth + 1,
                         "path_title": section_title or "知识库根目录"}
                questions = {
                    "choose_dir": {
                        "type": "multi-choice",
                        "instructions": "从候选子目录中选择最可能包含 `situation` 所问内容的目录"
                                        "（最多选 2 个；若都不相关则选空集）。",
                        "criteria": criteria,
                    },
                }
                try:
                    resp = lingdt_decide(state, questions, {}, dt_cfg)
                except Exception as exc:
                    return None, f"目录下钻决策失败：{exc}"
                valid, _problems = validate_dt_answers(questions, resp.get("answers") or {})
                choice = valid.get("choose_dir") or {}
                picked = [key_map[k] for k in (choice.get("choices") or [])
                          if k in key_map][:WIKI_TOC_DRILL_CHOICES]
                if not picked:
                    # 模型判断本层没有相关子目录：直接展开本层页面作为候选（不再往深处钻）
                    self._toc_append_pages(con, node_id, section_title, entries, seen,
                                           lines, first_line_at, use_dir_line=False)
                    continue
                next_frontier.extend((c["id"], c["title"] or "") for c in picked)
            frontier = next_frontier
            if not frontier:
                break
        # 下钻次数用完仍有分支：整树展开补齐，保证候选池不空
        for node_id, section_title in frontier:
            self._toc_full_entries(con, node_id, section_title, entries, seen,
                                   lines, first_line_at)
        return entries, None

    # ============== 两阶段召回与重排（模块 4：决策模型之前的候选组装）==============

    def _recall_fts_route(self, query: str) -> list:
        """FTS5 正文路召回：取模块 2 的文件聚合结果，按相关度排序返回 rel_path 列表。

        名称由来：recall = 召回（先不排序、尽量捞全），fts = 全文检索（chunks_fts），
        route = 一路（三路召回中的一路）。
        排序口径：命中词种数（区分度）降序 -> 片段命中次数降序 -> 路径升序（保证结果稳定），
        取前 WIKI_RECALL_FTS_LIMIT（150）个文件，与规范「FTS5 路 top 150」一致。
        """
        hits = self._content_hits(query)
        ordered = sorted(hits.items(), key=lambda kv: (-len(kv[1][1]), -kv[1][0], kv[0]))
        return [rel for rel, _v in ordered[:WIKI_RECALL_FTS_LIMIT]]

    def _recall_vector_route(self, query: str) -> list:
        """向量路召回：Qdrant 片段级检索前 150 条，聚合到文件后按最高余弦分排序。

        名称由来：vector = 向量（bge-small 嵌入后的语义检索），route = 一路。
        self.retrieval.vector_hits 内部包装 KBVectorStore（Qdrant 本地嵌入模式），其 search(query, limit)
        返回片段命中列表，每项含 rel_path（所属文件）、seq（片段序号）、score（余弦相似度）。
        聚合口径（规范「top 150 个 chunk，聚合到文件取最大分」）：
        一个页面有多个片段命中时只保留最高分，避免长文档因片段多而占优。
        """
        best = {}
        for h in self.retrieval.vector_hits(query, limit=WIKI_RECALL_VECTOR_LIMIT):
            rel = h["rel_path"]
            score = float(h["score"])
            if score > best.get(rel, -2.0):
                best[rel] = score
        return [rel for rel, _s in sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))]

    @staticmethod
    def _rrf_fuse(route_lists: list) -> dict:
        """RRF（Reciprocal Rank Fusion，倒数排名融合）：把多路召回的名次合成一个融合分。

        名称由来：reciprocal = 倒数，rank = 名次，fusion = 融合（业界通用算法，k 取 60）。
        公式：score(文件) = Σ_每路 1 / (k + 该路名次)，名次从 1 开始；该路没召回的文件不贡献分。
        为什么用它：BM25 是「负值、越小越相关」、余弦是「-1~1、越大越相关」，两者量纲与方向
        完全不同，直接加权相加会被某一方主导；只保留名次信息后两路就可比了。
        返回：{rel_path: 融合分}。
        """
        fused = {}
        for route in route_lists:
            for rank, rel in enumerate(route, start=1):
                fused[rel] = fused.get(rel, 0.0) + 1.0 / (WIKI_RRF_K + rank)
        return fused

    def _query_type(self, query: str, anchors: list, fused: dict) -> str:
        """判定问题类型，决定重排用哪套权重（规范「专有名词型 / 定义型分别调权重」）。

        名称由来：query type = 问题类型。
        判定顺序（先定义型、再专有名词型、最后普通型）：
          1. definition：问题命中 DEFINITION_QUERY_RE（「什么是 X / X 的定义 / X 是指什么」），
             这类问题靠语义匹配更稳，故提高向量与 RRF 权重（WIKI_RERANK_WEIGHTS_DEFINITION）；
          2. proper：问题里有概念/实体锚点命中（人名、项目名、系统名这类专有名词），
             或关键词很少但正文召回很集中，这类问题靠「锚点 + 关键词覆盖」最稳
             （WIKI_RERANK_WEIGHTS_PROPER，两项合计 0.5）；
          3. normal：其余问题用默认权重 WIKI_RERANK_WEIGHTS。
        """
        if DEFINITION_QUERY_RE.search(query or ""):
            return "definition"
        if anchors:
            return "proper"
        if fused and len(fused) >= 3:
            return "normal"
        return "proper"

    def _toc_leaf_map(self, rel_paths: list) -> dict:
        """查候选页面在目录树里挂靠的节点（用于「同一叶目录命中 ≥ 3 页」聚合与目录子树信号）。

        名称由来：toc = 目录树，leaf map = 叶子映射（页面 -> 它所在的目录节点）。
        返回：{rel_path: (node_id, 节点标题)}；页面不在目录树里时不出现在结果中。
        查询走 idx_toc_members_file（toc_members(file_id) 索引）与 files 表主键，按 400 一批点查。
        """
        out = {}
        if not rel_paths:
            return out
        con = sqlite3.connect(str(self.engine.db_path))
        con.row_factory = sqlite3.Row
        try:
            batch = 400
            for i in range(0, len(rel_paths), batch):
                chunk = rel_paths[i:i + batch]
                placeholders = ",".join("?" for _ in chunk)
                rows = con.execute(
                    "SELECT f.rel_path AS rel_path, m.node_id AS node_id, n.title AS title "
                    "FROM files f JOIN toc_members m ON m.file_id = f.id "
                    "JOIN toc_nodes n ON n.id = m.node_id "
                    f"WHERE f.rel_path IN ({placeholders})", tuple(chunk))
                for r in rows:
                    # 同一页面在多个分区出现时取第一个（与 _parse_directory 的「首现为准」口径一致）
                    out.setdefault(r["rel_path"], (int(r["node_id"]), r["title"] or ""))
        finally:
            con.close()
        return out

    def _in_degree_map(self, rel_paths: list) -> dict:
        """查候选页面的双链入度（被多少条双链指向），用于重排的「先验」信号。

        名称由来：in-degree = 入度（图论中指向该节点的边数），map = 映射。
        口径：links.resolved_file_id 统计（只算已解析成功的双链），走 idx_links_resolved 索引。
        返回：{rel_path: 入度}；没有入链的页面不出现在结果中（按 0 处理）。
        """
        out = {}
        if not rel_paths:
            return out
        con = sqlite3.connect(str(self.engine.db_path))
        con.row_factory = sqlite3.Row
        try:
            id_to_rel = {}
            batch = 400
            for i in range(0, len(rel_paths), batch):
                chunk = rel_paths[i:i + batch]
                placeholders = ",".join("?" for _ in chunk)
                for r in con.execute(
                        f"SELECT id, rel_path FROM files WHERE rel_path IN ({placeholders})",
                        tuple(chunk)):
                    id_to_rel[r["id"]] = r["rel_path"]
            ids = list(id_to_rel)
            for i in range(0, len(ids), batch):
                chunk = ids[i:i + batch]
                placeholders = ",".join("?" for _ in chunk)
                for fid, n in con.execute(
                        "SELECT resolved_file_id, COUNT(1) FROM links "
                        f"WHERE resolved_file_id IN ({placeholders}) "
                        "GROUP BY resolved_file_id", tuple(chunk)):
                    out[id_to_rel[fid]] = int(n)
        finally:
            con.close()
        return out

    def _rank_options(self, query: str, cands: list, batch_no: int = 0,
                      relaxed: bool = False) -> tuple:
        """阶段二重排 + 24 选项组装（模块 4 全流程）。

        名称由来：rank = 重排打分，options = 决策模型看到的选项。
        步骤：
          1. 三路召回：FTS5 路（_recall_fts_route）、向量路（_recall_vector_route）、
             结构路（本批候选现有顺序：锚点回链候选在最前，其后是目录 / 双链候选）；
          2. RRF 融合得到每个 rel_path 的融合分（_rrf_fuse，k=60）；
          3. 六项信号归一化（每项都在 0~1），按问题类型选权重加权求和：
             keyword  关键词覆盖度（命中词数/问题词数）× 密度（片段命中次数封顶 5 次）
             anchor   锚点距离：锚点直达候选 1.0；锚点候选的下一跳（hop=1 有 via）0.5；其余 0
             title    标题 / 相对路径里出现的关键词比例
             level    标题层级：目录页 0；所在分区标题命中关键词 1.0，未命中 0.5；无分区 0
             toc      目录子树命中聚合：同一目录节点下命中的候选页数封顶 3 页记 1.0
             indeg    双链入度：本批候选里的最大值归一化（仅作先验）
          4. 按总分降序得到全序候选（截断到 WIKI_OPTION_ORDER_LIMIT=300）；
          5. 聚合候选：同一目录节点下命中 ≥ WIKI_AGG_MIN_PAGES（3）页时合并成一个选项，
             选项标题形如「分区名（43 篇，命中 5 篇）」，被选中后展开得分最高的
             WIKI_AGG_EXPAND_PAGES（4）页；
          6. 组装 24 个选项：锚点 ≤ 8、融合排序 ≥ 12、目录通道 ≥ 4，先按文件与标题去重。
        参数 batch_no：当前批次号（0 起）。规范「每 24 个一批」：0 批按配额组装，
        后续批次按全序候选直接切片（第 batch_no 段 24 个）。
        参数 relaxed：是否处于「放宽召回」批次（规范：仍为空时剔除最不可靠关键词或改为向量优先），
        True 时把向量路排到第一路，让 RRF 更偏向语义召回。
        返回：(ordered, options)——ordered 是全序候选（含聚合占位项），options 是本批 24 个选项。
        """
        kws = parse_terms(query)
        n_kw = max(1, len(kws))
        hits = self._content_hits(query)
        fts_route = self._recall_fts_route(query)
        vector_route = self._recall_vector_route(query)
        structure_route = [c["rel_path"] for c in cands]
        # 放宽批次：向量优先（规范「剔除最不可靠关键词，或改为向量优先」）
        routes = ([vector_route, fts_route, structure_route] if relaxed
                  else [fts_route, vector_route, structure_route])
        fused = self._rrf_fuse(routes)
        anchors = [c for c in cands if c.get("anchor_pinned")]
        qtype = self._query_type(query, anchors, fused)
        if qtype == "definition":
            weights = WIKI_RERANK_WEIGHTS_DEFINITION
        elif qtype == "proper":
            weights = WIKI_RERANK_WEIGHTS_PROPER
        else:
            weights = WIKI_RERANK_WEIGHTS

        rel_list = [c["rel_path"] for c in cands]
        leaf_map = self._toc_leaf_map(rel_list)
        indeg_map = self._in_degree_map(rel_list)
        max_indeg = max(indeg_map.values()) if indeg_map else 0
        # 目录子树命中聚合：统计每个目录节点下「正文真正命中」的候选页数。
        # 只数 hits 里出现的页面（而不是所有候选），否则整棵目录树都会算成命中，
        # 聚合会把 24 个选项压成一两个大分区，决策模型就没法细选了。
        toc_counts = {}
        for rel in rel_list:
            leaf = leaf_map.get(rel)
            if leaf and rel in hits:
                toc_counts[leaf[0]] = toc_counts.get(leaf[0], 0) + 1

        # ---- 逐候选算六项信号并加权求和 ----
        for c in cands:
            rel = c["rel_path"]
            hit_n, hit_kws = hits.get(rel, (0, set()))
            signals = {
                # 关键词覆盖度（命中词种数占比）× 密度（命中次数封顶 5）
                "keyword": (len(hit_kws) / n_kw) * min(1.0, hit_n / 5.0),
                # 锚点距离：锚点直达 1.0；锚点候选的下一跳 0.5；其余 0
                "anchor": (1.0 if c.get("anchor_pinned")
                           else (0.5 if c.get("via") and c.get("hop", 0) == 1 else 0.0)),
                # 标题 / 路径字面命中比例
                "title": sum(1 for kw in kws
                             if kw and (kw in (c.get("title") or "") or kw in rel)) / n_kw,
                # 命中块的标题层级（用所在目录分区标题近似：命中 1.0、有分区未命中 0.5、目录页 0）
                "level": (0.0 if c.get("note_type") == "目录"
                          else (1.0 if c.get("section") and any(
                              kw and kw in c["section"] for kw in kws)
                          else (0.5 if c.get("section") else 0.0))),
                # 目录子树命中聚合
                "toc": min(1.0, toc_counts.get(leaf_map.get(rel, (0, ""))[0], 0) / 3.0),
                # 双链入度（先验，按本批最大值归一）
                "indeg": (indeg_map.get(rel, 0) / max_indeg) if max_indeg else 0.0,
                # RRF 融合分（按本批最大值归一）
                "rrf": fused.get(rel, 0.0),
            }
            max_rrf = max(fused.values()) if fused else 0.0
            if max_rrf:
                signals["rrf"] = signals["rrf"] / max_rrf
            c["signals"] = signals
            c["rerank_score"] = sum(weights[key] * signals[key] for key in weights)
            c["query_type"] = qtype

        ordered = sorted(cands, key=lambda x: -x["rerank_score"])[:WIKI_OPTION_ORDER_LIMIT]

        # ---- 聚合候选：同一目录分区下「正文命中」≥ 3 页时合并为一个选项 ----
        # 聚合口径（模块 4）：只合并真正被问题关键词命中的页面，且不合并锚点直达候选与
        # 混合检索补充候选（这两类必须让决策模型逐个看到，合并会破坏它们的优先级）。
        group_of_leaf = {}
        for c in ordered:
            if c["rel_path"] not in hits:
                continue   # 标题/摘要字面命中但正文没命中的页面不参与聚合
            if c.get("anchor_pinned") or c.get("hybrid_pinned"):
                continue
            leaf = leaf_map.get(c["rel_path"])
            if leaf:
                group_of_leaf.setdefault(leaf[0], []).append(c)
        merged_agg = {}
        agg_owner = {}   # rel_path -> 聚合选项（该页面属于哪个聚合组）
        agg_head = {}    # 聚合选项 rel_path -> 组内得分最高成员的 rel_path（决定插入位置）
        for node_id, members in group_of_leaf.items():
            if len(members) < WIKI_AGG_MIN_PAGES:
                continue
            best = members[0]   # members 已按重排分降序，第一个就是得分最高的页面
            agg = merged_agg[node_id] = {
                "title": f"{best.get('section') or '目录分区'}"
                         f"（{len(members)} 篇，命中 {len(members)} 篇）",
                "rel_path": f"__agg__/{node_id}",
                "abs_path": "",
                "note_type": "目录聚合",
                "is_empty": False,
                "is_evidence": False,
                "summary": f"同一目录分区下命中的 {len(members)} 篇页面，选中后展开得分最高的 "
                           f"{WIKI_AGG_EXPAND_PAGES} 篇",
                "section": best.get("section") or "",
                "dir_line": 0,
                "hop": best.get("hop", 0),
                "via": None,
                "aggregate": {"node_id": node_id,
                              "members": members[:WIKI_AGG_EXPAND_PAGES],
                              "total": len(members)},
                "rerank_score": best["rerank_score"],
                "signals": best["signals"],
                "query_type": qtype,
            }
            agg_head[agg["rel_path"]] = best["rel_path"]
            # 组内全部页面都从全序里撤下，改为通过聚合选项展开（其余成员分数更低，
            # 展开时只取前 WIKI_AGG_EXPAND_PAGES 页，与规范一致）
            for m in members:
                agg_owner[m["rel_path"]] = agg
        # 聚合项插入到它「最好成员」的位置；组内其他页面不再单独出现
        ordered2 = []
        placed = set()
        for c in ordered:
            agg = agg_owner.get(c["rel_path"])
            if agg is not None:
                if agg["rel_path"] not in placed and c["rel_path"] == agg_head[agg["rel_path"]]:
                    ordered2.append(agg)
                    placed.add(agg["rel_path"])
                continue
            ordered2.append(c)
        ordered2 = sorted(ordered2, key=lambda x: -x["rerank_score"])[:WIKI_OPTION_ORDER_LIMIT]

        # ---- 组装本批选项 ----
        if batch_no == 0:
            options = []
            seen = set()

            def _add(item):
                key = (item.get("rel_path"), item.get("title"))
                if key in seen or len(options) >= WIKI_BATCH_SIZE:
                    return False
                seen.add(key)
                options.append(item)
                return True

            # 1) 锚点直达候选（≤ 8，按重排分降序）
            for c in sorted((x for x in ordered2 if x.get("anchor_pinned")),
                            key=lambda x: -x["rerank_score"])[:WIKI_OPTION_ANCHOR_MAX]:
                _add(c)
            # 2) 融合排序候选（≥ 12，跳过已在选项里的）
            fusion_added = 0
            for c in ordered2:
                if fusion_added >= WIKI_OPTION_FUSION_MIN:
                    break
                if _add(c):
                    fusion_added += 1
            # 3) 目录通道候选（≥ 4，hop=0 的目录条目 / 目录下钻页面）
            dir_added = 0
            for c in ordered2:
                if dir_added >= WIKI_OPTION_DIR_MIN:
                    break
                if c.get("hop", 0) == 0 and _add(c):
                    dir_added += 1
            # 4) 剩余名额按全序补齐
            for c in ordered2:
                if not _add(c):
                    continue
        else:
            # 后续批次：直接按全序候选切片（第 batch_no 段，每段 WIKI_BATCH_SIZE 个）
            start = batch_no * WIKI_BATCH_SIZE
            options = ordered2[start:start + WIKI_BATCH_SIZE]
        return ordered2, options

    def _match_anchor_pages(self, query: str) -> list:
        """纯代码匹配问题中出现的概念/实体名词，返回命中的锚点页列表（不调用任何模型）。

        锚点（anchor，航海「锚」，引申为固定起点）：空概念/实体页是知识库的检索枢纽节点，
        问题里出现它的名字时，直接以它为起点沿双链查，比在目录候选里被动等决策模型选中更准。
        匹配来源（改造后统一取自索引库的锚点名词典 anchor_terms 表）：
          - anchor_terms.term_norm：迁移时由「页面标题 + 指向该页的双链目标名/别名」归一化写入
            （clean_display_text 去表情符号后再 casefold 小写），src='title' 表示来自标题，
            src='alias' 表示来自别名）；
          - anchor_terms.in_degree（被多少条双链指向）、df_files（在多少篇笔记的正文里出现）
            两个派生列，用于过滤与排序，使本函数的代价与全库规模无关。
        匹配方式（模块 1 第 1~4 点）：
          1. 子串枚举：把问题文本切成 2~WIKI_ANCHOR_MAX_TERM_LEN（12）字的全部子串，
             分批用 anchor_terms 主键（term_norm, file_id 复合主键的 WITHOUT ROWID 表）做等值
             查词条；查询次数只与问题长度有关、与锚点页数无关（替代改造前按页逐个查别名的 N+1）。
             之后做「最长匹配去重」：较长词条覆盖它内部包含的较短词条（问题里出现「多智能体系统」
             时，不再把其中的「智能体」也算一个独立锚点）。
          2. 过滤：入度为 0 的空页剔除（没有任何页面指向它，不可能被用到）；df_files 超过噪声
             阈值（与模块 2 同一口径 T = min(max(10, 文件数 x 15%), WIKI_NOISE_ABS_MAX)）的词条
             剔除（这种词是「项目」「文档」一类泛词，没有区分度）；ASCII 短词（长度 ≤ 3，如 AI、OA）
             必须满足词边界且与页面标题/别名的原样大小写一致，避免「AI」命中 persAI 这类无关位置。
          3. 同名消歧：同一词条对应多个实体页时，用各实体「回链页的标题与路径」去匹配问题其余
             关键词打分；第一名 ≥ 第二名 WIKI_ANCHOR_DEDUPE_RATIO（1.5）倍才单选，否则保留打分
             最高的 WIKI_ANCHOR_SAME_NAME_MAX（3）个，并在 self._anchor_notes 里留一条轨迹提示
             （列出各实体路径与回链数，提示可补充所属项目限定）。
          4. 排序：得分 = idf(df_files) + 0.5 * log(1 + in_degree)，取前 WIKI_ANCHOR_MAX 个。
             含义是「词越稀有越具体 + 被引用越多越核心」；回链页的具体截取（每锚点最多 12 页）
             在 _expand_anchor_backlinks 里做。
        同一页命中多个名字（标题 + 别名）时保留最长命中词作代表，避免「Agent / Agents」双记；
          同长度时标题优先于别名（与改造前口径一致）。
        返回元素结构与 _expand_candidates 的候选字段对齐（便于直接进候选池/读页流程）：
          {title, rel_path, abs_path, note_type, is_empty, is_evidence, summary,
           section, dir_line, hop, via, hit_name}。
        """
        # 同名消歧提示：本次调用产出的提示文本，由 run_events 写进检索轨迹（每次调用重置）
        self._anchor_notes = []
        # 取问题原文（保留用户输入的大小写，供别名命中时展示），超长按上限截断，
        # 保证子串枚举量可控（见 ANCHOR_QUERY_MAX_CHARS 的说明）。
        raw = (query or "").strip()[:ANCHOR_QUERY_MAX_CHARS]
        if not raw:
            return []

        # 第一步：把问题文本切成 2~12 字的全部子串（只保留长度 >= MIN_ANCHOR_TERM_LEN 的部分）。
        # 词典写入时同样丢弃短于 MIN_ANCHOR_TERM_LEN 的词条，两侧阈值取自同一个常量，保证口径一致；
        # 长度上限取 WIKI_ANCHOR_MAX_TERM_LEN（12），概念的规范名词不会超过这个长度。
        # 子串按「归一化形式 -> 首次出现的原文写法」存进字典：
        #   - 键 term_norm 用于查词典（词典里存的就是归一化词条）；
        #   - 值保留用户在问题里输入的原始大小写，作为别名命中时的展示名（与改造前展示口径一致）。
        # 用字典而不是列表，顺带完成去重：同一子串在问题里出现多次时只查一次词典。
        candidates = {}
        length = len(raw)
        for start in range(length):
            for end in range(start + MIN_ANCHOR_TERM_LEN,
                             min(length, start + WIKI_ANCHOR_MAX_TERM_LEN) + 1):
                piece = raw[start:end]
                # casefold：大小写归一（英文概念名如 Agent/agent 视为同词）
                candidates.setdefault(piece.casefold(), piece)
        # 按词条长度降序查：先命中的就是该页最长的词条，后续短词条无需覆盖（见下方 best 的合并规则）
        ordered = sorted(candidates, key=len, reverse=True)

        con = sqlite3.connect(str(self.engine.db_path))
        con.row_factory = sqlite3.Row
        try:
            total_files = con.execute("SELECT COUNT(1) FROM files").fetchone()[0]
            # 噪声阈值与模块 2 同一口径：相对阈值取较小者，百万级库不会被 15% 放大成十几万
            noise_limit = min(max(10, int(total_files * 0.15)), WIKI_NOISE_ABS_MAX)
            # 分批查询：一次 SQL 用 IN 带上 ANCHOR_LOOKUP_BATCH 个候选子串，
            # 让 SQLite 在一次调用里完成多次主键查找，避免「一个子串一次 Python 往返」的开销
            # （实测 46 字问题从逐条查询的 27ms 降到 2.7ms）。
            # 批大小取 400 是保守值：老版本 SQLite 单条语句的绑定参数上限为 999，留足余量。
            # 选出的列包含 in_degree / df_files 两个派生列，它们是本模块过滤与排序的唯一依据。
            sql_head = (
                "SELECT t.term_norm, t.src, t.in_degree, t.df_files, f.id, f.rel_path, "
                "f.abs_path, f.title, f.note_type, f.is_empty "
                "FROM anchor_terms t JOIN files f ON f.id = t.file_id "
                "WHERE t.term_norm IN ("
            )
            rows_all = []
            for i in range(0, len(ordered), ANCHOR_LOOKUP_BATCH):
                chunk = ordered[i:i + ANCHOR_LOOKUP_BATCH]
                # 每个 ? 对应一个候选子串；term_norm 是 anchor_terms 的主键首列
                # （term_norm, file_id 复合主键的 WITHOUT ROWID 表），查询走主键索引，不做全表扫描。
                rows_all.extend(con.execute(
                    sql_head + ",".join("?" for _ in chunk) + ")", chunk).fetchall())

            # ---- 过滤（模块 1 第 2 点）：噪声词条 / 入度为 0 的空页 ----
            kept_rows = []
            for r in rows_all:
                if int(r["df_files"]) > noise_limit:
                    continue    # 出现在过多笔记正文里的泛词，没有区分度
                if int(r["in_degree"]) <= 0 and bool(r["is_empty"]):
                    continue    # 没有任何页面指向的空概念/实体页，沿回链走不到任何内容
                kept_rows.append(r)
            if not kept_rows:
                return []

            # ---- 最长匹配去重：较长词条覆盖它内部包含的较短词条 ----
            matched_terms = sorted({r["term_norm"] for r in kept_rows}, key=len, reverse=True)
            kept_terms = []
            for t in matched_terms:
                if any(t in longer for longer in kept_terms):
                    continue
                kept_terms.append(t)

            # ---- 同一页多个词条命中：保留最长词条（同长时标题来源优先，与改造前口径一致）----
            best = {}
            for r in kept_rows:
                if r["term_norm"] not in kept_terms:
                    continue
                prev = best.get(r["id"])
                if prev is None:
                    best[r["id"]] = r
                    continue
                prev_key = (len(prev["term_norm"]), 1 if prev["src"] == "title" else 0)
                cur_key = (len(r["term_norm"]), 1 if r["src"] == "title" else 0)
                if cur_key > prev_key:
                    best[r["id"]] = r

            # ---- 别名原始写法：anchor_terms 只存归一化小写词条，别名原本的大小写
            # （如 [[目标|Skills]] 里的 Skills）要回 links 表取，同时用于 ASCII 短词的大小写校验 ----
            ids = sorted(best)
            alias_by_file = {}
            for i in range(0, len(ids), ANCHOR_LOOKUP_BATCH):
                chunk_ids = ids[i:i + ANCHOR_LOOKUP_BATCH]
                placeholders = ",".join("?" for _ in chunk_ids)
                for row in con.execute(
                        "SELECT resolved_file_id, alias FROM links "
                        f"WHERE resolved_file_id IN ({placeholders}) AND alias IS NOT NULL",
                        chunk_ids):
                    cleaned = clean_display_text(row["alias"] or "").strip()
                    if cleaned:
                        alias_by_file.setdefault(row["resolved_file_id"], []).append(cleaned)

            # ---- ASCII 短词校验（模块 1 第 2 点）：长度 ≤ 3 的纯英文/数字词条，
            # 必须与页面标题或别名的原样大小写一致，且在问题原文里落在词边界上 ----
            filtered = {}
            for fid, r in best.items():
                term = r["term_norm"]
                if _is_ascii_short_term(term):
                    names = [clean_display_text(r["title"] or "").strip()] + alias_by_file.get(fid, [])
                    # 只认「写法与词条归一化后完全相同」的名字，再要求该写法在问题里有合法词边界
                    if not any(n and n.casefold() == term and _has_word_boundary(raw, n) for n in names):
                        continue
                filtered[fid] = r
            best = filtered
            if not best:
                return []

            # ---- 同名消歧（模块 1 第 3 点）：同一词条对应多个实体页 ----
            groups = {}
            for fid, r in best.items():
                groups.setdefault(r["term_norm"], []).append(r)
            chosen = {}
            for term, group in groups.items():
                display_term = candidates.get(term, term)
                if len(group) == 1:
                    chosen[group[0]["id"]] = group[0]
                    continue
                scores = self._anchor_entity_scores(con, group, raw, term)
                ranked = sorted(group, key=lambda r: -scores.get(r["id"], 0.0))
                top = scores.get(ranked[0]["id"], 0.0)
                second = scores.get(ranked[1]["id"], 0.0) if len(ranked) > 1 else 0.0
                if top > 0 and top >= second * WIKI_ANCHOR_DEDUPE_RATIO:
                    # 第一名明显领先：按语境唯一确定，只保留它
                    chosen[ranked[0]["id"]] = ranked[0]
                    self._anchor_notes.append(
                        f"同名实体『{display_term}』共 {len(group)} 个，"
                        f"按回链标题匹配唯一确定为《{ranked[0]['title']}》"
                        f"（{ranked[0]['rel_path']}，回链 {ranked[0]['in_degree']} 条）")
                else:
                    # 无法唯一确定：保留打分最高的若干实体，全部检索并在作答里分别列出
                    picked = ranked[:WIKI_ANCHOR_SAME_NAME_MAX]
                    for r in picked:
                        chosen[r["id"]] = r
                    detail = "；".join(
                        f"《{r['title']}》{r['rel_path']}（回链 {r['in_degree']} 条）"
                        for r in ranked[:WIKI_ANCHOR_SAME_NAME_MAX])
                    self._anchor_notes.append(
                        f"『{display_term}』对应 {len(group)} 个实体：{detail}；"
                        f"已全部检索，可补充所属项目限定")

            # ---- 排序（模块 1 第 4 点）：idf(df_files) + 0.5 * log(1 + in_degree) ----
            # idf（inverse document frequency，逆文档频率）= 词条的稀有度：df 越小 ipf 越大，
            # 说明这个词越具体（「多智能体编排」比「项目」更能定位内容）；
            # 入度（in_degree）= 被多少条双链指向，代表该实体在知识库里的核心程度。
            # 两者相加：既偏好具体名词，又不让「冷门到没人引用」的空页排在最前。
            base = max(1, total_files)

            def _anchor_score(r) -> float:
                df = max(1, int(r["df_files"]))
                idf = math.log((base + 1) / (df + 1))
                return idf + 0.5 * math.log(1 + max(0, int(r["in_degree"])))

            ranked_pages = sorted(chosen.values(), key=_anchor_score, reverse=True)

            hits = []
            for r in ranked_pages[:WIKI_ANCHOR_MAX]:
                term = r["term_norm"]
                title = clean_display_text(r["title"] or "").strip()
                if title and title.casefold() == term:
                    # 命中词条就是页面标题的归一化结果：展示标题原文（保留原有大小写，如 Agent）
                    display = title
                else:
                    # 命中的是别名：优先用 links 表里别名原始写法（如 Skills）；
                    # 词典里若已没有对应别名（词条来自历史数据），退回用户输入里的写法
                    display = candidates.get(term, term)
                    for alias in alias_by_file.get(r["id"], ()):
                        if alias.casefold() == term:
                            display = alias
                            break
                hits.append({
                    "title": title or r["rel_path"],
                    "rel_path": r["rel_path"],
                    "abs_path": r["abs_path"],
                    "note_type": r["note_type"],
                    "is_empty": bool(r["is_empty"]),
                    "is_evidence": is_evidence_page(r["note_type"], bool(r["is_empty"])),
                    "summary": f"锚点直达：问题命中「{display}」",
                    "section": "",
                    "dir_line": 0,
                    "hop": 0,
                    "via": None,
                    "hit_name": display,
                })
            return hits
        finally:
            con.close()

    def _anchor_entity_scores(self, con, group: list, raw: str, term: str) -> dict:
        """给同名实体的每个候选页打「与问题其余关键词的匹配度」分（同名消歧专用）。

        名称由来：entity = 实体（同名但属于不同项目/部门的概念或实体页），scores = 分数。
        做法（模块 1 第 3 点）：取每个实体「回链页」的标题与相对路径（即知识库里哪些笔记
        提到了这个实体）拼成一段文本，再用问题里「除该词条本身之外」的关键词去做字面命中
        计数——命中越多，说明这个实体所处语境越贴近提问。
        为什么用回链页而不是实体页自身：空概念/实体页本身没有正文，唯一可用的语境信号
        就是「谁在什么标题的笔记里提到了它」。
        参数 con：已连接的 SQLite 连接；group：同一归一化词条下的候选页（files 行 + 词条列）；
        raw：问题原文；term：该组共有的归一化词条。
        返回 {file_id: 命中关键词个数}。
        """
        kws = [k for k in parse_terms(raw) if k.casefold() != term]
        ids = [r["id"] for r in group]
        placeholders = ",".join("?" for _ in ids)
        # 每个实体最多取 WIKI_ANCHOR_BACKLINK_LIMIT 条回链参与打分：整体 LIMIT 按「实体数 x 12」，
        # 保证这条 SQL 的返回行数与同名实体规模无关（避免某个热门实体有上千条回链时全量拉回）
        rows = con.execute(
            "SELECT l.resolved_file_id AS fid, f.title AS title, f.rel_path AS path "
            "FROM links l JOIN files f ON f.id = l.file_id "
            f"WHERE l.resolved_file_id IN ({placeholders}) "
            "AND l.status='resolved' AND l.is_embed=0 "
            "ORDER BY l.resolved_file_id, l.line_no LIMIT ?",
            ids + [len(ids) * WIKI_ANCHOR_BACKLINK_LIMIT]).fetchall()
        texts = {}
        for r in rows:
            texts.setdefault(r["fid"], []).append(f"{r['title'] or ''} {r['path'] or ''}")
        scores = {}
        for fid in ids:
            blob = " ".join(texts.get(fid, ())).casefold()
            scores[fid] = float(sum(1 for k in kws if k.casefold() in blob))
        return scores

    def _expand_anchor_backlinks(self, anchors: list, visited: dict, query: str = "") -> list:
        """从锚点空页出发沿「回链（反向双链）」提取起步候选（来源页 -> 锚点页的双链关系）。

        背景：空概念/实体页按规范是空文件、自身没有任何双链出链，它与其他 Wiki 页的连接
        方向是「知识页 --[[锚点名]]--> 概念页」（实测 Agent 概念页出链 0 条、回链 46 条）。
        因此从空枢纽页起步必须沿回链反向走，才能到达讨论该概念/实体的知识页；
        后续跳数再由这些知识页沿正常出链扩展（hop+1，见 _expand_candidates，逻辑不变）。
        做法：查索引库 links 表中 resolved_file_id 指向锚点页的双链记录，来源页即回链页
        （排除目录页与已访问页 visited，复用 _expand_candidates 的候选字段结构，便于直接进候选池）。
        模块 1 第 4 点补充：每个锚点最多入池 WIKI_ANCHOR_BACKLINK_LIMIT（12）页，排序口径为
        「正文关键词命中次数降序 -> 来源页入度降序 -> 双链行号升序」——正文里真的讨论过问题
        关键词的页面先读，其次是知识库里被引用较多的核心页面。
        参数 query：用户问题，用于取正文关键词命中表（命中表由 _content_hits 缓存，不会重复查库）。
        溯源（via）记录「锚点名 <- 来源页第 N 行 [[锚点名]]」，满足「扩展路径可回链核验」红线。
        """
        out, seen = [], set()
        # 正文关键词命中表（与模块 2 同一份缓存）：用来给回链页排序——正文里真的讨论过问题
        # 关键词的页面，比「只在标题里被链接」的页面更值得先读
        content_hits = self._content_hits(query) if query else {}
        for a in anchors:
            anchor_title = a["title"]
            # 取回链页（来源页 -> 锚点页的双链记录）。LIMIT 是「考察上限」：枢纽锚点可能有
            # 上千条回链，这里只取前 ANCHOR_BACKLINK_FETCH（200）条做排序，再选最相关 12 条入池，
            # 保证单个锚点的开销是常数级，不随全库规模增长。
            rows = self.graph.backlinks(a["rel_path"], limit=ANCHOR_BACKLINK_FETCH)
            # 过滤：已访问页、目录页（目录只做导航，不作起步候选）
            cand = [r for r in rows if r["rel_path"] not in visited and r["note_type"] != "目录"]
            cand = [r for r in cand if r["rel_path"] not in seen]
            if not cand:
                continue
            # 来源页自身的入度（被多少条双链指向）：LinkGraph 一次 GROUP BY 点查取回，
            # 作为「页面在库里的核心程度」先验；查询行数不超过 cand 数，不构成 N+1
            in_deg = self.graph.in_degrees([r["rel_path"] for r in cand])
            # 排序口径（模块 1 第 4 点）：正文关键词命中次数降序 -> 来源页入度降序 -> 行号升序
            # （行号升序保证同分时按双链在原文出现的先后排，结果稳定可复现）
            cand.sort(key=lambda r: (-content_hits.get(r["rel_path"], (0, set()))[0],
                                     -in_deg.get(r["rel_path"], 0), r["line_no"]))
            for lr in cand[:WIKI_ANCHOR_BACKLINK_LIMIT]:
                t_rel = lr["rel_path"]
                seen.add(t_rel)
                out.append({
                    "title": lr["title"] or t_rel,
                    "rel_path": t_rel,
                    "abs_path": lr["abs_path"],
                    "note_type": lr["note_type"],
                    "is_empty": bool(lr["is_empty"]),
                    "is_evidence": is_evidence_page(lr["note_type"], bool(lr["is_empty"])),
                    "summary": f"回链直达：《{lr['title'] or t_rel}》提及《{anchor_title}》",
                    "section": "",
                    "dir_line": 0,
                    "hop": 1,
                    # via 溯源：谁在第几行用 [[锚点名]] 指向了锚点页（回链触发，与出链扩展口径区分）；
                    # backlink 标记让轨迹渲染如实写成「来源页提及锚点」而非「锚点指向来源页」
                    "via": {"via_title": anchor_title, "via_rel_path": a["rel_path"],
                            "link_line": lr["line_no"], "target_name": lr["alias"] or anchor_title,
                            "backlink": True},
                })
        return out

    def _content_hits(self, query: str) -> dict:
        """统计问题关键词在候选正文里的命中（人名、工号等只出现在正文里的词）。

        背景：目录候选的标题/摘要/路径打分只覆盖「标题层」关键词，「林涛」「XS0411」
        这类正文里才出现的词在标题层命中为 0，预筛会全体平局、退化为原序截断，
        把真正相关的正文页挡在候选外（实测林涛问题 5 轮空选 0 页）。
        做法：旧版对 chunks 表逐词 LIKE '%词%' 字面子串匹配，每个词都要全表扫描 chunks.text，
        百万级规模下代价不可接受；现改为查已建好的 chunks_fts（FTS5 分词倒排索引），
        查询代价只与命中片段数有关、与全库片段总数无关。
        查询口径与 kb_migrate._df_files 保持一致：
          1. text_seg: 列限定 —— chunks_fts 有 text_seg（正文分词）和 title_seg（标题+标题路径分词）
             两列，本函数语义是「正文命中」，必须限定 text_seg 列，避免标题命中被误计入；
          2. jieba 分词短语 —— 关键词先经 segment_text（jieba 切词空格连接）再包成 FTS5 短语，
             与建库时写入 text_seg 的分词口径一致，多词关键词（如「AI质检系统」）才能命中；
             短语内的双引号剔除，防止破坏 FTS5 查询语法（不转义、不 fallback）。
        口径差异（如实说明）：FTS5 按词元匹配，旧 LIKE 按子串匹配。例如「项目」旧版可命中
        「项目管理」「子项目」，FTS5 只命中独立词元「项目」；命中数 n 因此可能少于旧版，
        但命中词集合 ks 与排序用途（区分度打分）不受影响。
        模块 2 的四项改造：
          1. 一次问答内缓存：同一 query 第二次起直接返回上次结果（5 轮决策循环不再查库）；
          2. 噪声阈值：T = min(max(10, 全库文件数 x 15%), WIKI_NOISE_ABS_MAX（默认 20000))，
             百万级库不会被 15% 放大成十几万而让泛词逃过过滤；
          3. 词表预判：先查 chunks_vocab（FTS5 的 fts5vocab 词表视图，term/doc 两个字段）
             的 doc 数，doc ≤ T 的词必定不是噪声，跳过精确计数；只有 doc > T 的少数词才做
             精确计数（SELECT DISTINCT file_id ... LIMIT T+1），把「全表倒排遍历」降到少数词；
          4. 多词召回：每个非噪声词内层按 bm25(chunks_fts, 1.0, 3.0) 升序（SQLite 的 bm25
             是负值，越小越相关）取前 WIKI_FTS_PER_TERM_LIMIT（2000）个文件分组，
             各词结果合并后按 file_id 聚合出「命中词种数 / 总命中次数 / 最佳 bm25」，
             再按「词种数降序、最佳 bm25 升序」取前 WIKI_FTS_FILE_LIMIT（300）个文件
             （SQLite 不允许在 UNION ALL 分支上分别带 LIMIT，故改为每词一次点查后在程序内合并，
              查询次数等于关键词个数，不随库规模增长）。
        返回 {rel_path: (正文命中总次数, 命中词集合)}（结构不变，调用方无需改动）。
        """
        # 问答内缓存：本实例是「一次问答一个实例」，同一 query 的结果在 5 轮决策里直接复用
        if self._content_hits_cache is not None and self._content_hits_cache[0] == query:
            return self._content_hits_cache[1]
        kws = parse_terms(query)
        if not kws:
            self._content_hits_cache = (query, {})
            return {}
        con = sqlite3.connect(str(self.engine.db_path))
        con.row_factory = sqlite3.Row
        try:
            total_files = con.execute("SELECT COUNT(1) FROM files").fetchone()[0]
            # 噪声阈值：相对阈值与绝对上限取较小者（见 WIKI_NOISE_ABS_MAX 的说明）
            noise_limit = min(max(10, int(total_files * 0.15)), WIKI_NOISE_ABS_MAX)
            usable = []   # 通过噪声判定、参与召回的关键词
            for k in kws:
                # 词元：segment_text 把关键词按 jieba 切开，用于查 fts5vocab 词表
                tokens = segment_text(k).split()
                if not tokens:
                    continue
                vocab_rows = con.execute(
                    "SELECT term, doc FROM chunks_vocab WHERE term IN ("
                    + ",".join("?" * len(tokens)) + ")",
                    [t.lower() for t in tokens]).fetchall()
                docs = [int(r["doc"]) for r in vocab_rows]
                # 词表里查不到的词元 doc 视为 0（该词元根本不存在），短语命中文件数不可能更多；
                # 取各词元 doc 的最小值作为「短语命中文件数」的上界：短语不可能比它包含的
                # 任一词元命中更多片段，所以最小值 ≤ 阈值就必定不是噪声词，省掉精确计数
                if len(docs) < len(tokens) or (docs and min(docs) <= noise_limit):
                    usable.append(k)
                    continue
                phrase = 'text_seg:"' + segment_text(k).replace('"', "") + '"'
                # 精确计数：最多数到 T+1 个不同文件就够判定（LIMIT 让倒排遍历提前停止）
                hit_files = con.execute(
                    "SELECT COUNT(1) FROM ("
                    "  SELECT DISTINCT c.file_id FROM chunks_fts "
                    "  JOIN chunks c ON c.id = chunks_fts.rowid "
                    "  WHERE chunks_fts MATCH ? LIMIT ?)",
                    (phrase, noise_limit + 1)).fetchone()[0]
                if hit_files > noise_limit:
                    continue   # 命中文件数超过阈值 = 噪声词（无区分度），剔除
                usable.append(k)
            if not usable:
                self._content_hits_cache = (query, {})
                return {}
            # 多词召回：每个词一层「按 bm25 升序 + LIMIT」的分组查询，再在 Python 里合并成
            # file_id -> (总命中次数, 最佳 bm25, 命中词集合)。
            # 为什么不用一条 UNION ALL：SQLite 的语法不允许在 UNION ALL 的各个分支上分别写
            # ORDER BY / LIMIT（实测报 near "UNION": syntax error），而每个词单独截断正是
            # 「避免高词频词把几万文件全捞回来」的关键；拆成「每词一次点查」把查询次数
            # 固定为「关键词个数」（通常 2~5 次），不随全库规模增长，不构成 N+1。
            merged = {}
            for i, k in enumerate(usable):
                phrase = 'text_seg:"' + segment_text(k).replace('"', "") + '"'
                # bm25() 只允许出现在「直接遍历 FTS5 表」的单层 SELECT 里（带 GROUP BY 或塞进
                # 子查询都会被 SQLite 拒绝：unable to use function bm25 in the requested context），
                # 所以这里按「片段」取回前 WIKI_FTS_PER_TERM_LIMIT（2000）行最佳排名结果，
                # 再在程序里按 file_id 聚合成「命中次数 n」与「最佳分 best」——这正是
                # 「JOIN chunks 后按 file_id 聚合」的实现方式，且 LIMIT 让倒排遍历提前停止。
                rows = con.execute(
                    "SELECT c.file_id AS fid, bm25(chunks_fts, 1.0, 3.0) AS score"
                    " FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid"
                    " WHERE chunks_fts MATCH ?"
                    # SQLite 的 bm25 返回负值（越小越相关），升序即最相关片段在前
                    " ORDER BY score LIMIT ?",
                    (phrase, WIKI_FTS_PER_TERM_LIMIT)).fetchall()
                for r in rows:
                    cur = merged.get(r["fid"])
                    if cur is None:
                        merged[r["fid"]] = [1, float(r["score"]), {i}]
                    else:
                        cur[0] += 1
                        cur[1] = min(cur[1], float(r["score"]))
                        cur[2].add(i)
            # 排序口径：命中词种数降序（多词共同命中更能说明相关），同分时最佳 bm25 升序
            order = sorted(merged.items(), key=lambda kv: (-len(kv[1][2]), kv[1][1]))
            order = order[:WIKI_FTS_FILE_LIMIT]
            if not order:
                self._content_hits_cache = (query, {})
                return {}
            # 一次性取回这些文件的相对路径（IN 点查，走 files 主键索引）
            ids = [fid for fid, _ in order]
            path_map = {r["id"]: r["rel_path"] for r in con.execute(
                "SELECT id, rel_path FROM files WHERE id IN (" + ",".join("?" * len(ids)) + ")",
                ids).fetchall()}
            hits = {}
            for fid, (n, _best, kw_idx) in order:
                rel = path_map.get(fid)
                if rel is None:
                    continue
                hits[rel] = (n, {usable[i] for i in kw_idx})
            self._content_hits_cache = (query, hits)
            return hits
        finally:
            con.close()

    def _rank_candidates(self, query: str, cands: list) -> list:
        """按问题关键词相关度给候选页面排序（目录预筛与后续轮次补候选共用同一口径）。

        打分 = 问题关键词命中「标题 + 摘要 + 相对路径」的词数 + 正文命中（来自
        _content_hits，人名/工号等正文关键词计 1 分），同分时知识页（有正文证据资格）
        优先于空概念/实体节点页（导航价值更高）。
        只在正文命中、标题层未命中的候选会标注召回来源 recall_source（轨迹展示用）。
        Python 的 sorted 是稳定排序，同分候选保持原有先后顺序
        （双链扩展候选在前、目录补候选在后的相对次序不被打乱）。
        """
        kws = parse_terms(query)
        content_hits = self._content_hits(query)

        def score(c):
            text = f"{c['title']} {c.get('summary', '')} {c['rel_path']}"
            title_hits = sum(1 for k in kws if k in text)
            body_n, body_ks = content_hits.get(c["rel_path"], (0, set()))
            if body_n:
                # 正文命中词写进候选（供 _decide_round 在决策选项里展示「正文含关键词」，
                # 让决策模型能依据正文线索选页——只看标题它无从判断哪篇正文提到「林涛」）
                c["body_kws"] = sorted(body_ks)[:3]
                # 标注条件：正文命中词中存在「标题层没出现」的词才标注召回来源
                # （标题常含「项目」等泛词会让旧条件永不触发）；
                # 已有召回来源的候选（如混合检索旁路召回，recall_source="混合检索补充"）
                # 不覆盖，避免轨迹里丢掉「这页是旁路召回的」这一关键信息
                extra = body_ks - {k for k in kws if k in text}
                if extra and not c.get("recall_source"):
                    c["recall_source"] = "正文命中：" + "、".join(sorted(extra)[:3])
            s = title_hits + len(body_ks)
            return (s, 1 if c.get("is_evidence") else 0)

        return sorted(cands, key=score, reverse=True)

    def _narrow_candidates(self, query: str, entries: list) -> list:
        """目录条目过多时用文本预筛缩小候选（保留召回来源标注，后续轮次可继续扩展）。

        预筛打分复用 _rank_candidates（关键词命中标题/摘要/路径计分 + 知识页优先），
        命中 0 个关键词的条目仍保留（防止关键词解析偏差丢候选），只按排序截断到
        WIKI_CANDIDATE_LIMIT。

        两阶段召回（百万级扩展改造）：_rank_candidates 对每条候选要做「标题文本拼接 +
        逐关键词子串判断 + 回写 body_kws/recall_source」，是 O(条目数 x 关键词数) 的
        逐条加工；目录条目达到几十万时，仅首轮这一步就会成为瓶颈。因此当条目数超过
        WIKI_NARROW_FULL_SCAN_LIMIT（默认 2000）时改为两阶段：
          阶段一（粗筛）：只保留「正文层 FTS 命中」或「标题/摘要/路径命中任一关键词」的条目，
                          用集合查找（O(1)）先挡掉绝大多数无关条目；
          阶段二（精排）：只对粗筛结果调用 _rank_candidates 并截断到 WIKI_CANDIDATE_LIMIT。
        粗筛结果不足决策所需数量时，按目录顺序补齐（这是保证候选充足的正常路径：
        关键词解析偏差导致粗筛为 0 时，仍能从目录拿到候选）。
        真实库目录 266/293 条远低于 2000，走原先的全量精排分支，行为完全不变。
        """
        if len(entries) <= WIKI_CANDIDATE_LIMIT:
            return entries
        if len(entries) <= WIKI_NARROW_FULL_SCAN_LIMIT:
            return self._rank_candidates(query, entries)[:WIKI_CANDIDATE_LIMIT]

        # 阶段一：廉价粗筛。正文命中集合来自 chunks_fts（_content_hits，查询代价与目录规模无关），
        # 标题层用关键词子串判断；两者都只做一次遍历，不做字典加工与排序
        kws = parse_terms(query)
        body_hits = self._content_hits(query)
        coarse, taken = [], set()
        for c in entries:
            text = f"{c['title']} {c.get('summary', '')} {c['rel_path']}"
            if c["rel_path"] in body_hits or any(k in text for k in kws):
                coarse.append(c)
                taken.add(c["rel_path"])
        # 粗筛不足决策所需数量：按目录顺序补齐（目录顺序即导航顺序，保证至少有候选可选）
        if len(coarse) < WIKI_CANDIDATE_LIMIT:
            for c in entries:
                if len(coarse) >= WIKI_CANDIDATE_LIMIT:
                    break
                if c["rel_path"] in taken:
                    continue
                taken.add(c["rel_path"])
                coarse.append(c)
            return coarse

        # 阶段二：只对粗筛结果做相关度精排（规模已由目录全量降到粗筛集）
        return self._rank_candidates(query, coarse)[:WIKI_CANDIDATE_LIMIT]

    def _hybrid_supplement_pages(self, query: str) -> list:
        """混合检索旁路：用一次「全文 + 向量融合检索」召回页面，作为目录之外的补充候选。

        名称由来：hybrid = 混合（全文检索 + 向量语义两路），supplement = 补充，
        pages = 页面级候选（不是证据片段）。
        解决的问题：目录候选的排序依据是「标题 / 摘要 / 路径」字面命中，存在两种漏召回：
          1. 词汇鸿沟 —— 问题问法与目录标题用词不同（「怎么把检索做得更准」与
             目录标题「混合检索优化」）；
          2. 正文细节 —— 人名、工号、日期、数字只出现在正文深处，标题层命中为 0。
        做法：由 Wiki 线自己的检索模块完成（kb_wiki_search.WikiSearch，不再借 RAG 引擎）：
          text_hits 做全文/标题/别名四路直接命中 —— 只取直接相关页面，沿双链扩展是
            LLM Wiki 循环自己的职责（_expand_candidates 负责）；
          vector_hits（内部包 KBVectorStore 向量检索器）做语义相似度召回；
          fuse 把两路结果合并打分排序，顺带给出每条的 is_evidence 证据资格标注
            （空节点/目录页为 False）；retrieve 是这三步的组合入口。
        融合结果是「片段级」的（同一页面可能有多个片段命中），这里：
          1. 按 rel_path 去重成「页面级」候选，同页多片段只留排序最前的一条作代表；
          2. 只保留有证据资格的页面（空概念/实体页、目录页不作候选，与证据红线一致）；
          3. 截取前 WIKI_HYBRID_SUPPLEMENT_LIMIT 个，字段结构与目录候选完全一致，
             便于直接并入同一个候选池（hybrid_pinned 标记供主流程第 3.1 步分组排序）。
        返回：页面级候选列表（hop=0、via=None，表示「目录外直接召回」，不是双链扩展）。
        """
        # 两路召回（直接命中 + 向量）交给 Wiki 线自己的融合器打分
        fused = self.retrieval.retrieve(query, limit=HYBRID_SUPPLEMENT_RECALL)

        out, seen = [], set()
        for h in fused:
            if not h["is_evidence"]:
                continue   # 空概念/实体页与目录页只作导航线索，不进候选池作证据（红线）
            if h["rel_path"] in seen:
                continue   # 同页多片段命中：页面级去重，保留排位最前的一条作代表
            seen.add(h["rel_path"])
            out.append({
                "title": h["title"],
                "rel_path": h["rel_path"],
                "abs_path": h["abs_path"],
                "note_type": h["note_type"],
                # 有证据资格的页面必然非空文件（is_evidence_page 的判定规则），故 is_empty=False
                "is_empty": False,
                "is_evidence": True,
                # summary 会出现在决策模型的选择项里：写明召回通道与融合得分，便于模型判断
                "summary": f"混合检索补充：{h['match_type']}命中（融合得分 {h['score']:.3f}）",
                "section": "",
                "dir_line": 0,
                "hop": 0,          # 第 0 跳 = 目录外直接召回，不是沿双链扩展到达
                "via": None,
                "recall_source": "混合检索补充",
                "hybrid_pinned": True,   # 主流程第 3.1 步据此把本类候选排在锚点直达之后
            })
            if len(out) >= WIKI_HYBRID_SUPPLEMENT_LIMIT:
                break
        return out

    def _fallback_initial_pages(self, query: str) -> list:
        """目录缺失时的回退：用全文+向量混合检索命中的页面作为初始候选（明确标注回退来源）。

        检索复用 KBAnswer 融合排序（与 RAG 同一口径），去重到文件级，
        每个文件作为一个可读取页面（hop=0，via=None，回退来源在 recall_source 标注）。
        """
        items = self.retrieval.evidence(query, set())
        out, seen = [], set()
        for h in items:
            if h["rel_path"] in seen:
                continue
            seen.add(h["rel_path"])
            out.append({
                "title": h["title"], "rel_path": h["rel_path"], "abs_path": h["abs_path"],
                "note_type": h["note_type"], "is_empty": False,
                "is_evidence": bool(h["is_evidence"]),
                "summary": "来自全文+向量回退检索", "section": "",
                "dir_line": 0, "hop": 0, "via": None,
            })
        return out

    def _fallback_retrieve(self, query: str, evidence_keys: set) -> list:
        """决策 API 失败后的回退取证：一次性混合检索（不选页、不扩展），返回证据片段。"""
        return self.retrieval.evidence(query, evidence_keys)

    # ============== LingDT 决策 ==============

    def _decide_round(self, query: str, round_no: int, evidence: list,
                      pid_map: dict, dt_calls: list, dt_cfg: dict):
        """调用 LingDT 决策模型做一轮「选页/扩展/充分性」结构化决策。

        三问一次提交：
          enough      —— noul 判断题：现有证据是否已足够回答问题（0~1 概率）；
          expand      —— noul 判断题：证据不足时是否值得继续沿双链扩展；
          select_pages—— multi-choice 多选题：从本轮候选页面 ID 中选出要读取的页。
        DAG 依赖：select_pages 依赖 enough + expand（上游答案自动注入下游判断依据，
        对应官方文档「下游基于上游结论继续语义判断」的用法；回答里 instructions 显式引用上游 ID）。
        返回：(decision, error)——成功时 error 为 None；失败时 decision 为 None，error 是原因。
        无效候选 ID 在 validate_dt_answers 中剔除并记录（不允许模型自由生成路径/文件名）。
        """
        criteria = {}
        for pid, c in pid_map.items():
            tag = "" if c["is_evidence"] else "（空节点/目录页，仅导航无正文，不作证据）"
            # body_hint：正文含关键词提示（来自 _rank_candidates 的正文命中统计）。
            # 没有它，决策模型只看标题无从判断哪篇正文提到「林涛」这类正文词，容易集体跳过。
            body_hint = f"；正文含关键词：{'、'.join(c['body_kws'])}" if c.get("body_kws") else ""
            criteria[pid] = f"《{c['title']}》（{c['note_type']}）{c['summary'][:50]}{body_hint}{tag}"
        digest = "；".join(f"[{h['n']}]《{h['title']}》{h['heading_path']}" for h in evidence[-8:])
        state = {
            "situation": query,
            "round": round_no,
            "evidence_count": len(evidence),
            "evidence_digest": digest or "（暂无证据）",
        }
        questions = {
            "enough": {
                "type": "noul",
                "instructions": "现有证据是否已足够回答 situation 中的问题？",
                "criteria": {"true": "证据充分，可基于证据作答", "false": "证据不足，需要继续"},
            },
            "expand": {
                "type": "noul",
                "instructions": "若证据仍不足，是否值得继续读取候选页面扩展证据？",
                "criteria": {"true": "候选页面可能补充关键证据，值得继续", "false": "候选页面价值不大，不值得继续"},
            },
            "select_pages": {
                "type": "multi-choice",
                "instructions": "综合 `enough` 与 `expand` 的答案：选择本轮最值得读取正文的候选页面"
                                "（可多选；若判断无需继续则选空集）。",
                "criteria": criteria,
            },
        }
        edges = {"select_pages": {"depends": ["enough", "expand"]}}
        start = time.time()
        try:
            resp = lingdt_decide(state, questions, edges, dt_cfg)
        except Exception as exc:
            dt_calls.append({"round": round_no, "status": "failed", "model": dt_cfg["model"],
                             "latency_ms": int((time.time() - start) * 1000), "error": str(exc)})
            return None, str(exc)

        latency_ms = int((time.time() - start) * 1000)
        usage = resp.get("usage") or {}

        # 按官方文档 4.2 校验答案完整性与合法性（无效候选 ID 丢弃；整体不可用视为调用失败）
        valid, problems = validate_dt_answers(questions, resp.get("answers") or {})

        # 保存本轮决策的完整证据，两件事成对记录：
        #   layers  —— 模型「看到了什么」（state 原文 + 每题候选描述 + 注入的上游答案）
        #   answers —— 模型「选了什么」（含 confidence / probabilities）
        # 排查「选错页 / 漏选同名实体 / 过早停止」时不必再重跑一遍；
        # layers 里的 request 只含 state 与 questions，不含鉴权头，可安全落盘。
        dt_calls.append({
            "round": round_no,
            "status": "ok" if ("enough" in valid and "select_pages" in valid) else "partial",
            "model": dt_cfg["model"],
            "latency_ms": latency_ms,
            "usage": dict(usage),
            "error": None,
            "answers": valid,
            "problems": problems,
            "layers": [
                {
                    "index": layer.get("index"),
                    "questions": layer.get("questions"),
                    "new_state_keys": layer.get("new_state_keys"),
                    "latency_ms": layer.get("latencyMs"),
                    "attempts": layer.get("attempts"),
                    "request": layer.get("request"),
                }
                for layer in (resp.get("layers") or [])
            ],
        })

        if "enough" not in valid or "select_pages" not in valid:
            return None, "响应答案缺失或不合法：" + "；".join(problems)
        resp = {**resp, "answers": valid}
        # 记录实测耗时到响应（_decision_brief 优先取 layers 耗时，无 layers 时取本字段）
        resp["_latency_ms"] = latency_ms
        if problems:
            resp["warnings"] = list(resp.get("warnings") or []) + problems
        return resp, None

    @staticmethod
    def _decision_brief(decision: dict) -> dict:
        """提炼一轮决策的关键信息（供界面展示检索路径与调试轨迹）。"""
        ans = decision["answers"]
        sel = ans.get("select_pages", {})
        return {
            "enough_prob": ans.get("enough", {}).get("noul"),
            "expand_prob": ans.get("expand", {}).get("noul"),
            "selected": sel.get("choices"),
            "confidence": sel.get("confidence"),
            "latency_ms": sum(layer.get("latencyMs", 0) for layer in decision.get("layers", []))
                          or decision.get("_latency_ms", 0),
            "usage": decision.get("usage"),
        }

    # ============== 读页与双链扩展 ==============

    def _chunk_vector_scores(self, query: str) -> dict:
        """取「问题向量与已索引片段向量」的余弦相似度查找表（一次问答内缓存）。

        名称由来：chunk = 片段（kb_chunker 切出的一段正文），vector = 向量，scores = 分数。
        返回结构：{(rel_path, seq): 余弦分}，供 _score_chunk 的 vector 信号查表用。
        做法：self.retrieval.vector_hits（内部包 KBVectorStore）做一次片段级语义检索
        （Qdrant 里每个点就是一个片段，payload 带 rel_path 与 seq 两个字段），
        只取前 WIKI_CHUNK_VECTOR_RECALL（200）条最佳匹配片段：页内打分要的是「该片段与本问题
        的相似度」，没进前 N 名的片段说明相似度很低，该信号记 0（这是该信号未召回的明确处理，
        不是兜底分支）。缓存原因：多轮读页会反复调用 _read_pages，而重复做 bge-small 嵌入推理
        是整条链路上最贵的操作，本方法只在第一次调用时真正查库，后续轮次直接返回同一张表。
        """
        if self._vec_chunk_cache is not None:
            return self._vec_chunk_cache
        scores = {}
        for h in self.retrieval.vector_hits(query, limit=WIKI_CHUNK_VECTOR_RECALL):
            scores[(h["rel_path"], h["seq"])] = float(h["score"])
        self._vec_chunk_cache = scores
        return scores

    @staticmethod
    def _trim_chunk_window(ch, kws: list, doc, limit: int = WIKI_CHUNK_MAX_CHARS) -> tuple:
        """把超长片段围绕命中词截成窗口，并按行边界重算起止行号（模块 5 第 1 点）。

        名称由来：trim = 裁剪，chunk window = 片段窗口（以命中词为中心的一段原文）。
        为什么不能从头截断：kb_chunker 的单块阈值是 2000 字，命中词可能落在第 1500 字处，
        从头截 800 字会把答案依赖的那句话切掉；以命中词为锚点开窗口才能保住关键内容。
        参数 ch：kb_chunker.Chunk 数据类实例（属性 text 片段原文、start_line/end_line 原文件行号、
                  seq 片段序号）；参数 kws：问题关键词列表（kb_wiki_search.parse_terms 的结果），
                  用于定位窗口锚点；参数 doc：kb_parser.ParsedDoc 实例，提供 body_lines
                  （保留换行符的正文原始行）与 body_start_line（正文首行行号）两个属性。
        参数 limit：窗口字数上限（默认 WIKI_CHUNK_MAX_CHARS=800）。
        返回 (window_text, start_line, end_line)：窗口原文与窗口在原文件中的真实起止行号。
        为什么不对 ch.text 直接切行：kb_chunker 的标题块 text 是 line.strip() 的结果，
        行尾换行符会被吃掉，对 ch.text 做 splitlines 会把「标题行」和它的下一行并成一行，
        行号随之整体偏移。这里改用 doc.body_lines（splitlines(keepends=True) 得到的原始行，
        换行符完整）按绝对行号切片重建片段，行号映射因此精确：片段在正文列表中的起始下标
        base = ch.start_line - doc.body_start_line，窗口首行在片段内的偏移 s_idx 加上
        ch.start_line 即得原文件行号。
        """
        if len(ch.text) <= limit:
            # 未超预算：不裁剪，沿用切片阶段算好的原文与行号（避免无谓的行号重算）
            return ch.text, ch.start_line, ch.end_line
        # 按绝对行号从正文原始行取回该片段覆盖的行（含换行符，块间空行也保留）
        base = ch.start_line - doc.body_start_line
        lines = doc.body_lines[base:base + (ch.end_line - ch.start_line + 1)]
        if not lines:
            # 行号落在正文之外（索引与原件不一致）：原样返回，引用范围仍然合法
            return ch.text, ch.start_line, ch.end_line
        full = "".join(lines)
        # 锚点位置：所有关键词中「最早出现」的位置；片段由向量/标题等非词面信号召回时取 0
        hit_pos = -1
        for k in kws:
            p = full.find(k)
            if p >= 0 and (hit_pos < 0 or p < hit_pos):
                hit_pos = p
        if hit_pos < 0:
            hit_pos = 0
        # 窗口起点：在命中词之前留出约三分之一预算做上下文（命中词太靠前时退到片段开头）
        lead = max(0, hit_pos - limit // 3)
        s_idx, char_pos = 0, 0
        for i, ln in enumerate(lines):
            if char_pos + len(ln) > lead:
                s_idx = i
                break
            char_pos += len(ln)
        # 窗口终点：从首行起按整行累加，直到「再加一行就会超出 limit」为止（保证行号精确）
        window, total, e_idx = [], 0, s_idx
        for i in range(s_idx, len(lines)):
            ln = lines[i]
            if window and total + len(ln) > limit:
                break
            window.append(ln)
            total += len(ln)
            e_idx = i
        window_text = "".join(window)
        if len(window_text) > limit:
            # 单行本身就超过 limit（超长段落）：只能在该行内硬切，起止行号取同一行，引用仍可定位
            window_text = window_text[:limit]
        return window_text, ch.start_line + s_idx, ch.start_line + e_idx

    def _score_chunk(self, ch, kws: list, rel_path: str, total_chunks: int,
                     vec_scores: dict, is_definition: bool) -> float:
        """给页内单个片段打相关度分（模块 5 第 4 点），分数用于选 top 3 与全局两遍裁剪。

        名称由来：score = 打分，chunk = 片段。五个信号先各自归一化到 0~1，再按
        kb_config.WIKI_CHUNK_WEIGHTS（权重放配置文件，便于评测时调权）加权求和：
          keyword  0.45 —— 关键词覆盖度（覆盖了几个问题关键词）与密度（每 40 字命中一次算满密度）；
          vector   0.25 —— 问题向量与该片段向量的余弦相似度（完全相似记 1.0）；
          heading  0.15 —— 片段所属标题路径（Chunk 属性 heading_path，形如「页面 > 章节」）命中关键词；
          level    0.10 —— 章节层级：heading_path 里 " > " 的个数即标题深度，越浅越有概括价值；
          position 0.05 —— 页内位置：seq 越靠前越相关；定义型问题额外给带定义句式的片段满分。
        参数 ch：Chunk 实例；kws：问题关键词列表；rel_path：所属页面的相对路径（拼向量查找表的键）；
        total_chunks：该页片段总数（用于算页内相对位置）；vec_scores：_chunk_vector_scores 返回的
        {(rel_path, seq): 分数} 查找表；is_definition：是否定义型问题（DEFINITION_QUERY_RE 是否命中）。
        返回：0~1 之间的浮点分，保留 4 位小数（便于轨迹展示与稳定比较）。
        """
        w = WIKI_CHUNK_WEIGHTS
        text = ch.text
        hit_kws = [k for k in kws if k in text]
        # 覆盖度：命中关键词个数 / 问题关键词总数（没有关键词时记 0）
        coverage = len(hit_kws) / len(kws) if kws else 0.0
        # 密度：命中总次数 x 40 字 / 片段字数，即平均每 40 字出现一次关键词就视为满密度
        occurrences = sum(text.count(k) for k in hit_kws)
        density = min(1.0, occurrences * 40.0 / len(text)) if text else 0.0
        keyword = 0.6 * coverage + 0.4 * density
        heading = 1.0 if any(k in ch.heading_path for k in kws) else 0.0
        # 章节层级：heading_path 由 kb_chunker 用 " > " 连接多级标题，分隔符越多层级越深
        depth = ch.heading_path.count(" > ")
        level = max(0.0, 1.0 - depth / 4.0)
        # 页内位置：seq 从 0 开始，越靠后分数越低
        position = max(0.0, 1.0 - (ch.seq / total_chunks if total_chunks else 0.0))
        if is_definition and any(m in text for m in DEFINITION_SENTENCE_MARKS):
            # 定义型问题且片段含定义句式（是指/指的是/定义为等）：位置信号按满分计
            position = 1.0
        vector = vec_scores.get((rel_path, ch.seq), 0.0)
        return round(w["keyword"] * keyword + w["vector"] * vector
                     + w["heading"] * heading + w["level"] * level
                     + w["position"] * position, 4)

    def _read_pages(self, selected: list, visited: dict, evidence: list, evidence_keys: set,
                    query: str = ""):
        """读取所选页面的实际 Markdown 正文并按证据预算吸收片段（模块 5）。

        原有逻辑保留：kb_parser.parse_markdown 重新解析原文件（保证读到实际正文而非缓存），
        kb_chunker.build_chunks 结构感知切片得到「标题路径 + 行号 + 原文」片段；
        有证据资格的页面（非空且非目录页）吸收片段进证据池，无资格页面（空概念/实体页）
        只登记访问、不作证据（红线）。经双链扩展到达的页面在 exp 里记录
        「来源页 / 链接行号 / 目标页 / 跳数」，供轨迹展示。
        本次改造在「吸收」环节加入预算控制（模块 5 第 1~3 点）：
          1. 页内用 _score_chunk 打分成比例分，按分数降序取前 WIKI_PAGE_MAX_CHUNKS（3）条；
          2. 单页累计字数不超过 WIKI_PAGE_MAX_CHARS（2000 字），超了就不再吸收该页剩余片段；
          3. 每条用 _trim_chunk_window 截到 WIKI_CHUNK_MAX_CHARS（800 字）并按行边界重算
             start_line/end_line，引用仍能定位到「原始文件 + 标题路径 + 行号」；
          4. seq 连续的两条片段合并为一条（仅当合并后仍不超过 800 字，否则各自独立，
             保证单条证据依然 ≤800 字）；
          5. 证据池总量仍受 WIKI_EVIDENCE_TOTAL_LIMIT（80 条）约束，按读取顺序先到先得。
        参数 query：用户问题原文，页内打分（关键词项）与窗口锚点都靠它的关键词。
        返回：(read_desc 读页描述列表, new_items 新增证据, exp 扩展溯源记录)。
        """
        read_desc, new_items, exp = [], [], []
        # kws：问题关键词（来自 kb_wiki_search.parse_terms，与索引侧同一套 jieba 分词）
        kws = parse_terms(query) if query else []
        # is_definition：是否定义型问题，决定页内位置信号是否给定义句式加分
        is_definition = bool(DEFINITION_QUERY_RE.search(query))
        # vec_scores：向量相似度查找表（本次问答缓存，第一次调用才真正查 Qdrant）
        vec_scores = self._chunk_vector_scores(query) if query else {}
        for c in selected:
            rel = c["rel_path"]
            if rel in visited:
                continue
            abs_path = Path(c["abs_path"])
            try:
                doc = parse_markdown(abs_path, rel)
            except Exception as exc:
                read_desc.append(f"《{c['title']}》 读取失败：{exc}")
                continue
            visited[rel] = {"title": c["title"], "hop": c["hop"], "via": c.get("via")}
            # 扩展溯源：凡经双链到达的页面（via 非空）登记一条「来源页 -> 目标页」记录
            if c.get("via"):
                exp.append({**c["via"], "target_title": c["title"], "hop": c["hop"]})
            got = 0
            if doc.is_empty:
                read_desc.append(f"《{c['title']}》（{doc.note_type}）读取为空页（无正文），仅作导航线索，不作证据")
            else:
                chunks = build_chunks(doc)
                eligible = is_evidence_page(doc.note_type, False)
                # 来源标签（写进证据的 match_type / source，回答引用时据此标注来源类型）：
                #   via 非空 —— 沿双链扩展到达，标「双链扩展」；
                #   hybrid_pinned —— 混合检索旁路召回，标「混合检索补充」；
                #   其余 —— 从 Wiki 目录选中的页面，标「Wiki目录」。
                source_label = ("双链扩展" if c.get("via")
                                else "混合检索补充" if c.get("hybrid_pinned")
                                else "Wiki目录")
                # 证据预算（总量上限）：证据池达到 WIKI_EVIDENCE_TOTAL_LIMIT 后不再吸收新片段。
                # 名称由来：evidence total = 证据总量，limit = 上限；理论天花板是
                # 「每页 8 条 x 最多 WIKI_MAX_PAGES（10）页」= 80 条（页内实际只取 WIKI_PAGE_MAX_CHUNKS 条），
                # 单条再由 _trim_chunk_window 压到 800 字，回答模型提示词规模因此有确定上界。
                # 按读取顺序先到先得（决策模型优先选的页面先占额度）；页面本身仍登记进 visited，
                # 避免被判定为未读而反复选中。
                # 页内打分：先给本页每条片段打分（_score_chunk 五信号加权），再按分数降序挑，
                # 排序带 seq 作次键，保证同分片段仍按原文顺序排，结果稳定可复现。
                scored = [(self._score_chunk(ch, kws, rel, len(chunks), vec_scores, is_definition), ch)
                          for ch in chunks]
                scored.sort(key=lambda item: (-item[0], item[1].seq))
                picked, page_chars = [], 0
                for sc, ch in scored:
                    if not eligible:
                        break
                    if len(picked) >= WIKI_PAGE_MAX_CHUNKS:
                        break   # 单页片段数预算：只取分数最高的前 3 条
                    if len(evidence) + len(new_items) >= WIKI_EVIDENCE_TOTAL_LIMIT:
                        break   # 证据池总量预算已耗尽
                    key = (rel, ch.start_line)
                    if key in evidence_keys:
                        continue
                    # 窗口截取：超长块围绕命中词开窗口，并按行边界重算起止行号
                    window, start_line, end_line = self._trim_chunk_window(ch, kws, doc)
                    if page_chars + len(window) > WIKI_PAGE_MAX_CHARS:
                        # 单页字数预算：本页已吸收字数再加这一条会超过 2000 字，
                        # 跳过它继续试更短的片段（后面可能还有短片段能塞进剩余额度）
                        continue
                    evidence_keys.add(key)
                    picked.append({
                        "n": 0,   # 占位编号：合并相邻片段后再按证据池顺序统一编号
                        "title": doc.title,
                        "rel_path": rel,
                        "abs_path": doc.abs_path,
                        "note_type": doc.note_type,
                        "is_evidence": True,
                        "heading_path": ch.heading_path,
                        "seq": ch.seq,
                        "start_line": start_line,
                        "end_line": end_line,
                        "text": window,
                        "match_type": source_label,
                        "source": source_label,
                        "expand_via": (c.get("via") or {}).get("via_title"),
                        "score": sc,
                    })
                    page_chars += len(window)
                # seq 连续片段合并（模块 5 第 4 点）：kb_chunker 会把一段连续正文切成相邻序号片段，
                # 两条都被选中时拼成一条证据更连贯（行号范围自然连成一段）；
                # 仅当拼接后仍不超过 WIKI_CHUNK_MAX_CHARS 才合并，否则保持独立，保证单条 ≤800 字。
                merged = []
                for item in picked:
                    if (merged and item["seq"] == merged[-1]["seq"] + 1
                            and len(merged[-1]["text"].rstrip("\n")) + 1 + len(item["text"])
                            <= WIKI_CHUNK_MAX_CHARS):
                        prev = merged[-1]
                        prev["text"] = prev["text"].rstrip("\n") + "\n" + item["text"]
                        prev["end_line"] = item["end_line"]   # 行号范围延伸到第二段末尾
                        prev["score"] = max(prev["score"], item["score"])   # 取两段中较高分
                        continue
                    merged.append(item)
                # 统一编号：n 按证据池当前总数连续分配（compose_with_citations 用它校验引用是否真实存在）
                for item in merged:
                    item["n"] = len(evidence) + len(new_items) + 1
                    new_items.append(item)
                got = len(merged)
                if got:
                    read_desc.append(f"《{c['title']}》（{doc.note_type}）读取正文 {len(chunks)} 片段，吸收 {got} 条证据")
                elif not eligible:
                    read_desc.append(f"《{c['title']}》（{doc.note_type}）读取正文 {len(chunks)} 片段（无证据资格，不作证据）")
                elif len(evidence) + len(new_items) >= WIKI_EVIDENCE_TOTAL_LIMIT:
                    # 预算耗尽的读页描述要与「片段已在池中」区分开，轨迹里能看出是额度问题而非重复
                    read_desc.append(f"《{c['title']}》（{doc.note_type}）读取正文 {len(chunks)} 片段"
                                     f"（证据池已达上限 {WIKI_EVIDENCE_TOTAL_LIMIT} 条，本次未再吸收）")
                else:
                    read_desc.append(f"《{c['title']}》（{doc.note_type}）读取正文 {len(chunks)} 片段（片段已全部在证据池中）")
        return read_desc, new_items, exp

    def _expand_candidates(self, visited: dict, max_hops: int) -> list:
        """从已读页面的实际双链中生成下一轮候选（带来源页与链接行号溯源）。

        复用索引库 links 表的双链解析结果（status='resolved' 的出链）：
        候选 = 出链目标 - 已访问 - 目录页；每个候选记录 via（来源页/链接行号）与 hop。
        只来自已读页面的实际双链，不允许凭空扩展（红线）。

        扇出控制（改造说明）：旧版每个已读页把全部已解析出链一次性取回（SQL 无 LIMIT），
        枢纽页（如汇总报告、索引页）有成千上万条出链时会直接生成同等规模候选字典，
        把下一轮候选池与内存拖垮。现给 SQL 加 LIMIT（WIKI_EXPAND_PER_PAGE_LIMIT，
        名称由来：expand = 沿双链扩展，per page = 每页，limit = 上限），
        按 links.line_no 升序取页面里靠前的链接——保留原有「来源页 -> 链接行号」溯源语义，
        其余过滤（去重、跳过目录页、跳数上限）逻辑完全不变。
        """
        out, seen = [], set()
        for rel, info in visited.items():
            # LIMIT 放在 SQL 层：先按行号取前 N 条，再在 Python 侧做去重/目录页/跳数过滤，
            # 避免把超大枢纽页的全部出链读进内存（真实库单页最大 337 条，不触发截断）
            link_rows = self.graph.out_links(rel, WIKI_EXPAND_PER_PAGE_LIMIT)
            for lr in link_rows:
                t_rel = lr["rel_path"]
                if t_rel in seen or t_rel in visited:
                    continue
                if lr["note_type"] == "目录":
                    continue
                hop = info["hop"] + 1
                if hop > max_hops:
                    continue
                seen.add(t_rel)
                out.append({
                    "title": lr["title"] or t_rel,
                    "rel_path": t_rel,
                    "abs_path": lr["abs_path"],
                    "note_type": lr["note_type"],
                    "is_empty": bool(lr["is_empty"]),
                    "is_evidence": is_evidence_page(lr["note_type"], bool(lr["is_empty"])),
                    "summary": f"由《{info['title']}》双链触发",
                    "section": "",
                    "dir_line": 0,
                    "hop": hop,
                    "via": {"via_title": info["title"], "via_rel_path": rel,
                            "link_line": lr["line_no"], "target_name": lr["target_name"]},
                })
        return out

    # ============== 回答组装 ==============

    def _budget_evidence(self, evidence: list) -> tuple:
        """两遍裁剪把证据池压到 WIKI_EVIDENCE_MAX_CHARS 以内（模块 5 第 3 点）。

        名称由来：budget = 预算（送给回答模型的原文总字数额度），evidence = 证据池。
        计数口径：compose_with_citations 拼提示词时每条原文只取前 EVIDENCE_TEXT_LIMIT（500）字，
        因此预算按 min(len(text), EVIDENCE_TEXT_LIMIT) 计算，与真正送进模型的内容一致。
        第一遍：按 rel_path 分组，每组只保留 score 最高的一条，保证每个已读页至少 1 条片段；
                页数最多 WIKI_MAX_PAGES（10）x 500 字 = 5000 字，这一遍必然装得进 12000 字预算。
        第二遍：其余片段按 score 降序全局贪心补满剩余额度，装不下就跳过它继续试更短的片段。
        编号处理：保留各条原有的 n 不重新编号——kb_citation 的引用校验按 n 建索引，
        重新编号会让模型引用的 [n] 与证据清单错位（这是引用正确率的红线）。
        返回 (kept, dropped_count)：保留的证据（保持证据池原顺序）与被裁掉的条数。
        """
        def cost(h) -> int:
            # 单条真实占用：正文超过 500 字的部分根本不会进提示词，按 500 计
            return min(len(h["text"]), EVIDENCE_TEXT_LIMIT)

        total = sum(cost(h) for h in evidence)
        if total <= WIKI_EVIDENCE_MAX_CHARS:
            return list(evidence), 0
        # 第一遍：每页留一条最高分片段（dict 的插入顺序 = 该页在证据池中首次出现的顺序）
        best_per_page = {}
        for h in evidence:
            cur = best_per_page.get(h["rel_path"])
            if cur is None or h.get("score", 0.0) > cur.get("score", 0.0):
                best_per_page[h["rel_path"]] = h
        kept_ids, used = set(), 0
        for h in best_per_page.values():
            kept_ids.add(id(h))
            used += cost(h)
        # 第二遍：其余片段按分数降序贪心补满（id() 用作条目身份标识，避免同内容 dict 被误判重复）
        rest = sorted((h for h in evidence if id(h) not in kept_ids),
                      key=lambda h: -h.get("score", 0.0))
        for h in rest:
            c = cost(h)
            if used + c > WIKI_EVIDENCE_MAX_CHARS:
                continue
            kept_ids.add(id(h))
            used += c
        # 保持证据池原顺序输出，引用编号与轨迹展示顺序一致
        ordered = [h for h in evidence if id(h) in kept_ids]
        return ordered, len(evidence) - len(ordered)

    def _compose(self, query: str, evidence: list, budget: bool = False) -> dict:
        """回答模型（DeepSeek）基于证据池作答，引用编号经程序校验（防编造引用）。

        引用校验由 kb_citation.compose_with_citations 执行（与 RAG 线同一套规则，各自调用）：
        模型引用的 [n] 必须真实存在于证据池，编造的引用直接丢弃；
        证据为空时不调用回答模型，直接给「知识库未找到足够依据」。
        参数 budget：是否启用证据预算（模块 5）。LLM Wiki 主流程传 True，
        在拼提示词前用 _budget_evidence 做两遍裁剪，把原文总量压到 WIKI_EVIDENCE_MAX_CHARS；
        RAG 检索入口（kb_web 的 /api/ask）沿用默认 False，其证据规模由检索阶段自己控制，
        这里不改动它的行为。
        返回：{text, insufficient, used_evidence, citations, evidence_count, evidence_chars, evidence_dropped}。
        """
        dropped = 0
        if budget:
            evidence, dropped = self._budget_evidence(evidence)
        # evidence_chars：本次真正拼进提示词的原文总字数（每条按 EVIDENCE_TEXT_LIMIT 截断）
        evidence_chars = sum(min(len(h["text"]), EVIDENCE_TEXT_LIMIT) for h in evidence)
        if not evidence:
            return {
                "text": "知识库未找到足够依据：本次读取的页面没有可用正文证据。",
                "insufficient": True,
                "used_evidence": [],
                "citations": [],
                "evidence_count": 0,
                "evidence_chars": 0,
                "evidence_dropped": dropped,
            }
        lines = [f"知识库检索任务。问题：{query}",
                 f"检索已结束，共 {len(evidence)} 条证据（编号全局唯一，均来自实际读取的正文）："]
        for h in evidence:
            lines.append(
                f"[{h['n']}] 《{h['title']}》 {h['heading_path']}（第 {h['start_line']}-{h['end_line']} 行）\n"
                f"原文：{h['text'][:EVIDENCE_TEXT_LIMIT]}"
            )
        lines.append("请输出 action=answer 动作 JSON：证据足够则归纳作答并标注 [n] 引用与依据类型；"
                     "证据不足则 insufficient=true 且 answer 开头写「知识库未找到足够依据」。")
        try:
            cfg = load_llm_config()   # 回答模型配置（含密钥，只读设置文件，失败也纳入错误显示）
            action = chat_completion(
                [{"role": "system", "content": WIKI_ANSWER_SYSTEM_PROMPT},
                 {"role": "user", "content": "\n\n".join(lines)}],
                cfg,
            )
        except Exception as exc:
            # 回答模型调用失败：明确报错（不假装已调用），检索轨迹与引用结果不受影响
            return {
                "text": f"回答模型调用失败：{exc}（下方检索结果与引用来源仍可查看核验）",
                "insufficient": True,
                "used_evidence": [],
                "citations": [],
                "error": str(exc),
                "evidence_count": len(evidence),
                "evidence_chars": evidence_chars,
                "evidence_dropped": dropped,
            }
        result = compose_with_citations(query, action, evidence)
        # 补记证据预算结果（供界面与容量评估展示：保留条数 / 实际字数 / 被裁条数）
        result["evidence_count"] = len(evidence)
        result["evidence_chars"] = evidence_chars
        result["evidence_dropped"] = dropped
        return result

    @staticmethod
    def _empty_result(query: str, trace: list, dt_calls: list, reason: str) -> dict:
        """没有任何候选时的空结果（结构与正常结果同构，界面可统一渲染）。"""
        return {
            "query": query, "mode": "wiki", "coverage": False,
            "directory": {"status": "失败", "recall_source": None, "fallback_reason": reason},
            "rounds": [], "stop_reason": reason, "completeness": "证据可能不完整",
            "evidence": [],
            "answer": {"text": f"知识库未找到足够依据：{reason}", "insufficient": True,
                       "used_evidence": [], "citations": []},
            "trace": trace,
            "decision_api": {"status": "未调用", "model": None, "calls": len(dt_calls),
                             "usage": None, "error": None, "call_log": dt_calls},
        }
