# -*- coding: utf-8 -*-
# ============== 模块名称：kb_agent（LLM 智能体多轮检索问答）==============
# 模块名由来：kb = knowledge base（知识库），agent = 智能体（能自主决策、多步行动的 AI 程序）。
# 本模块实现「LLM Wiki」模式：不是普通 RAG 的一次性「检索 -> 回答」，而是把 DeepSeek
# 大模型当作一个在知识库里做研究的研究员，执行「检索 -> 看结果 -> 自主决定下一步 -> 再检索 -> ... -> 作答」
# 的多轮循环（Agentic RAG，智能体检索增强）：
#   1. 每轮把「问题 + 已找到的证据」交给 DeepSeek，模型输出一个 JSON 动作：
#        action=search —— 换关键词/换角度继续检索（附 reason 理由，供界面展示检索路径）；
#        action=answer —— 判断证据已足够，基于证据原文归纳作答（带 [n] 引用编号）；
#   2. 检索复用 KBAnswer 的全文 + 向量混合检索与融合排序（打分口径与智能问答一致）；
#   3. 证据全局去重累加编号，模型引用的 [n] 严格对应真实检索到的片段，可回链原文核验。
# 红线（写进系统提示词并在结果侧校验）：
#   - 只准使用检索到的证据原文作答，禁止模型常识冒充库内事实；
#   - 证据不足时必须明确说「知识库未找到足够依据」；
#   - 空概念/实体页与目录页不作证据（检索融合阶段已过滤 is_evidence）。
#
# 大模型调用说明（名称由来）：
#   DeepSeek —— 深度求索公司的开源模型服务，本项目固定使用 deepseek-flash（flash = 闪电，快速低成本版）；
#   chat/completions —— OpenAI 兼容的对话补全接口（DeepSeek 沿用该协议），一次 HTTP POST 返回完整 JSON；
#   response_format=json_object —— 接口的「JSON 输出模式」，强制模型输出合法 JSON，避免动作解析失败。

import json
import os
import re
import urllib.request
from pathlib import Path

from kb_config import EVIDENCE_TEXT_LIMIT, resolve_setting  # noqa: F401（kb_wiki 从这里取）
from kb_query import KBSearch
from kb_search import Channel, fuse
from kb_search.fuse import SOURCE_DECAY

# ============== 大模型配置 ==============

# MAX_ROUNDS_DEFAULT：默认最大检索轮数上限（防止模型无限制循环检索）。
MAX_ROUNDS_DEFAULT = 5

# EVIDENCE_PER_ROUND：每轮检索最多吸收进证据池的片段条数（太多会撑爆提示词上下文）。
EVIDENCE_PER_ROUND = 5

# LLM_MAX_TOKENS / LLM_TEMPERATURE：对话补全参数。
# max_tokens 限制造成回答长度上限；temperature 取 0.3 偏低值，让模型决策更稳定、少发散。
LLM_MAX_TOKENS = 2000
LLM_TEMPERATURE = 0.3

# LLM_TIMEOUT：单次大模型 HTTP 请求超时秒数（多轮循环整体耗时 = 轮数 x 单次耗时）。
LLM_TIMEOUT = 120

# SYSTEM_PROMPT：系统提示词（system role），定义智能体的角色、动作协议与铁律。
# 动作协议要求模型每轮只输出一个 JSON 对象：search 动作带 query/reason，answer 动作带
# answer/used_evidence/insufficient，其中 [n] 引用编号对应提示词里给出的全局证据编号。
SYSTEM_PROMPT = """你是用户 Obsidian 知识库（LLM Wiki）的检索研究员。你的任务是在知识库证据中反复检索、自主决策，直到找齐回答问题所需的依据，然后基于证据作答。

每轮你输出一个 JSON 动作（不要输出 JSON 以外的任何文字）：
1. {"action":"search","query":"换用的检索词","reason":"为什么这样搜"}
   - 证据不足时选这个；每轮换角度：同义说法、上位/下位概念、相关专有名词（可利用知识库的双链关联与概念/实体节点）。
2. {"action":"answer","answer":"基于证据归纳的中文回答","used_evidence":[1,3],"insufficient":false}
   - 证据足够时选这个；answer 中每条结论句末尾标注证据编号，如 [1][3]；
   - 若证据确实不足，insufficient 设为 true，answer 开头必须写「知识库未找到足够依据」。

铁律：
- 只能使用工具返回的证据原文内容作答，绝对禁止使用你的常识或库外知识补充、改写、推断；
- 引用编号只能用证据列表里真实存在的编号；
- 证据之间有矛盾时并列展示各自说法，不强行合并；
- 尽量高效：每轮检索词不要与之前轮次重复。"""


# ============== 应用设置读取 ==============

def load_llm_config() -> dict:
    """读取回答模型（OpenAI 兼容接口，默认 DeepSeek）配置。

    来源优先级见 kb_config.resolve_setting：环境变量 KB_LLM_API_KEY / KB_LLM_BASE_URL / KB_LLM_MODEL，
    其次 kb_settings.json 的 llm_api_key / llm_base_url / llm_model。
    """
    api_key = resolve_setting("KB_LLM_API_KEY", "llm_api_key", "llmApiKey")
    if not api_key:
        raise RuntimeError("未配置回答模型密钥：请设置环境变量 KB_LLM_API_KEY，或在 kb_settings.json 填写 llm_api_key")
    return {
        "api_key": api_key,
        "base_url": resolve_setting("KB_LLM_BASE_URL", "llm_base_url", "llmBaseUrl", "https://api.deepseek.com"),
        "model": resolve_setting("KB_LLM_MODEL", "llm_model", "llmModel", "deepseek-flash"),
    }


# ============== 大模型 HTTP 调用 ==============

# LAST_LLM_USAGE：最近一次对话补全调用的 token 用量快照，只读。
# 名称由来：last = 最近一次，llm = 大语言模型（本项目指 DeepSeek 回答模型），usage = 接口返回的用量统计。
# 为何需要它：chat_completion 的返回值是「模型解析出的动作字典」，接口原始响应里的 usage 被丢弃；
# 评测脚本（tools/eval_wiki.py 模块 6）需要统计每题的作答 token，故在此保留一份内存快照。
# 它不改变 chat_completion 的返回值结构，也不影响任何既有调用方行为（纯记录）。
LAST_LLM_USAGE = {"input_tokens": 0, "output_tokens": 0}


def chat_completion(
    messages: list,
    cfg: dict,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict:
    """调用 DeepSeek chat/completions 接口（OpenAI 兼容协议），返回模型解析出的 JSON 动作。

    参数 messages：对话消息列表（[{"role":"system"/"user"/"assistant","content":"..."}]）；
    参数 cfg：load_llm_config 的返回值；
    参数 temperature / max_tokens：可选覆盖，不传就用全局常量。
    返回：模型输出的 JSON 动作字典（{"action": ...}）。
    实现：urllib.request（Python 标准库 HTTP 客户端）发 POST，不引入额外第三方依赖。

    为什么留这两个可选参数：检索问答要的是稳定短输出（2000 token 够），
    而 T4 精筛一次判 20 个词、返回的 JSON 能到 3000 token 以上，
    用同一个常量会把输出截断成半截 JSON。
    """
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": LLM_TEMPERATURE if temperature is None else temperature,
        "max_tokens": LLM_MAX_TOKENS if max_tokens is None else max_tokens,
        # response_format=json_object：接口的 JSON 输出模式，强制输出合法 JSON（动作协议要求）
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",   # Bearer 令牌是 OpenAI 兼容接口的标准鉴权头
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    # 记录本次调用的 token 用量（DeepSeek 沿用 OpenAI 口径：prompt_tokens 输入、completion_tokens 输出），
    # 写法是「先清空再更新」，保证快照里只有最近一次调用的数值，不会被上一次残留污染。
    usage = data.get("usage") or {}
    LAST_LLM_USAGE["input_tokens"] = int(usage.get("prompt_tokens") or 0)
    LAST_LLM_USAGE["output_tokens"] = int(usage.get("completion_tokens") or 0)
    # 响应结构：choices[0].message.content 是模型输出的 JSON 字符串，需再解析一次
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


# ============== 决策模型配置（实现在 kb_core，这里只留薄转发）==============
# 2026-11-19 变更：决策服务的地址 / 模型名 / 密钥原先写在本文件的常量区，其中地址是一个
# 厂商域名硬编码——后果是别人 clone 下来不改源码就跑不起来，也违背「key 与协议分离」。
# 现在全部迁到 kb_core：
#   - 配置读取：kb_core/config.py（优先级 环境变量 KB_DT_* > kb_settings.json 的 dt_* >
#     旧 Electron 设置 > 无默认；决策服务刻意不给默认地址，因为它随部署而异）
#   - 协议实现：kb_core/decision/systemone.py（云端服务与本地自托管共用同一份代码，
#     差异只在构造参数 base_url / model）
#   - 无决策 key 时自动降级：kb_core/decision/openai_compat.py（用回答模型勉强做决策）
# 本文件保留 load_dt_config / lingdt_decide 两个函数名，是为了不改 kb_wiki.py 的既有调用点；
# 新代码请直接用 kb_core.config.build_provider()，不要在这里加东西。
#
# 注意：模型版本对决策质量影响很大（实测见 docs/BASELINE.md：1.0 系列命中率只有 54.1%，
# 1.1 系列 86.5%），所以模型名必须显式配置在 kb_settings.json / 环境变量里，
# 不再有代码内默认值——默认值最容易在平台悄悄下线模型后变成「静默降级」。

from kb_core.config import dt_config as _dt_config
from kb_core.decision.systemone import SystemOneProvider

# DT_ENOUGH_THRESHOLD：「证据足够」判定阈值。
# enough 问题用 noul 题型（返回 0~1 概率，noul 即该题型名称：输出概率值的判断题），
# 概率超过本阈值即停止检索进入作答。
DT_ENOUGH_THRESHOLD = 0.8

# SEARCH_DIRECTION_CRITERIA：下一轮检索方向的固定候选集（choice 题型的 criteria = 选项及其说明）。
# 把「换什么角度搜」变成「从固定选项里选」的结构化决策，这正是决策模型的主场；
# key 是方向代号，value 是给决策模型看的中文说明。
SEARCH_DIRECTION_CRITERIA = {
    "definition": "查概念定义、术语含义、基本原理",
    "howto": "查做法、步骤、流程、实践方法",
    "comparison": "查方案、工具、概念之间的对比与选型",
    "related": "查关联概念、上下游组成、相关专有名词",
    "example": "查实际案例、应用场景、示例",
}

# CANDIDATE_TERM_LIMIT：next_term 候选检索词数量上限（choice 题型选项过多会稀释决策准确率）。
CANDIDATE_TERM_LIMIT = 8


def load_dt_config() -> dict:
    """读取决策服务配置（薄转发，真实实现在 kb_core.config.dt_config）。

    返回值形状保持不变（api_key / base_url / model / timeout），因为 kb_wiki.py 里有
    三处调用直接读 cfg["model"] 做展示与记录。改形状会连带动到检索流程，不值得。
    缺任何一项都直接报错，而不是带着半套配置发请求——403/404 排查成本远高于这里报错。
    """
    cfg = _dt_config()
    missing = [name for name in ("api_key", "base_url", "model") if not cfg.get(name)]
    if missing:
        raise RuntimeError(
            "未配置决策服务：" + "、".join(missing) + " 为空。"
            "请设置环境变量 KB_DT_API_KEY / KB_DT_BASE_URL / KB_DT_MODEL，"
            "或在 kb_settings.json 填写 dt_api_key / dt_base_url / dt_model"
            "（决策服务的地址与模型名没有内置默认值，必须由你填写）"
        )
    return cfg


def lingdt_decide(state: dict, questions: dict, edges: dict, cfg: dict) -> dict:
    """调用决策服务完成一组结构化决策（薄转发，真实实现在 kb_core/decision/systemone.py）。

    保留这个函数名的原因：kb_wiki.py 里有两处调用（选页、目录下钻）与这里一处（选检索方向），
    三处共用同一份实现正是这次重构的目的；改函数名会让 diff 变大而收益为零。

    参数 state / questions / edges / cfg 的含义见 kb_core/decision/provider.py 的接口文档。
    返回：{"answers", "usage", "layers"}，其中 answers 会被 kb_wiki.validate_dt_answers 再校验一遍。
    """
    provider = SystemOneProvider(
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        model=cfg["model"],
        timeout=cfg.get("timeout", 30),
    )
    return provider.decide(state, questions, edges)


# ============== 智能体主类 ==============

class KBAgent:
    """LLM 智能体多轮检索问答器。

    名称由来：KB = knowledge base（知识库），Agent = 智能体。
    组合 KBAnswer（混合检索引擎）与 DeepSeek（决策大脑）：
    检索、打分、去重交给 KBAnswer；「搜什么、何时停、怎么答」交给大模型决策。
    """

    def __init__(self, engine):
        # engine 只提供向量检索器（KBVectorStore）；全文检索与融合由本模块自己持有，
        # 不再向 RAG 编排器（kb_answer）借 searcher / _fuse —— 两条线互不依赖。
        self.engine = engine
        self.db_path = Path(engine.db_path)
        self.searcher = KBSearch(self.db_path)

    # ============== 多轮检索循环 ==============

    def run(self, query: str, max_rounds: int = MAX_ROUNDS_DEFAULT) -> dict:
        """执行「多轮检索 -> 模型决策 -> 归纳作答」完整循环。

        参数 query：用户问题；max_rounds：最大检索轮数上限（不含最后的作答轮）。
        返回字典：
          query    —— 问题原文；
          rounds   —— 每轮过程记录（动作、检索词、理由、新增证据编号），供界面展示检索路径；
          evidence —— 全局证据池（去重编号 1..N，带完整可回链位置信息）；
          answer   —— 最终回答（text 带 [n] 引用、citations 引用来源、insufficient 是否证据不足）。
        """
        cfg = load_llm_config()
        # 对话历史：system 提示词 + 用户问题，之后按「assistant 动作 -> user 检索结果」成对追加
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"知识库检索任务。问题：{query}\n"
                                        f"最多检索 {max_rounds} 轮。现在开始第 1 轮，请输出动作 JSON。"},
        ]

        evidence = []            # 全局证据池：[{"n": 编号, ...命中字段}, ...]
        evidence_keys = set()    # 去重键集合：(rel_path, start_line)，同一片段多轮命中只收一次
        rounds = []              # 每轮过程记录（展示检索路径用）
        answer_action = None     # 模型给出的作答动作（action=answer 时记录）

        for round_no in range(1, max_rounds + 1):
            # 第 1 步：请模型决策（输出动作 JSON）
            action = chat_completion(messages, cfg)

            if action.get("action") == "answer":
                # 模型判断证据足够 -> 跳出循环进入作答
                answer_action = action
                rounds.append({"round": round_no, "action": "answer",
                               "query": None, "reason": action.get("reason", ""), "new_evidence": []})
                break

            # 第 2 步：search 动作 -> 用模型给的检索词在知识库检索（混合检索 + 融合排序）
            search_query = (action.get("query") or "").strip() or query
            new_items = self._retrieve(search_query, evidence_keys)
            for h in new_items:
                h["n"] = len(evidence) + 1
                evidence.append(h)
            rounds.append({
                "round": round_no,
                "action": "search",
                "query": search_query,
                "reason": action.get("reason", ""),
                "new_evidence": [h["n"] for h in new_items],
            })

            # 第 3 步：把检索结果作为工具反馈追加进对话，进入下一轮决策
            messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
            messages.append({"role": "user", "content": self._format_tool_result(round_no, new_items, len(evidence))})

        # 循环结束仍未作答（轮数用尽）：追加一轮强制作答请求（证据不足就明确说不足）
        if answer_action is None:
            messages.append({"role": "assistant", "content": json.dumps(
                {"action": "search", "query": "(检索轮数已用尽)", "reason": "达到最大轮数"}, ensure_ascii=False)})
            messages.append({"role": "user", "content":
                f"检索轮数已用尽。请基于以上 {len(evidence)} 条证据立即输出 action=answer 动作："
                f"证据足够则归纳作答并标注 [n] 引用；证据不足则 insufficient=true 且 answer 开头写"
                f"「知识库未找到足够依据」。只准使用证据原文，禁止常识补充。"})
            answer_action = chat_completion(messages, cfg)
            rounds.append({"round": max_rounds + 1, "action": "answer",
                           "query": None, "reason": "轮数用尽，强制作答", "new_evidence": []})

        answer = self._compose(query, answer_action, evidence)
        return {
            "query": query,
            "max_rounds": max_rounds,
            "rounds": rounds,
            "evidence": evidence,
            "answer": answer,
        }

    # ============== LingDT 决策循环（混合方案：决策便宜化）==============

    def run_lingdt(self, query: str, max_rounds: int = MAX_ROUNDS_DEFAULT) -> dict:
        """LingDT 决策模型驱动的多轮检索循环（run 的「便宜决策」变体，循环骨架相同）。

        与 run() 的唯一区别在「决策大脑」：
          run()      —— 每轮调用 DeepSeek 做决策（生成式大模型，贵）；
          run_lingdt()—— 每轮调用 LingDT 决策模型做结构化决策（一次调用同时回答
                        「证据够不够 / 下轮查什么方向 / 具体搜哪个词」三问，Token 消耗低 90%+），
                        DeepSeek 只在最后调用一次归纳作答（写文字的活只有生成式模型能干）。
        候选检索词不是模型写的，而是从问题关键词、证据标题、章节名、双链关联节点中自动提取的
        固定选项（见 _candidate_terms），LingDT 只负责「选」——这正对应它 choice 题型的强项。
        返回：与 run() 同构，额外带 decision_mode / decision_model / decision_usage 三个决策元信息。
        """
        dt_cfg = load_dt_config()    # 决策模型配置（DTMaaS 密钥）
        llm_cfg = load_llm_config()  # 生成式模型配置（最后作答用）

        evidence = []            # 全局证据池（与 run() 同构）
        evidence_keys = set()    # 全局去重键集合
        rounds = []              # 每轮过程记录（含 LingDT 决策详情，供界面展示检索路径）
        searched_terms = set()   # 已检索过的词集合（防止多轮重复搜同一个词，换词补充检索）
        dt_usage = {"input_tokens": 0, "output_tokens": 0}   # 决策调用 token 累计

        for round_no in range(1, max_rounds + 1):
            # 第 1 步：提取候选检索词（choice 选项集，已搜过的词剔除），构造并调用 LingDT 一次决策三问
            candidates = self._candidate_terms(query, evidence, searched_terms)
            decision = self._lingdt_round(query, round_no, evidence, candidates, searched_terms, dt_cfg)
            ans = decision["answers"]
            usage = decision.get("usage") or {}
            dt_usage["input_tokens"] += usage.get("input_tokens", 0)
            dt_usage["output_tokens"] += usage.get("output_tokens", 0)

            # 第 2 步：解读三问答案（noul 概率 / choice 选项 + 置信度）
            enough_prob = float(ans.get("enough", {}).get("noul", 0.0))
            direction = (ans.get("direction", {}).get("choice") or "").strip()
            term = (ans.get("next_term", {}).get("choice") or "").strip()
            searched_terms.add(term)   # 记录本轮检索词，后续轮次的候选集不再包含它

            # 第 3 步：证据足够判定 -> 跳出循环进入作答。
            # 证据池为空时不允许判定「足够」（防止零证据空答，红线：无证据必须说不足）。
            if evidence and enough_prob >= DT_ENOUGH_THRESHOLD:
                rounds.append({
                    "round": round_no, "action": "answer", "query": None,
                    "reason": f"LingDT 判定证据足够（概率 {enough_prob:.2f}），停止检索进入作答",
                    "new_evidence": [],
                    "decision": self._decision_brief(ans, decision),
                })
                break

            # 第 4 步：按决策出的检索词继续检索（混合检索 + 融合排序，与 run() 同一套口径）
            new_items = self._retrieve(term, evidence_keys)
            for h in new_items:
                h["n"] = len(evidence) + 1
                evidence.append(h)
            rounds.append({
                "round": round_no, "action": "search", "query": term,
                "reason": f"检索方向：{SEARCH_DIRECTION_CRITERIA.get(direction, direction)}",
                "new_evidence": [h["n"] for h in new_items],
                "decision": self._decision_brief(ans, decision),
            })
        else:
            # for/else：循环正常耗尽（中途没有因「证据足够」break）才执行——轮数用尽，强制作答
            rounds.append({"round": max_rounds + 1, "action": "answer", "query": None,
                           "reason": "轮数用尽，基于已有证据作答", "new_evidence": []})

        # 第 5 步：生成式大模型（DeepSeek）一次性归纳作答（全程唯一一次生成式调用），
        # 再经 _compose 做引用编号校验（编造的引用丢弃，证据不足明确说明）
        answer_action = self._compose_prompt(query, evidence, llm_cfg)
        answer = self._compose(query, answer_action, evidence)

        return {
            "query": query,
            "max_rounds": max_rounds,
            "rounds": rounds,
            "evidence": evidence,
            "answer": answer,
            "decision_mode": "lingdt",
            "decision_model": dt_cfg["model"],
            "decision_usage": dt_usage,
        }

    def _candidate_terms(self, query: str, evidence: list, searched: set) -> dict:
        """从问题与现有证据中提取候选检索词，作为 LingDT next_term 问题的选项集。

        候选来源（每项附来源说明，供决策模型判断该词的价值）：
          1. 问题关键词（KBSearch.parse_query 解析出的检索词）；
          2. 证据笔记标题（知识页/原始笔记的主题入口）；
          3. 证据的一级章节名（标题路径形如「页面标题 > 一级章节 > 二级章节」，
             分隔符是 " > "，去掉首段页面标题后取一级章节，避免把整条路径当成检索词）；
          4. 双链关联节点名（expand_via，空概念/实体枢纽，天然的换角度检索入口）。
        参数 searched：已检索过的词集合——这些词从候选中剔除，逼迫决策模型换词补充检索
        （否则问题关键词每轮都在候选里，模型容易反复选同一个词、多轮空转）。
        返回：{检索词: 来源说明}，按上述优先级去重后截取前 CANDIDATE_TERM_LIMIT 个。
        """
        terms = {}
        q = self.searcher.parse_query(query)
        for kw in q["keywords"]:
            terms.setdefault(kw, "来自问题关键词")
        for h in evidence:
            terms.setdefault(h["title"], f"来自证据笔记《{h['title']}》标题")
            segs = [seg.strip() for seg in (h["heading_path"] or "").split(" > ")]
            head = segs[1] if len(segs) > 1 else ""
            if head:
                terms.setdefault(head, f"来自章节「{head}」")
            via = h.get("expand_via")
            if via:
                terms.setdefault(via, f"来自关联节点 [[{via}]]")
        for t in searched:
            terms.pop(t, None)   # 剔除已检索过的词
        return dict(list(terms.items())[:CANDIDATE_TERM_LIMIT])

    def _lingdt_round(self, query: str, round_no: int, evidence: list,
                      candidates: dict, searched: set, dt_cfg: dict) -> dict:
        """构造一轮 LingDT 决策请求并调用（三个结构化问题一次提交）。

        三问相互独立（无需 DAG 依赖注入），故 edges 传空 dict——整组决策在一层内并行完成（最快最省）；
        若将来需要「方向依赖足够判断」这类链式决策，只需往 edges 里加依赖声明即可。
        参数 candidates：_candidate_terms 的返回值（next_term 选项集）；
        参数 searched：已检索过的词集合（写进 state，让决策模型知道搜过什么、还缺什么）。
        """
        # evidence_digest：证据摘要（标题 + 标题路径），决策模型据此判断「够不够」，
        # 不塞全文避免撑爆输入（全文在证据池/索引里，需要时可回链）
        digest = "；".join(f"[{h['n']}]《{h['title']}》{h['heading_path']}" for h in evidence[-8:])
        state = {
            "situation": query,
            "round": round_no,
            "evidence_count": len(evidence),
            "evidence_digest": digest or "（暂无证据）",
            "searched_terms": "、".join(sorted(searched)) or "（无）",
        }
        questions = {
            "enough": {
                "type": "noul",
                "instructions": "现有证据是否已足够回答 situation 中的问题？",
                "criteria": {
                    "true": "证据充分，可基于证据归纳作答",
                    "false": "证据不足，需要继续检索",
                },
            },
            "direction": {
                "type": "choice",
                "instructions": "下一轮检索应采用哪个方向？",
                "criteria": SEARCH_DIRECTION_CRITERIA,
            },
            "next_term": {
                "type": "choice",
                "instructions": "从候选检索词中选出下一轮最值得搜索的一个",
                "criteria": candidates,
            },
        }
        return lingdt_decide(state, questions, {}, dt_cfg)

    @staticmethod
    def _decision_brief(answers: dict, decision: dict) -> dict:
        """提炼一轮 LingDT 决策的关键信息，附在轮次记录里供界面展示检索路径。

        参数 answers：decision["answers"]（三问答案平铺）；decision：完整响应（取 layers 延迟）。
        返回：{enough_prob 证据足够概率, direction 检索方向, term 检索词,
               direction_conf/term_conf 决策置信度, latency_ms 决策耗时}。
        """
        enough = answers.get("enough", {})
        direction = answers.get("direction", {})
        term = answers.get("next_term", {})
        return {
            "enough_prob": enough.get("noul"),
            "direction": direction.get("choice"),
            "direction_conf": direction.get("confidence"),
            "term": term.get("choice"),
            "term_conf": term.get("confidence"),
            "latency_ms": sum(layer.get("latencyMs", 0) for layer in decision.get("layers", [])),
        }

    @staticmethod
    def _compose_prompt(query: str, evidence: list, cfg: dict) -> dict:
        """最后一步：调用生成式大模型（DeepSeek）基于证据池归纳作答，输出 action=answer 动作 JSON。

        复用 SYSTEM_PROMPT 的动作协议与铁律（只用库内证据、引用编号真实、证据不足明说），
        把全部证据以「[n] 标题 位置 + 原文」格式一次性给模型，不再检索。
        参数 cfg：load_llm_config 的返回值。
        """
        lines = [f"知识库检索任务。问题：{query}",
                 f"检索已结束，共 {len(evidence)} 条证据（编号全局唯一）："]
        for h in evidence:
            text = h["text"][:EVIDENCE_TEXT_LIMIT]
            lines.append(
                f"[{h['n']}] 《{h['title']}》 {h['heading_path']}（第 {h['start_line']}-{h['end_line']} 行）\n"
                f"原文：{text}"
            )
        lines.append("请输出 action=answer 动作 JSON：证据足够则归纳作答并标注 [n] 引用；"
                     "证据不足则 insufficient=true 且 answer 开头写「知识库未找到足够依据」。")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(lines)},
        ]
        return chat_completion(messages, cfg)

    # ============== 检索与提示词构造 ==============

    def _retrieve(self, search_query: str, evidence_keys: set) -> list:
        """用一轮检索词做混合检索（全文 + 向量 + 融合排序），返回新增的证据片段。

        实现说明：复用 KBAnswer 的 parse_query / _fuse（融合打分口径与「智能问答」完全一致），
        只取有证据资格的页面（is_evidence=1，空概念/实体页与目录页已排除）前 EVIDENCE_PER_ROUND 条；
        已进证据池的片段（evidence_keys 中已有）跳过，保证全局去重。
        参数 search_query：本轮检索词；evidence_keys：全局去重键集合（会被本函数读取，不修改）。
        """
        q = self.searcher.parse_query(search_query)
        text_result = self.searcher.search(search_query, limit=8, hops=2)
        vec_hits = self.engine.vector.search(search_query, limit=8)
        fused = self._fuse_legacy(q, text_result, vec_hits)
        out = []
        for h in fused:
            if not h["is_evidence"]:
                continue   # 空节点/目录页只作线索，不进证据池（红线）
            key = (h["rel_path"], h["start_line"])
            if key in evidence_keys:
                continue   # 全局去重：同一片段多轮命中只收一次
            evidence_keys.add(key)
            out.append(h)
            if len(out) >= EVIDENCE_PER_ROUND:
                break
        return out

    def _fuse_legacy(self, q: dict, text_result: dict, vec_hits: list) -> list:
        """把旧三路检索结果（全文 / 节点扩展 / 双链扩展 + 向量）翻译成 kb_search 通用通道后融合。

        参数 q：KBSearch.parse_query 的返回值；text_result：{direct_hits, node_hits,
        link_expansions}；vec_hits：向量命中列表。拓展通道按双链衰减系数（SOURCE_DECAY）降权，
        与 Wiki 线的融合口径一致，算法仍只有 kb_search.fuse 一份。
        """
        decay_link = SOURCE_DECAY["双链扩展"]
        channels = [Channel("全文", text_result.get("direct_hits") or [])]
        node_hits = text_result.get("node_hits") or []
        if node_hits:
            channels.append(Channel(
                "节点扩展",
                [hit for node in node_hits for hit in node.get("expand_hits") or []],
                source="双链扩展",
                decay=decay_link,
            ))
        expansions = text_result.get("link_expansions") or []
        if expansions:
            channels.append(Channel(
                "双链扩展", expansions, source="双链扩展", decay=decay_link))
        channels.append(Channel("向量语义", vec_hits or [], match_type="语义", vector=True))
        return fuse(q, channels)

    @staticmethod
    def _format_tool_result(round_no: int, new_items: list, total: int) -> str:
        """把本轮检索结果拼装成「工具反馈」文本，作为 user 消息追加进对话。

        格式：每条证据带全局编号 [n]、标题、标题路径、行号范围、原文摘录，
        让模型在下一轮能看到「已有什么证据、还缺什么」并据此决定继续搜什么。
        参数 round_no：轮次；new_items：本轮新增证据；total：证据池总数。
        """
        if not new_items:
            return (f"第 {round_no} 轮检索结果：没有新增证据（证据池仍为 {total} 条）。"
                    f"请换检索词/换角度再搜，或基于现有证据作答。")
        lines = [f"第 {round_no} 轮检索结果（新增 {len(new_items)} 条，证据池共 {total} 条，编号全局唯一）："]
        for h in new_items:
            text = h["text"][:EVIDENCE_TEXT_LIMIT]
            lines.append(
                f"[{h['n']}] 《{h['title']}》 {h['heading_path']}（第 {h['start_line']}-{h['end_line']} 行）"
                f" 类型={h['note_type']} 匹配={h['match_type']}\n原文：{text}"
            )
        lines.append("请输出下一个动作 JSON（search 继续检索 / answer 作答）。")
        return "\n\n".join(lines)

    # ============== 回答组装（引用校验）==============

    @staticmethod
    def _compose(query: str, answer_action: dict, evidence: list) -> dict:
        """把模型的作答动作组装成最终回答，并校验引用编号真实存在（防模型编造引用）。

        参数 query：问题原文；answer_action：模型的 action=answer 动作；evidence：全局证据池。
        返回：{text, insufficient, used_evidence, citations}
          text        —— 回答文本（模型归纳作答，含 [n] 引用编号）；
          insufficient—— 是否证据不足（模型判定或未引用任何证据）；
          used_evidence —— 实际引用到的证据编号；
          citations   —— 引用来源（只保留真实存在的编号，带文件路径/标题路径/行号，可回链）。
        """
        text = (answer_action.get("answer") or "").strip()
        # 从回答文本中提取实际出现的 [n] 引用编号（正则 \[(\d+)\]：匹配方括号内的数字）
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
        valid = {h["n"] for h in evidence}
        cited = [n for n in cited if n in valid]   # 丢弃模型编造的编号（不存在于证据池的）
        insufficient = bool(answer_action.get("insufficient")) or not cited

        citations = []
        by_n = {h["n"]: h for h in evidence}
        for n in cited:
            h = by_n[n]
            citations.append({
                "n": n,
                "title": h["title"],
                "rel_path": h["rel_path"],
                "abs_path": h["abs_path"],
                "heading_path": h["heading_path"],
                "start_line": h["start_line"],
                "end_line": h["end_line"],
                "match_type": h["match_type"],
                "source": h["source"],
                "expand_via": h.get("expand_via"),
                "score": h["score"],
                "sentences": [h["text"][:EVIDENCE_TEXT_LIMIT]],
            })
        return {
            "text": text,
            "insufficient": insufficient,
            "used_evidence": cited,
            "citations": citations,
        }
