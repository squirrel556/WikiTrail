# -*- coding: utf-8 -*-
# ============== 模块名称：kb_llm（回答模型调用层，RAG/Wiki/Agentic 共享）==============
# 模块名由来：kb = knowledge base（知识库），llm = 大语言模型（本项目指 DeepSeek 回答模型）。
# 2026-11-25 从 kb_agent.py 迁出（检测报告 docs/notes/wiki-rag-coupling-audit.md 发现①②③）：
# 此前 kb_wiki（Wiki 线主循环）、kb_ingest/refine、kb_ingest/generate、kb_retrieval/answerer
# 都从 kb_agent（Agentic 线模块）拿 LLM 入口，是两线最大的耦合结；迁出后 kb_agent 只是普通消费方。
# 提供：load_llm_config（配置读取）、chat_completion（HTTP 调用）、LAST_LLM_USAGE（token 快照）。

import json
import urllib.request

from kb_config import resolve_setting

# LLM_MAX_TOKENS / LLM_TEMPERATURE：对话补全参数。
# max_tokens 限制造成回答长度上限；temperature 取 0.3 偏低值，让模型决策更稳定、少发散。
LLM_MAX_TOKENS = 2000
LLM_TEMPERATURE = 0.3

# LLM_TIMEOUT：单次大模型 HTTP 请求超时秒数（多轮循环整体耗时 = 轮数 x 单次耗时）。
LLM_TIMEOUT = 120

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
