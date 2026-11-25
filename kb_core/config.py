# -*- coding: utf-8 -*-
# ============== 模块名称：config（key 与域名的唯一出口）==============
# 模块名由来：config = configuration（配置）。
#
# 为什么要单独一个模块（而不是各自 resolve_setting）：
#   项目里有两个外部服务——回答模型（chat/completions）与决策模型（/v1/systemone）。
#   它们的 key、地址、模型名以前散落在 kb_agent.py 的常量区，结果是：
#     - 换一个部署就要改代码（蚂蚁的域名写死在源码里，别人 clone 下来根本用不了）
#     - 两个 key 的优先级规则各写一遍，迟早不一致
#   现在统一在这里读，优先级固定为：环境变量 > kb_settings.json > 旧 Electron 设置 > 默认值
#   （resolve_setting 已实现这套顺序，这里只负责挑键名，不再重复实现优先级）。
#
# 红线：本文件不出现任何决策服务的域名与模型名。协议是通用的（/v1/systemone），
#       地址和模型是实现细节，必须由使用者填。唯一的默认值是回答模型（DeepSeek），
#       因为它是本项目的产品默认，README 里写明了，且用户可随时改。

from __future__ import annotations

from kb_config import resolve_setting

from .decision.openai_compat import OpenAICompatProvider
from .decision.provider import DecisionError, DecisionProvider
from .decision.systemone import SystemOneProvider

# 回答模型的兜底默认值：只有「用户没配 base_url / model」时才生效。
# 这两个值不涉及决策服务，换厂商只需在 kb_settings.json 里覆盖 llm_base_url / llm_model。
DEFAULT_LLM_BASE_URL = "https://api.deepseek.com"
DEFAULT_LLM_MODEL = "deepseek-flash"
DEFAULT_LLM_TIMEOUT = 60


def llm_config() -> dict:
    """回答模型配置。返回 {"api_key", "base_url", "model", "timeout"}；未配置时 api_key 为空串。"""
    return {
        "api_key": resolve_setting("KB_LLM_API_KEY", "llm_api_key", "llmApiKey"),
        "base_url": resolve_setting("KB_LLM_BASE_URL", "llm_base_url", "llmBaseUrl",
                                    DEFAULT_LLM_BASE_URL),
        "model": resolve_setting("KB_LLM_MODEL", "llm_model", "llmModel", DEFAULT_LLM_MODEL),
        "timeout": DEFAULT_LLM_TIMEOUT,
    }


def dt_fallback_models() -> list[str]:
    """兜底模型名列表（`dt_fallback_models`，逗号分隔）。默认空 = 不兜底。

    为什么需要：主模型是付费的，账号欠费会返回 HTTP 402 insufficient_balance，
    整条决策链就降级到本地初筛（2026-11-25 实测 top1 从 82.1% 掉到 53.6%）。
    兜底模型（如平台的限时免费小模型）能顶住，代价是质量略低——所以只在
    余额类错误时切换，并把「换过模型」写进调用方 reason，绝不静默。
    红线：本文件不写模型名，列表由使用者在配置里给。
    """
    raw = resolve_setting("KB_DT_FALLBACK_MODELS", "dt_fallback_models", "dtFallbackModels")
    return [s.strip() for s in str(raw or "").split(",") if s.strip()]


def dt_config() -> dict:
    """决策服务配置。字段都没有默认值——地址因部署而异，写死就会绑死厂商。

    返回 {"api_key", "base_url", "model", "fallback_models", "timeout"}；
    未配置的字段为空串/空列表。
    timeout 默认 30 秒：决策模型不生成文本，响应比大模型快约 10 倍。
    """
    return {
        "api_key": resolve_setting("KB_DT_API_KEY", "dt_api_key", "dtApiKey"),
        "base_url": resolve_setting("KB_DT_BASE_URL", "dt_base_url", "dtBaseUrl"),
        "model": resolve_setting("KB_DT_MODEL", "dt_model", "dtModel"),
        "fallback_models": dt_fallback_models(),
        "timeout": 30,
    }


def build_provider() -> DecisionProvider:
    """按「有决策 key 用决策模型，没有就降级」的规则造一个 provider。

    优先级（不要改，改了会影响所有已测指标的可比性）：
      1. 决策服务三项（api_key / base_url / model）都齐 → SystemOneProvider
      2. 只有回答模型 key → OpenAICompatProvider（慢、贵、准确率低，但能用）
      3. 都没有 → 抛 DecisionError，由调用方决定是否退回纯检索

    为什么要三项都齐才算「配好决策」：只给 key 不给地址，请求根本发不出去；
    只给地址不给模型名，服务端不知道加载哪个权重。少一项就当没配，早点降级比 403 好排查。
    """
    dt = dt_config()
    if dt["api_key"] and dt["base_url"] and dt["model"]:
        primary = SystemOneProvider(dt["base_url"], dt["api_key"], dt["model"], dt["timeout"])
        # 配了兜底模型就包一层：只在余额/额度错误时切换，其它错误照常抛。
        others = [SystemOneProvider(dt["base_url"], dt["api_key"], name, dt["timeout"])
                  for name in dt["fallback_models"] if name != dt["model"]]
        if others:
            from .decision.fallback import FallbackProvider

            return FallbackProvider([primary, *others])
        return primary

    llm = llm_config()
    if llm["api_key"]:
        return OpenAICompatProvider(llm["base_url"], llm["api_key"], llm["model"], llm["timeout"])

    raise DecisionError("没有任何可用的模型密钥：请配置 KB_DT_*（决策模型）或 KB_LLM_*（回答模型）")


def try_build_provider() -> tuple[DecisionProvider | None, str | None]:
    """build_provider 的不抛异常版本，返回 (provider, 失败原因)。

    检索流程需要它：决策不可用时不该中断整次问答，而应记录原因、走纯检索兜底，
    并在结果里如实标注「决策模型未参与」。把 try/except 收敛在这里，调用方少写一层。
    """
    try:
        return build_provider(), None
    except DecisionError as exc:
        return None, str(exc)
