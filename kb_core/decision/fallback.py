# -*- coding: utf-8 -*-
# ============== 模块名称：fallback（余额不足时自动换模型）==============
# 模块名由来：fallback = 兜底。这个文件只回答一个问题：
#   「主模型因为账号余额/额度不可用时，能不能换一个便宜（甚至免费）的模型顶上，
#     并且让调用方一眼看出换过？」
#
# 为什么需要它（2026-11-25 实测）：
#   主模型 lingdt-decision-1.1-27b 是限时 5 折的付费模型，账号一旦欠费，
#   接口返回 HTTP 402 {"type":"insufficient_balance"}，整条候选决议链直接降级到
#   本地初筛，top1 从 82.1% 掉到 53.6%。而平台上还有限时免费的 lingdt-decision-1.0，
#   同一套请求它能跑，top1 71.4%。欠费是运维状态，不该让功能静默掉档。
#
# 设计约束（红线「不静默失败」）：
#   1. 只有**余额/额度**类错误才换模型；模型名写错、协议不兼容换谁都好不了，必须暴露。
#   2. 换过就把 switch_note 写下来，由调用方拼进 reason——用户要能看到
#      「这次不是主模型答的」，而不是以为质量一直那样。
#   3. 换模型不改变返回结构：仍然是 {answers, usage, layers}，调用方零改动。

from __future__ import annotations

from .provider import DecisionError

# 余额/额度类错误的识别词。命中任一即认为「换个模型可能还能用」。
# 命中词都取自真实响应体：
#   HTTP 402 {"error":{"message":"Insufficient balance: apikey status is overdue",
#              "type":"insufficient_balance"}}
BALANCE_MARKERS = (
    "insufficient_balance",
    "insufficient balance",
    "apikey status is overdue",
    "quota",
    "arrears",
    "余额",
    "欠费",
    "额度",
)


def is_balance_error(exc: BaseException) -> bool:
    """判断异常是不是「账号没钱/没额度」这一类（这类错误换模型有意义）。"""
    text = str(exc).lower()
    return any(m in text for m in BALANCE_MARKERS)


def _model_name(provider) -> str:
    """取模型名用于日志：SystemOneProvider 有 model，其它按 name 兜底。"""
    return (getattr(provider, "model", None)
            or getattr(provider, "name", None)
            or type(provider).__name__)


class FallbackProvider:
    """按顺序尝试多个 provider，只在余额/额度错误时换下一个。

    参数 providers：按优先级排列的 provider 列表（第一个是主模型）。
    属性 switch_note：本次进程里最后一次换模型的说明（没换过就是空串）。
    属性 providers：列表本身，供测试与诊断查看。
    """

    name = "fallback"

    def __init__(self, providers):
        self.providers = [p for p in providers if p is not None]
        if not self.providers:
            raise DecisionError("FallbackProvider 需要至少一个 provider")
        self.switch_note: str = ""

    def decide(self, state: dict, questions: dict, edges: dict | None = None) -> dict:
        last: DecisionError | None = None
        for i, provider in enumerate(self.providers):
            try:
                return provider.decide(state, questions, edges)
            except DecisionError as exc:
                last = exc
                if not is_balance_error(exc) or i + 1 >= len(self.providers):
                    raise
                note = (f"主模型 {_model_name(provider)} 余额/额度不可用，"
                        f"已改用 {_model_name(self.providers[i + 1])}")
                self.switch_note = (self.switch_note + "；" + note) if self.switch_note else note
        raise last  # pragma: no cover —— 循环里必然 return 或 raise，这行只为类型完整


def switch_note(provider) -> str:
    """取「本次是否换过模型」的说明；普通 provider 没有这个字段，返回空串。"""
    return getattr(provider, "switch_note", "") or ""