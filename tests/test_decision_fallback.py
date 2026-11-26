# -*- coding: utf-8 -*-
# ============== 测试：余额不足时自动换模型（FallbackProvider）==============
# 守三件事：
#   1. 主模型欠费（HTTP 402 insufficient_balance）时，必须自动用兜底模型答出来；
#   2. 其它错误（模型名错、协议不兼容）不许换——换也白换，要暴露；
#   3. 换过模型必须留下 switch_note，调用方拼进 reason，用户能看到「不是主模型答的」。
# 全部离线，不发网络请求。

import pytest

import kb_config
from kb_core.config import build_provider, dt_config
from kb_core.decision.fallback import FallbackProvider, is_balance_error, switch_note
from kb_core.decision.provider import DecisionError

# W10 测试分账：共用底座（kb_core/kb_llm/建库底座），两条线都算。
pytestmark = [pytest.mark.wiki_line, pytest.mark.rag_line]

BALANCE_402 = (
    '决策接口 HTTP 402：{"error":{"message":"Insufficient balance: apikey status is overdue",'
    '"type":"insufficient_balance"}}'
)


class _Fake:
    """最小 provider：可选先抛一次异常，其余按 qid 回多选题答案。"""

    def __init__(self, model, exc=None):
        self.model = model
        self.exc = exc
        self.calls = 0

    def decide(self, state, questions, edges=None):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        answers = {qid: {"type": "multi-choice", "choices": ["p0"]} for qid in questions}
        return {"answers": answers, "usage": {"input_tokens": 7, "output_tokens": 0}}


@pytest.fixture
def clean_config(monkeypatch):
    """清掉所有配置来源，别让本机 kb_settings.json 影响断言。"""
    for name in ("KB_DT_API_KEY", "KB_DT_BASE_URL", "KB_DT_MODEL",
                 "KB_DT_FALLBACK_MODELS", "KB_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(kb_config, "USER_SETTINGS", {})
    monkeypatch.setattr(kb_config, "_legacy_electron_settings", lambda: {})


def test_switches_to_fallback_on_balance_error():
    primary = _Fake("paid-27b", exc=DecisionError(BALANCE_402))
    free = _Fake("free-4b")
    provider = FallbackProvider([primary, free])

    resp = provider.decide({"situation": "x"}, {"b0": {"type": "multi-choice",
                                                    "instructions": "选",
                                                    "criteria": {"p0": "a"}}})

    assert resp["answers"]["b0"]["choices"] == ["p0"]
    assert primary.calls == 1 and free.calls == 1
    note = switch_note(provider)
    assert "paid-27b" in note and "free-4b" in note and "已改用" in note


def test_does_not_switch_on_other_errors():
    """模型名不被允许是配置错误，换模型不会变好，必须抛出来。"""
    primary = _Fake("paid-27b", exc=DecisionError("决策接口 HTTP 403：model_not_allowed"))
    free = _Fake("free-4b")
    provider = FallbackProvider([primary, free])

    with pytest.raises(DecisionError):
        provider.decide({"situation": "x"}, {"b0": {"type": "multi-choice",
                                                "instructions": "选",
                                                "criteria": {"p0": "a"}}})
    assert free.calls == 0
    assert switch_note(provider) == ""


def test_raises_when_all_providers_fail():
    provider = FallbackProvider([_Fake("a", exc=DecisionError(BALANCE_402)),
                                 _Fake("b", exc=DecisionError(BALANCE_402))])
    with pytest.raises(DecisionError):
        provider.decide({}, {"b0": {"type": "multi-choice", "instructions": "选",
                                  "criteria": {"p0": "a"}}})
    assert "a" in switch_note(provider) and "b" in switch_note(provider)


def test_is_balance_error_recognises_real_bodies():
    assert is_balance_error(DecisionError(BALANCE_402)) is True
    assert is_balance_error(DecisionError('{"type":"insufficient_balance"}')) is True
    assert is_balance_error(DecisionError("决策接口 HTTP 403：model_not_allowed")) is False


def test_dt_config_parses_fallback_list(clean_config, monkeypatch):
    monkeypatch.setenv("KB_DT_API_KEY", "k")
    monkeypatch.setenv("KB_DT_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("KB_DT_MODEL", "main")
    monkeypatch.setenv("KB_DT_FALLBACK_MODELS", " free-a , free-b ,")
    cfg = dt_config()
    assert cfg["fallback_models"] == ["free-a", "free-b"]
    assert cfg["model"] == "main"


def test_build_provider_wraps_configured_fallbacks(clean_config, monkeypatch):
    monkeypatch.setenv("KB_DT_API_KEY", "k")
    monkeypatch.setenv("KB_DT_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("KB_DT_MODEL", "main")
    monkeypatch.setenv("KB_DT_FALLBACK_MODELS", "free-a,main")  # 与主模型重名要去重
    provider = build_provider()
    assert isinstance(provider, FallbackProvider)
    assert [p.model for p in provider.providers] == ["main", "free-a"]


def test_build_provider_stays_plain_without_fallbacks(clean_config, monkeypatch):
    monkeypatch.setenv("KB_DT_API_KEY", "k")
    monkeypatch.setenv("KB_DT_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("KB_DT_MODEL", "main")
    provider = build_provider()
    assert not isinstance(provider, FallbackProvider)
    assert provider.model == "main"
