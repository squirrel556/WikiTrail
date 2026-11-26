# -*- coding: utf-8 -*-
# ============== 测试：决策层装配（T1B 验收） ==============
# 这组测试全部离线运行，不碰网络、不需要真 key。
# 它们守的不是"能跑"，而是三条设计承诺：
#   1. 只有回答模型 key 时，系统必须降级而不是崩溃；
#   2. 两个 key 都配时，必须优先走决策模型；
#   3. 换部署（云端 -> 本地）只改配置，调用方代码零改动。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_provider.py -q

import io
import json

import pytest

import kb_config
from kb_core.config import build_provider
from kb_core.decision.provider import DecisionError, validate_answers
from kb_core.decision.systemone import SystemOneProvider

# W10 测试分账：共用底座（kb_core/kb_llm/建库底座），两条线都算。
pytestmark = [pytest.mark.wiki_line, pytest.mark.rag_line]

DT_ENV = ("KB_DT_API_KEY", "KB_DT_BASE_URL", "KB_DT_MODEL")
LLM_ENV = ("KB_LLM_API_KEY", "KB_LLM_BASE_URL", "KB_LLM_MODEL")


@pytest.fixture
def clean_config(monkeypatch):
    """把所有配置来源清空，让测试不依赖本机的 kb_settings.json 和旧 Electron 设置。

    三处都要清：
      - 环境变量（最高优先级）
      - kb_config.USER_SETTINGS（kb_settings.json 的内存副本，模块导入时就加载好了）
      - kb_config._legacy_electron_settings（旧版设置文件的读取函数）
    只清环境变量是不够的——本机 kb_settings.json 里存着真实地址，会让断言假绿。
    """
    for name in DT_ENV + LLM_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(kb_config, "USER_SETTINGS", {})
    monkeypatch.setattr(kb_config, "_legacy_electron_settings", lambda: {})


@pytest.fixture
def fake_urlopen(monkeypatch):
    """替掉 urllib.request.urlopen，记录请求并返回给定响应体。"""
    calls = []

    def install(response: dict, status: int = 200):
        def _fake(req, timeout=None):
            calls.append({
                "url": req.full_url,
                "method": req.get_method(),
                "headers": dict(req.header_items()),
                "body": json.loads(req.data.decode("utf-8")),
                "timeout": timeout,
            })
            return io.BytesIO(json.dumps(response, ensure_ascii=False).encode("utf-8"))
        monkeypatch.setattr("kb_core.decision.systemone.urllib.request.urlopen", _fake)
        return calls

    return install


# ---------------- 装配优先级 ----------------

def test_only_llm_key_degrades_to_openai_compat(clean_config, monkeypatch):
    """只有大模型 key 时必须降级，不能抛异常。

    这是「别人 clone 下来只配一个 DeepSeek key 也能跑」的底线。
    """
    monkeypatch.setenv("KB_LLM_API_KEY", "sk-test")
    provider = build_provider()
    assert provider.name == "openai-compat"


def test_both_keys_prefer_systemone(clean_config, monkeypatch):
    """两个 key 都配时必须走决策模型：降级路径慢、贵、准确率低，只在没得选时用。"""
    monkeypatch.setenv("KB_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("KB_DT_API_KEY", "dt-test")
    monkeypatch.setenv("KB_DT_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("KB_DT_MODEL", "some-model")
    assert build_provider().name == "systemone"


def test_partial_dt_config_counts_as_not_configured(clean_config, monkeypatch):
    """只给了 key 不给地址，就当没配决策——带着半套配置发请求只会换来难查的 403/404。"""
    monkeypatch.setenv("KB_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("KB_DT_API_KEY", "dt-test")
    assert build_provider().name == "openai-compat"


def test_no_key_at_all_raises(clean_config):
    """两个 key 都没有时明确报错，由调用方决定是否退回纯检索。"""
    with pytest.raises(DecisionError):
        build_provider()


# ---------------- 换部署不改代码 ----------------

def test_local_deploy_only_changes_base_url(fake_urlopen):
    """把地址指向本地自托管服务，请求形状必须完全一样。

    这条测的是「一份协议、两处部署」这句承诺：
    同一个 provider 类，只换 base_url，就能从云端切到本地。
    """
    calls = fake_urlopen({"answers": {}, "errorCode": 0})
    provider = SystemOneProvider("http://127.0.0.1:8000", "local", "local-model", 5)
    provider.decide({"situation": "测试问题"},
                    {"q1": {"type": "choice", "instructions": "选一个",
                            "criteria": {"a": "选项甲", "b": "选项乙"}}},
                    {})
    assert calls[0]["url"] == "http://127.0.0.1:8000/v1/systemone"
    assert calls[0]["method"] == "POST"
    assert calls[0]["timeout"] == 5


def test_request_body_shape(fake_urlopen):
    """请求体三件套（model / state / questions）——对齐官方文档。

    官方协议没有 options.dag.edges；实测（2026-11-26，lingdt 决策接口）非空
    edges 会返回业务错误 errorCode=1 invalid_request:dag_invalid。questions
    相互独立评估，edges 形参只为兼容 decide() 签名保留，不进请求体。
    """
    calls = fake_urlopen({"answers": {}, "errorCode": 0})
    provider = SystemOneProvider("https://example.invalid", "k", "m")
    provider.decide({"situation": "s"},
                    {"q1": {"type": "noul", "instructions": "够不够",
                            "criteria": {"true": "够", "false": "不够"}}},
                    {"q3": ["q1", "q2"]})
    body = calls[0]["body"]
    assert set(body) == {"model", "state", "questions"}
    assert body["questions"]["q1"]["type"] == "noul"


def test_base_url_trailing_slash_is_normalized(fake_urlopen):
    """地址末尾多写一个斜杠是常见的手填错误，不该拼出 //v1/systemone。"""
    calls = fake_urlopen({"answers": {}, "errorCode": 0})
    SystemOneProvider("https://example.invalid/", "k", "m").decide({"s": 1}, {
        "q1": {"type": "choice", "instructions": "x", "criteria": {"a": "A"}}})
    assert calls[0]["url"] == "https://example.invalid/v1/systemone"


# ---------------- 失败要变成 DecisionError ----------------

def test_business_error_code_becomes_decision_error(fake_urlopen):
    """HTTP 200 也可能带业务错误码，不能当成功。"""
    fake_urlopen({"errorCode": 1001, "message": "boom"})
    provider = SystemOneProvider("https://example.invalid", "k", "m")
    with pytest.raises(DecisionError) as exc:
        provider.decide({"s": 1}, {"q1": {"type": "choice", "instructions": "x",
                                          "criteria": {"a": "A"}}})
    assert "1001" in str(exc.value)


def test_bad_request_type_is_rejected_before_network(clean_config):
    """题型拼错要在发请求之前就报：否则换来一个看不懂的服务端 400。"""
    provider = SystemOneProvider("https://example.invalid", "k", "m")
    with pytest.raises(DecisionError) as exc:
        provider.decide({"s": 1}, {"q1": {"type": "choose", "instructions": "x",
                                          "criteria": {"a": "A"}}})
    assert "choose" in str(exc.value)


def test_missing_address_is_rejected(clean_config):
    """缺地址在构造时就报，别等到发请求。"""
    with pytest.raises(DecisionError):
        SystemOneProvider("", "k", "m")


# ---------------- 答案校验（契约的最后一道关） ----------------

def test_unknown_candidate_id_is_dropped():
    """模型编了一个不存在的候选 id：必须剔除并记录，不能让它变成一次错误检索。"""
    questions = {"q1": {"type": "multi-choice", "instructions": "选页",
                        "criteria": {"p1": "页一", "p2": "页二"}}}
    valid, problems = validate_answers(questions, {
        "q1": {"type": "multi-choice", "choices": ["p1", "p99"]}})
    assert valid["q1"]["choices"] == ["p1"]
    assert any("p99" in p for p in problems)


def test_probability_written_as_percentage_is_rejected():
    """模型把概率写成 85（百分数）而不是 0.85，是实测最常见的一类漂移。"""
    questions = {"q1": {"type": "noul", "instructions": "够不够",
                        "criteria": {"true": "够", "false": "不够"}}}
    valid, problems = validate_answers(questions, {"q1": {"type": "noul", "noul": 85}})
    assert "q1" not in valid
    assert problems


# ---------------- W9：单次请求问题数上限（唯一定义） ----------------

def test_max_questions_per_request_settled():
    """W9 定数 32：官方文档口径；2026-11-26 直连实测 17/32 过、33 拒（questions_too_many）。"""
    from kb_core.decision import provider as provider_mod
    from kb_retrieval import terms

    assert provider_mod.MAX_QUESTIONS_PER_REQUEST == 32
    # terms 引用的是同一个常量对象，不是本地复制的数字
    assert terms.MAX_QUESTIONS_PER_REQUEST is provider_mod.MAX_QUESTIONS_PER_REQUEST
    # 旧名必须消失：本地数字一旦回来就会重新出现第二个真相源
    assert not hasattr(terms, "MAX_QUESTIONS_PER_CALL")


def test_check_request_rejects_more_than_max_questions():
    """超过 32 个问题在本地就报，不要等到服务端 400 才发现。"""
    from kb_core.decision.provider import (
        MAX_QUESTIONS_PER_REQUEST,
        MULTI_CHOICE,
        check_request,
    )

    def make_questions(n):
        return {
            f"q{i}": {"type": MULTI_CHOICE, "instructions": "从候选里选一个。",
                      "criteria": {"a": "甲", "b": "乙"}}
            for i in range(n)
        }

    check_request({}, make_questions(MAX_QUESTIONS_PER_REQUEST))  # 恰好 32 问：形状合法
    with pytest.raises(DecisionError, match="32 个问题"):
        check_request({}, make_questions(MAX_QUESTIONS_PER_REQUEST + 1))
