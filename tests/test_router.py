# -*- coding: utf-8 -*-
# ============== 测试：两级路由（T9）==============
# 用假 provider + 临时注册表，不调真模型、不写真实注册表。
#
# 覆盖的契约（TICKETS T9 验收）：
#   - registry 为 [] 且禁止自动注册 → 明确报错，不静默失败
#   - 空表允许自动注册 → 建 default 库
#   - 只有 1 个库 → 跳过选库，不调模型（used_model=False）
#   - 造 2 个库 → 模型选中正确的库
#   - 非法库名（不在候选集）→ 重试仍失败 → 降级到 default 库，degraded=True
#   - 决策抛异常 → 降级
#   - 换 openai-compat provider → 选库结果一致（协议无关）
#   - 第二级路径默认 hybrid；非法路径报错

import json

import pytest

from kb_core.decision.provider import CHOICE
from kb_retrieval.router import (
    load_registry, route, select_library, select_path,
)

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _write_registry(tmp_path, records):
    p = tmp_path / "registry.json"
    p.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return p


class FakeProvider:
    """可注入答案/异常的假决策器。name 可改成 openai-compat 验证协议无关。"""
    def __init__(self, answers=None, raise_exc=None, name="systemone"):
        self.answers = answers or {}
        self.raise_exc = raise_exc
        self.name = name
        self.calls = []

    def decide(self, state, questions, edges=None):
        self.calls.append((state, questions, edges))
        if self.raise_exc:
            raise self.raise_exc("boom")
        return {"answers": self.answers,
                "usage": {"input_tokens": 10, "output_tokens": 5}, "layers": []}


def _choice_answer(library_id):
    return {"library": {"type": CHOICE, "choice": library_id, "confidence": 0.88}}


# ---------------- 空状态 ----------------

def test_empty_registry_raises_when_auto_register_off(tmp_path):
    p = _write_registry(tmp_path, [])
    with pytest.raises(ValueError, match="注册表为空"):
        load_registry(p, auto_register=False)


def test_empty_registry_auto_registers_default(tmp_path):
    p = _write_registry(tmp_path, [])
    recs = load_registry(p, auto_register=True)
    assert [r.id for r in recs] == ["default"]
    assert json.loads(p.read_text(encoding="utf-8"))[0]["id"] == "default"


def test_bad_entries_skipped(tmp_path):
    p = _write_registry(tmp_path, [{"id": "ok"}, {"name": "没id"}, "字符串"])
    assert [r.id for r in load_registry(p)] == ["ok"]


# ---------------- 第一级：选库 ----------------

def test_single_library_skips_model(tmp_path):
    p = _write_registry(tmp_path, [{"id": "default", "name": "默认库"}])
    provider = FakeProvider(raise_exc=AssertionError)  # 万一调了就炸
    r = route("招投标", registry_path=p, provider=provider)
    assert r.library == "default"
    assert r.used_model is False and not r.degraded
    assert not provider.calls


def test_two_libraries_model_selects_correct(tmp_path):
    p = _write_registry(tmp_path, [
        {"id": "ai_notes", "name": "AI 笔记", "description": "大模型、RAG 相关"},
        {"id": "bid_docs", "name": "招投标文档", "description": "招标文件与合同"},
    ])
    provider = FakeProvider(_choice_answer("bid_docs"))
    r = route("招投标有哪些要求", registry_path=p, provider=provider)
    assert r.library == "bid_docs"
    assert r.used_model is True and not r.degraded
    assert provider.calls[0][0]["situation"] == "招投标有哪些要求"
    assert set(provider.calls[0][1]["library"]["criteria"]) == {"ai_notes", "bid_docs"}


def test_illegal_library_name_retries_then_degrades(tmp_path):
    p = _write_registry(tmp_path, [
        {"id": "ai_notes", "name": "AI 笔记"},
        {"id": "bid_docs", "name": "招投标文档"},
    ])
    provider = FakeProvider(_choice_answer("不存在的库"))
    r = route("招投标", registry_path=p, provider=provider, )
    assert r.library == "ai_notes"          # 降级到第一个库
    assert r.degraded is True and r.used_model is True
    assert len(provider.calls) == 3         # 重试 3 次


def test_provider_exception_degrades(tmp_path):
    p = _write_registry(tmp_path, [{"id": "a"}, {"id": "b"}])
    provider = FakeProvider(raise_exc=RuntimeError)
    r = route("问题", registry_path=p, provider=provider)
    assert r.library == "a" and r.degraded is True
    assert len(provider.calls) == 1         # 异常不重试，直接降级


def test_openai_compat_provider_same_result(tmp_path):
    """换 provider 实现不改调用方，选库结果一致（T9 验收最后一条）。"""
    p = _write_registry(tmp_path, [{"id": "a"}, {"id": "b"}])
    sysone = FakeProvider(_choice_answer("b"), name="systemone")
    compat = FakeProvider(_choice_answer("b"), name="openai-compat")
    r1 = route("问题", registry_path=p, provider=sysone)
    r2 = route("问题", registry_path=p, provider=compat)
    assert r1.library == r2.library == "b"
    assert r1.used_model == r2.used_model is True


def test_select_library_empty_records_raises():
    with pytest.raises(ValueError, match="为空"):
        select_library("问题", [])


# ---------------- 第二级：选路径 ----------------

def test_default_path_is_hybrid():
    r = select_path("问题", "default")
    assert r.path == "hybrid"


def test_explicit_path():
    assert select_path("问题", "default", "rag").path == "rag"
    assert select_path("问题", "default", "wiki").path == "wiki"


def test_illegal_path_raises():
    with pytest.raises(ValueError, match="未知检索路径"):
        select_path("问题", "default", "wrong")


def test_route_default_hybrid_zero_cost(tmp_path):
    p = _write_registry(tmp_path, [{"id": "default"}])
    r = route("问题", registry_path=p, provider=FakeProvider(raise_exc=AssertionError))
    assert r.path == "hybrid"
    assert r.used_model is False and not r.degraded
