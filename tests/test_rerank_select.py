# -*- coding: utf-8 -*-
"""证据挑选第 6 步的接缝测试：重排模型选证据（kb_search.rerank + KBAnswer.ask 的接线）。

抓住什么：
  - 重排开启：候选 = 证据合格条目的前 RERANK_POOL 条，模型分前 EVIDENCE_TOP_N 条进证据池；
  - 「空页不作证据」在进候选池之前过滤——换模型不松红线；
  - 三种回退都走规则选择（类别词最多占 1 个证据位）：
      a) tuning 显式 rerank=False；b) engine 没有 rerank 属性；c) 模型打分抛异常；
  - 喂给模型的片段文本去过表格 HTML 标签；
  - 重排选出的证据照常进入 small-to-big 回补（第 6.5 步不因换选择器而跳过）。

抓不到：
  - 重排模型本身挑得准不准（37 条企业库用例评测负责，见 tools/eval_rag.py 与
    docs/notes/rag-wiki-decoupling.md §8）；
  - 真实 ONNX 模型的加载与推理（FakeReranker 顶替；模型行为由 §6.2/§8 的评测覆盖）。

运行：.venv/Scripts/python.exe -m pytest tests/test_rerank_select.py -q
"""

from pathlib import Path

import pytest

import kb_answer
from kb_config import RERANK_POOL
from kb_search.compose import EVIDENCE_TOP_N
from kb_search.rerank import Reranker, select_by_rerank

# W10 测试分账：本文件属于 RAG 线（kb_search 包/kb_answer/kb_agent）。
pytestmark = pytest.mark.rag_line

SENTENCE = "客户需求调研显示，智能客服系统的响应时长需要控制在三秒以内。"


def make_hit(rel_path, start_line=1, text=SENTENCE, is_evidence=True,
             match_type="全文精确", title=None, note_type="知识", term=None):
    hit = {
        "rel_path": rel_path,
        "abs_path": "/vault/" + rel_path,
        "title": title or rel_path.rsplit("/", 1)[-1],
        "note_type": note_type,
        "is_evidence": is_evidence,
        "heading_path": "",
        "seq": 0,
        "start_line": start_line,
        "end_line": start_line + 5,
        "text": text,
        "match_type": match_type,
    }
    if term is not None:
        hit["term"] = term
        hit["terms"] = [term]
    return hit


class StubVector:
    def __init__(self, hits=()):
        self.hits = list(hits)

    def search(self, query, limit=10):
        return list(self.hits)


class NullConn:
    def close(self):
        pass


class FakeReranker:
    """假重排模型：记录喂进来的 (query, docs)，按给定分数表打分（适配器边界）。"""

    def __init__(self, scores=None, error=None):
        self.available = True
        self.scores = list(scores or [])
        self.error = error
        self.calls = []

    def score(self, query, docs, batch_size=8):
        if self.error:
            raise self.error
        self.calls.append({"query": query, "docs": list(docs)})
        return self.scores[:len(docs)]


def make_engine(monkeypatch, direct=(), reranker="unset"):
    """不走 __init__（会真开 Qdrant 并加载模型），只替换召回层适配器。
    reranker="unset" 表示不给 engine 设 rerank 属性（等价于旧调用方/旧测试的形态）。"""
    monkeypatch.setattr(kb_answer, "direct_hits", lambda conn, parsed, **kw: list(direct))
    engine = kb_answer.KBAnswer.__new__(kb_answer.KBAnswer)
    engine.db_path = Path("unused.db")
    engine.vector = StubVector([])
    if reranker != "unset":
        engine.rerank = reranker
    return engine


# ============== 纯函数：select_by_rerank ==============

def test_model_top_n_in_score_order():
    hits = [make_hit(f"Raw/p{i}.md") for i in range(25)]
    scores = [0.1] * 25
    scores[7], scores[3], scores[19] = 3.0, 2.0, 1.0  # 模型偏爱融合分不靠前的条目
    fake = FakeReranker(scores)
    picked = select_by_rerank("智能客服", hits, fake, pool=20, top=3)
    assert [p["rel_path"] for p in picked] == ["Raw/p7.md", "Raw/p3.md", "Raw/p19.md"]
    assert [p["rerank_score"] for p in picked] == [3.0, 2.0, 1.0]


def test_pool_caps_at_20_and_drops_ineligible():
    hits = [make_hit(f"Raw/a{i}.md") for i in range(25)]
    hits.insert(5, make_hit("Raw/empty.md", text="空页面占位", is_evidence=False))
    fake = FakeReranker(list(range(len(hits))))  # 分数 = 序号，越靠后越"相关"
    picked = select_by_rerank("q", hits, fake, pool=20, top=4)
    # 喂给模型的只有前 20 条合格候选；空页没进池
    assert len(fake.calls[0]["docs"]) == 20
    assert "空页面占位" not in fake.calls[0]["docs"]
    # 候选池 = a0..a19（插入的空页被跳过），分数最高的是池内最后一条
    assert picked[0]["rel_path"] == "Raw/a19.md"
    assert len(picked) == 4


def test_no_candidates_or_no_reranker_returns_empty():
    assert select_by_rerank("q", [make_hit("Raw/e.md", is_evidence=False)], FakeReranker([1])) == []
    assert select_by_rerank("q", [], FakeReranker([1])) == []
    assert select_by_rerank("q", [make_hit("Raw/a.md")], None) == []


def test_same_article_takes_only_its_best_chunk():
    # 同一篇笔记的两个片段都进了候选：只有得分最高的那个占位，另一个让位给别的文章
    hits = [make_hit("Raw/a.md", 1, SENTENCE),            # 该篇第 1 段
            make_hit("Raw/a.md", 40, SENTENCE),           # 该篇第 40 行起的另一段
            make_hit("Raw/b.md")]
    fake = FakeReranker([1.0, 5.0, 0.5])                  # a#40 > a#1 > b
    picked = select_by_rerank("q", hits, fake, pool=3, top=2)
    assert [(p["rel_path"], p["start_line"]) for p in picked] == [("Raw/a.md", 40), ("Raw/b.md", 1)]


def test_table_html_is_stripped_before_feeding_model():
    hit = make_hit("Raw/t.md", text="<table><tr><td>告警</td><td>等级</td></tr></table>")
    fake = FakeReranker([1.0])
    select_by_rerank("告警", [hit], fake)
    doc = fake.calls[0]["docs"][0]
    assert "<table>" not in doc and "告警" in doc


def test_reranker_available_only_when_files_exist(tmp_path):
    assert Reranker(model_dir=tmp_path).available is False
    (tmp_path / "model_int8.onnx").write_bytes(b"")
    assert Reranker(model_dir=tmp_path).available is False
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    assert Reranker(model_dir=tmp_path).available is True


# ============== 编排接线：KBAnswer.ask 第 6 步 ==============

def test_ask_uses_reranker_to_pick_evidence(monkeypatch):
    direct = [make_hit(f"Raw/a{i}.md") for i in range(6)]
    fake = FakeReranker([0.1, 0.1, 2.0, 0.1, 0.1, 5.0])  # 模型把 a5、a2 排最前
    engine = make_engine(monkeypatch, direct=direct, reranker=fake)
    res = engine.ask("智能客服")
    ev = res["evidence"]
    assert [e["rel_path"] for e in ev][:2] == ["Raw/a5.md", "Raw/a2.md"]
    assert len(ev) == EVIDENCE_TOP_N == 5
    assert res["path"]["rerank_used"] is True
    assert fake.calls and fake.calls[0]["query"] == "智能客服"


def test_ask_rerank_disabled_by_tuning_keeps_rule_selection(monkeypatch):
    # 类别词霸池场景：五篇同词命中的标题页，规则选择只放 1 条进证据
    direct = [make_hit(f"Raw/g{i}.md", match_type="标题", term="文档",
                       title=f"某公司ERP系统项目技术架构设计文档{i}") for i in range(5)]
    fake = FakeReranker([9.0] * 5)
    engine = make_engine(monkeypatch, direct=direct, reranker=fake)
    res = engine.ask("开票分布在哪些文档里", tuning={"rerank": False})
    assert fake.calls == []  # 模型压根没被调用
    assert res["path"]["rerank_used"] is False
    assert len(res["evidence"]) == 1  # 「文档」这类类别词最多占 1 个证据位


def test_engine_without_rerank_attribute_uses_rules(monkeypatch):
    direct = [make_hit(f"Raw/a{i}.md") for i in range(3)]
    engine = make_engine(monkeypatch, direct=direct, reranker="unset")
    res = engine.ask("智能客服")
    assert res["path"]["rerank_used"] is False
    assert len(res["evidence"]) == 3


def test_reranker_failure_falls_back_to_rules(monkeypatch):
    direct = [make_hit(f"Raw/a{i}.md") for i in range(3)]
    fake = FakeReranker(error=RuntimeError("onnx boom"))
    engine = make_engine(monkeypatch, direct=direct, reranker=fake)
    res = engine.ask("智能客服")
    assert res["path"]["rerank_used"] is False
    assert len(res["evidence"]) == 3


def test_reranked_evidence_still_flows_into_expand(monkeypatch):
    # 用户点名保留 small-to-big：重排选出的 5 条必须照常进第 6.5 步回补
    seen = {}

    def fake_expand(conn, evidence, **kw):
        seen["evidence"] = list(evidence)
        return list(evidence)

    monkeypatch.setattr(kb_answer, "expand_evidence", fake_expand)
    direct = [make_hit(f"Raw/a{i}.md") for i in range(6)]
    fake = FakeReranker([0.1, 0.1, 2.0, 0.1, 0.1, 5.0])
    engine = make_engine(monkeypatch, direct=direct, reranker=fake)
    engine.ask("智能客服")
    assert [e["rel_path"] for e in seen["evidence"]] == [
        "Raw/a5.md", "Raw/a2.md", "Raw/a0.md", "Raw/a1.md", "Raw/a3.md"]


def test_pool_constant_is_20_per_user_decision():
    assert RERANK_POOL == 20
