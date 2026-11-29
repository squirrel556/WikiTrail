# -*- coding: utf-8 -*-
"""navigator 的契约测试：FakeProvider 三剧本（起始确认 → 每跳决策 → 停步/降级）。

测试只验证导航状态机的程序行为：页是否被读、预算是否被尊重、停步原因
是否如实。不测模型智能（那是评测集的事），也不真调模型（FakeProvider）。
"""
import sqlite3

import pytest

from kb_core.decision.provider import MULTI_CHOICE, NOUL
from kb_retrieval.navigator import navigate
from kb_retrieval.retriever import PageRef

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


# ---------- 测试夹具 ----------

def make_db(tmp_path):
    """建一个最小 pages 表，字段与 kb_ingest.index_table 一致。"""
    db = tmp_path / "nav_test.db"
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE pages ("
        "canonical TEXT PRIMARY KEY, page_path TEXT, page_type TEXT,"
        "aliases TEXT, definition TEXT, links TEXT, sources TEXT)"
    )
    pages = [
        ("注意力机制", "概念/注意力机制.md", "concept", "[]",
         "对序列各位置加权聚合的机制", '["RAG"]', '[]'),
        ("RAG", "概念/RAG.md", "concept", "[]",
         "检索增强生成", '["注意力机制", "向量检索"]', '[{"rel_path": "notes/a.md", "start_line": 1, "end_line": 9}]'),
        ("向量检索", "概念/向量检索.md", "concept", "[]",
         "把文本变成向量后按距离找近邻", '[]', '[]'),
    ]
    conn.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?)", pages)
    conn.commit()
    conn.close()
    return str(db)


class FakeProvider:
    """按剧本回放决策答案。每次 decide 弹出剧本里的下一幕。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def decide(self, state, questions, edges):
        self.calls.append({"state": state, "questions": questions, "edges": edges})
        return self.script.pop(0)


def fake_retrieve(query):
    """固定返回两个候选，模拟粗筛。"""
    return [
        PageRef(canonical="注意力机制", page_path="概念/注意力机制.md",
                page_type="concept", score=0.9, via="index"),
        PageRef(canonical="RAG", page_path="概念/RAG.md",
                page_type="concept", score=0.7, via="vector"),
    ]


# ---------- 剧本一：第一跳证据就够 ----------

def test_enough_after_first_hop(tmp_path):
    provider = FakeProvider([
        # 起始页选择
        {"answers": {"start_pages": {"choices": ["p0"], "probabilities": {"p0": 0.9}}},
         "usage": {"input_tokens": 10, "output_tokens": 5}},
        # 第一跳：Q1 足够
        {"answers": {"q1": {"probability": 0.9}, "q2": {"probability": 0.5},
                     "q3": {"choices": [], "probabilities": {}}},
         "usage": {"input_tokens": 20, "output_tokens": 8}},
    ])
    state = navigate("注意力机制是什么", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    assert state.stop_reason == "证据足够"
    assert state.degraded is False
    assert "注意力机制" in state.visited
    assert len(provider.calls) == 2  # 起始确认 + 一跳
    assert state.usage["input_tokens"] == 30  # 累加


# ---------- 剧本二：跳一跳后收敛 ----------

def test_converge_after_second_hop(tmp_path):
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p0"]}},
         "usage": {"input_tokens": 10, "output_tokens": 5}},
        # 第一跳：不够，值得跳；q3 的候选 = 起始页出链（只有 RAG）→ p0
        {"answers": {"q1": {"probability": 0.2}, "q2": {"probability": 0.8},
                     "q3": {"choices": ["p0"], "probabilities": {"p0": 0.8}}},
         "usage": {"input_tokens": 20, "output_tokens": 8}},
        # 第二跳：够了
        {"answers": {"q1": {"probability": 0.9}, "q2": {"probability": 0.1}},
         "usage": {"input_tokens": 15, "output_tokens": 6}},
    ])
    state = navigate("RAG 的原理", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    assert state.stop_reason == "证据足够"
    assert "RAG" in state.visited
    assert state.hops[0].read_pages == ["RAG"]
    assert len(state.hops) == 2


# ---------- 剧本三：跳完仍不足 → 降级 ----------

def test_degrade_when_insufficient(tmp_path):
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p0"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.1}, "q2": {"probability": 0.8},
                     "q3": {"choices": ["p0"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.2}, "q2": {"probability": 0.7},
                     "q3": {"choices": ["p0"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.15}, "q2": {"probability": 0.6},
                     "q3": {"choices": []}}, "usage": {}},
    ])
    state = navigate("库里没有的问题", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path),
                     max_hops=3)
    assert state.degraded is True
    assert state.stop_reason == "多跳后证据仍不足"
    assert "向量检索" in state.visited  # 第三跳也读了


# ---------- 剧本四：起始选不出 → 直接降级 ----------

def test_no_start_page(tmp_path):
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": []}}, "usage": {}},
    ])
    state = navigate("随便问", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    assert state.stop_reason == "起始页无法确定"
    assert state.degraded is True
    assert state.hops == []


# ---------- 剧本五：已访问页绝不进下一跳候选池 ----------

def test_visited_never_reselected(tmp_path):
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p0"]}}, "usage": {}},
        # q3 候选池只含 RAG（注意力机制已访问，收集阶段就被过滤）
        {"answers": {"q1": {"probability": 0.3}, "q2": {"probability": 0.9},
                     "q3": {"choices": ["p0"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.95}, "q2": {"probability": 0.1}},
         "usage": {}},
    ])
    state = navigate("测试", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    assert set(state.visited) == {"注意力机制", "RAG"}
    # 第二跳的候选里没有已访问页：q3 只给了 RAG（p0），选它之后无新候选
    assert state.hops[0].read_pages == ["RAG"]


# ---------- 剧本六：decide 抛异常 → 降级退出 ----------

class ExplodingProvider(FakeProvider):
    def decide(self, state, questions, edges):
        raise RuntimeError("决策服务超时")


def test_provider_exception_degrades(tmp_path):
    # 起始页 decide 抛异常 → 走「起始页无法确定」降级（起始阶段就失败）。
    state = navigate("测试", provider=ExplodingProvider([]),
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    assert state.degraded is True
    assert state.stop_reason in ("决策异常：决策服务超时", "起始页无法确定")


# ---------- 证据红线：evidence 里不出现 definition 正文 ----------

def test_evidence_never_contains_definition(tmp_path):
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p0"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.99}, "q2": {"probability": 0.1}},
         "usage": {}},
    ])
    state = navigate("注意力机制是什么", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    for ev in state.evidence:
        assert "加权聚合" not in (ev.get("text") or "")
        assert ev.get("rel_path")
        assert "start_line" in ev and "end_line" in ev


def test_get_probability_reads_real_noul_wire_key():
    """回归：真实接口 noul 题的概率在 noul 字段（2026-11-26 实测），不是 probability。

    旧读法把它当 0，导致「证据足够概率 0.88」被误判成 0 而走降级。
    """
    from kb_retrieval.navigator import _get_probability

    assert _get_probability({"type": "noul", "noul": 0.8838}) == 0.8838
    assert _get_probability({"type": "noul", "noul": 0.0885}) == 0.0885
    # 兼容旧契约测试的 probability 形状
    assert _get_probability({"probability": 0.9}) == 0.9
    # 缺键/坏值按 0：调用方走降级，不误判“证据足够”
    assert _get_probability({}) == 0.0
    assert _get_probability({"noul": "bad"}) == 0.0
    assert _get_probability(None) == 0.0


# ---------- W5：读页摘要 = definition + 正文首段（pages.summary） ----------

def make_db_with_bodies(tmp_path):
    """带 pages.summary 列的库，字段与 kb_ingest.index_table 新 schema 一致。"""
    db = tmp_path / "nav_body_test.db"
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE pages ("
        "canonical TEXT PRIMARY KEY, page_path TEXT, page_type TEXT,"
        "aliases TEXT, definition TEXT, summary TEXT, links TEXT, sources TEXT)"
    )
    pages = [
        ("注意力机制", "概念/注意力机制.md", "concept", "[]",
         "对序列各位置加权聚合的机制", "", '["RAG"]', "[]"),
        ("RAG", "概念/RAG.md", "concept", "[]",
         "检索增强生成", "把检索和生成拼起来：先查资料再回答，能缓解幻觉、可溯源。",
         '["注意力机制", "向量检索"]',
         '[{"rel_path": "notes/a.md", "start_line": 1, "end_line": 9}]'),
        ("向量检索", "概念/向量检索.md", "concept", "[]",
         "把文本变成向量后按距离找近邻", "用 embedding 表示文本，按向量距离找最相近的段落。",
         "[]", "[]"),
    ]
    conn.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?,?)", pages)
    conn.commit()
    conn.close()
    return str(db)


def test_digest_includes_body_and_definition(tmp_path):
    """有正文综述时，state 里每页摘要是 definition + 正文首段，不是干巴巴的定义。"""
    provider = FakeProvider([
        # 选 p1 = RAG（fake_retrieve 的第二个候选，有综述的页）
        {"answers": {"start_pages": {"choices": ["p1"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.9}, "q2": {"probability": 0.1}},
         "usage": {}},
    ])
    state = navigate("RAG 是什么", provider=provider,
                     retriever=fake_retrieve, db_path=make_db_with_bodies(tmp_path))
    assert state.stop_reason == "证据足够"
    hop_state = provider.calls[1]["state"]
    read = {p["canonical"]: p["summary"] for p in hop_state["read_pages"]}
    assert "检索增强生成" in read["RAG"]          # definition 部分
    assert "先查资料再回答" in read["RAG"]        # 正文综述部分


def test_legacy_db_without_summary_column(tmp_path):
    """旧库（T6 时代建的无 summary 列）不炸：PRAGMA 探测缺列，退回 definition-only。"""
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p1"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.9}, "q2": {"probability": 0.1}},
         "usage": {}},
    ])
    state = navigate("RAG 是什么", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    assert state.stop_reason == "证据足够"
    hop_state = provider.calls[1]["state"]
    read = {p["canonical"]: p["summary"] for p in hop_state["read_pages"]}
    assert read["RAG"] == "检索增强生成"          # 与升级前行为完全一致


def test_digest_body_only_page(tmp_path):
    """definition 为空但综述在的页：摘要就是综述本身，不拼出前导空格。"""
    db_path = make_db_with_bodies(tmp_path)
    db = sqlite3.connect(db_path)
    db.execute("UPDATE pages SET definition = '' WHERE canonical = 'RAG'")
    db.commit()
    db.close()
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p1"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.9}, "q2": {"probability": 0.1}},
         "usage": {}},
    ])
    navigate("RAG 是什么", provider=provider,
             retriever=fake_retrieve, db_path=db_path)
    hop_state = provider.calls[1]["state"]
    read = {p["canonical"]: p["summary"] for p in hop_state["read_pages"]}
    assert read["RAG"] == "把检索和生成拼起来：先查资料再回答，能缓解幻觉、可溯源。"

# ---------- W16 修复 2：第 1 跳程序直读（不发 q3） ----------

def test_first_hop_reads_pool_head_without_q3(tmp_path):
    """第 1 跳只问 q1/q2，选页由程序按候选池相关度取头名。"""
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p0"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.9}, "q2": {"probability": 0.5}},
         "usage": {}},
    ])
    state = navigate("注意力机制是什么", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    assert "q3" not in provider.calls[1]["questions"]
    assert state.hops[0].read_pages == ["RAG"]
    assert state.hops[0].decision.get("_program")   # 供 trace 标注程序直读
    assert state.stop_reason == "证据足够"


def test_first_hop_reads_even_when_expand_prob_low(tmp_path):
    """A06 反例：q2=0.06 也不影响程序把起始页出链读进来。"""
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p0"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.2}, "q2": {"probability": 0.06}},
         "usage": {}},
    ])
    state = navigate("注意力机制是什么", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    assert state.visited.get("RAG")
    assert state.stop_reason == "无值得跳转页"
    assert state.degraded is True      # 判降级规则本票不动


def test_second_hop_uses_three_questions(tmp_path):
    """第 2 跳起恢复 q3，且修复 2 不增加决策调用次数。"""
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p0"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.2}, "q2": {"probability": 0.8}},
         "usage": {}},
        {"answers": {"q1": {"probability": 0.95}, "q2": {"probability": 0.1}},
         "usage": {}},
    ])
    state = navigate("RAG 的原理", provider=provider,
                     retriever=fake_retrieve, db_path=make_db(tmp_path))
    assert "q3" in provider.calls[2]["questions"]
    assert len(provider.calls) == 3


def test_t19_defaults_are_calibrated():
    """T19 标定结果写进默认参数：answer 0.35 / expand 0.3 / pph 1。

    36 题强制轨迹离线重放：answer 0.5→19/36、0.4→22/36、0.35→24/36（达标 ≥0.62）。
    expand 四档结果完全一致（q1 判断在前），pph 2→1 在 10 题 A/B 里 citation 无损、读页 −43%。
    默认值被改回去，收敛率会静默掉回 0.53 而没人报警，所以锁一条签名断言。
    """
    import inspect
    import kb_retrieval.navigator as NAV

    sig = inspect.signature(NAV.navigate)
    assert sig.parameters["answer_threshold"].default == 0.35
    assert sig.parameters["expand_threshold"].default == 0.3
    assert sig.parameters["pages_per_hop"].default == 1
