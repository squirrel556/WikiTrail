# -*- coding: utf-8 -*-
# ============== 测试：T28 navigator 接线（默认粗筛 + nav_adapter 形状契约 + kb_web 引擎分支）==============
# 全部离线：FakeProvider 脚本化决策、假检索器/假 LLM 注入，不碰真实索引库与真实模型。

import json
import sqlite3

from kb_retrieval import nav_adapter
from kb_retrieval.nav_adapter import (
    RESULT_KEYS,
    materialize_evidence,
    run_navigator,
    to_response,
    with_rag_fallback,
)
from kb_retrieval.navigator import NavState, navigate
from kb_wiki_search import WikiSearch, page_candidates
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


# ---------- 公共装置 ----------

def make_wiki_db(tmp_path):
    """最小 Wiki 索引库：pages 表 + 3 个页面（sources 用反斜杠路径，贴近真实数据）。"""
    db_path = tmp_path / "index.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE pages (
            canonical TEXT PRIMARY KEY,
            page_path TEXT,
            page_type TEXT,
            degree INTEGER DEFAULT 0,
            definition TEXT,
            aliases TEXT,
            links TEXT,
            sources TEXT
        );
        """
    )
    rows = [
        ("智能体", "概念/智能体.md", "concept", 3,
         "能自主规划并执行任务的 AI 系统。", "[]", '["工具调用"]',
         json.dumps(["notes\\agent-a.md", "notes\\agent-b.md"])),
        ("RAG", "概念/RAG.md", "concept", 2,
         "检索增强生成。", "[]", '["智能体"]',
         json.dumps(["notes/rag-a.md"])),
        ("工具调用", "实体/工具调用.md", "entity", 1,
         "智能体可调用的能力模块。", "[]", "[]", "[]"),
    ]
    conn.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?,?)", rows)
    # W13：真实索引库都带 alias_index（canonical 本身也在里面），fixture 补齐贴近真实
    conn.execute("CREATE TABLE alias_index (norm TEXT, canonical TEXT, PRIMARY KEY (norm, canonical))")
    conn.executemany(
        "INSERT OR IGNORE INTO alias_index VALUES (?,?)",
        [("智能体", "智能体"), ("rag", "RAG"), ("工具调用", "工具调用")],
    )
    conn.commit()
    conn.close()
    return db_path


class FakeProvider:
    """脚本化决策 provider：按调用序弹出一批预置响应（导航层只依赖 decide 协议）。"""

    name = "fake"

    def __init__(self, script=None):
        self.script = list(script or [])
        self.calls = []

    def decide(self, state, questions, edges=None):
        self.calls.append({"state": state, "questions": questions, "edges": edges})
        if self.script:
            return self.script.pop(0)
        return {"answers": {}, "usage": {}}


def scripted_state(db_path):
    """跑一次 1 跳收敛导航：起始选「智能体」，第 1 轮判定证据足够（q1 概率 0.9）。"""

    def fake_retrieve(query, limit=10):
        return [
            {"canonical": "智能体", "page_path": "概念/智能体.md", "page_type": "concept",
             "definition": "能自主规划并执行任务的 AI 系统。", "via": "直接命中"},
            {"canonical": "RAG", "page_path": "概念/RAG.md", "page_type": "concept",
             "definition": "检索增强生成。", "via": "笔记反向"},
        ]

    provider = FakeProvider(script=[
        {"answers": {"start_pages": {"choices": ["智能体"]}}, "usage": {"input_tokens": 10}},
        {"answers": {"q1": {"probability": 0.9}, "q2": {"probability": 0.2},
                     "q3": {"choices": []}}, "usage": {"input_tokens": 20}},
    ])
    state = navigate("智能体是什么", provider=provider, retriever=fake_retrieve,
                     db_path=db_path, max_hops=2, max_pages=6, pages_per_hop=2)
    return state, provider


# ---------- kb_wiki_search.page_candidates（默认粗筛） ----------

def test_page_candidates_direct_and_reverse(tmp_path, monkeypatch):
    db_path = make_wiki_db(tmp_path)
    monkeypatch.setattr(WikiSearch, "retrieve", lambda self, query, limit=8: [
        {"rel_path": "notes\\agent-a.md", "is_evidence": True, "score": 0.9, "title": "note-a"},
        {"rel_path": "_wiki/概念/RAG.md", "is_evidence": True, "score": 0.8, "title": "RAG"},
        {"rel_path": "_wiki/知识页/rag-a·01.md", "is_evidence": True, "score": 0.7,
         "title": "rag知识页"},
    ])
    out = page_candidates("智能体", db_path=db_path)
    # W13 三路：路 A 别名表直搜「智能体」正名页（头名），同一页又被路 C 笔记反查
    # 命中 -> via 串接（notes\agent-a.md 的反斜杠归一后是「智能体」的 sources）
    assert out[0]["canonical"] == "智能体"
    assert out[0]["via"] == "alias-index+笔记反向"
    assert out[0]["page_type"] == "concept"
    # 路 A 定义包含：「工具调用」页的定义提到「智能体」，按描述召回
    assert out[1]["canonical"] == "工具调用"
    assert out[1]["via"] == "page-name"
    # 路 C 直接命中：_wiki/概念/RAG.md 的文件名就是页面正名；
    # 知识页分卷剥掉 ·01 后缀回到笔记 rag-a.md -> RAG，已去重不重复出现
    assert out[2]["canonical"] == "RAG"
    # rag-a·01.md 剥后缀反查同样回到 RAG 页：同页第二来路串接（W13 via 记录全部来路）
    assert out[2]["via"] == "直接命中+笔记反向"
    assert [c["canonical"] for c in out] == ["智能体", "工具调用", "RAG"]


def test_navigate_default_retriever_uses_page_candidates(tmp_path, monkeypatch):
    """retriever=None 时导航默认粗筛走 kb_wiki_search.page_candidates（T28 第 2 点）。"""
    import kb_wiki_search

    db_path = make_wiki_db(tmp_path)

    def fake_page_candidates(query, db_path=None, limit=10):
        return [
            {"canonical": "智能体", "page_path": "概念/智能体.md", "page_type": "concept",
             "definition": "能自主规划并执行任务的 AI 系统。", "via": "直接命中"},
        ]

    monkeypatch.setattr(kb_wiki_search, "page_candidates", fake_page_candidates)
    provider = FakeProvider(script=[
        {"answers": {"start_pages": {"choices": ["智能体"]}}, "usage": {}},
        {"answers": {"q1": {"probability": 0.9}, "q2": {"probability": 0.2},
                     "q3": {"choices": []}}, "usage": {}},
    ])
    state = navigate("智能体是什么", provider=provider, db_path=db_path, max_hops=2)
    assert [c["canonical"] for c in state.start_candidates] == ["智能体"]
    assert state.start_candidates[0]["via"] == "直接命中"  # 粗筛提供的 via 不再被覆盖
    assert "智能体" in provider.calls[0]["questions"]["start_pages"]["criteria"]["p0"]
    assert "智能体" in state.visited
    assert state.stop_reason == "证据足够"


# ---------- 证据材料化（红线：definition 绝不作证据） ----------

def _make_vault(tmp_path):
    vault = tmp_path / "vault"
    (vault / "notes").mkdir(parents=True)
    (vault / "_wiki/概念").mkdir(parents=True)
    (vault / "_wiki/实体").mkdir(parents=True)
    (vault / "notes/agent-a.md").write_text(
        "智能体可以自主规划任务并调用工具。\n第二行内容。", encoding="utf-8")
    (vault / "notes/agent-b.md").write_text("工具调用示例。", encoding="utf-8")
    # 枢纽页文件存在且带 definition——红线：绝不作为证据
    (vault / "_wiki/概念/智能体.md").write_text(
        "---\ntitle: 智能体\n---\n能自主规划并执行任务的 AI 系统。\n\n相关：[[RAG]]",
        encoding="utf-8")
    return vault


def test_materialize_evidence_red_line(tmp_path):
    """证据只取 sources 指向的原始笔记正文；反斜杠路径归一；编号从 1 连续。"""
    db_path = make_wiki_db(tmp_path)
    vault = _make_vault(tmp_path)
    state, _ = scripted_state(db_path)
    evidence = materialize_evidence(state, db_path=db_path, vault_root=vault)
    assert len(evidence) == 1
    item = evidence[0]
    assert item["n"] == 1
    assert item["rel_path"] == "notes/agent-a.md"  # 反斜杠来源已归一成正斜杠
    assert item["source"] == "raw_note"
    assert "自主规划" in item["text"]
    assert "能自主规划并执行任务的 AI 系统" not in item["text"]  # definition 绝不作证据
    assert item["start_line"] == 1 and item["end_line"] == 2


def test_materialize_evidence_wiki_page_fallback(tmp_path):
    """无 sources 的页面兜底读 _wiki 页文件正文，剥 frontmatter，如实标注 wiki_page。"""
    db_path = make_wiki_db(tmp_path)
    vault = tmp_path / "vault"
    (vault / "_wiki/实体").mkdir(parents=True)
    (vault / "_wiki/实体/工具调用.md").write_text(
        "---\ntitle: 工具调用\n---\n工具是智能体可调用的能力模块。", encoding="utf-8")
    state = NavState(
        query="工具调用是什么",
        start_pages=[],
        visited={},
        evidence=[{"canonical": "工具调用", "via": "起始页", "hop": 0}],
        hops=[],
        stop_reason="证据足够",
        degraded=False,
        usage={},
    )
    evidence = materialize_evidence(state, db_path=db_path, vault_root=vault)
    assert len(evidence) == 1
    item = evidence[0]
    assert item["rel_path"] == "_wiki/实体/工具调用.md"
    assert item["source"] == "wiki_page"
    assert "工具是智能体可调用的能力模块" in item["text"]
    assert "title: 工具调用" not in item["text"]  # frontmatter 已剥


# ---------- to_response（旧引擎 12 键形状契约） ----------

def test_to_response_shape(tmp_path):
    """NavState -> 旧引擎 /api/wiki 响应：12 键、轮次形状、决策摘要键、候选快照。"""
    db_path = make_wiki_db(tmp_path)
    state, _ = scripted_state(db_path)
    assert not state.degraded
    assert state.stop_reason == "证据足够"
    resp = to_response(state, answer={"text": "答案"}, evidence=[{"n": 1}],
                       db_path=db_path, model_name="fake-model")
    assert set(resp.keys()) == set(RESULT_KEYS)
    assert resp["mode"] == "wiki"
    assert resp["completeness"] == "完整"
    assert resp["stop_reason"] == "证据足够"
    # 轮次：起始 select -> 第 1 跳 select（空读）-> 最终 answer 动作
    assert [r["action"] for r in resp["rounds"]] == ["select", "select", "answer"]
    assert resp["rounds"][0]["query"] == "智能体是什么"
    assert resp["rounds"][0]["candidate_count"] == 2
    assert resp["rounds"][0]["selected"][0]["title"] == "智能体"
    assert resp["rounds"][0]["selected"][0]["note_type"] == "概念"
    assert resp["rounds"][0]["selected"][0]["is_evidence"] is False
    # 每跳决策摘要键对齐 legacy kb_wiki._decision_brief
    brief = resp["rounds"][1]["decision"]
    assert set(brief) == {"enough_prob", "expand_prob", "selected",
                          "confidence", "latency_ms", "usage"}
    assert brief["enough_prob"] == 0.9
    # 候选快照：起始候选完整清单（canonical 序列）
    assert resp["candidate_snapshot"][0] == {"round": 0, "batch": 0,
                                             "paths": ["智能体", "RAG"]}
    # 决策调用日志：起始 1 次 + 每跳 1 次
    assert resp["decision_api"]["calls"] == 2
    assert resp["decision_api"]["model"] == "fake-model"
    assert resp["decision_api"]["status"] == "ok"
    stages = [t["stage"] for t in resp["trace"]]
    assert stages[0] == "入口"
    assert "起始页粗筛" in stages and "起始页选择" in stages and "停止原因" in stages
    assert set(resp["directory"]) == {"status", "recall_source", "fallback_reason"}
    assert resp["directory"]["status"] == "ok"


def test_with_rag_fallback(tmp_path):
    """降级路由：RAG 信封装进响应，加注记、directory 记回退、trace 追加降级段。"""
    db_path = make_wiki_db(tmp_path)
    state, _ = scripted_state(db_path)
    resp = to_response(state, answer=None, evidence=[], db_path=db_path)
    rag_result = {
        "answer": {"text": "回答文本", "citations": [{"n": 1, "rel_path": "notes/agent-a.md"}]},
        "evidence": [{"n": 1, "rel_path": "notes/agent-a.md", "text": "原始笔记正文"}],
        "path": {"fused": 5},
    }
    out = with_rag_fallback("智能体是什么", resp, rag_result)
    assert out["answer"]["text"].startswith("没有专门页面，以下来自原文检索。\n\n回答文本")
    assert out["mode"] == "wiki"  # 入口是 wiki，检索降级到原文
    assert out["directory"]["status"] == "回退"
    assert "RAG 原文检索" in out["directory"]["fallback_reason"]
    assert out["evidence"] == rag_result["evidence"]
    assert out["trace"][-1]["stage"] == "降级路由"
    assert out["stop_reason"] == state.stop_reason  # 停步原因保持导航层原话


def test_run_navigator_end_to_end(tmp_path, monkeypatch):
    """一条龙：脚本导航 + 真实材料化 + 假 LLM 作答，产出 12 键完整响应。"""
    db_path = make_wiki_db(tmp_path)
    vault = _make_vault(tmp_path)
    state, provider = scripted_state(db_path)
    monkeypatch.setattr(nav_adapter, "navigate", lambda *a, **k: state)

    def fake_llm(messages, cfg):
        return {"action": "answer", "answer": "智能体是能自主规划并执行任务的系统。[1]",
                "insufficient": False, "used_evidence": [1]}

    got_state, resp = run_navigator("智能体是什么", provider=provider, db_path=db_path,
                                    vault_root=vault, llm=fake_llm, cfg={})
    assert got_state is state
    assert set(resp.keys()) == set(RESULT_KEYS)
    assert resp["evidence"][0]["rel_path"] == "notes/agent-a.md"
    assert "[1]" in resp["answer"]["text"]
    assert resp["answer"]["insufficient"] is False
    assert resp["completeness"] == "完整"


def test_run_navigator_answers_when_degraded_but_has_evidence(tmp_path, monkeypatch):
    """W16 修复 2b：判了降级但已读到页时仍作答，不再整题丢证据。

    实测 A06/A07/A11/C01/C02/C04 都是起始页选对、页也读了，却因 q1 低于作答阈值
    被判降级，随后 evidence 被清空、作答被跳过——白读一遍还答不出。
    """
    db_path = make_wiki_db(tmp_path)
    vault = _make_vault(tmp_path)
    state, provider = scripted_state(db_path)
    state.degraded = True          # 模拟「多跳后证据仍不足」
    monkeypatch.setattr(nav_adapter, "navigate", lambda *a, **k: state)

    def fake_llm(messages, cfg):
        return {"action": "answer", "answer": "智能体是能自主规划并执行任务的系统。[1]",
                "insufficient": False, "used_evidence": [1]}

    _, resp = run_navigator("智能体是什么", provider=provider, db_path=db_path,
                            vault_root=vault, llm=fake_llm, cfg={})
    assert resp["answer"] is not None                 # 仍然作答
    assert resp["evidence"]                           # 证据不再被清空
    assert resp["trace"][-1]["stage"] == "降级但有证据"
    assert resp["directory"]["fallback_reason"] == "导航未收敛但已有证据，按已读页作答"


def test_run_navigator_degraded_without_evidence_still_empty(tmp_path, monkeypatch):
    """降级且一条证据都没有时行为不变：answer=None、走 RAG 回退。"""
    db_path = make_wiki_db(tmp_path)
    state, provider = scripted_state(db_path)
    state.degraded = True
    state.evidence = []
    state.visited = {}
    monkeypatch.setattr(nav_adapter, "navigate", lambda *a, **k: state)

    def boom(messages, cfg):          # 不该被调用
        raise AssertionError("没有证据时不得调用作答模型")

    _, resp = run_navigator("智能体是什么", provider=provider, db_path=db_path,
                            llm=boom, cfg={})
    assert resp["answer"] is None
    assert resp["evidence"] == []


def test_run_navigator_degrades_when_model_says_evidence_irrelevant(tmp_path, monkeypatch):
    """降级 + 已读页，但 q1 低于挡位（模型认为证据无关）→ 照旧拒答。

    36 题实测：库外题 q1 一致落在 0.02 以下（D01 0.0189 / D02 0.0173 / D08 0.0089），
    这条挡位就是给它们留的——不加它，库外题会被硬答（correct_refusal 1.0→0.625）。
    """
    db_path = make_wiki_db(tmp_path)
    vault = _make_vault(tmp_path)
    state, provider = scripted_state(db_path)
    state.degraded = True
    state.hops[-1].decision["q1"] = {"probability": 0.01}
    monkeypatch.setattr(nav_adapter, "navigate", lambda *a, **k: state)

    def boom(messages, cfg):
        raise AssertionError("q1 低于挡位时不该作答")

    _, resp = run_navigator("智能体是什么", provider=provider, db_path=db_path,
                            vault_root=vault, llm=boom, cfg={})
    assert resp["answer"] is None
    assert resp["evidence"] == []


# ---------- kb_web 引擎分支（flask test client，全部打桩） ----------

class _StubNavState:
    def __init__(self, degraded=False):
        self.degraded = degraded


def _patch_web(monkeypatch, run_navigator_fn, engine_obj, wiki_db=None):
    import kb_web
    if wiki_db is None:
        # W7：缺省 engine 走拓扑自动路由；给个「有出链」的库，默认引擎仍是 navigator。
        import pathlib
        import tempfile

        d = pathlib.Path(tempfile.mkdtemp())
        wiki_db = d / "wiki.db"
        conn = sqlite3.connect(wiki_db)
        conn.execute("CREATE TABLE pages (canonical TEXT PRIMARY KEY, links TEXT)")
        conn.execute("INSERT INTO pages VALUES ('甲', ?)", (json.dumps(["乙"]),))
        conn.commit()
        conn.close()
    monkeypatch.setattr(kb_web, "WIKI_INDEX_DB", wiki_db)
    monkeypatch.setattr(kb_web, "get_engine", lambda kb_id="primary": engine_obj)
    monkeypatch.setattr(kb_web, "build_provider", lambda: "fake-provider")
    monkeypatch.setattr(kb_web, "dt_config", lambda: {"model": "fake-model"})
    monkeypatch.setattr(kb_web.nav_adapter, "run_navigator", run_navigator_fn)
    return kb_web.app.test_client()


def test_web_wiki_default_engine_is_navigator(tmp_path, monkeypatch):
    """不传 engine 默认走 navigator（T28 第 1 点），非降级不触发 RAG 兜底。"""

    class _NoRagEngine:
        def ask(self, query):
            raise AssertionError("非降级不应触发 RAG 兜底")

    captured = {}

    def fake_run_navigator(query, *, provider, db_path, model_name=None, **kwargs):
        captured["query"] = query
        captured["provider"] = provider
        return _StubNavState(degraded=False), {"query": query, "mode": "wiki",
                                               "answer": {"text": "ok"}}

    client = _patch_web(monkeypatch, fake_run_navigator, _NoRagEngine())
    resp = client.post("/api/wiki", json={"query": "智能体是什么"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["mode"] == "wiki" and data["answer"]["text"] == "ok"
    assert captured["query"] == "智能体是什么"
    assert captured["provider"] == "fake-provider"


def test_web_wiki_legacy_engine_unchanged(tmp_path, monkeypatch):
    """engine=legacy 走旧 KBWikiAgent，行为与接线前完全一致（对照/回退分支）。"""
    import kb_web
    captured = {}

    class _FakeAgent:
        def __init__(self, engine):
            captured["engine_arg"] = engine

        def run(self, **kwargs):
            captured["run_kwargs"] = kwargs
            return {"legacy": True, "query": kwargs.get("query")}

    monkeypatch.setattr(kb_web, "get_engine", lambda kb_id="primary": object())
    monkeypatch.setattr(kb_web, "KBWikiAgent", _FakeAgent)
    client = kb_web.app.test_client()
    resp = client.post("/api/wiki", json={"query": "智能体", "engine": "legacy",
                                           "max_rounds": 2, "max_pages": 5})
    assert resp.status_code == 200
    assert resp.get_json() == {"legacy": True, "query": "智能体"}
    assert captured["run_kwargs"]["max_rounds"] == 2
    assert captured["run_kwargs"]["max_pages"] == 5


def test_web_wiki_unknown_engine_rejected(tmp_path, monkeypatch):
    import kb_web
    monkeypatch.setattr(kb_web, "get_engine", lambda kb_id="primary": object())
    client = kb_web.app.test_client()
    resp = client.post("/api/wiki", json={"query": "x", "engine": "bogus"})
    assert resp.status_code == 400
    assert "navigator" in resp.get_json()["error"]


def test_web_wiki_navigator_degraded_routes_to_rag(tmp_path, monkeypatch):
    """导航降级（T28 第 4 点）：路由到 RAG 线入口补答，回答前注明没有专门页面。"""

    class _FakeRagEngine:
        def ask(self, query):
            return {"answer": {"text": "RAG 回答", "citations": []},
                    "evidence": [{"n": 1, "rel_path": "notes/a.md"}],
                    "path": {"fused": 2}}

    def fake_run_navigator(query, *, provider, db_path, model_name=None, **kwargs):
        return _StubNavState(degraded=True), {
            "query": query, "mode": "wiki", "stop_reason": "多跳后证据仍不足",
            "directory": {"status": "ok", "recall_source": "x", "fallback_reason": None},
            "trace": [],
        }

    client = _patch_web(monkeypatch, fake_run_navigator, _FakeRagEngine())
    resp = client.post("/api/wiki", json={"query": "任意问题"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["answer"]["text"].startswith("没有专门页面，以下来自原文检索")
    assert data["directory"]["status"] == "回退"
    assert data["trace"][-1]["stage"] == "降级路由"


def test_web_wiki_stream_navigator(tmp_path, monkeypatch):
    """流式接口 navigator 模式：粗粒度进度 + 最终 result（NDJSON）。"""

    class _NoRagEngine:
        def ask(self, query):
            raise AssertionError("非降级不应触发 RAG 兜底")

    def fake_run_navigator(query, *, provider, db_path, model_name=None, **kwargs):
        return _StubNavState(degraded=False), {"query": query, "mode": "wiki",
                                               "stop_reason": "证据足够",
                                               "answer": {"text": "ok"}}

    client = _patch_web(monkeypatch, fake_run_navigator, _NoRagEngine())
    resp = client.post("/api/wiki/stream", json={"query": "智能体是什么"})
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.get_data(as_text=True).splitlines() if line]
    assert events[0]["type"] == "progress" and events[0]["stage"] == "起始页粗筛"
    assert events[-1]["type"] == "result"
    assert events[-1]["data"]["mode"] == "wiki"


# ---------- W7：拓扑自动路由（auto_wiki_engine）+ cards 引擎分支 ----------

def _topo_db(tmp_path, out_links):
    db = tmp_path / ("topo" + str(out_links) + ".db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE topology (key TEXT PRIMARY KEY, value REAL NOT NULL)")
    conn.execute("INSERT INTO topology VALUES ('pages_total', 3)")
    conn.execute("INSERT INTO topology VALUES ('pages_with_bodies_ratio', 0.5)")
    conn.execute("INSERT INTO topology VALUES ('out_links_total', ?)", (float(out_links),))
    conn.commit()
    conn.close()
    return db


def test_auto_wiki_engine_reads_topology(tmp_path, monkeypatch):
    """W7：有 topology 表按表路由——出链>0 → navigator，出链=0 → cards。"""
    import kb_web
    monkeypatch.setattr(kb_web, "WIKI_INDEX_DB", _topo_db(tmp_path, 5))
    assert kb_web.auto_wiki_engine() == "navigator"
    monkeypatch.setattr(kb_web, "WIKI_INDEX_DB", _topo_db(tmp_path, 0))
    assert kb_web.auto_wiki_engine() == "cards"


def test_auto_wiki_engine_legacy_db_uses_pages_links(tmp_path, monkeypatch):
    """W7 之前的旧库没有 topology 表：按 pages.links 现算出链（零行为回归）。"""
    import kb_web
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE pages (canonical TEXT PRIMARY KEY, links TEXT)")
    conn.execute("INSERT INTO pages VALUES ('甲', ?)", (json.dumps(["乙"]),))
    conn.execute("INSERT INTO pages VALUES ('乙', '[]')")
    conn.commit()
    conn.close()
    monkeypatch.setattr(kb_web, "WIKI_INDEX_DB", db)
    assert kb_web.auto_wiki_engine() == "navigator"
    conn = sqlite3.connect(db)
    conn.execute("UPDATE pages SET links = '[]'")
    conn.commit()
    conn.close()
    assert kb_web.auto_wiki_engine() == "cards"


def test_auto_wiki_engine_no_pages_table_is_cards(tmp_path, monkeypatch):
    """从没建过 Wiki 线的库（企业库只有 files/links/chunks，没有 pages）→ cards。"""
    import kb_web
    db = tmp_path / "enterprise.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, rel_path TEXT)")
    conn.commit()
    conn.close()
    monkeypatch.setattr(kb_web, "WIKI_INDEX_DB", db)
    assert kb_web.auto_wiki_engine() == "cards"


def _patch_cards_web(monkeypatch, engine_obj, run_cards_fn, wiki_db):
    import kb_web
    monkeypatch.setattr(kb_web, "WIKI_INDEX_DB", wiki_db)
    monkeypatch.setattr(kb_web, "get_engine", lambda kb_id="primary": engine_obj)
    monkeypatch.setattr(kb_web, "build_provider", lambda: "fake-provider")
    monkeypatch.setattr(kb_web, "dt_config", lambda: {"model": "fake-model"})
    monkeypatch.setattr(kb_web.cards_adapter, "run_cards", run_cards_fn)
    return kb_web.app.test_client()


def test_web_wiki_cards_engine_explicit(tmp_path, monkeypatch):
    """engine=cards：走 cards_adapter.run_cards，卡片层读所选库的 RAG 索引。"""
    captured = {}

    class _Engine:
        db_path = str(tmp_path / "rag.db")

        def ask(self, query):
            raise AssertionError("已作答不应触发 RAG 兜底")

    def fake_run_cards(query, *, provider, db_path, model_name=None, **kwargs):
        captured.update(query=query, provider=provider, db_path=db_path,
                        model=model_name)
        return None, {"query": query, "mode": "cards", "answer": {"text": "卡片答案"}}

    db = _topo_db(tmp_path, 0)
    client = _patch_cards_web(monkeypatch, _Engine(), fake_run_cards, db)
    resp = client.post("/api/wiki", json={"query": "微服务是什么", "engine": "cards"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["mode"] == "cards" and data["answer"]["text"] == "卡片答案"
    assert captured["query"] == "微服务是什么"
    assert captured["db_path"] == _Engine.db_path
    assert captured["provider"] == "fake-provider"
    assert captured["model"] == "fake-model"


def test_web_wiki_cards_routes_to_rag_when_unanswered(tmp_path, monkeypatch):
    """cards 没作答（answer=None：降级或无证据）→ 路由 RAG 线补答，注明没有专门页面。"""

    class _FakeRagEngine:
        db_path = str(tmp_path / "rag.db")

        def ask(self, query):
            return {"answer": {"text": "RAG 回答", "citations": []},
                    "evidence": [{"n": 1, "rel_path": "notes/a.md"}],
                    "path": {"fused": 2}}

    def fake_run_cards(query, *, provider, db_path, model_name=None, **kwargs):
        return None, {"query": query, "mode": "cards", "stop_reason": "决策模型不可用",
                      "directory": {"status": "ok", "recall_source": "卡片选择",
                                    "fallback_reason": None},
                      "trace": []}

    db = _topo_db(tmp_path, 0)
    client = _patch_cards_web(monkeypatch, _FakeRagEngine(), fake_run_cards, db)
    resp = client.post("/api/wiki", json={"query": "任意问题", "engine": "cards"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["answer"]["text"].startswith("没有专门页面，以下来自原文检索")
    assert data["directory"]["status"] == "回退"
    assert data["trace"][-1]["stage"] == "降级路由"


def test_web_wiki_default_routes_to_cards_without_topology(tmp_path, monkeypatch):
    """缺省 engine + 无拓扑库（出链=0）→ 自动选 cards（W7 路由规则）。"""
    captured = {}

    class _Engine:
        db_path = str(tmp_path / "rag.db")

        def ask(self, query):
            raise AssertionError("已作答不应触发 RAG 兜底")

    def fake_run_cards(query, *, provider, db_path, model_name=None, **kwargs):
        captured["db_path"] = db_path
        return None, {"query": query, "mode": "cards", "answer": {"text": "auto cards"}}

    db = _topo_db(tmp_path, 0)
    client = _patch_cards_web(monkeypatch, _Engine(), fake_run_cards, db)
    resp = client.post("/api/wiki", json={"query": "微服务"})
    assert resp.status_code == 200
    assert resp.get_json()["mode"] == "cards"
    assert captured["db_path"] == _Engine.db_path


def test_web_wiki_stream_cards(tmp_path, monkeypatch):
    """流式接口 cards 模式：三段进度 + 最终 result（NDJSON）。"""

    class _Engine:
        db_path = str(tmp_path / "rag.db")

        def ask(self, query):
            raise AssertionError("已作答不应触发 RAG 兜底")

    def fake_run_cards(query, *, provider, db_path, model_name=None, **kwargs):
        return None, {"query": query, "mode": "cards", "stop_reason": "卡片取证完成",
                      "answer": {"text": "ok"}}

    db = _topo_db(tmp_path, 0)
    client = _patch_cards_web(monkeypatch, _Engine(), fake_run_cards, db)
    resp = client.post("/api/wiki/stream", json={"query": "微服务是什么", "engine": "cards"})
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.get_data(as_text=True).splitlines() if line]
    assert events[0]["type"] == "progress" and events[0]["stage"] == "卡片选择"
    assert events[-1]["type"] == "result"
    assert events[-1]["data"]["mode"] == "cards"


def test_t19_degraded_answer_floor_refuses_low_confidence():
    """T19 把降级作答挡位从 0.05 抬到 0.12：库外题 D06(0.078)/D08(0.103) 回到拒答。

    0.05 时这两题被放进来作答并产出证据，库外题拒答率只有 6/8；抬到 0.12 后 8/8。
    库内最接近挡位的 C01(0.234)/A06(0.326)/B05(0.329) 远在挡位之上，不受影响。
    """
    from kb_retrieval.nav_adapter import DEGRADED_ANSWER_FLOOR, _degraded_answer_allowed

    def state_with(prob):
        hop = type("H", (), {"decision": {"q1": {"probability": prob}}})()
        return type("S", (), {"hops": [hop]})()

    assert DEGRADED_ANSWER_FLOOR == 0.12
    assert not _degraded_answer_allowed(state_with(0.078))   # D06
    assert not _degraded_answer_allowed(state_with(0.103))   # D08
    assert _degraded_answer_allowed(state_with(0.234))       # C01
    assert _degraded_answer_allowed(state_with(0.326))       # A06
