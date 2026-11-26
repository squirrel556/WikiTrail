# -*- coding: utf-8 -*-
# ============== 测试：RAG 线的 HTTP 边界（kb_web 的问答/检索/切片路由）==============
# 对应契约：前端只通过这些路由取数，所以它们的行为（状态码、字段名、参数透传、
# 空值与坏库的处理）必须被固定住——内部检索逻辑换实现时这些测试不该动。
#
# seam 说明（tdd 的"先定 seam"）：
#   seam   = Flask test_client 打 HTTP，断言状态码 + JSON 形状；
#   替换点 = kb_web.get_engine / kb_web.resolve_search_base / kb_web.chunk_health，
#            即"磁盘与模型适配器"这一层，不 mock 路由内部函数；
#   抓不到 = 检索质量（召回、排序）、embedding 是否正确（那些由 test_retriever /
#            test_answerer 与 tools/eval.py 负责）。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_web_api.py -q

from pathlib import Path

import pytest

import kb_web

# W10 测试分账：本文件属于 RAG 线（kb_search 包/kb_answer/kb_agent）。
pytestmark = pytest.mark.rag_line


class FakeSearcher:
    """假全文检索器：记录调用参数，回固定结构。"""

    def __init__(self, result=None):
        self.calls = []
        self.result = result or {"query": {}, "direct_hits": [{"rel_path": "a.md"}],
                                 "node_hits": [], "link_expansions": []}

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class FakeVector:
    """假向量检索器：记录调用参数，回固定命中。"""

    def __init__(self, hits=None):
        self.calls = []
        self.hits = hits if hits is not None else [{"score": 0.42, "rel_path": "b.md"}]

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return self.hits


class FakeEngine:
    """假问答引擎：把 ask 的入参记下来，回一个可辨识的结构。"""

    def __init__(self):
        self.searcher = FakeSearcher()
        self.vector = FakeVector()
        self.search_calls = []
        self.ask_calls = []
        self.answer = {"query": {"keywords": ["检索"]}, "hops": 1, "path": {},
                       "text_result": {}, "vec_hits": [], "fused": [], "evidence": [],
                       "answer": {"sentences": [], "citations": [], "type": "抽取式"}}

    def ask(self, **kwargs):
        self.ask_calls.append(kwargs)
        return self.answer

    def search_direct(self, **kwargs):
        """RAG 线只做直接检索：/api/search 走这里，不再透传 hops。"""
        self.search_calls.append(kwargs)
        return {"query": {}, "direct_hits": [{"rel_path": "a.md"}],
                "node_hits": [], "link_expansions": []}


@pytest.fixture
def client():
    return kb_web.app.test_client()


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(kb_web, "get_engine", lambda kb_id="primary": fake)
    return fake


@pytest.fixture
def scope(tmp_path, monkeypatch):
    """假的知识库解析结果：索引文件真实存在（建库路由会 stat 它），内容为空。"""
    db = tmp_path / "kb_index.db"
    db.write_bytes(b"")
    info = {"id": "1a9a5b77060c", "db_path": db, "qdrant_path": tmp_path / "qdrant",
            "source_path": tmp_path}
    monkeypatch.setattr(kb_web, "resolve_search_base", lambda kb_id="primary": info)
    return info


# ---------------- /api/search ----------------


def test_search_rejects_empty_query(client, engine):
    resp = client.post("/api/search", json={"query": "   "})
    assert resp.status_code == 400
    assert resp.get_json()["error"]
    assert engine.search_calls == []


def test_search_forwards_filters_and_returns_three_channels(client, engine):
    resp = client.post("/api/search", json={"query": "智能客服", "limit": 5, "hops": 2,
                                            "note_type": "知识页"})
    assert resp.status_code == 200
    body = resp.get_json()
    assert set(body) == {"query", "direct_hits", "node_hits", "link_expansions"}
    assert body["node_hits"] == [] and body["link_expansions"] == []
    call = engine.search_calls[0]
    assert call["query"] == "智能客服"
    assert call["limit"] == 5
    # 旧前端仍可能传 hops，接口只做兼容、不转发（RAG 线不做双链扩展）
    assert "hops" not in call
    assert call["note_type"] == "知识页"
    assert call["tag"] is None and call["dir_prefix"] is None


def test_search_unknown_kb_is_404(client, monkeypatch):
    def boom(kb_id="primary"):
        raise KeyError("找不到所选知识库")

    monkeypatch.setattr(kb_web, "get_engine", boom)
    resp = client.post("/api/search", json={"query": "x", "kb_id": "ffffffffffff"})
    assert resp.status_code == 404
    assert "找不到" in resp.get_json()["error"]


def test_search_unreachable_kb_is_409(client, monkeypatch):
    def boom(kb_id="primary"):
        raise ValueError("原知识库文件夹目前无法访问，请检查磁盘或文件夹位置。")

    monkeypatch.setattr(kb_web, "get_engine", boom)
    resp = client.post("/api/search", json={"query": "x"})
    assert resp.status_code == 409
    assert "无法访问" in resp.get_json()["error"]


# ---------------- /api/vsearch ----------------


def test_vsearch_wraps_hits_and_defaults_limit(client, engine):
    resp = client.post("/api/vsearch", json={"query": "客户需求调研"})
    assert resp.status_code == 200
    assert resp.get_json() == {"hits": [{"score": 0.42, "rel_path": "b.md"}]}
    assert engine.vector.calls[0]["limit"] == 10


def test_vsearch_rejects_empty_query(client, engine):
    resp = client.post("/api/vsearch", json={})
    assert resp.status_code == 400
    assert engine.vector.calls == []


# ---------------- /api/ask ----------------


def test_ask_rejects_empty_query(client, engine):
    resp = client.post("/api/ask", json={"query": ""})
    assert resp.status_code == 400
    assert engine.ask_calls == []


def test_ask_passes_limit_and_tuning_through(client, engine):
    resp = client.post("/api/ask", json={"query": "什么是微服务", "limit": 6,
                                         "tuning": {"w_vector": 0.4}})
    assert resp.status_code == 200
    assert resp.get_json()["answer"]["type"] == "抽取式"
    call = engine.ask_calls[0]
    assert call["query"] == "什么是微服务"
    assert call["limit"] == 6
    assert call["tuning"] == {"w_vector": 0.4}


# ---------------- /api/chunk/advice ----------------

REPORT = {
    "metrics": {"blocks": 987, "sections": 1063},
    "recommend": {"target_chars": 700, "merge_min": 250, "split_level": 2},
    "current": {"target_chars": 700, "source": "chunking_config"},
    "needs_rebuild": False,
    "estimate": {"blocks": 987, "seconds": 26},
    "text": "块长中位数 529",
}


def test_chunk_advice_404_when_kb_unknown(client, monkeypatch):
    def boom(kb_id="primary"):
        raise KeyError("找不到所选知识库")

    monkeypatch.setattr(kb_web, "resolve_search_base", boom)
    resp = client.get("/api/chunk/advice?kb_id=ffffffffffff")
    assert resp.status_code == 404


def test_chunk_advice_409_when_index_missing(client, tmp_path, monkeypatch):
    info = {"id": "1a9a5b77060c", "db_path": tmp_path / "missing.db",
            "qdrant_path": tmp_path / "qdrant", "source_path": tmp_path}
    monkeypatch.setattr(kb_web, "resolve_search_base", lambda kb_id="primary": info)
    resp = client.get("/api/chunk/advice")
    assert resp.status_code == 409
    assert "还没有建索引" in resp.get_json()["error"]


def test_chunk_advice_returns_report_with_kb_id(client, scope, monkeypatch):
    monkeypatch.setattr(kb_web.chunk_health, "health_report", lambda *a, **k: dict(REPORT))
    resp = client.get("/api/chunk/advice?kb_id=1a9a5b77060c")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["kb_id"] == "1a9a5b77060c"
    assert body["recommend"]["target_chars"] == 700
    assert body["needs_rebuild"] is False


# ---------------- /api/chunk/config ----------------


@pytest.mark.parametrize("target", [399, 1601, "abc", None])
def test_chunk_config_rejects_bad_target(client, scope, target):
    resp = client.post("/api/chunk/config", json={"target_chars": target})
    assert resp.status_code == 400
    assert "单块上限" in resp.get_json()["error"]


def test_chunk_config_preview_does_not_persist(client, scope, monkeypatch):
    saved = []
    monkeypatch.setattr(kb_web.chunk_health, "health_report", lambda *a, **k: dict(REPORT))
    monkeypatch.setattr(kb_web.chunk_health, "save_advice",
                        lambda *a, **k: saved.append((a, k)))
    resp = client.post("/api/chunk/config", json={"target_chars": 800, "confirm": False})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["applied"] is False and body["source"] == "preview"
    assert saved == []
    assert "未保存" in body["rebuild_hint"]


def test_chunk_config_applies_custom_value(client, scope, monkeypatch):
    saved = []
    monkeypatch.setattr(kb_web.chunk_health, "health_report", lambda *a, **k: dict(REPORT))
    monkeypatch.setattr(kb_web.chunk_health, "save_advice",
                        lambda *a, **k: saved.append((a, k)))
    resp = client.post("/api/chunk/config", json={"target_chars": 800, "confirm": True})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["applied"] is True
    assert body["source"] == "user"          # 800 != 推荐值 700，记为自定义
    assert len(saved) == 1
    assert saved[0][1]["source"] == "user" and saved[0][1]["target"] == 800
    assert "已保存" in body["rebuild_hint"]
