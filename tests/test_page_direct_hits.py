# -*- coding: utf-8 -*-
# ============== 测试：W13 起始页粗筛三路（A 直搜 / C 原文兜底 / B 综述向量）==============
# 全部离线：FakeEmbedding 打桩 kb_vector.embed_texts、手工 npz 向量文件、
# WikiSearch 检索打桩 —— 零模型调用、零 qdrant 接触。分词口径归 terms.py 自己的测试，
# 这里除验收用例外一律打桩 extract_query_terms 隔离 jieba 的切词波动。

import json
import sqlite3

import numpy as np
import pytest

import kb_wiki_search as W
from kb_wiki_search import page_candidates, page_direct_hits, claim_hits, _claim_text

# W10 测试分账：本文件属于 Wiki 线。
pytestmark = pytest.mark.wiki_line


# ---------- 公共装置 ----------

PAGES = [
    # (canonical, page_path, page_type, degree, definition, summary, aliases, links, sources)
    ("模型上下文协议", "概念/模型上下文协议.md", "concept", 2,
     "为 LLM 提供工具与资源接入标准的一套协议。",
     "让大模型以标准方式连接外部工具的一层约定，讲协议组成与消息流。",
     json.dumps(["MCP", "Model Context Protocol"]), "[]", json.dumps(["notes/mcp-note.md"])),
    ("检索增强生成", "概念/检索增强生成.md", "concept", 3,
     "先检索再生成的问答范式。",
     "讲向量检索、重排与生成如何配合成完整链路。",
     json.dumps(["RAG"]), "[]", json.dumps(["notes/rag-note.md"])),
    ("智能体", "概念/智能体.md", "concept", 5,
     "能自主规划并执行任务的 AI 系统。",
     "讲规划、记忆、工具调用如何组成一个会自己干活的系统。",
     "[]", "[]", json.dumps(["notes\\agent-note.md", "notes\\shared-note.md"])),
]


def _norm(text):
    return "".join((text or "").split()).lower()


def make_wiki_db(tmp_path, pages=PAGES, with_alias=True, with_summary=True):
    """9 列 pages（贴近真实库）+ 可选 alias_index；with_summary=False 造 W5 之前的旧库。"""
    db_path = tmp_path / "index.db"
    conn = sqlite3.connect(db_path)
    cols = ["canonical TEXT PRIMARY KEY", "page_path TEXT", "page_type TEXT",
            "degree INTEGER DEFAULT 0", "definition TEXT"]
    if with_summary:
        cols.append("summary TEXT NOT NULL DEFAULT ''")
    cols += ["aliases TEXT", "links TEXT", "sources TEXT"]
    conn.execute("CREATE TABLE pages (" + ", ".join(cols) + ")")
    if with_summary:
        conn.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)", pages)
    else:
        conn.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?,?)",
                         [(*row[:5], row[6], row[7], row[8]) for row in pages])
    if with_alias:
        conn.execute("CREATE TABLE alias_index (norm TEXT, canonical TEXT, PRIMARY KEY (norm, canonical))")
        pairs = []
        for row in pages:
            for name in [row[0], *json.loads(row[6] or "[]")]:
                pairs.append((_norm(name), row[0]))
        conn.executemany("INSERT OR IGNORE INTO alias_index VALUES (?,?)", pairs)
    conn.commit()
    conn.close()
    return db_path


class FakeEmbed:
    """打桩 kb_vector.embed_texts：记录编码文本，按 VECS 返回可控向量。"""

    def __init__(self, default=(1.0, 0.0, 0.0)):
        self.captured = []
        self.vecs = {}
        self.default = np.asarray(default, dtype=np.float32)

    def __call__(self, texts):
        out = []
        for t in texts:
            self.captured.append(t)
            out.append(np.asarray(self.vecs.get(t, self.default), dtype=np.float32))
        return out


def make_npz(tmp_path, names, matrix, filename="entity_vectors.npz", db_path=None):
    """手造向量文件。给了 db_path 就写上匹配的内容指纹——
    否则 W15 的 ensure_fresh 会认为文件过期，用假 embedding 重算，把这里精心构造的
    几何关系冲掉（测试就测不到阈值逻辑了）。"""
    vp = tmp_path / filename
    extra = {}
    if db_path is not None:
        from kb_retrieval import vectors as V

        extra["digest"] = np.array(V.current_digest(db_path))
    np.savez(vp, names=np.array(names, dtype=object),
             matrix=np.asarray(matrix, dtype=np.float32), allow_pickle=True, **extra)
    return vp


# ---------- 路 A：关键词直搜页 ----------


def test_alias_index_hit_real_tokenization(tmp_path, monkeypatch):
    """验收用例：「MCP 是什么」经 alias_index 命中《模型上下文协议》页（真实分词）。"""
    db_path = make_wiki_db(tmp_path)
    hits = page_direct_hits("MCP 是什么", db_path=db_path)
    assert any(h["canonical"] == "模型上下文协议" and h["via"] == "alias-index" for h in hits), hits
    # 别名表命中直接进 page_candidates 头名（检索打空，聚焦路 A）
    _stub_retrieve(monkeypatch, [])
    out = page_candidates("MCP 是什么", db_path=db_path, search_db=str(tmp_path / "none.db"))
    assert out and out[0]["canonical"] == "模型上下文协议"


def test_definition_like_route(tmp_path, monkeypatch):
    """词对不上名字/别名时，定义前 120 字包含也能按描述找到页（via=page-name）。"""
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: ["问答范式"])
    db_path = make_wiki_db(tmp_path)
    hits = page_direct_hits("问答范式", db_path=db_path)
    assert hits == [{"canonical": "检索增强生成", "via": "page-name"}], hits


def test_alias_route_priority_over_definition(tmp_path, monkeypatch):
    """同一页被别名与定义同时命中：取更强的来路（alias-index 覆盖 page-name）。"""
    db_path = make_wiki_db(tmp_path)
    # 「检索增强生成」既是正名（别名表），也出现在别的页定义里
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE pages SET definition='检索增强生成是先检索再生成的问答范式。' WHERE canonical='智能体'")
    conn.commit(); conn.close()
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: ["检索增强生成"])
    hits = page_direct_hits("检索增强生成", db_path=db_path)
    both = [h for h in hits if h["canonical"] in ("检索增强生成", "智能体")]
    assert {h["canonical"]: h["via"] for h in both} == {
        "检索增强生成": "alias-index",  # 同页取更强来路
        "智能体": "page-name",
    }


def test_direct_hits_no_terms_no_crash(tmp_path, monkeypatch):
    """查询抽不出词：安静返回空，不炸。"""
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: [])
    db_path = make_wiki_db(tmp_path)
    assert page_direct_hits("嗯", db_path=db_path) == []


def test_legacy_db_without_alias_index(tmp_path, monkeypatch):
    """旧库没有 alias_index 表：别名路安静缺席，定义 LIKE 照常（W13 前的库也能用新路）。"""
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: ["问答范式"])
    db_path = make_wiki_db(tmp_path, with_alias=False)
    hits = page_direct_hits("问答范式", db_path=db_path)
    assert hits == [{"canonical": "检索增强生成", "via": "page-name"}], hits


# ---------- 路 B：综述向量 ----------


def test_claim_text_strips_question_frame(monkeypatch):
    """编码文本剥掉疑问框架词：留实词（RAG/范式），去「是什么/是一种」。"""
    text = _claim_text("RAG 是一种什么范式")
    assert "RAG" in text
    assert "什么" not in text and "一种" not in text


def test_claim_hits_threshold_ratio(tmp_path, monkeypatch):
    """Top1 与 Top2 拉开 15% 以上才全交；分不清 -> 只留 Top1（W20 批 1）。"""
    db_path = make_wiki_db(tmp_path)
    names = ["模型上下文协议", "检索增强生成", "智能体"]
    # 页面综述向量：MCP/智能体对查询方向都远，RAG 正对
    # （MCP 行取 0.4/0.16/0.9：与查询余弦 0.43 < floor 0.5，正好验证低分尾巴过滤）
    matrix = [[0.4, 0.16, 0.9], [0.95, 0.31, 0.0], [0.31, 0.95, 0.0]]
    make_npz(tmp_path, names, matrix, db_path=db_path)
    fake = FakeEmbed()
    monkeypatch.setattr("kb_vector.embed_texts", fake)

    q1 = _claim_text("RAG 是一种什么范式")
    fake.vecs[q1] = [0.95, 0.31, 0.0]
    hits = claim_hits("RAG 是一种什么范式", db_path=db_path)
    assert hits and hits[0][0] == "检索增强生成", hits
    # 低分尾巴（< MIN_SCORE=0.5）不借 top1 的光混进结果
    assert all(score >= 0.5 for _n, score in hits), hits

    # 两页对查询几乎同分（0.9332 vs 0.8308，差 <15%）：分不清前两名 -> 只留 Top1
    q2 = _claim_text("模糊的问题")
    fake.vecs[q2] = [0.78, 0.62, 0.0]
    ambiguous = claim_hits("模糊的问题", db_path=db_path)
    assert [n for n, _s in ambiguous] == ["检索增强生成"], ambiguous


def test_claim_hits_ratio_low_keeps_only_top1(tmp_path, monkeypatch):
    """W20 批 1 三场景：ratio 0.9 只回 Top1；ratio 1.3 回 TopK；全低于 0.5 回空。

    B06 实测 Top1 crew 0.631 / Top2 CrewAI 0.567 / Top3 多智能体 0.559——
    三条都过绝对下限且语义相关，旧逻辑整段丢弃，等于这一路白跑。
    """
    names = ["CrewAI", "crew", "多智能体"]
    fake = FakeEmbed()
    monkeypatch.setattr("kb_vector.embed_texts", fake)

    def _setup(sub: str, matrix):
        """每个场景独立目录：npz 的 digest 与本库逐题绑定，混用会互相判过期。"""
        d = tmp_path / sub
        d.mkdir()
        db = make_wiki_db(d)
        make_npz(d, names, matrix, db_path=db)
        return db

    # 场景一：分不清（Top1/Top2 ≈ 1.09 < 1.15）-> 只回 Top1，Top3 不借光
    db1 = _setup("s1", [[1.0, 0.0, 0.0], [0.92, 0.39, 0.0], [0.86, 0.51, 0.0]])
    fake.vecs[_claim_text("多智能体怎么协作")] = [1.0, 0.0, 0.0]
    got = claim_hits("多智能体怎么协作", db_path=db1)
    assert [n for n, _s in got] == ["CrewAI"], got

    # 场景二：分得清（Top1/Top2 = 1.30）-> 回全部过下限的 TopK
    db2 = _setup("s2", [[1.0, 0.0, 0.0], [0.769, 0.639, 0.0], [0.6, 0.8, 0.0]])
    fake.vecs[_claim_text("分得清的问题")] = [1.0, 0.0, 0.0]
    got2 = claim_hits("分得清的问题", db_path=db2)
    assert [n for n, _s in got2] == ["CrewAI", "crew", "多智能体"], got2
    assert all(s >= 0.5 for _n, s in got2), got2

    # 场景三：全低于绝对下限 -> 空（Top1 都八竿子打不着，不因"只留 Top1"而豁免）
    db3 = _setup("s3", [[1.0, 0.0, 0.0], [0.92, 0.39, 0.0], [0.97, 0.24, 0.0]])
    fake.vecs[_claim_text("毫不相关")] = [0.0, 1.0, 0.0]
    assert claim_hits("毫不相关", db_path=db3) == []



def test_claim_hits_absolute_floor(tmp_path, monkeypatch):
    """Top1 低于绝对下限（vectors.MIN_SCORE）：八竿子打不着，整段丢弃。"""
    db_path = make_wiki_db(tmp_path)
    names = ["模型上下文协议", "检索增强生成", "智能体"]
    # 三页都聚在 x 轴附近，查询朝 y 轴：与每页余弦都 < 0.5
    matrix = [[1.0, 0.0, 0.0], [0.99, 0.1, 0.0], [0.98, 0.2, 0.0]]
    make_npz(tmp_path, names, matrix)
    fake = FakeEmbed()
    monkeypatch.setattr("kb_vector.embed_texts", fake)
    fake.vecs[_claim_text("毫不相关的提问")] = [0.0, 1.0, 0.0]
    assert claim_hits("毫不相关的提问", db_path=db_path) == []


def test_claim_hits_missing_npz_returns_empty(tmp_path):
    """没跑过向量化（npz 不存在）：路 B 安静缺席，不拖垮另外两路。"""
    db_path = make_wiki_db(tmp_path)
    assert claim_hits("RAG 是什么", db_path=db_path) == []


def test_claim_hits_corrupt_npz_returns_empty(tmp_path):
    """npz 损坏（非 npz 格式）：安静缺席。"""
    db_path = make_wiki_db(tmp_path)
    bad = tmp_path / "entity_vectors.npz"
    bad.write_text("这不是 npz", encoding="utf-8")
    assert claim_hits("RAG 是什么", db_path=db_path) == []


# ---------- 三路合并（page_candidates）----------


def _stub_retrieve(monkeypatch, hits):
    monkeypatch.setattr(W.WikiSearch, "retrieve", lambda self, q, limit=8: list(hits))


def test_three_route_merge_via_concatenation(tmp_path, monkeypatch):
    """A 别名命中 + C 笔记反查同页：条目不重复，via 串接记录全部来路。"""
    db_path = make_wiki_db(tmp_path)
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: ["智能体"])
    _stub_retrieve(monkeypatch, [
        {"rel_path": "notes\\agent-note.md", "is_evidence": True, "score": 0.9, "title": "agent"},
        {"rel_path": "_wiki/概念/检索增强生成.md", "is_evidence": True, "score": 0.8, "title": "RAG"},
    ])
    out = page_candidates("智能体", db_path=db_path)
    assert out[0]["canonical"] == "智能体"
    assert out[0]["via"] == "alias-index+笔记反向", out[0]["via"]
    assert out[1]["canonical"] == "检索增强生成" and out[1]["via"] == "直接命中"
    assert [c["canonical"] for c in out] == ["智能体", "检索增强生成"]


def test_route_c_fallback_kept(tmp_path, monkeypatch):
    """路 C 原文兜底不回退：路 A 全空（无别名表+定义不匹配）时，笔记反查仍能找到页。"""
    db_path = make_wiki_db(tmp_path, with_alias=False)
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: ["查无此词"])
    _stub_retrieve(monkeypatch, [
        {"rel_path": "notes/agent-note.md", "is_evidence": True, "score": 0.9, "title": "agent"},
    ])
    out = page_candidates("智能体", db_path=db_path)
    assert [(c["canonical"], c["via"]) for c in out] == [("智能体", "笔记反向")]


def test_route_b_fills_when_text_routes_empty(tmp_path, monkeypatch):
    """路 B 补位：字面两路全空（换说法的问题）时，语义命中顶上。"""
    db_path = make_wiki_db(tmp_path)
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: ["查无此词"])
    _stub_retrieve(monkeypatch, [])
    names = ["模型上下文协议", "检索增强生成", "智能体"]
    # MCP 行 0.4/0.16/0.9 -> 与查询余弦 0.43 < 0.5 被低分尾巴过滤，只留两页
    make_npz(tmp_path, names, [[0.4, 0.16, 0.9], [0.95, 0.31, 0.0], [0.31, 0.95, 0.0]], db_path=db_path)
    fake = FakeEmbed()
    monkeypatch.setattr("kb_vector.embed_texts", fake)
    q = _claim_text("RAG 是一种什么范式")
    fake.vecs[q] = [0.95, 0.31, 0.0]
    out = page_candidates("RAG 是一种什么范式", db_path=db_path)
    assert [(c["canonical"], c["via"]) for c in out] == [("检索增强生成", "语义"), ("智能体", "语义")]


def test_priority_order_and_limit_truncation(tmp_path, monkeypatch):
    """顺序 A -> C -> B；超 limit 按优先级截断（路 A 头名最优先保留）。"""
    db_path = make_wiki_db(tmp_path)
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: ["智能体"])
    # C 路给一堆命中，但 limit=1 只留路 A 头名
    _stub_retrieve(monkeypatch, [
        {"rel_path": "notes/agent-note.md", "is_evidence": True, "score": 0.9, "title": "agent"},
        {"rel_path": "notes/shared-note.md", "is_evidence": True, "score": 0.85, "title": "shared"},
        {"rel_path": "_wiki/概念/检索增强生成.md", "is_evidence": True, "score": 0.8, "title": "RAG"},
    ])
    out = page_candidates("智能体", db_path=db_path, limit=1)
    assert [c["canonical"] for c in out] == ["智能体"]
    assert out[0]["via"] == "alias-index"  # 路被截断时后面的来路还没机会串上


def test_lazy_vector_wired_into_default_search(tmp_path, monkeypatch):
    """默认检索库分支把向量底座接进 WikiSearch：fuse 的语义通道真的活了（W13 顺手修复）。"""
    db_path = make_wiki_db(tmp_path)
    # 路全空：文本检索打空，逼 fuse 只剩语义路
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: ["查无此词"])
    monkeypatch.setattr(W.WikiSearch, "text_hits", lambda self, q, limit=8: [])

    class FakeStore:
        def __init__(self):
            self.calls = []

        def search(self, query, limit=10, note_type=None):
            self.calls.append((query, limit, note_type))
            # 完整 chunk 形状：fuse 的 take() 消费全部字段并以 (rel_path, start_line) 去重
            return [{"rel_path": "notes/rag-note.md", "abs_path": "Z:/fake/notes/rag-note.md",
                     "title": "rag", "note_type": "note", "is_empty": False, "is_evidence": True,
                     "heading_path": [], "seq": 1, "start_line": 1, "end_line": 10,
                     "text": "RAG 笔记正文", "score": 0.92, "rank": 1}]

    fake_store = FakeStore()
    monkeypatch.setattr(W._LAZY_VECTOR, "_store", fake_store)
    out = page_candidates("检索增强生成是什么", db_path=db_path)  # search_db=None -> 默认分支
    assert fake_store.calls, "语义通道没被调用：底座没接活"
    # 语义命中 rag-note.md -> 反查到「检索增强生成」页
    assert any(c["canonical"] == "检索增强生成" for c in out), out


def test_custom_search_db_stays_pure_text(tmp_path, monkeypatch):
    """传自定义 search_db：不接向量底座（零 qdrant 接触，测试/调用方可控）。"""
    db_path = make_wiki_db(tmp_path)
    constructed = []
    orig_init = W.WikiSearch.__init__

    def spy_init(self, db_path=None, vector=None):
        constructed.append(vector)
        orig_init(self, db_path=db_path, vector=vector)

    monkeypatch.setattr(W.WikiSearch, "__init__", spy_init)
    _stub_retrieve(monkeypatch, [])
    page_candidates("智能体", db_path=db_path, search_db=str(tmp_path / "none.db"))
    assert constructed and constructed[0] is None


def test_legacy_7col_db_no_crash(tmp_path, monkeypatch):
    """W5 之前的 7 列旧库：三路都不炸（缺列/缺表安静缺席）。"""
    db_path = make_wiki_db(tmp_path, with_summary=False, with_alias=False)
    monkeypatch.setattr(W, "extract_query_terms", lambda q, **kw: ["问答范式"])
    _stub_retrieve(monkeypatch, [
        {"rel_path": "notes/agent-note.md", "is_evidence": True, "score": 0.9, "title": "agent"},
    ])
    out = page_candidates("问答范式", db_path=db_path)
    assert any(c["canonical"] == "智能体" for c in out), out


# ---------- vectors.build 编码文本扩展 ----------


def test_vectors_build_includes_summary(tmp_path, monkeypatch):
    """build 的编码文本 = 名字+别名+综述（W20 批 4）。

    综述已改成"它是什么"的一句话定义，与 definition 同义；
    两个都拼等于把同一句话稀释两遍，所以有综述时不再拼 definition。
    """
    db_path = make_wiki_db(tmp_path)
    fake = FakeEmbed()
    monkeypatch.setattr("kb_vector.embed_texts", fake)
    import kb_retrieval.vectors as V
    res = V.build(db_path, tmp_path / "v.npz")
    assert res["entities"] == 3
    joined = " || ".join(fake.captured)
    assert "讲规划、记忆、工具调用" in joined  # 智能体页的综述进了编码文本
    assert "能自主规划并执行任务" not in joined  # 有综述就不再拼定义（同义重复）


def test_vectors_build_legacy_db_without_summary(tmp_path, monkeypatch):
    """旧库没有 summary 列：退化为原编码（名字+别名+定义），不炸。"""
    db_path = make_wiki_db(tmp_path, with_summary=False)
    fake = FakeEmbed()
    monkeypatch.setattr("kb_vector.embed_texts", fake)
    import kb_retrieval.vectors as V
    res = V.build(db_path, tmp_path / "v.npz")
    assert res["entities"] == 3
    joined = " || ".join(fake.captured)
    assert "讲规划、记忆" not in joined  # 没有综述可拼
    assert "能自主规划并执行任务" in joined

