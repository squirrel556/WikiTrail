"""seam = KBAnswer.ask()（RAG 问答编排的公共入口）。

抓住什么：
  - 返回信封的键与字段含义（界面与命令行都吃这套结构）；
  - RAG 恒为「直接检索」：hops 恒 0、不产出节点扩展/双链扩展、不向召回层传扩展参数；
  - 两通道融合的去重键、各通道取最大分不叠加；
  - 向量相似度下限（默认 VECTOR_SCORE_FLOOR）与 tuning 覆盖是否真的影响准入；
  - 文本/向量权重覆盖是否真的改变排序；
  - 文章数上限（final_limit）与证据条数上限（EVIDENCE_TOP_N）的截断；
  - retrieval_mode 决定哪些通道被调用；
  - 空证据时 answer_type = 证据不足（不用模型常识冒充库内事实）。

抓不到什么：
  - 检索质量（SQL/FTS 四路召回与 Qdrant 向量是否准）——那要跑 tools/eval.py 的企业库评测集；
  - 排序分数是否「好」，只验证排序规则可复现；
  - 真实磁盘索引/模型行为。

替换点：kb_search.direct_hits（SQLite 召回层）与 KBVectorStore.search（Qdrant + jina 向量层），
两者都是适配器边界；parse（jieba 分词 + 问题类型判定）与 fuse/compose 用真实实现，
避免把分词、打分、抽句的行为一并假设掉。

运行：.venv/Scripts/python.exe -m pytest tests/test_answer_orchestration.py -q
"""

from pathlib import Path

import pytest

import kb_answer

# W10 测试分账：本文件属于 RAG 线（kb_search 包/kb_answer/kb_agent）。
pytestmark = pytest.mark.rag_line

SENTENCE = "客户需求调研显示，智能客服系统的响应时长需要控制在三秒以内。补充说明一句话。"


def make_hit(rel_path, start_line=1, text=SENTENCE, is_evidence=True,
             match_type="全文精确", title=None, note_type="知识"):
    return {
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


def make_vec_hit(rel_path, score, start_line=1, text=SENTENCE, is_evidence=True):
    hit = make_hit(rel_path, start_line=start_line, text=text, is_evidence=is_evidence)
    hit["score"] = score
    return hit


class StubVector:
    """假向量检索器：记录调用参数，回固定命中（Qdrant + embedding 是适配器边界）。"""

    def __init__(self, hits=()):
        self.hits = list(hits)
        self.calls = []

    def search(self, query, limit=10):
        self.calls.append({"query": query, "limit": limit})
        return list(self.hits)


class NullConn:
    """假 SQLite 连接：召回层被替换后连接只用来关闭。"""

    def close(self):
        pass


def make_engine(monkeypatch, direct=(), vec_hits=()):
    """不走 __init__（会真开 Qdrant 并加载 jina 模型），只替换两个适配器边界。"""
    calls = []

    def fake_direct_hits(conn, parsed, **kwargs):
        calls.append({"parsed": parsed, "conn": conn, **kwargs})
        return list(direct)

    monkeypatch.setattr(kb_answer, "direct_hits", fake_direct_hits)
    engine = kb_answer.KBAnswer.__new__(kb_answer.KBAnswer)
    engine.db_path = Path("unused.db")
    engine.vector = StubVector(vec_hits)
    engine._connect = NullConn
    return engine, calls


def test_ask_returns_documented_envelope(monkeypatch):
    engine, calls = make_engine(monkeypatch, direct=[make_hit("Raw/需求.md")])

    out = engine.ask("客户需求调研")

    assert set(out) == {"query", "hops", "path", "text_result", "vec_hits", "fused",
                        "hits", "evidence", "answer"}
    assert out["hops"] == 0
    assert out["path"]["text_direct"] == 1
    assert out["path"]["article_count"] == 1
    assert out["path"]["evidence_used"] == 1
    assert out["answer"]["citations"][0]["n"] == 1
    assert out["answer"]["text"].startswith("[1] ")
    assert calls[0]["limit"] == 10


def test_ask_never_expands_links(monkeypatch):
    """RAG 线的口径：直接检索。扩展通道的一行都不该出现。"""
    engine, calls = make_engine(monkeypatch, direct=[make_hit("Raw/甲.md")])

    out = engine.ask("客户需求调研", tuning={"hops": 2, "decay_link": 0.5})

    # 旧调用方可能仍在 tuning 里塞扩展参数：忽略，不得生效
    assert out["hops"] == 0
    assert out["path"]["hops"] == 0
    assert out["path"]["text_nodes"] == 0 and out["path"]["text_expansions"] == 0
    assert out["text_result"]["node_hits"] == [] and out["text_result"]["link_expansions"] == []
    assert "hops" not in calls[0] and "expand_links" not in calls[0]
    assert all("双链扩展" not in h["channels"] for h in out["fused"])


def test_vector_hits_below_floor_never_become_evidence(monkeypatch):
    engine, _ = make_engine(monkeypatch, vec_hits=[make_vec_hit("Raw/语义.md", score=0.20)])

    out = engine.ask("客户需求调研")

    assert out["path"]["vector_hits"] == 1
    assert out["path"]["vector_effective"] == 0
    assert out["fused"] == []
    assert out["answer"]["answer_type"] == "证据不足"
    assert out["answer"]["citations"] == []


@pytest.mark.parametrize(
    "tuning, expected_fused",
    [(None, 0), ({"vector_floor": 0.10}, 1)],
    ids=["默认下限挡住", "tuning 下调下限放行"],
)
def test_vector_floor_is_overridable_by_tuning(monkeypatch, tuning, expected_fused):
    engine, _ = make_engine(monkeypatch, vec_hits=[make_vec_hit("Raw/语义.md", score=0.20)])

    out = engine.ask("客户需求调研", tuning=tuning)

    assert len(out["fused"]) == expected_fused
    assert out["path"]["vector_effective"] == expected_fused


def test_same_fragment_from_both_channels_merges_into_one_entry(monkeypatch):
    hit = make_hit("Raw/需求.md", start_line=12)
    engine, _ = make_engine(
        monkeypatch,
        direct=[hit],
        vec_hits=[make_vec_hit("Raw/需求.md", score=0.62, start_line=12)],
    )

    out = engine.ask("客户需求调研")

    assert len(out["fused"]) == 1
    fused = out["fused"][0]
    assert fused["channels"] == ["全文", "向量语义"]
    assert fused["text_score"] > 0 and fused["vec_score"] == 0.62
    assert fused["score"] > 0


def test_channel_weights_flip_the_ranking(monkeypatch):
    """权重覆盖必须真的改变排序，否则「调参面板」是假的。"""
    text_hit = make_hit("Raw/文本.md")                                   # 含全部问题词
    semantic_hit = make_vec_hit("Raw/语义.md", score=0.9, text="完全无关的一句话。")
    engine, _ = make_engine(monkeypatch, direct=[text_hit], vec_hits=[semantic_hit])

    text_first = engine.ask("客户需求调研", tuning={"weight_text": 100, "weight_vector": 0})
    vec_first = engine.ask("客户需求调研", tuning={"weight_text": 0, "weight_vector": 100})

    assert text_first["fused"][0]["rel_path"] == "Raw/文本.md"
    assert vec_first["fused"][0]["rel_path"] == "Raw/语义.md"


def test_articles_are_capped_by_final_limit(monkeypatch):
    hits = [make_hit("Raw/甲.md"), make_hit("Raw/乙.md"), make_hit("Raw/丙.md")]
    engine, _ = make_engine(monkeypatch, direct=hits)

    out = engine.ask("客户需求调研", final_limit=2)

    assert out["path"]["article_count"] == 2
    assert len({h["rel_path"] for h in out["fused"]}) == 2


def test_evidence_count_is_capped_while_all_articles_stay_selectable(monkeypatch):
    hits = [make_hit(f"Raw/{n}.md") for n in range(6)]
    engine, _ = make_engine(monkeypatch, direct=hits)

    out = engine.ask("客户需求调研")

    assert out["path"]["article_count"] == 6
    assert len(out["evidence"]) == kb_answer.EVIDENCE_TOP_N


def test_non_evidence_pages_do_not_reach_output(monkeypatch):
    """现状：目录页/空节点页不进证据，也不出现在 fused 里（按 selected_paths 过滤）。"""
    engine, _ = make_engine(
        monkeypatch, direct=[make_hit("Wiki/目录.md", is_evidence=False)])

    out = engine.ask("客户需求调研")

    assert out["fused"] == []
    assert out["evidence"] == []
    assert out["answer"]["answer_type"] == "证据不足"


@pytest.mark.parametrize(
    "mode, direct_called, vector_called",
    [("hybrid", True, True), ("keyword", True, False), ("semantic", False, True)],
)
def test_retrieval_mode_decides_which_channels_run(monkeypatch, mode, direct_called, vector_called):
    engine, calls = make_engine(
        monkeypatch,
        direct=[make_hit("Raw/甲.md")],
        vec_hits=[make_vec_hit("Raw/乙.md", score=0.6)],
    )

    out = engine.ask("客户需求调研", retrieval_mode=mode)

    assert bool(calls) is direct_called
    assert bool(engine.vector.calls) is vector_called
    assert out["path"]["retrieval_mode"] == mode


def test_two_pages_become_cross_note_synthesis(monkeypatch):
    hits = [make_hit("Raw/甲.md"), make_hit("Raw/乙.md", start_line=20)]
    engine, _ = make_engine(monkeypatch, direct=hits)

    answer = engine.ask("客户需求调研")["answer"]

    assert answer["answer_type"] == "跨笔记归纳（综合 2 篇笔记）"
    assert [c["n"] for c in answer["citations"]] == [1, 2]
    assert answer["notes"]


def test_search_direct_returns_direct_hits_only(monkeypatch):
    """界面「全文检索」面板的入口：过滤条件透传，扩展通道恒空。"""
    engine, calls = make_engine(monkeypatch, direct=[make_hit("Raw/甲.md")])

    out = engine.search_direct("智能客服", limit=5, note_type="知识页",
                               tag="客服", dir_prefix="Raw")

    assert set(out) == {"query", "direct_hits", "node_hits", "link_expansions"}
    assert out["node_hits"] == [] and out["link_expansions"] == []
    assert out["direct_hits"][0]["rel_path"] == "Raw/甲.md"
    call = calls[0]
    assert call["limit"] == 5 and call["note_type"] == "知识页"
    assert call["tag"] == "客服" and call["dir_prefix"] == "Raw"
    assert call["parsed"].keywords

def test_agent_owns_its_fuse_and_keeps_double_link_decay(monkeypatch):
    """Agentic 线（/api/agent）自己持有融合：不再向 kb_answer 借 _fuse，衰减口径不变。"""
    from kb_agent import KBAgent

    class _NoEngine:      # 只测纯函数，不建向量/全文检索器
        db_path = ":memory:"

    agent = KBAgent.__new__(KBAgent)
    agent.engine = _NoEngine()
    q = {"keywords": ["客户需求调研"], "exact_terms": ["客户需求调研"],
         "question_type": "simple"}
    text_result = {
        "direct_hits": [make_hit("Raw/甲.md")],
        "node_hits": [],
        "link_expansions": [make_hit("Raw/乙.md")],
    }

    fused = agent._fuse_legacy(q, text_result, [])

    assert [e["rel_path"] for e in fused] == ["Raw/甲.md", "Raw/乙.md"]
    assert fused[1]["channels"] == ["双链扩展"]
    assert fused[1]["source"] == "双链扩展"
    assert fused[1]["score"] / fused[0]["score"] == pytest.approx(
        kb_answer.SOURCE_DECAY["双链扩展"], abs=1e-3)

