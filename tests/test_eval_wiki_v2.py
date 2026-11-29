# -*- coding: utf-8 -*-
# ============== 测试：T11 统一评测脚本（tools/eval_wiki_v2.py）==============
# 全部离线：FakeProvider 脚本化决策、假作答 llm、临时 sqlite 库与临时 vault，
# 零真实 token。覆盖三个引擎 runner、judge_wiki 双 gold 空间、build_page_map、
# path_quality 的 T29 门、load_baseline 三形状、summarize 分组复用。
# 运行：.venv\Scripts\python.exe -m pytest tests/test_eval_wiki_v2.py -q

import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

from kb_retrieval.cards import load_cards

# W10 测试分账：本文件属于 Wiki 线（评测对象是 Wiki 线三引擎）。
pytestmark = pytest.mark.wiki_line

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 按路径加载 tools/eval_wiki_v2.py（与 eval_cards.py 加载 eval.py 同一模式）：
# tools 目录不是包，独立实例名避免与进程内其他加载方混淆。
_spec = importlib.util.spec_from_file_location(
    "eval_wiki_v2_for_test", PROJECT_ROOT / "tools" / "eval_wiki_v2.py")
V2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V2)


# ---------- 装置 ----------

def make_wiki_db(tmp_path):
    """最小 Wiki 索引库：3 页 pages 表（8 列），RAG 页来源指向 notes/rag-a.md。"""
    db_path = tmp_path / "wiki.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE pages (canonical TEXT PRIMARY KEY, page_path TEXT, page_type TEXT,"
        " degree REAL, definition TEXT, aliases TEXT, links TEXT, sources TEXT)")
    rows = [
        ("智能体", "wiki/agent.md", "concept", 2.0, "智能体是能自主使用工具的模型。", "[]",
         '["工具调用"]', json.dumps(["notes\\agent-a.md"])),
        ("RAG", "wiki/rag.md", "concept", 1.0, "检索增强生成。", "[]", "[]",
         json.dumps(["notes/rag-a.md"])),
        ("工具调用", "wiki/tool.md", "entity", 1.0, "工具调用。", "[]", "[]", "[]"),
    ]
    conn.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()
    return db_path


def make_vault(tmp_path):
    vault = tmp_path / "vault"
    (vault / "notes").mkdir(parents=True)
    (vault / "notes" / "rag-a.md").write_text(
        "RAG 检索增强生成第一行。\n第二行：先查资料再回答。\n第三行。\n", encoding="utf-8")
    return vault


class FakeProvider:
    """脚本化决策 provider：只依赖 decide 协议（与 test_cards_adapter 同模式）。"""

    name = "fake"

    def __init__(self, script=None, fail=False):
        self.script = list(script or [])
        self.fail = fail
        self.calls = []

    def decide(self, state, questions, edges=None):
        self.calls.append(questions)
        if self.fail:
            raise RuntimeError("决策接口炸了")
        if self.script:
            return self.script.pop(0)
        return {"answers": {}, "usage": {}}


def _fake_retrieve(query, limit=10):
    return [
        {"canonical": "RAG", "page_path": "wiki/rag.md", "page_type": "concept",
         "definition": "检索增强生成。", "via": "笔记反向"},
        {"canonical": "智能体", "page_path": "wiki/agent.md", "page_type": "concept",
         "definition": "智能体是能自主使用工具的模型。", "via": "笔记反向"},
    ]


def _fake_llm(messages, cfg):
    return {"action": "answer",
            "answer": "检索增强生成是先查资料再回答的方法。[1]",
            "insufficient": False, "used_evidence": [1]}


def _cards_llm(messages, cfg):
    return {"action": "answer",
            "answer": "微服务是把单体应用按业务边界拆成可独立部署小服务的架构风格。[1]",
            "insufficient": False, "used_evidence": [1]}


def make_cards_db(tmp_path):
    """最小企业库：2 张卡（微服务/RAG）+ 1 条证据笔记（双链指向微服务卡）。
    形状与 tests/test_cards_adapter.py 同源（同一生产表 schema）。"""
    db_path = tmp_path / "cards.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE files (
            id INTEGER PRIMARY KEY, rel_path TEXT, title TEXT, note_type TEXT,
            summary TEXT, abs_path TEXT, is_evidence INTEGER DEFAULT 0
        );
        CREATE TABLE links (
            id INTEGER PRIMARY KEY, file_id INTEGER, resolved_file_id INTEGER
        );
        CREATE TABLE anchor_terms (file_id INTEGER, term_norm TEXT, in_degree INTEGER);
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY, file_id INTEGER, seq INTEGER, heading_path TEXT,
            start_line INTEGER, end_line INTEGER, text TEXT
        );
        """
    )
    files = [
        (1, "实体/微服务.md", "微服务", "实体", "微服务是一种架构风格。",
         "E:/tmp/实体/微服务.md", 0),
        (2, "概念/RAG.md", "RAG", "概念", "检索增强生成。", "E:/tmp/概念/RAG.md", 0),
        (3, "notes/ms-notes.md", "微服务实践笔记", "笔记", "",
         "E:/tmp/notes/ms-notes.md", 1),
    ]
    conn.executemany("INSERT INTO files VALUES (?,?,?,?,?,?,?)", files)
    conn.execute("INSERT INTO links (file_id, resolved_file_id) VALUES (3, 1)")
    conn.execute("INSERT INTO anchor_terms VALUES (1, 'MSA', 2)")
    conn.execute("INSERT INTO anchor_terms VALUES (2, '检索增强', 3)")
    conn.execute(
        "INSERT INTO chunks (file_id, seq, heading_path, start_line, end_line, text) "
        "VALUES (3, 1, '', 1, 3, ?)",
        ("微服务是把单体应用按业务边界拆成可独立部署小服务的架构风格。",),
    )
    conn.commit()
    conn.close()
    return db_path


# ---------- judge_wiki：双 gold 空间 ----------

def test_judge_wiki_covers_both_gold_spaces():
    page_map = {"notes/rag-a.md": {"RAG"}, "notes/agent-a.md": {"智能体"}}
    # 正名型 gold（Wiki 用例）：证据路径经 page_map 映射命中
    case = {"gold": ["RAG"]}
    s = V2.judge_wiki(case, ["notes/rag-a.md"],
                      [{"n": 1, "rel_path": "notes/rag-a.md"}], page_map)
    assert s["decision_hit"] is True
    assert s["evidence_coverage"] == 1.0
    assert s["citation_accuracy"] == 1.0
    assert s["citation_self_consistent"] == 1.0
    # 路径型 gold（企业库用例）：直接命中，与 T0 基线 judge 可比
    case2 = {"gold": ["notes/rag-a.md"]}
    s2 = V2.judge_wiki(case2, ["notes/rag-a.md"],
                       [{"n": 1, "rel_path": "notes/rag-a.md"}], page_map)
    assert s2["decision_hit"] is True
    assert s2["citation_accuracy"] == 1.0
    # 反斜杠路径归一（历史库 sources 里是反斜杠）
    s3 = V2.judge_wiki(case2, ["notes\\rag-a.md"],
                       [{"n": 1, "rel_path": "notes\\rag-a.md"}], page_map)
    assert s3["decision_hit"] is True
    assert s3["citation_self_consistent"] == 1.0
    # 引用指向不相关笔记 -> 正确率 0
    s4 = V2.judge_wiki(case, ["notes/rag-a.md"],
                       [{"n": 1, "rel_path": "notes/other.md"}], page_map)
    assert s4["citation_accuracy"] == 0.0
    assert s4["citation_self_consistent"] == 0.0
    # gold 为空（库外题）-> 全零且不命中
    s5 = V2.judge_wiki({"gold": []}, ["notes/rag-a.md"], [], page_map)
    assert s5["decision_hit"] is False
    assert s5["evidence_coverage"] == 0.0


def test_gold_is_canonical_heuristic():
    assert V2._gold_is_canonical({"gold": ["大语言模型"]}) is True
    assert V2._gold_is_canonical({"gold": ["Raw/某笔记.md"]}) is False
    assert V2._gold_is_canonical({"gold": []}) is False
    assert V2._gold_is_canonical({"gold": ["报告.MD"]}) is False


def test_build_page_map_maps_page_path_and_sources(tmp_path):
    db = tmp_path / "wiki.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE pages (canonical TEXT, page_path TEXT, page_type TEXT,"
        " degree REAL, definition TEXT, aliases TEXT, links TEXT, sources TEXT)")
    conn.execute("INSERT INTO pages VALUES (?,?,?,?,?,?,?,?)",
                 ("RAG", "wiki/rag.md", "concept", 1.0, "d", "[]", "[]",
                  json.dumps(["notes/rag-a.md"])))
    conn.execute("INSERT INTO pages VALUES (?,?,?,?,?,?,?,?)",
                 ("智能体", "wiki\\agent.md", "concept", 1.0, "d", "[]", "[]",
                  json.dumps([{"rel_path": "notes\\agent-a.md", "anchor": "x"}])))
    conn.commit()
    conn.close()
    m = V2.build_page_map(db)
    assert m["wiki/rag.md"] == {"RAG"}
    assert m["notes/rag-a.md"] == {"RAG"}
    assert m["wiki/agent.md"] == {"智能体"}
    assert m["notes/agent-a.md"] == {"智能体"}


# ---------- navigator runner：离线一条龙 ----------

def test_run_navigator_case_end_to_end_offline(tmp_path):
    wiki_db = make_wiki_db(tmp_path)
    vault = make_vault(tmp_path)
    page_map = V2.build_page_map(wiki_db)
    provider = FakeProvider(script=[
        {"answers": {"start_pages": {"choices": ["RAG"]}}, "usage": {"input_tokens": 50}},
        {"answers": {"q1": {"probability": 0.9}, "q2": {"probability": 0.1},
                      "q3": {"choices": []}}, "usage": {"input_tokens": 30}},
    ])
    case = {"id": "A03", "type": "alias", "query": "检索增强生成", "gold": ["RAG"]}
    row = V2.run_navigator_case(case, provider=provider, wiki_db=wiki_db,
                                page_map=page_map, retriever=_fake_retrieve,
                                vault_root=vault, llm=_fake_llm, cfg={})
    assert row["engine"] == "navigator"
    assert row["start_pages"] == ["RAG"]
    assert row["start_hit"] is True
    assert row["hops"] >= 1
    assert row["converged"] is True
    assert row["degraded"] is False
    assert row["evidence_paths"] == ["notes/rag-a.md"]
    assert row["decision_hit"] is True
    assert row["citation_accuracy"] == 1.0
    assert "[1]" in row["answer"]
    assert row["recall_hit"] is True
    assert row["correct_refusal"] is False
    assert row["decision_tokens"]["input_tokens"] >= 50
    assert row["decision_calls"] >= 1


def test_run_navigator_case_empty_gold_counts_correct_refusal(tmp_path):
    wiki_db = make_wiki_db(tmp_path)
    vault = make_vault(tmp_path)
    page_map = V2.build_page_map(wiki_db)
    provider = FakeProvider(script=[
        {"answers": {"start_pages": {"choices": []}}, "usage": {"input_tokens": 10}},
    ])
    case = {"id": "N01", "type": "not_in_kb", "query": "量子纠缠", "gold": []}
    row = V2.run_navigator_case(case, provider=provider, wiki_db=wiki_db,
                                page_map=page_map, retriever=_fake_retrieve,
                                vault_root=vault, llm=_fake_llm, cfg={})
    # 起始页无法确定 -> navigator 降级：不产出证据、不命中
    assert row["decision_hit"] is False
    assert row["correct_refusal"] is True
    assert row["converged"] is False


# ---------- path_quality：T29 门 ----------

def test_path_quality_gates_and_navigator_only():
    rows = [
        {"engine": "navigator", "start_hit": True, "hops": 1, "converged": True,
         "read_pages": ["RAG"], "gold": ["RAG"]},
        {"engine": "navigator", "start_hit": False, "hops": 3, "converged": False,
         "read_pages": ["X", "Y"], "gold": ["RAG"]},
        {"engine": "legacy", "start_hit": None, "hops": None, "converged": True,
         "read_pages": [], "gold": []},
    ]
    q = V2.path_quality(rows)
    assert q["count"] == 2
    assert q["start_page_hit_rate"] == 0.5
    assert q["avg_hops"] == 2.0
    assert q["convergence_rate"] == 0.5
    assert q["pages_read_total"] == 3
    assert q["wrong_read_total"] == 2
    assert q["detour_rate"] == pytest.approx(2 / 3)
    assert q["gate_start_page"] is False
    assert q["gate_avg_hops"] is True
    assert q["gate_convergence"] is False
    # 非 navigator 行不参与：全 legacy -> 空
    assert V2.path_quality([{"engine": "legacy"}]) == {}


def test_correct_refusal_rate_for_not_in_kb():
    rows = [
        {"gold": [], "correct_refusal": True},
        {"gold": [], "correct_refusal": False},
        {"gold": ["RAG"], "correct_refusal": False},
    ]
    r = V2.correct_refusal_rate(rows)
    assert r["count"] == 2
    assert r["correct_refusal_rate"] == 0.5


# ---------- legacy runner：run_events 末条 result ----------

class StubAgent:
    def __init__(self, result=None):
        self.queries = []
        self.result = result

    def run_events(self, query):
        self.queries.append(query)
        yield {"type": "progress", "data": {"note": "正在检索"}}
        if self.result is not None:
            yield {"type": "result", "data": self.result}


def test_run_legacy_case_from_result_event():
    result = {
        "evidence": [{"n": 1, "rel_path": "notes/rag-a.md", "text": "……"}],
        "answer": {"text": "检索增强生成是先查资料再回答的方法。[1]",
                   "citations": [{"n": 1, "rel_path": "notes/rag-a.md"}],
                   "invalid_citation_rate": 0.0},
        "rounds": [{"round": 1}],
        "candidate_snapshot": [{"round": 0, "paths": ["RAG"]}],
        "stop_reason": "证据足够",
        "decision_api": {"calls": 2, "usage": {"input_tokens": 100, "output_tokens": 10}},
    }
    agent = StubAgent(result)
    case = {"id": "A03", "type": "alias", "query": "检索增强生成", "gold": ["RAG"]}
    row = V2.run_legacy_case(case, agent=agent, page_map={"notes/rag-a.md": {"RAG"}})
    assert agent.queries == ["检索增强生成"]
    assert row["engine"] == "legacy"
    assert row["stop_reason"] == "证据足够"
    assert row["converged"] is True
    assert row["decision_calls"] == 2
    assert row["decision_tokens"]["input_tokens"] == 100
    assert row["decision_hit"] is True
    assert row["citation_accuracy"] == 1.0
    assert row["recall_hit"] is True  # 快照 paths 原样与正名 gold 相交


def test_run_legacy_case_without_result_event():
    case = {"id": "X01", "type": "alias", "query": "q", "gold": ["RAG"]}
    row = V2.run_legacy_case(case, agent=StubAgent(), page_map={})
    assert row["stop_reason"] == "检索流程没有产出结果"
    assert row["degraded"] is True
    assert row["converged"] is False
    assert row["correct_refusal"] is True
    assert row["decision_tokens"]["input_tokens"] == 0


# ---------- cards runner ----------

def test_run_cards_case_offline(tmp_path):
    db = make_cards_db(tmp_path)
    cards = load_cards(db)
    provider = FakeProvider(script=[
        {"answers": {"b0": {"choices": ["p0"], "probabilities": {"p0": 0.98}}},
         "usage": {"input_tokens": 60}},
    ])
    case = {"id": "D01", "type": "definition", "query": "微服务是什么",
            "gold": ["notes/ms-notes.md"]}
    row = V2.run_cards_case(case, provider=provider, db_path=db, cards=cards,
                            page_map={}, llm=_cards_llm, cfg={})
    assert row["engine"] == "cards"
    assert row["decision_calls"] == 1
    assert row["converged"] is True
    assert row["degraded"] is False
    assert row["evidence_paths"] == ["notes/ms-notes.md"]
    assert row["decision_hit"] is True
    assert row["citation_accuracy"] == 1.0
    assert "[1]" in row["answer"]
    assert row["decision_tokens"]["input_tokens"] == 60
    assert row["recall_hit"] is None  # 卡片层没有候选快照


def test_run_cards_case_degraded(tmp_path):
    db = make_cards_db(tmp_path)
    cards = load_cards(db)
    provider = FakeProvider(fail=True)
    case = {"id": "D01", "type": "definition", "query": "微服务是什么",
            "gold": ["notes/ms-notes.md"]}
    row = V2.run_cards_case(case, provider=provider, db_path=db, cards=cards,
                            page_map={}, llm=_cards_llm, cfg={})
    assert row["degraded"] is True
    assert row["decision_calls"] == 0
    assert row["answer"] == ""
    assert row["evidence_paths"] == []
    assert row["correct_refusal"] is True
    assert row["decision_tokens"]["input_tokens"] == 0


def test_answer_budget_constants_match_eval_cards():
    """作答口径与 tools/eval_cards.py / cards_adapter 实测对齐：3000 token + 2 次重试。"""
    assert V2.ANSWER_MAX_TOKENS == 3000
    assert V2.ANSWER_RETRIES == 2


# ---------- 汇总复用与基线 ----------

def _summarize_row(type_):
    return {"id": "A", "type": type_, "decision_hit": True, "evidence_coverage": 1.0,
            "citation_total": 1, "citation_accuracy": 1.0,
            "citation_self_consistent": 1.0, "invalid_citation_rate": 0.0,
            "elapsed_ms": 100.0,
            "decision_tokens": {"input_tokens": 10, "output_tokens": 2},
            "answer_tokens": {"input_tokens": 20, "output_tokens": 5},
            "recall_hit": True, "gold": ["RAG"], "engine": "navigator"}


def test_summarize_groups_wiki_case_types():
    m = V2.summarize_rows([_summarize_row("alias"), _summarize_row("definition")])
    assert m["all"]["count"] == 2
    groups = {k for k in m if k != "all"}
    assert "alias" in groups          # TYPE_LABEL 扩展后 Wiki 题型能分组
    assert "definition" in groups
    assert m["alias"]["count"] == 1
    assert m["alias"]["decision_hit"] == 1.0


def test_load_baseline_shapes(tmp_path):
    # 形状一：{"metrics": {...}}（metrics_full_t0.json 风格）
    p1 = tmp_path / "b1.json"
    p1.write_text(json.dumps({"metrics": {"all": {"count": 5}}}), encoding="utf-8")
    assert V2.load_baseline(p1) == {"all": {"count": 5}}
    # 形状二：eval_baseline 包装（baseline_before.json 风格）
    p2 = tmp_path / "b2.json"
    p2.write_text(json.dumps({"eval_baseline": {"full_run_reproduced":
                                      {"metrics": {"all": {"count": 7}}}}}), encoding="utf-8")
    assert V2.load_baseline(p2)["all"]["count"] == 7
    # 形状三：summarize 直出
    p3 = tmp_path / "b3.json"
    p3.write_text(json.dumps({"all": {"count": 3}}), encoding="utf-8")
    assert V2.load_baseline(p3)["all"]["count"] == 3
    # 文件不存在 -> 空 dict
    assert V2.load_baseline(tmp_path / "nope.json") == {}
    assert V2.load_baseline(None) == {}

# ---------- W19：库内/库外分桶（metrics.all 的子桶）----------

def _bucket_row(gold, citation=1.0, refusal=False, decision=True, hit=None):
    """一题最小行：gold 空 = 库外题，correct_refusal 表示是否正确拒答。"""
    return {"id": "X", "type": "alias" if gold else "not_in_kb",
            "decision_hit": decision, "evidence_coverage": 1.0,
            "citation_total": 1, "citation_accuracy": citation,
            "citation_hit": (citation > 0) if hit is None else hit,
            "citation_self_consistent": citation, "invalid_citation_rate": 0.0,
            "elapsed_ms": 100.0, "gold": gold, "correct_refusal": refusal,
            "decision_tokens": {"input_tokens": 10, "output_tokens": 2},
            "answer_tokens": {"input_tokens": 20, "output_tokens": 5},
            "recall_hit": True if gold else None, "engine": "navigator"}


def test_bucket_metrics_splits_in_kb_and_not_in_kb():
    rows = [_bucket_row(["RAG"], 1.0), _bucket_row(["Agent"], 0.5),
            _bucket_row([], 0.0, True), _bucket_row([], 0.0, False)]
    b = V2.bucket_metrics(rows)
    in_kb, nik = b["in_kb"], b["not_in_kb"]
    assert in_kb["count"] == 2 and in_kb["correctness_metric"] == "citation_accuracy"
    assert in_kb["citation_accuracy"] == pytest.approx(0.75)
    assert in_kb["decision_hit"] == 1.0
    assert nik["count"] == 2 and nik["correctness_metric"] == "correct_refusal_rate"
    assert nik["correct_refusal_rate"] == 0.5
    assert nik["answered_rate"] == pytest.approx(0.5)


def test_bucket_metrics_keeps_old_all_caliber():
    rows = [_bucket_row(["RAG"], 1.0), _bucket_row(["Agent"], 0.0),
            _bucket_row([], 0.0, True), _bucket_row([], 0.0, True)]
    metrics = {"all": dict(V2.summarize_rows(rows)["all"])}
    metrics["all"].update(V2.bucket_metrics(rows))   # 与 main() 同一写法
    allm = metrics["all"]
    # 旧口径保留：库外题的 0 分仍在分母里（历史对照用）
    assert allm["count"] == 4
    assert allm["citation_accuracy"] == pytest.approx(0.25)
    # 新口径：库内 0.5、库外 100% 拒答 —— 与上面的 0.25 不可混比
    assert allm["in_kb"]["citation_accuracy"] == pytest.approx(0.5)
    assert allm["not_in_kb"]["correct_refusal_rate"] == 1.0


def test_bucket_metrics_empty_bucket_is_none():
    assert V2.bucket_metrics([_bucket_row(["RAG"])])["not_in_kb"] is None
    assert V2.bucket_metrics([_bucket_row([], 0.0, True)])["in_kb"] is None
    assert V2.bucket_metrics([]) == {"in_kb": None, "not_in_kb": None}


def test_render_markdown_uses_bucket_table():
    rows = [_bucket_row(["RAG"], 1.0), _bucket_row([], 0.0, True)]
    metrics = {"all": dict(V2.summarize_rows(rows)["all"])}
    metrics["all"].update(V2.bucket_metrics(rows))
    md = V2.render_markdown(rows, metrics, {}, V2.correct_refusal_rate(rows), {},
                            "navigator", {"cases": "c.json", "wiki_db": "w", "db": "d"})
    assert "## 分桶指标（库内 / 库外分母分离）" in md
    assert "| 库内（gold 非空） | 1 | 100.0% | 100.0% |" in md
    assert "| 库外（gold 空） | 1 | — | — | — | — | — | 100.0% |" in md
    assert "不可直接混比" in md
    # 旧 all 口径表格保留但已标注，不与分桶表混比
    assert "## 与基线对比（all 口径，含库外题分母）" in md

def test_bucket_metrics_reports_hit_rate_and_precision():
    """W20 批 2b：in_kb 同时报 hit 率（交集非空即 1）与精确率（逐条严格）。"""
    rows = [_bucket_row(["RAG"], 1.0),                      # 全对
            _bucket_row(["Agent"], 0.5, hit=True),          # A04 型：引两条一条对
            _bucket_row(["Skill"], 0.0, hit=False)]         # 全错
    in_kb = V2.bucket_metrics(rows)["in_kb"]
    assert in_kb["citation_hit_rate"] == pytest.approx(2 / 3)
    assert in_kb["citation_accuracy"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert in_kb["citation_precision"] == in_kb["citation_accuracy"]


def test_bucket_metrics_hit_rate_derived_from_old_rows():
    """历史行没有 citation_hit：用「精确率 > 0」回推（v5 三题手算）。"""
    rows = [_bucket_row(["A04"], 0.5), _bucket_row(["B08"], 0.5),
            _bucket_row(["C01"], 0.667), _bucket_row(["B06"], 0.0)]
    for r in rows:
        r.pop("citation_hit")
    in_kb = V2.bucket_metrics(rows)["in_kb"]
    # 三条都至少有一条引用落在 gold -> 3/4；B06 一条没对 -> 0
    assert in_kb["citation_hit_rate"] == pytest.approx(0.75)
    assert in_kb["citation_accuracy"] == pytest.approx((0.5 + 0.5 + 0.667 + 0.0) / 4)


def test_judge_wiki_sets_citation_hit():
    """judge_wiki 直接产 citation_hit：引两条一条对 -> hit True、精确率 0.5。"""
    case = {"gold": ["RAG"]}
    page_map = {}
    cites = [{"n": 1, "rel_path": "RAG"}, {"n": 2, "rel_path": "无关页"}]
    score = V2.judge_wiki(case, ["RAG"], cites, page_map)
    assert score["citation_hit"] is True
    assert score["citation_accuracy"] == pytest.approx(0.5)
    # 无引用 -> hit False（不是 None，否则分桶求和会崩）
    empty = V2.judge_wiki(case, [], [], page_map)
    assert empty["citation_hit"] is False

def test_looks_like_refusal_detects_explicit_insufficient_answer():
    """W20 D02：证据非空但答案自述「没有关于…」——同样算正确拒答。"""
    assert V2.looks_like_refusal("知识库未找到足够依据：现有证据中没有关于考驾照的内容。")
    assert V2.looks_like_refusal("现有证据中未找到足够依据。")
    assert not V2.looks_like_refusal("RAG 是检索增强生成，先检索再生成。[1]")
    assert not V2.looks_like_refusal("")
