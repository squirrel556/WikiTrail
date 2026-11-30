# -*- coding: utf-8 -*-
# ============== 测试：建库编排的增量与费用估算 ==============
# 对应这轮定的三条：
#   1. 调用大模型前能估出费用（不打招呼就花钱是不行的）
#   2. 笔记内容没变就不重跑精筛（用内容哈希判断，不用修改时间）
#   3. 一条命令跑完，产出页面和索引
#
# 全部离线：collect / refine_terms / generate_pages 都被替换掉，不调模型。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_build.py -q

import sqlite3

import pytest

from kb_ingest import build as B
from kb_ingest.generate import GenerateStats
from kb_ingest.refine import RefineStats
from kb_ingest.schema import EvidenceRef, RefinedGroup, TermCandidate, WikiPage

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _silent(*_a, **_kw):
    """吞掉进度输出，测试里不需要打印。"""


def test_estimate_cost_scales_with_terms():
    in_tok, out_tok, cost = B.estimate_cost(1000)
    assert in_tok == 224_000 and out_tok == 200_000
    assert 0.5 < cost < 1.5          # 千词量级，一元以内


def test_fingerprint_ignores_nothing_but_content():
    a = [("b.md", "内容一"), ("a.md", "内容二")]
    assert B._fingerprint(a) == B._fingerprint(list(a))          # 同样内容同指纹
    changed = [("b.md", "内容一"), ("a.md", "内容二改")]
    assert B._fingerprint(a) != B._fingerprint(changed)          # 改一个字就变


def test_fingerprint_is_order_independent():
    """文件顺序变了（换个系统遍历顺序不同）不该导致重跑。"""
    a = [("x.md", "一"), ("y.md", "二")]
    b = [("y.md", "二"), ("x.md", "一")]
    assert B._fingerprint(a) == B._fingerprint(b)


@pytest.fixture
def fake_pipeline(monkeypatch):
    """把抽词、精筛、正文生成换成本地假实现，其余（渲染、索引）走真实代码。

    W4 起正文生成默认开，不打桩的话旧测试会真调模型。
    """
    calls = {"refine": 0, "generate": 0}

    def fake_collect(_notes):
        return {
            "甲": TermCandidate(term="甲", frequency=5, contexts=["甲在这里出现"]),
            "乙": TermCandidate(term="乙", frequency=3, contexts=["乙在这里出现"]),
        }

    def fake_refine(terms, **_kw):
        calls["refine"] += 1
        groups = {
            t: RefinedGroup(canonical=t, aliases=[], type="concept",
                            definition=f"{t}的定义", links=[], confidence=0.9)
            for t in terms
        }
        return groups, RefineStats(batches=1, ok_batches=1, kept=len(groups))

    def fake_generate(groups, _notes, **_kw):
        calls["generate"] += 1
        pages = {
            g.canonical: WikiPage(
                canonical=g.canonical,
                summary=f"{g.canonical}的综述，两句话。",
                points=["甲的要点（来源 [1]）"],
                link_notes=[],
                sources=["n1.md"],
                evidence=[EvidenceRef(source="n1.md", line=5)],
            )
            for g in groups.values()
        }
        stats = GenerateStats(pages=len(pages), with_summary=len(pages))
        return pages, stats

    monkeypatch.setattr(B, "collect", fake_collect)
    monkeypatch.setattr(B, "refine_terms", fake_refine)
    monkeypatch.setattr(B, "generate_pages", fake_generate)
    return calls


def test_build_produces_pages_and_index(tmp_path, fake_pipeline):
    src = tmp_path / "notes"
    src.mkdir()
    (src / "n1.md").write_text("甲和乙都在这篇笔记里。", encoding="utf-8")

    out = src / "_wiki"
    stats = B.build(src, out, yes=True, db_path=tmp_path / "idx.db",
                    work_dir=tmp_path / "work", progress=_silent)

    assert stats.pages == 2
    assert (out / "概念" / "甲.md").exists()
    assert (tmp_path / "idx.db").exists()
    assert stats.index_pages == 2


def test_second_build_reuses_cache(tmp_path, fake_pipeline):
    """内容没变时第二次不该再调模型——这是增量的核心承诺。"""
    src = tmp_path / "notes"
    src.mkdir()
    (src / "n1.md").write_text("甲和乙都在这篇笔记里。", encoding="utf-8")

    kwargs = dict(yes=True, db_path=tmp_path / "idx.db",
                  work_dir=tmp_path / "work", progress=_silent)
    B.build(src, src / "_wiki", **kwargs)
    assert fake_pipeline["refine"] == 1

    stats = B.build(src, src / "_wiki", **kwargs)
    assert stats.reused is True
    assert fake_pipeline["refine"] == 1          # 没有第二次调用


def test_content_change_triggers_rebuild(tmp_path, fake_pipeline):
    """笔记改过就必须重跑，否则页面永远停在旧内容。"""
    src = tmp_path / "notes"
    src.mkdir()
    (src / "n1.md").write_text("甲和乙都在这篇笔记里。", encoding="utf-8")

    kwargs = dict(yes=True, db_path=tmp_path / "idx.db",
                  work_dir=tmp_path / "work", progress=_silent)
    B.build(src, src / "_wiki", **kwargs)
    (src / "n1.md").write_text("甲和乙都在这篇笔记里，另外补了一句。", encoding="utf-8")

    stats = B.build(src, src / "_wiki", **kwargs)
    assert stats.reused is False
    assert fake_pipeline["refine"] == 2


def test_rebuild_flag_forces_rerun(tmp_path, fake_pipeline):
    src = tmp_path / "notes"
    src.mkdir()
    (src / "n1.md").write_text("甲和乙都在这篇笔记里。", encoding="utf-8")

    kwargs = dict(yes=True, db_path=tmp_path / "idx.db",
                  work_dir=tmp_path / "work", progress=_silent)
    B.build(src, src / "_wiki", **kwargs)
    B.build(src, src / "_wiki", rebuild=True, **kwargs)
    assert fake_pipeline["refine"] == 2


def test_empty_source_raises(tmp_path):
    src = tmp_path / "empty"
    src.mkdir()
    with pytest.raises((SystemExit, Exception)):
        B.build(src, src / "_wiki", yes=True, work_dir=tmp_path / "w", progress=_silent)


# ---------- W4：正文生成阶段（--with-bodies，默认开） ----------

def test_bodies_rendered_into_pages(tmp_path, fake_pipeline):
    """默认开：页面正文用综述，不再只有一句话定义。"""
    src = tmp_path / "notes"
    src.mkdir()
    (src / "n1.md").write_text("甲和乙都在这篇笔记里。", encoding="utf-8")

    out = src / "_wiki"
    stats = B.build(src, out, yes=True, db_path=tmp_path / "idx.db",
                    work_dir=tmp_path / "work", progress=_silent)

    assert stats.bodies == 2
    assert fake_pipeline["generate"] == 1
    body = (out / "概念" / "甲.md").read_text(encoding="utf-8")
    assert "甲的综述，两句话。" in body          # 综述进了正文
    assert "（第 5 行）" in body                # 来源笔记按片段编号，[1] 有处可查
    assert (tmp_path / "work" / "page_contents.json").exists()

    # W5：综述同时写进索引库 pages.summary，navigator 读页摘要靠它
    # W6：来源笔记回填进 RefinedGroup.sources，pages.sources 由此变真
    import json
    import sqlite3
    conn = sqlite3.connect(tmp_path / "idx.db")
    row = conn.execute("SELECT summary, sources FROM pages WHERE canonical = '甲'").fetchone()
    conn.close()
    assert row and row[0] == "甲的综述，两句话。"
    assert json.loads(row[1]) == ["n1.md"]          # 来源 = 提到「甲」的笔记


def test_bodies_cached_across_builds(tmp_path, fake_pipeline):
    """笔记没变时正文也复用——第二次构建不再调生成模型。"""
    src = tmp_path / "notes"
    src.mkdir()
    (src / "n1.md").write_text("甲和乙都在这篇笔记里。", encoding="utf-8")

    kwargs = dict(yes=True, db_path=tmp_path / "idx.db",
                  work_dir=tmp_path / "work", progress=_silent)
    B.build(src, src / "_wiki", **kwargs)

    stats = B.build(src, src / "_wiki", **kwargs)
    assert stats.bodies_reused is True
    assert fake_pipeline["generate"] == 1        # 没有第二次调用


def test_bodies_gate_asks_before_spending(tmp_path, fake_pipeline, monkeypatch):
    """组缓存命中（精筛门已过）但正文缓存缺失时，generate 有自己的费用门。

    回答 n → SystemExit，不花钱、不写半成品。这是 W4 独立费用门的意义：
    第二次带正文的构建不能蹭第一次的确认。
    """
    src = tmp_path / "notes"
    src.mkdir()
    (src / "n1.md").write_text("甲和乙都在这篇笔记里。", encoding="utf-8")

    kwargs = dict(yes=True, db_path=tmp_path / "idx.db",
                  work_dir=tmp_path / "work", progress=_silent)
    B.build(src, src / "_wiki", **kwargs)          # 第一次：建好组与正文

    (tmp_path / "work" / "page_contents.json").unlink()   # 模拟正文缓存丢失
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")

    with pytest.raises(SystemExit):
        B.build(src, src / "_wiki", yes=False, **{k: v for k, v in kwargs.items() if k != "yes"})
    assert fake_pipeline["generate"] == 1        # 门拦住了，没调模型


def test_bodies_all_fail_aborts(tmp_path, fake_pipeline, monkeypatch):
    """正文全部失败必须中止，不许静默产出一库没正文的页面（红线：不静默失败）。"""
    src = tmp_path / "notes"
    src.mkdir()
    (src / "n1.md").write_text("甲和乙都在这篇笔记里。", encoding="utf-8")

    def dead_generate(_groups, _notes, **_kw):
        stats = GenerateStats(pages=0, failures=[
            {"term": "甲", "error": "连接超时"},
            {"term": "乙", "error": "连接超时"},
        ])
        return {}, stats

    monkeypatch.setattr(B, "generate_pages", dead_generate)
    with pytest.raises(SystemExit):
        B.build(src, src / "_wiki", yes=True, db_path=tmp_path / "idx.db",
                work_dir=tmp_path / "work", progress=_silent)


def test_no_bodies_flag_keeps_old_behavior(tmp_path, fake_pipeline):
    """--no-bodies：跳过生成阶段，页面退回一句话定义，不调模型。"""
    src = tmp_path / "notes"
    src.mkdir()
    (src / "n1.md").write_text("甲和乙都在这篇笔记里。", encoding="utf-8")

    out = src / "_wiki"
    stats = B.build(src, out, yes=True, with_bodies=False,
                    db_path=tmp_path / "idx.db", work_dir=tmp_path / "work",
                    progress=_silent)

    assert stats.bodies == 0
    assert fake_pipeline["generate"] == 0
    assert not (tmp_path / "work" / "page_contents.json").exists()
    body = (out / "概念" / "甲.md").read_text(encoding="utf-8")
    assert "甲的综述" not in body                # 没有综述，只有定义
    assert "甲的定义" in body

# ---------------- W16 修复 3：canonical 变更表（验收钩子） ----------------


def test_snapshot_page_keys_reads_aliases(tmp_path):
    """重建前快照：canonical → aliases，供重建后对照页名漂移。"""
    db = tmp_path / "snap.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE pages (canonical TEXT PRIMARY KEY, aliases TEXT)")
    conn.executemany("INSERT INTO pages VALUES (?,?)",
                     [("甲", '["乙"]'), ("丙", "[]")])
    conn.commit()
    conn.close()
    keys = B._snapshot_page_keys(db)
    assert keys == {"甲": ["乙"], "丙": []}
    assert B._snapshot_page_keys(tmp_path / "missing.db") == {}


def test_canonical_drift_classifies_renamed_and_unknown():
    """旧名进新组 aliases = 改名（可接受）；既不在 canonical 也不在 aliases = 纯消失。"""
    old = {"甲": ["乙"], "丙": [], "丁": []}
    groups = {
        "乙": RefinedGroup(canonical="乙", aliases=["甲"], type="concept",
                           definition="x", links=[], confidence=0.9),
        "丁": RefinedGroup(canonical="丁", aliases=[], type="concept",
                           definition="y", links=[], confidence=0.9),
    }
    drift = B._canonical_drift(old, groups)
    assert {r["old"]: r["status"] for r in drift} == {"甲": "renamed", "丙": "unknown"}
    assert [r for r in drift if r["old"] == "甲"][0]["new"] == "乙"
    assert B._canonical_drift({}, groups) == []


def test_refine_progress_line_shows_failed_batches():
    """W21：进度行必须报出失败批与丢了多少词，不能只报「批全成」。"""
    from kb_ingest.refine import RefineStats

    ok = RefineStats(batches=4, ok_batches=4)
    assert B._refine_progress_line(10, ok) == '精筛完成：10 组（4/4 批成功，0 批失败）'

    bad = RefineStats(batches=85, ok_batches=24, failed_batches=61, failed_terms=1007)
    line = B._refine_progress_line(287, bad)
    assert '24/85 批成功' in line and '61 批失败含 1007 词' in line