# -*- coding: utf-8 -*-
# ============== 测试：建库编排的增量与费用估算 ==============
# 对应这轮定的三条：
#   1. 调用大模型前能估出费用（不打招呼就花钱是不行的）
#   2. 笔记内容没变就不重跑精筛（用内容哈希判断，不用修改时间）
#   3. 一条命令跑完，产出页面和索引
#
# 全部离线：collect / refine_terms 都被替换掉，不调模型。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_build.py -q

import pytest

from kb_ingest import build as B
from kb_ingest.refine import RefineStats
from kb_ingest.schema import RefinedGroup, TermCandidate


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
    """把抽词和精筛换成本地假实现，其余（渲染、索引）走真实代码。"""
    calls = {"refine": 0}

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

    monkeypatch.setattr(B, "collect", fake_collect)
    monkeypatch.setattr(B, "refine_terms", fake_refine)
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
