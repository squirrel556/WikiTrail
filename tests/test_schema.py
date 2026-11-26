# -*- coding: utf-8 -*-
# ============== 测试：schema 的行为契约 ==============
# 这个文件测的不是「代码能跑」，而是「契约真的会拦住错误数据」。
# 每一条 test 对应一个真实发生过的坏输出（或极易发生的坏输出）,
# 谁把 schema 改松了，这里会立刻红。
#
# W4 起 WikiPage 换了身份：从「没人用的落盘模型」变成 generate 的输出契约
# （综述/要点/链接说明），RefinedTerm 已删除（生产零引用，判定职责归 RefinedGroup）。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_schema.py -q

import pytest
from pydantic import ValidationError

from kb_ingest.schema import EvidenceRef, LinkNote, RefinedGroup, TermCandidate, WikiPage

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


# ---------------- RefinedGroup：精筛判定的硬校验 ----------------
# （基础校验的细节在 test_refine.py；这里只保 json-schema 暴露枚举这一条，
#   因为提示词字段说明是从这份 schema 生成的——两份定义必然会漂。）

def test_json_schema_exposes_enum_for_prompt():
    """提示词里的字段说明由模型生成，不再手写一份。"""
    schema = RefinedGroup.model_json_schema()
    type_schema = schema["properties"]["type"]
    enum_values = type_schema.get("enum")
    if enum_values is None:
        enum_values = next(b["enum"] for b in type_schema["anyOf"] if "enum" in b)
    assert enum_values == ["concept", "entity"]


def test_group_canonical_rejects_path_separator():
    """canonical 会变成文件名，路径分隔符必须硬拦。"""
    with pytest.raises(ValidationError):
        RefinedGroup(canonical="a/b", aliases=[], type="concept",
                     definition="x", confidence=0.9)


def test_group_sources_default_empty_and_cleaned():
    """W6：sources 默认空（refine 看不到文件名，不产出），传入时清洗去重——同 aliases/links。"""
    g = RefinedGroup(canonical="RAG", type="concept", definition="d", confidence=0.9)
    assert g.sources == []
    g2 = RefinedGroup(canonical="RAG", type="concept", definition="d", confidence=0.9,
                      sources=["notes/a.md", "notes/a.md", "  ", "notes/b.md"])
    assert g2.sources == ["notes/a.md", "notes/b.md"]


# ---------------- TermCandidate：本地候选词 ----------------

def test_candidate_rejects_zero_frequency():
    """频次至少为 1。0 频次说明聚合阶段出了 bug，不该静默流到 LLM 那里。"""
    with pytest.raises(ValidationError):
        TermCandidate(term="微服务", frequency=0)


def test_candidate_keeps_blank_contexts_out():
    c = TermCandidate(term="告警", frequency=122, contexts=["  ", "……触发告警……", "……告警收敛……"])
    assert c.contexts == ["……触发告警……", "……告警收敛……"]


# ---------------- WikiPage：generate 输出的正文契约（W4） ----------------

def test_page_canonical_cannot_escape_directory():
    """canonical 会直接变成 <canonical>.md，含路径分隔符就能写到目录外面。

    正常流程 canonical 来自已校验的 RefinedGroup，但这份契约也会从缓存 JSON
    model_validate 回来——缓存被手改或串库时，这是最后一道墙。
    """
    with pytest.raises(ValidationError):
        WikiPage(canonical="../etc/passwd")
    with pytest.raises(ValidationError):
        WikiPage(canonical="a\\b")


def test_page_canonical_blank_is_rejected():
    with pytest.raises(ValidationError):
        WikiPage(canonical="   ")


def test_summary_is_capped_by_sentence_not_half_sentence():
    """超 150 字时按句号截断，绝不留半句（断头句读起来像页面坏了）。"""
    long = "这是第一句话。这是第二句话。" + "这是一句很长很长的话，" * 30 + "这是收尾。"
    p = WikiPage(canonical="RAG", summary=long)
    assert len(p.summary) <= 150
    assert p.summary.endswith("。")
    assert not p.summary.endswith("，")          # 不能停在逗号上


def test_summary_short_is_kept_as_is():
    p = WikiPage(canonical="RAG", summary="  检索增强生成。  ")
    assert p.summary == "检索增强生成。"


def test_link_note_is_trimmed_to_50():
    """链接说明只是路标，写长了会喧宾夺主。超 50 字直接截断。"""
    long = "这一页讲检索增强生成，与本文的向量召回互为补充，" * 3
    n = LinkNote(target="RAG", note=long)
    assert len(long) > 50                    # 前提：输入确实超长
    assert len(n.note) == 50
    short = LinkNote(target="RAG", note="与向量召回互补。")
    assert short.note == "与向量召回互补。"          # 不超长就原样保留


def test_points_drop_blank_entries():
    p = WikiPage(canonical="RAG", points=["  ", "要点（来源 [1]）", "", "  另一条  "])
    assert p.points == ["要点（来源 [1]）", "另一条"]


def test_sources_strip_dedupe_keep_order():
    """页面上的 [n] 靠这个列表对照——顺序乱了引用就指错文章。"""
    p = WikiPage(canonical="RAG", sources=[" a.md ", "a.md", "b.md", ""])
    assert p.sources == ["a.md", "b.md"]


def test_evidence_ref_requires_source():
    """片段出处必须有笔记名；行号缺省 0（老缓存没有这个字段）。"""
    ref = EvidenceRef(source=" a.md ", line=12)
    assert ref.source == "a.md" and ref.line == 12
    assert EvidenceRef(source="a.md").line == 0
    with pytest.raises(ValidationError):
        EvidenceRef(source="   ")


def test_default_page_is_definition_only():
    """只给 canonical 就能建页：没有正文时 render 会退回一句话定义。"""
    p = WikiPage(canonical="RAG")
    assert p.summary == "" and p.points == [] and p.link_notes == [] and p.sources == []
    assert p.evidence == []
