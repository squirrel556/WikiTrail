# -*- coding: utf-8 -*-
"""证据池选择的接缝测试：只用公开函数 select_evidence，不碰内部协作者。

背景（企业库实测）：证据池是 fused 的前 EVIDENCE_TOP_N 条，页面级命中一次就能带进十几页
同分条目。问「开票分布在哪些文档里」时，「文档」一词命中 25 个标题（都是「…技术架构设计
文档」这类 H1 后缀），前 5 条证据全是同分无关页，真正的金标页排在 fused 第 6~10 却进不了池。
修法：类别词（词只占标题一小截）最多占 1 个证据位；主题词（清单/设计文档全名）不限。
"""

from kb_search.compose import EVIDENCE_SAME_TERM_MAX, select_evidence
from kb_search.fuse import TITLE_GENERIC_RATIO
import pytest

# W10 测试分账：本文件属于 RAG 线（kb_search 包/kb_answer/kb_agent）。
pytestmark = pytest.mark.rag_line


def _hit(rel_path, match_type="标题", term=None, title="", is_evidence=True, generic=None):
    """造一条 fused 条目（字段与 fuse() 输出保持一致的最小集合）。"""
    shown_title = title or rel_path.split("/")[-1]
    if generic is None:
        # 默认按真实规则判定：词占标题比例低于阈值的才记为类别词
        generic = [term] if (term and len(term) / max(len(shown_title), 1) < TITLE_GENERIC_RATIO) else []
    generic_terms = generic
    return {
        "rel_path": rel_path,
        "title": shown_title,
        "match_type": match_type,
        "term": term,
        "terms": [] if term is None else [term],
        "generic_terms": generic_terms,
        "is_evidence": is_evidence,
        "start_line": 1,
    }


def test_generic_class_suffix_term_takes_one_slot_only():
    # 「文档」是类别后缀（2 / 17 = 0.12 < 0.34），五篇同分页只能进一条证据
    hits = [_hit("Raw/a.md", title="中国中车ERP系统项目技术架构设计文档", term="文档"),
            _hit("Raw/b.md", title="中国中铁数字孪生平台来往账目文档", term="文档"),
            _hit("Raw/c.md", title="中国航发风控系统项目验收文档", term="文档"),
            _hit("Raw/d.md", title="中国银行数据中台技术架构设计文档", term="文档"),
            _hit("Raw/e.md", title="中粮集团项目管理系统技术架构设计文档", term="文档")]
    picked = select_evidence(hits, 5)
    assert len(picked) == EVIDENCE_SAME_TERM_MAX == 1
    assert picked[0]["rel_path"] == "Raw/a.md"


def test_topic_term_keeps_every_page():
    # 「项目人员清单」占标题大半（6 / 11 = 0.55 > 0.34），清单类问题本来就要列多篇
    hits = [_hit("Raw/a.md", title="中国航天项目人员清单", term="项目人员清单"),
            _hit("Raw/b.md", title="中国石油项目人员清单", term="项目人员清单"),
            _hit("Raw/c.md", title="中国石化项目人员清单", term="项目人员清单"),
            _hit("Raw/d.md", title="中国联通项目人员清单", term="项目人员清单")]
    assert len(select_evidence(hits, 5)) == 4


def test_generic_pages_yield_to_text_and_semantic_entries():
    hits = [_hit("Raw/junk1.md", title="中国中车ERP系统项目技术架构设计文档", term="文档"),
            _hit("Raw/junk2.md", title="中国中铁数字孪生平台来往账目文档", term="文档"),
            _hit("Raw/gold.md", match_type="语义", term=None, title="开票"),
            _hit("Raw/gold2.md", match_type="全文精确", term=None, title="开票流程")]
    picked = select_evidence(hits, 3)
    assert [h["rel_path"] for h in picked] == ["Raw/junk1.md", "Raw/gold.md", "Raw/gold2.md"]


def test_non_evidence_pages_and_limit_are_respected():
    hits = [_hit("Wiki/index.md", is_evidence=False, match_type="语义"),
            _hit("Raw/gold.md", match_type="语义"),
            _hit("Raw/gold2.md", match_type="语义"),
            _hit("Raw/gold3.md", match_type="语义")]
    assert [h["rel_path"] for h in select_evidence(hits, 2)] == ["Raw/gold.md", "Raw/gold2.md"]


def test_legacy_entries_without_generic_terms_still_capped():
    # 老结构（只有 term/title 没有 generic_terms）走兜底：按词占标题比例现算
    hits = [_hit("Raw/a.md", title="中国中车ERP系统项目技术架构设计文档", term="文档", generic=[]),
            _hit("Raw/b.md", title="中国中铁数字孪生平台来往账目文档", term="文档", generic=[])]
    hits[0]["terms"] = ["文档"]
    hits[1]["terms"] = ["文档"]
    assert len(select_evidence(hits, 5)) == 1


def test_threshold_sits_between_class_suffix_and_topic_words():
    # 阈值本身的边界：类别后缀 0.12 被判为泛词，主题词全名 0.55 不被判
    assert 2 / 17 < TITLE_GENERIC_RATIO < 6 / 11
