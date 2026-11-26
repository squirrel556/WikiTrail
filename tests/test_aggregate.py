# -*- coding: utf-8 -*-
# ============== 测试：按词聚合的行为契约 ==============
# 对应 TICKETS T3 的验收项：
#   - 跨文档频次要累加
#   - 频次 < 2 的词丢弃
#   - 每个词 contexts ≤ 20 条、每条 ≤ 200 字、每条含该词
#   - 两路候选并集去重（同名只留一条）
#   - 词典外的词（newterms 那路）能被收进来
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_aggregate.py -q

from kb_ingest.aggregate import collect
from kb_ingest.schema import TermCandidate
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line

# 语料设计说明：
#   「虎符中台」是虚构的自研系统名，jieba 词典里没有，只能靠 newterms 那路捞出来。
#   它出现 5 次、左右邻居各不相同（了/的/到/句首，系统/支持/已/之/负），
#   左右熵足够高，能被新词发现接受。
#   其余句子是稀释文本：term 占比越低，凝固度（互信息）越高，才过得了阈值 10。
DOC_A = """我们上线了虎符中台系统，权限统一管理。
虎符中台支持多租户隔离。
旧的虎符中台已经在去年下线。
迁移到虎符中台之后，鉴权链路短了一半。
虎符中台负责权限与审计。
另外，微服务架构改造也在推进，容器化部署已经完成，告警系统接入了统一平台。
"""

DOC_B = """微服务架构改造的第二步是容器化部署。
容器化部署完成后，告警系统才能真正生效。
这一轮微服务改造持续了三个月。
"""


def test_frequency_accumulates_across_documents():
    """同一个词出现在两篇笔记里，频次必须累加，不能各算各的。"""
    terms = collect([("a.md", DOC_A), ("b.md", DOC_B)])
    assert "微服务" in terms
    # DOC_A 里 1 次（结尾那句）、DOC_B 里 2 次，合计 3
    assert terms["微服务"].frequency == 3


def test_single_occurrence_is_dropped():
    """只出现一次的词不进结果——否则等于把噪音全送给 LLM。"""
    terms = collect([("a.md", "这里只有一个绛紫色。另外容器化部署很重要，容器化部署已经完成。")])
    assert "绛紫色" not in terms
    assert "容器化" in terms


def test_unknown_term_is_discovered_by_statistics():
    """词典外的新词（虎符中台）必须能被收进来，这是 T2 两路并集的意义。"""
    terms = collect([("a.md", DOC_A)])
    assert "虎符中台" in terms, f"没捞到虎符中台，实际收进：{list(terms)[:20]}"
    assert terms["虎符中台"].frequency == 5


def test_contexts_are_capped_and_contain_term():
    """每段上下文不超过 200 字，且必须包含该词本身（否则没法判断词义）。"""
    body = "。".join(f"第{i}段讲微服务架构改造的具体做法和注意事项" for i in range(30))
    terms = collect([("a.md", body)])
    cand = terms["微服务"]
    assert len(cand.contexts) <= 20
    for snippet in cand.contexts:
        assert len(snippet) <= 200, f"上下文超长：{len(snippet)} 字"
        assert "微服务" in snippet


def test_contexts_have_no_duplicates():
    """重复的上下文没有信息量，不该占名额。"""
    body = "微服务架构改造" * 30
    terms = collect([("a.md", body)])
    ctx = terms["微服务"].contexts
    assert len(ctx) == len(set(ctx))


def test_no_duplicate_keys_across_two_paths():
    """两路候选都命中的词只能有一条记录——dict 的键天然去重，这里验证没有被拆成两条。"""
    terms = collect([("a.md", DOC_A), ("b.md", DOC_B)])
    assert list(terms).count("微服务") == 1


def test_empty_input_returns_empty():
    """空输入不能抛异常——拖一个空文件夹进来应该是"没东西可建"，不是崩溃。"""
    assert collect([]) == {}
    assert collect([("a.md", "   "), ("b.md", "")]) == {}


def test_result_is_sorted_by_frequency():
    """结果按频次降序，T4 才能"先判高频词"。"""
    terms = collect([("a.md", DOC_A), ("b.md", DOC_B)])
    freqs = [c.frequency for c in terms.values()]
    assert freqs == sorted(freqs, reverse=True)


def test_returns_term_candidate_models():
    """返回的必须是 coreSchema 里的模型，不是裸 dict——否则 T4 拿到的字段没人保证。"""
    terms = collect([("a.md", DOC_A)])
    assert all(isinstance(v, TermCandidate) for v in terms.values())
