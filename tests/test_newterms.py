"""测试：无监督新词发现的行为契约。

对应 TICKETS 里 T2 补充项的验收，另外三条是实装时被真实语料打出来的问题：
  - 英文碎片：agent 被切出 gent(705 次)，把真词全挤下去
  - 2 字候选：差集之后剩下的 2 字串几乎全是跨词边界组合（帮你/里的/都能）
  - 排序：用左右熵排序会让虚词组合霸榜，熵只能当门槛

运行：.venv\\Scripts\\python.exe -m pytest tests/test_newterms.py -q
"""
from kb_ingest.newterms import discover_terms
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line

# 语料要保证目标词出现足够多次，否则连频次门槛都过不去。
# 「微服务」在 jieba 默认词典里会被切成「微 + 服务」，
# 这正是我们要它自己长出来的场景。
CORPUS = [
    "微服务架构改造的第一步，是把单体应用按业务边界拆成微服务。",
    "微服务之间通过接口通信，微服务的好处是可以独立部署。",
    "我们这次微服务改造重点是容器化，容器化之后微服务的发布更简单。",
    "容器化部署解决了环境不一致的问题，微服务的扩容也更快了。",
]


def terms_of(corpus, **kwargs):
    return [t["term"] for t in discover_terms(corpus, **kwargs)]


def test_finds_word_that_jieba_splits():
    """「微服务」必须能被捞出来——这是整套方法存在的理由。"""
    found = terms_of(CORPUS)
    assert "微服务" in found, f"没发现「微服务」，实际前 10 个是 {found[:10]}"


def test_respects_known_words():
    """传了已知词表就必须剔除，否则输出等于把词典重新发现一遍。"""
    found = terms_of(CORPUS, known={"微服务", "容器化"})
    assert "微服务" not in found
    assert "容器化" not in found


def test_never_returns_two_char_candidates():
    """净增量里不留 2 字候选。

    原因不是"2 字不好"，而是差集之后剩下的 2 字串必然是跨词边界拼的
    （帮你、里的、都能），真词早就被 jieba 认走了。
    """
    found = terms_of(CORPUS, known=set())
    assert all(len(t) >= 3 for t in found), [t for t in found if len(t) < 3]


def test_english_fragments_do_not_leak():
    """英文词的内部子串不能成为候选。

    实测 agent 会被切出 gent(705 次)，skill 被切出 kill(333 次)，
    频次高到能把真词全挤出去。
    """
    corpus = ["我们每天使用 agent 工具，agent 工具很好用。"] * 8
    found = terms_of(corpus, known=set(), min_freq=2)
    assert not any(t.isascii() for t in found), f"混进了英文片段：{[t for t in found if t.isascii()]}"


def test_low_entropy_candidate_is_rejected():
    """左右邻居太单调的串不是独立的词，只是某个长词的一截。

    「人工」在「人工智能」里右边几乎只有「智能」，
    右熵接近 0，应该被挡掉；而「人工智能」本身能自由接壤，应当留下。

    注意语料里必须掺一些无关句子：凝固度是相对全篇字数算的，
    如果目标词占了全文一成以上，PMI 天然算不高，测的就不是熵这项能力了。
    """
    corpus = (
        ["人工智能是方向。人工智能发展很快。人工智能的应用很多。"] * 3
        + ["今天天气不错，我们去公园散步。"] * 6
    )
    found = terms_of(corpus, known=set(), min_freq=2)
    assert "人工智能" in found
    # 「人工智」右邻只可能是「能」，不是词
    assert "人工智" not in found


def test_empty_input():
    assert discover_terms([]) == []
    assert discover_terms(["", "   "]) == []


def test_result_has_expected_fields():
    """返回结构是 T3 要消费的契约，字段名不能随便改。"""
    found = discover_terms(CORPUS)
    assert found, "语料下应该有候选"
    for item in found:
        assert set(item) == {"term", "freq", "cohesion", "entropy", "left_entropy", "right_entropy"}
        assert isinstance(item["term"], str) and item["term"]
        assert item["freq"] >= 1
        assert item["cohesion"] > 0
