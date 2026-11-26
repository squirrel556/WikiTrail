# -*- coding: utf-8 -*-
# ============== 测试：渲染的补链与文件契约 ==============
# 对应 T5 的验收项：
#   - 每页 sources 非空（点得回原文）
#   - 链接指向的页面都真实存在（无死链）
#   - 两页出现在同一篇笔记里会互链
#   - 正文里提到别的页名会自动加双链
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_render.py -q

from kb_ingest.render import _cooccur_links, _linkify, _safe_filename, render
from kb_ingest.schema import RefinedGroup
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _g(canonical, aliases=None, *, type="concept", definition="一句话定义", links=None, conf=0.8):
    return RefinedGroup(canonical=canonical, aliases=aliases or [], type=type,
                        definition=definition, links=links or [], confidence=conf)


def test_safe_filename_strips_windows_reserved_chars():
    """标题会直接变成文件名，Windows 禁用字符要清掉，否则写文件抛 OSError。"""
    assert _safe_filename('C++: 现代做法?') == "C++_ 现代做法_"
    assert _safe_filename("...") == "未命名"


def test_cooccur_links_pair_pages_sharing_a_note():
    """同一篇笔记里出现过的两页要互链，共享多的排在前面。"""
    sources = {
        "A": [("n1.md", ""), ("n2.md", "")],
        "B": [("n1.md", ""), ("n2.md", "")],
        "C": [("n1.md", "")],
        "D": [("n9.md", "")],
    }
    links = _cooccur_links(sources, limit=2)
    assert "B" in links["A"] and "A" in links["B"]
    assert links["A"][0] == "B"          # 共享 2 篇，排第一
    assert "D" not in links["A"]         # 没有共享笔记，不连


def test_linkify_prefers_longer_token():
    """「大模型」不能被「模型」截胡：长词优先匹配。"""
    candidates = {"模型": "模型", "大模型": "大模型"}
    ordered = dict(sorted(candidates.items(), key=lambda kv: -len(kv[0])))
    text, n = _linkify("大模型是一种模型", ordered)
    assert "[[大模型]]" in text
    assert n >= 1


def test_linkify_links_each_page_once():
    """同一页在正文里出现两次也只链一次，否则图谱里会出现重复边。"""
    text, n = _linkify("RAG 很好，RAG 很强", {"RAG": "RAG"})
    assert n == 1
    assert text.count("[[RAG]]") == 1


def test_render_writes_pages_with_frontmatter_and_backlinks(tmp_path):
    """渲染出来的页面要有 frontmatter、来源、反向链接，且链接不带死链。"""
    groups = {
        "大模型": _g("大模型", ["LLM"], type="concept", definition="参数规模巨大的语言模型"),
        "DeepSeek": _g("DeepSeek", type="entity", definition="深度求索公司的大模型系列"),
        "RAG": _g("RAG", type="concept", definition="先检索再生成"),
    }
    notes = [
        ("笔记1.md", "大模型和 DeepSeek 都在这里，RAG 也提到了一次。"),
        ("笔记2.md", "大模型继续出现，DeepSeek 也是。"),
    ]
    stats = render(groups, notes, tmp_path)

    assert stats.pages == 3
    page = (tmp_path / "实体" / "DeepSeek.md").read_text(encoding="utf-8")
    assert "generated: true" in page          # 重生成保护标记
    assert "类型: 实体" in page
    assert "aliases: []" in page              # 别名必须用英文字段名，Obsidian 只认这个键
    assert "## 来源笔记" in page
    assert "笔记1" in page
    # 和「大模型」共享两篇笔记 → 共现小节里应当互链
    assert "[[大模型]]" in page
    assert (tmp_path / "概念" / "大模型.md").exists()
    assert (tmp_path / "目录.md").exists()


def test_render_keeps_handwritten_pages(tmp_path):
    """没有 generated 标记的页面是用户手写的，重新生成时不能覆盖。"""
    (tmp_path / "概念").mkdir()
    handmade = tmp_path / "概念" / "我的笔记.md"
    handmade.write_text("# 我自己写的\n\n不要覆盖我\n", encoding="utf-8")

    groups = {"我的笔记": _g("我的笔记", definition="生成的定义")}
    stats = render(groups, [("n1.md", "我的笔记在这里")], tmp_path)

    assert stats.skipped_manual == 1
    assert "不要覆盖我" in handmade.read_text(encoding="utf-8")


def test_render_no_dead_links(tmp_path):
    """页面上出现的每个 [[链接]] 都必须有对应文件——这是 T5 的硬验收。"""
    groups = {
        "A": _g("A", ["甲"], definition="A 提到 B"),
        "B": _g("B", definition="B 提到 C"),
        "C": _g("C", definition="只有自己"),
    }
    notes = [("n1.md", "A 和 B 和 C 都出现在这篇笔记里。")]
    render(groups, notes, tmp_path)

    pages = list(tmp_path.rglob("*.md"))
    titles = {p.stem for p in pages}
    import re
    for p in pages:
        if p.name == "目录.md":
            continue
        for link in re.findall(r"\[\[([^\]]+)\]\]", p.read_text(encoding="utf-8")):
            base = link.split("|")[0]
            # 来源笔记的链接指向 .md 笔记文件，不指向页面，单独放过
            if base in {"n1"}:
                continue
            assert base in titles, f"{p.name} 里有死链：{base}"

def test_render_writes_backlinks_both_ways(tmp_path):
    """T17-1：A 出链 B 时，B 的 frontmatter 必须有 backlinks: [A]，且每页都有这个字段。

    为什么要写进文件：机器读页面时看不到 Obsidian 的反链面板，
    只算 degree 的写法等于「人看得见、程序看不见」，选页逻辑就用不上回链。
    """
    groups = {
        "A": _g("A", definition="A 的概念定义"),
        "B": _g("B", definition="B 的概念定义"),
        "C": _g("C", definition="C 的概念定义"),
    }
    # 只让 A 单向指向 B（模拟模型判定的语义相关，非共现）
    groups["A"] = _g("A", definition="A 的概念定义", links=["B"])
    notes = [("n1.md", "A 和 B 都在这篇笔记里。"), ("n2.md", "只有 A 出现在这里。")]
    render(groups, notes, tmp_path)

    page_b = (tmp_path / "概念" / "B.md").read_text(encoding="utf-8")
    assert "backlinks:" in page_b
    assert "  - A" in page_b
    page_c = (tmp_path / "概念" / "C.md").read_text(encoding="utf-8")
    assert "backlinks: []" in page_c          # 没有入链也要有字段，方便程序统一读


def test_hub_lists_pages_that_mention_it(tmp_path):
    """T17-2：枢纽页要有「提到我的知识页」清单，带对方一句简介。"""
    groups = {
        "A": _g("A", definition="甲方概念", links=["B"]),
        "B": _g("B", definition="乙方概念，被 A 点名"),
    }
    notes = [("n1.md", "A 提到 B，也提到自己。")]
    render(groups, notes, tmp_path)

    page_b = (tmp_path / "概念" / "B.md").read_text(encoding="utf-8")
    assert "## 提到我的知识页" in page_b
    assert "[[A]] — 甲方概念" in page_b


def test_directory_rows_carry_intro_and_counts(tmp_path):
    """T17-3：目录每行 = 链接 + 简介 + 连接数 + 来源篇数。"""
    groups = {
        "A": _g("A", definition="一句很长的定义" + "补充" * 30, links=["B"]),
        "B": _g("B", definition="B 的定义"),
    }
    notes = [("n1.md", "A 和 B 在同一篇里。")]
    render(groups, notes, tmp_path)

    text = (tmp_path / "目录.md").read_text(encoding="utf-8")
    rows = [l for l in text.splitlines() if l.startswith("- [[")]
    assert len(rows) == 2
    for row in rows:
        assert "—" in row and "连接" in row and "来源" in row and "篇" in row
    # 定义超过 40 字要截断加省略号，否则一行折行，目录扫不动
    assert "…" in text
