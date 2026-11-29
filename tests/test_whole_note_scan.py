# -*- coding: utf-8 -*-
# ============== 测试：整篇证据按节扫描回补（W20 批 3 · E01）==============
# 场景：nav 线材料化的是「整篇页面」证据（heading_path 空、无 seq），旧的 W14 守卫
# 让它原样返回，于是只有开头 600 字（引言）进上下文，正文里真正讲该词的段落全丢。
# 这条规则改成：按标题切块，挑与查询词字面重叠最高的 1-2 块，行号必须是真实行号。
#
# 全部离线：不调模型、不碰数据库（conn=None 时 guard 在触库之前就返回）。

from kb_retrieval.evidence_expand import (
    WHOLE_NOTE_BLOCK_CHARS,
    expand_evidence,
    expand_hit,
)

INTRO = ["# 序列", "", "这一页讲一些相关的概念。", "内容可能还会补充。", ""]
BODY = [
    "## 数学定义",
    "",
    "序列是按一定顺序排列的一列数，每一项都有确定的位置。",
    "常见的序列有等差数列与等比数列。",
    "",
]
# 填充段：把整页撑过 SECTION_EXPAND_MAX_CHARS(1500)，否则会走「本来就短」短路，
# 测不到整篇扫描本身。内容与查询词无字面重叠，保证不会被选中。
TAIL = (["## 其他", ""]
        + ["这里讲完全不相干的内容，比如排版、字体和留白。"] * 90
        + [""])


def _page(intro=INTRO, body=BODY, tail=TAIL):
    text = "\n".join(intro + body + tail)
    return {"n": 1, "title": "序列", "rel_path": "_wiki/概念/序列.md",
            "abs_path": "E:/vault/_wiki/概念/序列.md",
            "start_line": 1, "end_line": len(text.split("\n")),
            "text": text, "source": "wiki_page", "score": 0.0, "heading_path": ""}


def test_whole_note_picks_body_block_with_real_lines():
    """引言空泛 + 正文有货：选中的是正文块，行号指向正文真实位置。"""
    hit = _page()
    out = expand_hit(None, hit, query="序列是按什么顺序排列的")
    assert out["expand_mode"] == "whole-note"
    assert "按一定顺序排列的一列数" in out["text"]
    # 引言那句没命中查询词，不应被选中（否则等于没修）
    assert "这一页讲一些相关的概念" not in out["text"]
    lines = hit["text"].split("\n")
    # 行号是 1-based 真实行号：start_line 那一行必须就是回补文本的第一行
    assert lines[out["start_line"] - 1].strip() == out["text"].split("\n")[0].strip()
    assert lines[out["end_line"] - 1].strip() == out["text"].split("\n")[-1].strip()
    assert out["end_line"] <= hit["end_line"]


def test_whole_note_none_when_text_short():
    """整篇本来就不长（<= max_chars）：不回补，原样返回。"""
    short = _page(body=["## 定义", "", "序列是一列有顺序的数。"], tail=[])
    out = expand_hit(None, short, query="序列是什么")
    assert out["expand_mode"] == "none"
    assert out["text"] == short["text"]


def test_whole_note_none_when_no_literal_hit():
    """整篇没有任何字面命中：不换成空泛块，保持原样。"""
    hit = _page(body=["## 定义", "", "这里全是无关内容。"] * 20, tail=[])
    out = expand_hit(None, hit, query="量子纠缠的退相干时间")
    assert out["expand_mode"] == "none"


def test_whole_note_without_query_stays_none():
    """W14 守卫保留：不传 query 时整篇证据原样返回（旧测试依赖这条）。"""
    out = expand_hit(None, _page(), query=None)
    assert out["expand_mode"] == "none"


def test_whole_note_respects_char_budget():
    """两块都超预算时只留命中最强的一块，且整块保留（不截半句）。"""
    big = ["## 大段", ""] + ["序列的顺序很重要，第 %d 句。" % i for i in range(60)]
    hit = _page(body=big, tail=TAIL)
    # 预算压到 300：两块都放不下，只能留命中最强的一块
    out = expand_hit(None, hit, query="序列的顺序", max_chars=300)
    assert out["expand_mode"] == "whole-note"
    assert out["expand_chars"] == len(out["text"])
    # 只保留一块时，结束行就是该块最后一行（未被截断）
    assert out["end_line"] - out["start_line"] + 1 == len(out["text"].split("\n"))


def test_expand_evidence_threads_query():
    """expand_evidence 把 query 透传到整篇证据分支（管线接线）。"""
    hit = _page()
    out = expand_evidence(None, [hit], query="序列是按什么顺序排列的")[0]
    assert out["expand_mode"] == "whole-note"


def test_block_size_constant_used():
    """切块尺寸是模块常量（WHOLE_NOTE_BLOCK_CHARS），超长段落按行切开。"""
    assert WHOLE_NOTE_BLOCK_CHARS > 0
    long_para = ["## 长段", ""] + ["序列" + "很长的句子" * 40] * 6
    hit = _page(body=long_para)
    out = expand_hit(None, hit, query="序列")
    assert out["expand_mode"] == "whole-note"
    assert out["end_line"] - out["start_line"] + 1 <= len(long_para) + 25
