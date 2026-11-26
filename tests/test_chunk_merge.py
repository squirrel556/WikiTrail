# -*- coding: utf-8 -*-
# ============== 测试：碎片合并（merge_min 真的执行）==============
# 背景：标题结构优先于长度，于是「## 关键数据」这种只有标题没有正文的小节会自成一块，
# 实测当前库 169 块里 64 块不足 150 字。这类块检索时几乎不带证据。
# 这里锁住合并规则：短块并邻居、优先并后一块、绝不超上限、merge_min=0 时不动。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_chunk_merge.py -q

from kb_chunker import CHUNK_OVERLAP, build_chunks
from kb_parser import parse_markdown
import pytest

# W10 测试分账：共用底座（kb_core/kb_llm/建库底座），两条线都算。
pytestmark = [pytest.mark.wiki_line, pytest.mark.rag_line]


def _doc(tmp_path, body, name="note.md"):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return parse_markdown(path, name)


def _bodies(chunks):
    """每块去掉重叠后的正文长度（重叠是复制进去的，不该算进上限）。"""
    out = []
    prev = ""
    for c in chunks:
        cut = 0
        if prev:
            tail = prev[-CHUNK_OVERLAP:]
            nl = tail.find("\n")
            if nl >= 0:
                tail = tail[nl + 1:]
            if tail.strip() and c.text.startswith(tail):
                cut = len(tail)
        out.append(len(c.text) - cut)
        prev = c.text
    return out


# 页面总长要超过 min(1000, target) 才会走分节逻辑，否则整页一块，测不出合并
_LONG = "填充句子。" * 160


def test_heading_only_section_merges_into_next(tmp_path):
    """只有标题没有正文的小节，并进后面那一节，不留孤零零的标题块。"""
    body = "## 空标题节\n\n## 短节\n\n短节正文十个字左右。\n\n## 长节\n\n" + _LONG + "\n"
    plain = build_chunks(_doc(tmp_path, body), {"target_chars": 600})
    merged = build_chunks(_doc(tmp_path, body), {"target_chars": 600, "merge_min": 120})
    # 不合并：整页 4 块，第一块就是只有标题的 7 字碎块
    assert len(plain) == 4
    assert plain[0].text.strip() == "## 空标题节"
    # 合并后：碎块并进下一节，块数少一块，且没有"只有标题"的块了
    assert len(merged) == 3
    assert merged[0].text.startswith("## 空标题节\n## 短节")
    assert "短节正文十个字左右" in merged[0].text


def test_short_pair_merges_when_it_fits(tmp_path):
    """两个都短于下限的邻居，合起来不超上限就并成一块。"""
    body = ("## 第一节\n\n短句一。\n\n"
            "## 第二节\n\n短句二。\n")
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 600, "merge_min": 100})
    assert len(chunks) == 1
    assert "短句一" in chunks[0].text and "短句二" in chunks[0].text


def test_merge_never_exceeds_limit(tmp_path):
    """并起来会超上限时，宁可留碎块也不许超。"""
    body = ("## 甲\n\n" + "甲" * 300 + "。\n\n"
            "## 乙\n\n" + "乙" * 300 + "。\n")
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 500, "merge_min": 400})
    assert len(chunks) == 2
    assert max(_bodies(chunks)) <= 500


def test_merge_min_zero_keeps_old_behaviour(tmp_path):
    """merge_min=0 等于关掉合并，老库和未体检过的库行为不变。"""
    body = "## 空标题节\n\n## 短节\n\n短节正文十个字左右。\n\n## 长节\n\n" + _LONG + "\n"
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 600})
    assert len(chunks) == 4
    assert chunks[0].text.strip() == "## 空标题节"


def test_merged_chunk_spans_envelope_lines(tmp_path):
    """合并后行号覆盖两块，seq 重新连续编号。"""
    body = ("# 页首\n\n> 一句话总结。\n\n"
            "## 一节\n\n" + "正文" * 60 + "。\n")
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 600, "merge_min": 200})
    assert [c.seq for c in chunks] == list(range(len(chunks)))
    first = chunks[0]
    assert first.start_line == 1
    assert first.end_line > first.start_line
    assert "一句话总结" in first.text


def test_overlap_still_bounded_after_merge(tmp_path):
    """合并之后再加重叠，长度仍不超过「上限 + 重叠」。"""
    body = ("## 甲\n\n" + "甲" * 200 + "。\n\n"
            "## 乙\n\n乙。\n\n"
            "## 丙\n\n" + "丙" * 200 + "。\n")
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 300, "merge_min": 120})
    assert all(len(c.text) <= 300 + CHUNK_OVERLAP for c in chunks)
