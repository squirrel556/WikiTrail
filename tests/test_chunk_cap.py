# -*- coding: utf-8 -*-
# ============== 测试：单块上限必须真的卡住 ==============
# 对应这轮修掉的 bug：
#   - 原来 paragraph_max = max(1200, min(2400, target*2))，等于给单个自然段开了 2~3 倍后门，
#     target=800 时切出过 1,986 字的块（实测当前库最长块），上限形同虚设；
#   - 现在段落上限 = 上限本身，超长段落在 _split_block_by_lines 里按句末/行边界切开，
#     所以"正文长度 > 上限 + 重叠"这种情况不该再出现。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_chunk_cap.py -q

from kb_chunker import CHUNK_OVERLAP, build_chunks
from kb_parser import parse_markdown
import pytest

# W10 测试分账：共用底座（kb_core/kb_llm/建库底座），两条线都算。
pytestmark = [pytest.mark.wiki_line, pytest.mark.rag_line]

SENTENCE = "这句话一共十六个字用来测试切分。"
SENTENCE_LEN = len(SENTENCE)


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


def test_single_long_line_is_split_under_cap(tmp_path):
    """一整段没有换行的长正文（最容易被漏掉的情况）也不得超过上限。"""
    body = "## 长段\n\n" + SENTENCE * 180 + "\n"
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 600})
    assert len(chunks) > 1
    assert max(_bodies(chunks)) <= 600


def test_oversize_paragraph_does_not_get_two_times_the_cap(tmp_path):
    """回归：target=800 时曾切出 1,600 字的块（paragraph_max=1600 的后门）。"""
    body = "## 一节\n\n" + SENTENCE * 150 + "\n"
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 800})
    assert max(_bodies(chunks)) <= 800


def test_cut_falls_on_sentence_end(tmp_path):
    """切点落在句末，不是句子中间：每块正文都应以句末标点收尾。"""
    body = "## 长段\n\n" + SENTENCE * 120 + "\n"
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 500})
    assert len(chunks) > 1
    # 第一块可能只是标题行（"## 长段"），正文块才要求以句末标点收尾
    bodies = [c for c in chunks if len(c.text) > 30]
    assert bodies
    for c in bodies:
        assert c.text.rstrip().endswith("。"), c.text[-30:]


def test_short_page_stays_one_chunk(tmp_path):
    """短页整页一块：上限调小也不该把短页拆碎。"""
    body = "## 短页\n\n只有一句话的笔记。\n"
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 400})
    assert len(chunks) == 1


def test_overlap_only_between_adjacent_chunks(tmp_path):
    """重叠只贴到下一块开头，不会越贴越多：正文总长不因重叠膨胀。"""
    body = "## 长段\n\n" + SENTENCE * 90 + "\n"
    chunks = build_chunks(_doc(tmp_path, body), {"target_chars": 700})
    bodies = _bodies(chunks)
    joined = sum(bodies)
    assert joined <= len(SENTENCE * 90) + 10          # 允许标题行的差量
    # 每一块的正文都不超过上限：重叠贴在开头，不算进自己的长度
    assert max(bodies) <= 700
