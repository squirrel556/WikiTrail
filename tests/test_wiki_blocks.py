"""kb_ingest/blocks.py 的测试：Wiki 线切块（3000 门槛 / 1600 块 / 400 回溯 / 0 重叠）。"""

from pathlib import Path

from kb_chunker import fold_inline_images
from kb_ingest.blocks import (  # noqa: F401
    WikiPageBlock,
    WIKI_BLOCK_MAX,
    WIKI_PAGE_MAX,
    build_wiki_blocks,
    page_filename,
    render_page,
    safe_filename,
    write_knowledge_pages,
)
from kb_parser import parse_markdown
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _doc(tmp_path: Path, body: str, name: str = "note.md"):
    """把 body 写成文件再由真实解析器解析，避免手搓 ParsedDoc 与生产不一致。"""
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return parse_markdown(path, name)


def _flat(doc) -> str:
    """"原文正文"（折叠图片后），用来验证页面拼接逐字还原。"""
    return "".join(fold_inline_images(line) for line in doc.body_lines)


def _long_body(sections: int = 6, para_chars: int = 700) -> str:
    parts = ["# 长文档", ""]
    for i in range(sections):
        parts.append(f"## 小节{i}")
        parts.append("")
        parts.append("正文内容" * (para_chars // 4) + "。")
        parts.append("")
    return "\n".join(parts)


def test_short_doc_single_page(tmp_path):
    doc = _doc(tmp_path, "# 标题\n\n很短的正文。\n")
    pages = build_wiki_blocks(doc)
    assert len(pages) == 1
    assert pages[0].seq == 0
    assert pages[0].is_whole
    assert pages[0].text == _flat(doc)
    assert pages[0].start_line == doc.body_start_line


def test_empty_doc_no_pages(tmp_path):
    doc = _doc(tmp_path, "---\nx: 1\n---\n\n\n")
    assert build_wiki_blocks(doc) == []


def test_long_doc_split_and_restore(tmp_path):
    doc = _doc(tmp_path, _long_body())
    flat = _flat(doc)
    assert len(flat) > WIKI_PAGE_MAX
    pages = build_wiki_blocks(doc)
    assert len(pages) > 1
    assert [p.seq for p in pages] == list(range(1, len(pages) + 1))
    assert all(not p.is_whole for p in pages)
    # 0 重叠的硬约束：拼接必须逐字还原原文
    assert "".join(p.text for p in pages) == flat
    # 每页都在块上限内（单块超限会走回溯切，见下一个用例）
    assert all(len(p.text) <= WIKI_BLOCK_MAX for p in pages)
    assert pages[0].heading_path.startswith("长文档")
    # 行号必须递增且落在正文范围内
    for p in pages:
        assert doc.body_start_line <= p.start_line <= p.end_line
    for prev, cur in zip(pages[:-1], pages[1:]):
        assert cur.start_line >= prev.start_line


def test_heading_path_tracks_sections(tmp_path):
    doc = _doc(tmp_path, _long_body(sections=8, para_chars=800))
    pages = build_wiki_blocks(doc)
    paths = [p.heading_path for p in pages]
    assert all(p.startswith("长文档") for p in paths)
    # 至少有一些页带到了小节层
    assert any("小节" in p for p in paths)


def test_oversized_paragraph_hard_cut(tmp_path):
    # 一整段 4000 字、没有任何句末标点：只能硬切在上限处
    body = "# 无标点\n\n" + "无标点长句" * 800 + "\n"
    doc = _doc(tmp_path, body)
    flat = _flat(doc)
    pages = build_wiki_blocks(doc)
    assert len(pages) >= 3
    assert "".join(p.text for p in pages) == flat
    assert all(len(p.text) <= WIKI_BLOCK_MAX for p in pages)
    assert all(not p.text.endswith("。") for p in pages)


def test_oversized_paragraph_cuts_at_sentence(tmp_path):
    # 一整段 4000 字、全是短句：切点应落在句号后（回溯窗口内）
    sentence = "这是一个句子。"
    body = "# 多句\n\n" + sentence * 500 + "\n"
    doc = _doc(tmp_path, body)
    flat = _flat(doc)
    pages = build_wiki_blocks(doc)
    assert len(pages) >= 3
    assert "".join(p.text for p in pages) == flat
    assert all(len(p.text) <= WIKI_BLOCK_MAX for p in pages)
    # 首块是标题行（"# 多句"），它被并入第一页；其余每页都该断在句号后
    assert all(p.text.rstrip().endswith("。") for p in pages[1:])


def test_page_size_contract(tmp_path):
    """页面大小契约：整篇页 ≤ 3000，分块页每页 ≤ 1600（真实语料里两种都会出现）。"""
    parag = "这是很长的一个段落。" * 200          # 2000 字一段
    body = "# 混排\n\n" + (parag + "\n\n") * 3
    doc = _doc(tmp_path, body)
    pages = build_wiki_blocks(doc)
    assert len(pages) > 2
    assert "".join(p.text for p in pages) == _flat(doc)
    whole = [p for p in pages if p.seq == 0]
    blocks = [p for p in pages if p.seq > 0]
    assert whole == []  # 6000 字必然切开
    over = [(len(p.text), p.text[:20]) for p in blocks if len(p.text) > WIKI_BLOCK_MAX]
    assert over == []


def test_images_folded_and_located(tmp_path):
    b64 = "A" * 200
    body = (
        "# 图片文档\n\n"
        "第一段正文。\n\n"
        f"![配图](data:image/png;base64,{b64})\n\n"
        "第二段正文。\n"
    )
    doc = _doc(tmp_path, body)
    pages = build_wiki_blocks(doc)
    assert len(pages) == 1
    page = pages[0]
    assert "〔图片〕" in page.text
    assert "base64" not in page.text and b64 not in page.text
    assert page.image_lines == [doc.body_start_line + 4]


def test_page_filename():
    assert page_filename("笔记/原文件.md", 0) == "原文件.md"
    assert page_filename("笔记/原文件.md", 3) == "原文件·03.md"
    assert page_filename("笔记/na:me*.md", 0) == "na_me_.md"
    assert safe_filename("  ...  ") == "未命名"
    assert safe_filename("正常 名字") == "正常 名字"


def test_render_page_frontmatter(tmp_path):
    doc = _doc(tmp_path, _long_body())
    pages = build_wiki_blocks(doc)
    first, second = pages[0], pages[1]
    t1 = Path(page_filename(doc.rel_path, first.seq)).stem
    t2 = Path(page_filename(doc.rel_path, second.seq)).stem
    text = render_page(first, doc, prev_title="", next_title=t2)
    assert text.startswith("---\n")
    assert "类型: 知识页" in text
    assert "块序号: 1" in text
    assert f"源文件: {doc.rel_path}" in text
    assert f'下一段: "[[{t2}]]"' in text
    assert "上一段:" not in text
    # 正文自己以 H1 开头（原文档大标题）时不再补一个页标题，一页只允许一个大标题
    assert sum(1 for ln in text.splitlines() if ln.startswith("# ")) == 1
    assert first.text.splitlines()[0] in text
    assert first.text.rstrip() in text
    # 正文不以标题开头时，页标题补在最前面
    plain = render_page(WikiPageBlock(seq=2, text="中间一段正文。", heading_path="",
                                      start_line=3, end_line=3, image_lines=[]), doc,
                        prev_title=t1, next_title="")
    assert f"# {Path(page_filename(doc.rel_path, 2)).stem}" in plain


def test_write_knowledge_pages(tmp_path):
    doc_a = _doc(tmp_path / "src", _long_body(), name="笔记/a.md")
    doc_b = _doc(tmp_path / "src", "# 短\n\n短正文。\n", name="笔记/b.md")
    out = tmp_path / "wiki"
    stats = write_knowledge_pages([doc_a, doc_b], out)
    assert stats["docs"] == 2
    assert stats["pages"] == stats["whole"] + stats["blocks"]
    assert stats["whole"] == 1
    assert stats["blocks"] == len(build_wiki_blocks(doc_a))
    target = out / "知识页"
    files = sorted(target.glob("*.md"))
    assert len(files) == stats["pages"]
    assert (target / "b.md").exists()
    first = (target / "a·01.md").read_text(encoding="utf-8")
    assert '下一段: "[[a·02]]"' in first
    second = (target / "a·02.md").read_text(encoding="utf-8")
    assert '上一段: "[[a·01]]"' in second


def test_write_knowledge_pages_prunes_stale(tmp_path):
    """阈值变过之后再跑一次，旧的分块页必须消失（否则同一段文字会落在两页里）。"""
    doc = _doc(tmp_path / "src", _long_body(), name="笔记/a.md")
    out = tmp_path / "wiki"
    first = write_knowledge_pages([doc], out)
    assert first["blocks"] > 1
    stale = out / "知识页" / "a·99.md"
    assert not stale.exists()
    (out / "知识页" / "a·99.md").write_text(
        "---\ngenerated: true\n类型: 知识页\n标题: a·99\n---\n\n旧页\n", encoding="utf-8")
    handwritten = out / "知识页" / "手写笔记.md"
    handwritten.write_text("---\n类型: 知识页\n---\n\n用户手写\n", encoding="utf-8")

    second = write_knowledge_pages([doc], out)
    assert second["removed"] == 1
    assert not stale.exists()
    assert handwritten.exists()  # 没有 generated: true，不动


def test_build_index_fills_blocks_table(tmp_path):
    """index.db 的 blocks 表要从知识页 frontmatter 回填（T16 第 5 条）。"""
    from kb_ingest.index_table import build_index, lookup_blocks

    doc = _doc(tmp_path / "src", _long_body(), name="笔记/a.md")
    out = tmp_path / "wiki"
    stats = write_knowledge_pages([doc], out)
    db = tmp_path / "index.db"

    idx = build_index({}, db, wiki_root=out)
    assert idx["blocks"] == stats["pages"]
    assert idx["alias_conflicts"] == 0

    rows = lookup_blocks("笔记/a.md", db)
    assert [row["seq"] for row in rows] == list(range(1, len(rows) + 1))
    assert rows[0]["page_path"].startswith("知识页/")
    assert rows[0]["start_line"] >= 1
    assert rows[0]["next_page"] == "a·02"
    assert rows[1]["prev_page"] == "a·01"
