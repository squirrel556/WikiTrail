"""W18：知识页 ↔ 枢纽页双向链接（孤儿页根治）的契约测试。

覆盖四件事：
  1. 复用 render._linkify 的边界规则（英文卡词边界 / 中文子串 / 长词优先不嵌套 / 防自链）；
  2. 关联段加在正文之后，正文仍是原文逐字副本（逐字副本红线）；
  3. index_table 把知识页的双链双向登记到 pages.links / backlinks（孤儿页的两条边）；
  4. navigator 能把知识页当页面读，而证据仍回原始笔记（证据红线）。
"""

import json
import sqlite3
from pathlib import Path

import pytest

from kb_ingest.blocks import write_knowledge_pages
from kb_ingest.index_table import build_index
from kb_ingest.render import linkify_text
from kb_ingest.schema import RefinedGroup
from kb_parser import parse_markdown

pytestmark = pytest.mark.wiki_line

BODY = "# 微调心得\n\n这次微调用的是 LoRA，只训一小部分参数。\n"


def _doc(tmp_path: Path, body: str = BODY, name: str = "笔记/微调心得.md"):
    """真实解析器产出的 ParsedDoc（手搓会和生产不一致）。"""
    path = tmp_path / "src" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return parse_markdown(path, name)


def _ordered(pairs: dict) -> dict:
    """与生产同款：候选按写法长度降序（否则「大模型」会先被「模型」切坏）。"""
    return dict(sorted(pairs.items(), key=lambda kv: -len(kv[0])))


def _wiki(tmp_path: Path) -> Path:
    out = tmp_path / "wiki"
    write_knowledge_pages([_doc(tmp_path)], out, link_candidates=_ordered({"微调": "微调"}))
    return out


def _page(conn, canonical):
    conn.row_factory = sqlite3.Row
    return conn.execute(
        "SELECT canonical, links, backlinks, degree FROM pages WHERE canonical = ?",
        (canonical,),
    ).fetchone()


# ---- 1. 匹配规则（直接测公开入口，与 render 正文 linkify 同一份实现） ----


def test_english_alias_keeps_word_boundary():
    """「RAGFlow」里的 RAG 不能被链走——英文必须卡词边界。"""
    picked: list[str] = []
    text, n = linkify_text("RAGFlow 不是 RAG。", _ordered({"RAG": "检索增强生成"}), picked=picked)
    assert picked == ["检索增强生成"]
    assert n == 1
    assert "[[检索增强生成|RAG]]Flow" not in text
    assert text.count("[[") == 1


def test_chinese_substring_hits():
    picked: list[str] = []
    text, n = linkify_text("先在小数据上微调两轮。", _ordered({"微调": "微调"}), picked=picked)
    assert picked == ["微调"]
    assert n == 1
    assert "[[微调]]" in text


def test_longer_token_wins_and_no_nesting():
    """「大模型」命中后，短词「模型」不许把插进去的链接再咬一遍。"""
    picked: list[str] = []
    text, n = linkify_text("大模型很好用。", _ordered({"大模型": "大语言模型", "模型": "模型"}), picked=picked)
    assert picked == ["大语言模型"]
    assert n == 1
    assert "[[大语言模型|大模型]]" in text
    assert "[[模型]]" not in text
    assert text.count("[[") == 1


def test_exclude_prevents_self_link():
    """页面自己讲自己时不链自己（否则每页开头都有一条自环）。"""
    picked: list[str] = []
    text, n = linkify_text("微调就是继续训练。", _ordered({"微调": "微调"}), exclude="微调", picked=picked)
    assert (picked, n, text) == ([], 0, "微调就是继续训练。")


# ---- 2. 关联段：链接在页末，正文逐字不变 ----


def test_related_section_keeps_body_verbatim(tmp_path):
    out = _wiki(tmp_path)
    page = out / "知识页" / "微调心得.md"
    assert page.exists()
    text = page.read_text(encoding="utf-8")
    assert "## 关联" in text
    assert "[[微调]]" in text
    body = text.split("## 关联")[0]
    # 正文一个字都没改：双链只在页末，正文里没有 [[
    assert "这次微调用的是 LoRA，只训一小部分参数。" in body
    assert "[[" not in body


def test_write_knowledge_pages_counts_links(tmp_path):
    out = tmp_path / "wiki"
    stats = write_knowledge_pages([_doc(tmp_path)], out, link_candidates=_ordered({"微调": "微调"}))
    assert stats["links"] == 1
    # 不传候选时行为完全不变（老调用方零回归）
    plain = write_knowledge_pages([_doc(tmp_path)], tmp_path / "wiki2")
    assert plain["links"] == 0
    assert "## 关联" not in (tmp_path / "wiki2" / "知识页" / "微调心得.md").read_text(encoding="utf-8")


# ---- 3. 双向登记（孤儿页根治的核心） ----


def test_build_index_registers_two_way_links(tmp_path):
    out = _wiki(tmp_path)
    db = tmp_path / "index.db"
    groups = {
        "微调": RefinedGroup(canonical="微调", type="concept", confidence=0.9,
                             definition="在已有模型上继续训练，让它适配新任务。"),
    }
    idx = build_index(groups, db, wiki_root=out)

    conn = sqlite3.connect(db)
    try:
        row = _page(conn, "微调")
        assert json.loads(row["links"]) == ["微调心得"]
        assert json.loads(row["backlinks"]) == ["微调心得"]
        assert row["degree"] == 2
        block = conn.execute("SELECT links, digest FROM blocks").fetchone()
        assert json.loads(block[0]) == ["微调"]
        assert "微调" in block[1]
    finally:
        conn.close()
    # 拓扑按库里实数统计，出链要算上知识页这一半
    assert idx["out_links_total"] == 1


def test_links_to_unknown_targets_are_dropped(tmp_path):
    """上下段导航里的兄弟知识页不在 pages 表，不许污染 links。"""
    out = _wiki(tmp_path)
    db = tmp_path / "index.db"
    build_index({}, db, wiki_root=out)
    conn = sqlite3.connect(db)
    try:
        block = conn.execute("SELECT links FROM blocks").fetchone()
        assert json.loads(block[0]) == ["微调"]
    finally:
        conn.close()


# ---- 4. 知识页可读，证据仍回原文 ----


def test_knowledge_page_is_readable_and_evidence_stays_raw(tmp_path):
    from kb_retrieval.nav_adapter import materialize_evidence
    from kb_retrieval.navigator import NavState, _load_page

    out = _wiki(tmp_path)
    db = tmp_path / "index.db"
    build_index({}, db, wiki_root=out)  # 故意不建任何枢纽页：知识页不在 pages 表里

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        page = _load_page(conn, "微调心得")
    finally:
        conn.close()
    assert page["page_type"] == "knowledge"
    assert page["definition"].startswith("微调心得")
    assert page["sources"] == [{"rel_path": "笔记/微调心得.md", "start_line": 1, "end_line": 3}]
    assert page["links"] == ["微调"]

    state = NavState(query="微调怎么做", start_pages=[], visited={}, hops=[], stop_reason="",
                     degraded=False, usage={},
                     evidence=[{"canonical": "微调心得", "rel_path": "笔记/微调心得.md",
                                "start_line": 1, "end_line": 3, "via": "links", "hop": 1}])
    items = materialize_evidence(state, db_path=db, vault_root=tmp_path / "src")
    assert len(items) == 1
    assert items[0]["source"] == "raw_note"          # 证据回原文，不回知识页
    assert items[0]["rel_path"] == "笔记/微调心得.md"
    assert "LoRA" in items[0]["text"]
