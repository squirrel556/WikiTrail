# -*- coding: utf-8 -*-
# ============== 测试：索引器记住分节结构 + 改参数必须重切 ==============
# 三件事：
#   1. build() 把每篇笔记合并前的原始节长记进 meta（chunk_section_lens），体检据此算推荐；
#   2. 参数没变时不做无意义的重切（rechunked=False），参数一变就整体重切——否则面板改了上限、
#      重建却一个块都不动，因为文件的 mtime / size / content_hash 全都没变；
#   3. 建完库体检不该再喊"需要重建"。

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from kb_indexer import KBIndexer  # noqa: E402
import chunk_health as H  # noqa: E402
import pytest

# W10 测试分账：共用底座（kb_core/kb_llm/建库底座），两条线都算。
pytestmark = [pytest.mark.wiki_line, pytest.mark.rag_line]

LONG = "这是一句用来填充长度的正文。" * 40


def _vault(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "long.md").write_text(
        "## 第一节\n\n" + LONG * 3 + "\n\n## 第二节\n\n" + LONG + "\n", encoding="utf-8")
    (vault / "short.md").write_text("## 小节\n\n" + "短正文。" * 20 + "\n", encoding="utf-8")
    return vault


def _build(tmp_path, vault, cfg):
    indexer = KBIndexer(db_path=tmp_path / "idx.db", vault_root=vault, chunking_config=cfg)
    try:
        return indexer.build()
    finally:
        indexer.conn.close()


def test_build_records_section_lens_and_rechunks_on_change(tmp_path):
    vault = _vault(tmp_path)
    params = {"target_chars": 500, "merge_min": 0, "split_level": 2}
    first = _build(tmp_path, vault, params)
    assert first["rechunked"] is True          # 老库没有分节记录，强制整体切一次
    assert first["summary"]["chunk_count"] > 0

    db = tmp_path / "idx.db"
    import sqlite3
    conn = sqlite3.connect(str(db))
    stored = json.loads(conn.execute(
        "SELECT value FROM meta WHERE key='chunk_section_lens'").fetchone()[0])
    blocks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    conn.close()
    assert set(stored) == {"long.md", "short.md"}
    assert stored["short.md"] and stored["long.md"]

    # 参数没变：不重切，块数原样
    second = _build(tmp_path, vault, params)
    assert second["rechunked"] is False
    assert second["summary"]["chunk_count"] == blocks

    # 体检：参数与索引一致，不该再提示重建
    report = H.health_report(db)
    assert report["needs_rebuild"] is False
    assert report["metrics"]["section_source"] == "raw"

    # 参数一变：整体重切，块数跟着变
    third = _build(tmp_path, vault, {"target_chars": 1200, "merge_min": 0, "split_level": 2})
    assert third["rechunked"] is True
    assert third["summary"]["chunk_count"] < blocks


def test_chunker_logic_version_forces_rechunk(tmp_path):
    """切块代码升版也要整体重切，不然改好切块逻辑后重建，老片段会原样留着。

    实测踩到的坑：改好表格重叠规则、重建企业库，库里的脏片段一个没动——
    mtime/size/content_hash 全没变，增量逻辑把 332 篇笔记整批跳过了。
    """
    import sqlite3

    import kb_chunker

    vault = _vault(tmp_path)
    params = {"target_chars": 500, "merge_min": 0, "split_level": 2}
    _build(tmp_path, vault, params)

    conn = sqlite3.connect(str(tmp_path / "idx.db"))
    stored = json.loads(conn.execute(
        "SELECT value FROM meta WHERE key='chunk_built_config'").fetchone()[0])
    conn.close()
    assert stored["chunk_logic"] == kb_chunker.CHUNK_LOGIC_VERSION

    # 模拟「库是上一版切块代码建的」
    old = dict(stored, chunk_logic=kb_chunker.CHUNK_LOGIC_VERSION - 1)
    conn = sqlite3.connect(str(tmp_path / "idx.db"))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('chunk_built_config', ?)",
                 (json.dumps(old),))
    conn.commit()
    conn.close()

    again = _build(tmp_path, vault, params)
    assert again["rechunked"] is True
    assert len(again["updated"]) == 2
