# -*- coding: utf-8 -*-
# ============== 测试：向量复核清单工具（只出清单，不合并）==============

import json
import sqlite3

import numpy as np
import pytest

from kb_retrieval import vectors as V
from tools import review_candidates as R

pytestmark = pytest.mark.wiki_line


def _make_db(path, rows):
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE pages (
            canonical TEXT PRIMARY KEY,
            definition TEXT NOT NULL,
            summary TEXT NOT NULL DEFAULT '',
            aliases TEXT NOT NULL,
            sources TEXT NOT NULL
        );
    """)
    for canonical, aliases, definition, sources, summary in rows:
        conn.execute("INSERT INTO pages VALUES (?,?,?,?,?)",
                     (canonical, definition, summary,
                      json.dumps(aliases), json.dumps(sources)))
    conn.commit()
    conn.close()
    return path


def _page(canonical, definition="定义", aliases=None, sources=None, summary="", text=None):
    return {"canonical": canonical, "aliases": aliases or [],
            "definition": definition, "summary": summary,
            "sources": len(sources or []),
            "text": text if text is not None else canonical}


def _fake_embed(mapping):
    """编码文本 = 正名 + 别名 + 定义句，按首词（正名）取假向量。"""
    def embed(texts):
        return [np.asarray(mapping[t.split(" ")[0]], dtype=float) for t in texts]
    return embed


def test_norm_equal_pairs_are_excluded():
    """_norm 相同的对归第一层（闸门保证为 0），清单里不能出现。"""
    pages = [_page("Python"), _page("python")]
    pairs = R.pair_scores(pages, embed=_fake_embed({"Python": [1, 0], "python": [1, 0]}))
    assert pairs == []
    assert R.build_candidates(pages, pairs=pairs) == []


def test_threshold_boundary_includes_equal_and_excludes_below():
    """分数 >= 阈值出现，< 阈值不出现（边界用例）。"""
    pages = [_page("alpha"), _page("Beta")]
    embed = _fake_embed({"alpha": [1.0, 0.0], "Beta": [0.9, np.sqrt(1 - 0.81)]})
    pairs = R.pair_scores(pages, embed=embed)
    assert R.build_candidates(pages, threshold=0.9, pairs=pairs)      # 等于阈值 -> 出现
    assert R.build_candidates(pages, threshold=0.9001, pairs=pairs) == []


def test_rows_carry_definitions_and_source_counts():
    """每条候选带双方定义与来源数，供人一眼判断。"""
    pages = [_page("alpha", definition="甲的定义", sources=["n1", "n2"]),
             _page("Beta", definition="乙的定义", sources=["n3"])]
    rows = R.build_candidates(pages, threshold=0.5,
                              pairs=R.pair_scores(pages, embed=_fake_embed(
                                  {"alpha": [1, 0], "Beta": [1, 0.01]})))
    assert len(rows) == 1
    row = rows[0]
    assert row["a_definition"] == "甲的定义" and row["b_definition"] == "乙的定义"
    assert (row["a_sources"], row["b_sources"]) == (2, 1)
    assert row["suggestion"] == "review"
    assert set(row) == {"score", "a", "b", "a_sources", "b_sources",
                        "a_definition", "b_definition", "suggestion"}


def test_encoding_text_matches_vectors(tmp_path):
    """编码口径必须与 kb_retrieval/vectors.py 完全一致（复用同一个拼装函数）。"""
    db = _make_db(tmp_path / "idx.db", [
        ("alpha", ["a1", "A-one"], "定义甲", ["n1"], "综述甲"),
        ("Beta", [], "定义乙", [], ""),
    ])
    names, texts, _digest = V._page_texts(db)
    by_name = dict(zip(names, texts))
    assert by_name["alpha"] == V.page_encoding_text("alpha", ["a1", "A-one"], "综述甲")
    assert by_name["Beta"] == V.page_encoding_text("Beta", [], "定义乙")


def test_main_is_read_only(tmp_path, monkeypatch):
    """跑完清单后索引库内容一字不变（mode=ro + 不写 pages）。"""
    db = _make_db(tmp_path / "idx.db", [
        ("alpha", [], "定义甲", ["n1"], ""),
        ("Beta", [], "定义乙", [], ""),
    ])
    before = db.read_bytes()
    monkeypatch.setattr(R, "embed_texts", _fake_embed({"alpha": [1, 0], "Beta": [1, 0]}))
    out = tmp_path / "review.jsonl"

    code = R.main(["--db", str(db), "--threshold", "0.5", "--out", str(out)])
    assert code == 0
    assert db.read_bytes() == before
    assert not (tmp_path / "idx.db-journal").exists()
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["suggestion"] for row in lines] == ["review"]
