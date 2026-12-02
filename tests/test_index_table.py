# -*- coding: utf-8 -*-
# ============== 测试：索引表的三层匹配与下限规则 ==============
# 对应这轮定的契约：
#   - 精确匹配（忽略大小写与空格）
#   - 包含匹配有三个下限：至少 2 字、只取最长命中、占查询长度 30% 以上
#   - 查不到要返回空（不能硬凑一个不相干的页）
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_index_table.py -q

import json
import sqlite3

from kb_ingest.index_table import MIN_COVER_RATIO, build_index, lookup, read_topology
from kb_ingest.schema import RefinedGroup
import pytest

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _g(canonical, aliases=None, *, type="concept", links=None, sources=None) -> RefinedGroup:
    return RefinedGroup(canonical=canonical, aliases=aliases or [], type=type,
                        definition="定义", links=links or [], confidence=0.9,
                        sources=sources or [])


def _db(tmp_path, groups):
    db = tmp_path / "index.db"
    build_index(groups, db)
    return db


BASE = {
    "大语言模型": _g("大语言模型", ["LLM", "大模型", "大语言模型"], links=["RAG"]),
    "RAG": _g("RAG", ["检索增强生成", "检索增强"], links=["大语言模型"]),
    "检索": _g("检索", type="concept"),
    "DeepSeek": _g("DeepSeek", type="entity"),
}


def test_exact_hit_by_canonical(tmp_path):
    db = _db(tmp_path, BASE)
    hits = lookup("RAG", db)
    assert hits and hits[0]["canonical"] == "RAG"


def test_exact_hit_is_case_and_space_insensitive(tmp_path):
    """大小写和空格不该影响命中——用户不会严格照抄页面标题。"""
    db = _db(tmp_path, BASE)
    assert lookup("llm", db)[0]["canonical"] == "大语言模型"
    assert lookup(" Deep Seek ", db)[0]["canonical"] == "DeepSeek"


def test_alias_maps_to_canonical(tmp_path):
    """问「大模型」，索引里正名是「大语言模型」，要靠别名表桥接。"""
    db = _db(tmp_path, BASE)
    hits = lookup("大模型", db)
    assert hits[0]["canonical"] == "大语言模型"


def test_contains_match_picks_longest(tmp_path):
    """「检索增强」既包含「检索」也命中「检索增强」这个别名，必须取最长。"""
    db = _db(tmp_path, BASE)
    hits = lookup("检索增强是什么", db)
    assert hits[0]["canonical"] == "RAG"


def test_short_term_does_not_swallow_long_query(tmp_path):
    """2 字词命中 8 字问题时比例不足 30%，不能采用——否则「检索」会吃掉一切。"""
    db = _db(tmp_path, BASE)
    hits = lookup("检索增强生成和向量检索的关系", db)
    assert all(h["canonical"] != "检索" or len("检索") >= len("检索增强生成和向量检索的关系") * MIN_COVER_RATIO
               for h in hits)


def test_reverse_contains_prefers_longer_alias(tmp_path):
    """「检索增强」不在别名表里，但它是「检索增强生成」的前缀，应该命中 RAG 而不是「检索」。"""
    groups = {
        "RAG": _g("RAG", ["检索增强生成"]),
        "检索": _g("检索"),
    }
    db = _db(tmp_path, groups)
    hits = lookup("检索增强", db)
    assert hits[0]["canonical"] == "RAG", f"实际命中：{[h['canonical'] for h in hits]}"


def test_two_entities_in_one_question(tmp_path):
    """长问句里的两个短实体都要召回：整句算比例会把 RAG(3/13) 误杀。"""
    db = _db(tmp_path, BASE)
    hits = lookup("RAG 和 LLM 什么关系", db)
    names = {h["canonical"] for h in hits}
    assert "RAG" in names and "大语言模型" in names


def test_unknown_returns_empty(tmp_path):
    """库里没有就必须返回空，不能硬匹配一个不相干的页。"""
    db = _db(tmp_path, BASE)
    assert lookup("量子纠缠", db) == []
    assert lookup("", db) == []


def test_limit_is_respected(tmp_path):
    db = _db(tmp_path, BASE)
    assert len(lookup("检索增强生成", db, limit=1)) <= 1


def test_build_reports_page_count(tmp_path):
    db = tmp_path / "x.db"
    stats = build_index(BASE, db)
    assert stats["pages"] == 4
    assert stats["aliases"] >= 4      # 正名 + 别名都进表


def test_missing_page_is_counted(tmp_path):
    """产物目录里没有对应文件时要说出来，防止索引和页面脱节。"""
    db = tmp_path / "y.db"
    stats = build_index(BASE, db, wiki_root=tmp_path)
    assert stats["missing_pages"] == 4


def test_group_sources_field_written_to_pages(tmp_path):
    """W6：pages.sources 取 RefinedGroup.sources 字段，sources 参数与 getattr 兜底已删。"""
    import json
    import sqlite3
    groups = {"RAG": _g("RAG", sources=["notes/a.md", "notes/b.md"])}
    db = _db(tmp_path, groups)
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT sources FROM pages WHERE canonical = 'RAG'").fetchone()
    conn.close()
    assert json.loads(row[0]) == ["notes/a.md", "notes/b.md"]


def test_topology_written_by_build_index(tmp_path):
    """W7：build_index 写 topology 表（页数/正文比例/出链总数），read_topology 读回。"""
    import sqlite3

    groups = {
        "甲": _g("甲", links=["乙"]),
        "乙": _g("乙"),
        "丙": _g("丙", type="entity"),
    }
    db = tmp_path / "topo.db"
    stats = build_index(groups, db, bodies={"甲": "甲的综述。"})
    topo = read_topology(db)
    assert topo is not None
    assert topo["pages_total"] == 3
    assert abs(topo["pages_with_bodies_ratio"] - 1 / 3) < 1e-9
    assert topo["out_links_total"] == 1
    assert stats["out_links_total"] == 1


def test_read_topology_missing_table_returns_none(tmp_path):
    """W7 之前的旧库没有 topology 表：read_topology 返回 None（路由走 pages 兜底）。"""
    import sqlite3

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE pages (canonical TEXT PRIMARY KEY, links TEXT)")
    conn.execute("INSERT INTO pages VALUES ('甲', '[]')")
    conn.commit()
    conn.close()
    assert read_topology(db) is None


def test_build_index_rejects_duplicate_canonicals(tmp_path):
    """W23 闸门：_norm 归一后同名的两页必须拦在建库之前，不许写出一库重复页。"""
    from kb_ingest import refine
    from kb_ingest.index_table import _dup_norm

    # 闸门必须用 refine 的归一函数（会去英文复数尾 s），不是本地查询用的 _norm
    assert _dup_norm is refine._norm
    groups = {"python": _g("python"), "Python": _g("Python")}
    with pytest.raises(ValueError) as exc:
        build_index(groups, tmp_path / "dup.db")
    msg = str(exc.value)
    assert "建库前发现 1 组字面重复页" in msg
    assert "python" in msg and "Python" in msg
    # connect 也在闸门之后：被拒绝的建库不该在磁盘上留下空 db
    assert not (tmp_path / "dup.db").exists()


def test_duplicate_gate_fires_before_drop(tmp_path):
    """闸门必须在 DROP TABLE 之前：拒绝时旧库原封不动（行数不变）。"""
    db = _db(tmp_path, BASE)
    with sqlite3.connect(str(db)) as conn:
        before = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    with pytest.raises(ValueError):
        build_index({"python": _g("python"), "Python": _g("Python")}, db)
    with sqlite3.connect(str(db)) as conn:
        after = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    assert before > 0 and after == before


def test_groups_loaded_from_file_bypassing_merge_are_rejected(tmp_path):
    """W21 的教训：build 增量复用直接 _load_groups 不归并，闸门也要拦住这条路。"""
    from kb_ingest import build as B

    path = tmp_path / "refined_groups.json"
    payload = {"count": 2, "groups": [_g("deepseek").model_dump(), _g("DeepSeek").model_dump()]}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    groups = B._load_groups(path)
    assert len(groups) == 2
    with pytest.raises(ValueError, match="字面重复页"):
        build_index(groups, tmp_path / "index.db")
