# -*- coding: utf-8 -*-
"""W14 第 1 步：navigator 候选池合并与滞留治理的契约测试。

抓住什么：
  - 排序 = 距离分（跳数近的出链优先）+ 相关分（页名/定义与查询词的字面重叠）；
  - 滞留衰减：连续 2 跳未选中分数 ×0.6；连续 3 跳未选中移出池（防池子膨胀）；
  - 池上限 limit=16（实际读取量仍由 pages_per_hop 控制，不因池变大而膨胀）；
  - 剧本级：第 1 跳未选中的页在第 2 跳候选里仍可见（用户拍板的合并候选池）。

全离线：FakeProvider 回放决策剧本，不调任何模型。
"""
import sqlite3

import pytest

from kb_retrieval import navigator as NAV
from kb_retrieval.navigator import navigate
from kb_retrieval.retriever import PageRef

pytestmark = pytest.mark.wiki_line


# ---------- 测试夹具 ----------

def make_db(tmp_path, extra=15):
    """最小 pages 表；extra 生成无关页，让池子有足够竞争者。"""
    db = tmp_path / "hop_pool.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE pages ("
        "canonical TEXT PRIMARY KEY, page_path TEXT, page_type TEXT,"
        "aliases TEXT, definition TEXT, links TEXT, sources TEXT)"
    )
    pages = [
        ("RAG", "概念/RAG.md", "concept", "[]", "检索增强生成", '["注意力机制"]', "[]"),
        ("注意力机制", "概念/注意力机制.md", "concept", "[]", "对序列加权聚合", '["向量检索"]', "[]"),
        ("向量检索", "概念/向量检索.md", "concept", "[]", "把文本变成向量找近邻", "[]", "[]"),
    ]
    pages += [(f"无关页{i:02d}", f"概念/无关页{i:02d}.md", "concept", "[]",
               "美食旅游攻略", "[]", "[]") for i in range(1, extra + 1)]
    conn.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?)", pages)
    conn.commit()
    conn.close()
    return str(db)


class FakeProvider:
    """按剧本回放决策答案。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def decide(self, state, questions, edges):
        self.calls.append({"state": state, "questions": questions, "edges": edges})
        return self.script.pop(0)


def fake_retrieve(query):
    """只给 RAG 一个起始候选，起始页剧本选它。"""
    return [
        PageRef(canonical="RAG", page_path="概念/RAG.md",
                page_type="concept", score=0.9, via="index"),
    ]


# ---------- _pool_score：距离 + 相关 + 衰减 ----------

def test_pool_score_distance_overlap_decay():
    query_norm = NAV._norm("检索增强生成")
    page = {"canonical": "RAG", "definition": "检索增强生成"}
    near = NAV._pool_score(query_norm, page, {"hop": 1, "missed": 0}, cur_hop=1)
    far = NAV._pool_score(query_norm, page, {"hop": 0, "missed": 0}, cur_hop=1)
    assert near > far                       # 距离分：入池跳数近的优先
    stale = NAV._pool_score(query_norm, page, {"hop": 1, "missed": 2}, cur_hop=1)
    assert stale == pytest.approx(near * 0.6)  # 连续 2 跳未选中：×0.6
    other = {"canonical": "美食", "definition": "菜谱"}
    assert NAV._pool_score(query_norm, other, {"hop": 1, "missed": 0}, 1) < near


def test_age_pool_reset_increment_evict():
    pool = {
        "选中页": {"via": "a", "hop": 0, "missed": 1},
        "未选页": {"via": "a", "hop": 0, "missed": 0},
        "老页": {"via": "a", "hop": 0, "missed": 2},
    }
    NAV._age_pool_candidates(pool, [{"canonical": "选中页"}])
    assert pool["选中页"]["missed"] == 0     # 选中归零
    assert pool["未选页"]["missed"] == 1     # 未选中 +1
    assert "老页" not in pool                # 连续 3 跳未选：移出池


def test_age_pool_empty_legal_all_miss():
    pool = {"页": {"via": "a", "hop": 0, "missed": 0}}
    NAV._age_pool_candidates(pool, [])
    assert pool["页"]["missed"] == 1


# ---------- _collect_candidates：排序与上限 ----------

def test_collect_candidates_sorts_by_relevance(tmp_path):
    conn = sqlite3.connect(make_db(tmp_path))
    conn.row_factory = sqlite3.Row
    pool = {
        "无关页甲": {"via": "RAG", "hop": 0, "missed": 0},
        "无关页02": {"via": "RAG", "hop": 0, "missed": 0},
        "向量检索": {"via": "注意力机制", "hop": 1, "missed": 0},
    }
    out = NAV._collect_candidates(conn, pool, {}, [], limit=2, cur_hop=1,
                                  query="向量检索")
    assert out[0]["canonical"] == "向量检索"   # 相关分把它排到最前
    assert len(out) == 2                       # limit 生效
    conn.close()


def test_collect_candidates_default_limit_16(tmp_path):
    conn = sqlite3.connect(make_db(tmp_path, extra=18))
    conn.row_factory = sqlite3.Row
    pool = {f"无关页{i:02d}": {"via": "RAG", "hop": 0, "missed": 0}
            for i in range(1, 19)}
    pool["向量检索"] = {"via": "注意力机制", "hop": 0, "missed": 0}
    # 19 个池条目、无查询词（missed_terms 也空）→ 只取前 16 个
    out = NAV._collect_candidates(conn, pool, {}, [])
    assert len(out) == 16                      # W14：池上限 16
    conn.close()


# ---------- 剧本级：合并候选池 ----------

def test_unselected_page_visible_in_next_hop(tmp_path):
    """第 1 跳未选中的页（向量检索）在第 2 跳候选 criteria 里仍可见。"""
    provider = FakeProvider([
        # 起始页选择：读 RAG
        {"answers": {"start_pages": {"choices": ["p0"],
                                "probabilities": {"p0": 0.95}}},
         "usage": {"input_tokens": 10, "output_tokens": 5}},
        # 第 1 跳：证据不够、继续扩展、选注意力机制
        {"answers": {"q1": {"noul": 0.2}, "q2": {"noul": 0.8},
                     "q3": {"choices": ["p0"], "probabilities": {"p0": 0.8}}},
         "usage": {"input_tokens": 20, "output_tokens": 8}},
        # 第 2 跳：证据足够，停步
        {"answers": {"q1": {"noul": 0.9}, "q2": {"noul": 0.1},
                     "q3": {"choices": [], "probabilities": {}}},
         "usage": {"input_tokens": 30, "output_tokens": 8}},
    ])
    state = navigate("RAG是什么", provider=provider, retriever=fake_retrieve,
                     db_path=make_db(tmp_path))
    assert state.stop_reason == "证据足够"
    # calls[0]=起始页选择, calls[1]=第 1 跳, calls[2]=第 2 跳
    criteria = provider.calls[2]["questions"]["q3"]["criteria"]
    assert "向量检索" in "".join(criteria.values())   # 未选页仍在候选里


def test_stale_page_evicted_after_three_misses(tmp_path):
    """连续 3 跳未被选中的页移出池：第 4 跳候选为空（q3 省略）。"""
    # 图：RAG 出链 [无关页01, 无关页02, 向量检索]；W16 起第 1 跳由程序按相关度
    # 直读头两页（无关页01/02），因此池里只留 向量检索 与两页各自的出链。
    # 之后每跳都选「无关页链」上的下一页，向量检索连续 3 跳未选中 → missed 3
    # → 第 3 跳末移出池 → 第 4 跳候选为空。
    db = tmp_path / "evict.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE pages ("
        "canonical TEXT PRIMARY KEY, page_path TEXT, page_type TEXT,"
        "aliases TEXT, definition TEXT, links TEXT, sources TEXT)"
    )
    pages = [
        ("RAG", "概念/RAG.md", "concept", "[]", "检索增强生成",
         '["无关页01", "无关页02", "向量检索"]', "[]"),
        ("向量检索", "概念/向量检索.md", "concept", "[]", "把文本变成向量找近邻", "[]", "[]"),
        ("无关页01", "概念/无关01.md", "concept", "[]", "美食", '["无关页03"]', "[]"),
        ("无关页02", "概念/无关02.md", "concept", "[]", "旅游", '["无关页04"]', "[]"),
        ("无关页03", "概念/无关03.md", "concept", "[]", "菜谱", "[]", "[]"),
        ("无关页04", "概念/无关04.md", "concept", "[]", "地图", "[]", "[]"),
    ]
    conn.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?)", pages)
    conn.commit()
    conn.close()
    provider = FakeProvider([
        {"answers": {"start_pages": {"choices": ["p0"],
                                "probabilities": {"p0": 0.95}}},
         "usage": {"input_tokens": 10, "output_tokens": 5}},
        # 第 1 跳：程序直读无关页01/02（不发 q3）；向量检索留在池里 missed=1
        {"answers": {"q1": {"noul": 0.2}, "q2": {"noul": 0.8}},
         "usage": {"input_tokens": 20, "output_tokens": 8}},
        # 第 2 跳：读无关页03（用 canonical 选，不依赖池内排序）
        {"answers": {"q1": {"noul": 0.2}, "q2": {"noul": 0.8},
                     "q3": {"choices": ["无关页03"], "probabilities": {"p0": 0.8}}},
         "usage": {"input_tokens": 20, "output_tokens": 8}},
        # 第 3 跳：读无关页04（此后向量检索 missed=3，移出池）
        {"answers": {"q1": {"noul": 0.2}, "q2": {"noul": 0.8},
                     "q3": {"choices": ["无关页04"], "probabilities": {"p0": 0.8}}},
         "usage": {"input_tokens": 20, "output_tokens": 8}},
        # 第 4 跳：池已空 → q3 省略；q1 判证据足够，停步
        {"answers": {"q1": {"noul": 0.9}, "q2": {"noul": 0.1}},
         "usage": {"input_tokens": 20, "output_tokens": 8}},
    ])
    state = navigate("RAG是什么", provider=provider, retriever=fake_retrieve,
                     db_path=str(db), max_hops=4)
    assert "向量检索" not in state.visited      # 从未被读
    assert state.stop_reason == "证据足够"      # 第 4 跳 q1 高概率停步
    assert not state.degraded
    # 第 1 跳不发 q3（W16 程序直读）；第 2、3 跳候选里向量检索都还在
    assert "q3" not in provider.calls[1]["questions"]
    for call in provider.calls[2:4]:
        assert "向量检索" in "".join(call["questions"]["q3"]["criteria"].values())
    # 第 4 跳：池被清空 → 候选为空 → q3 被省略
    assert "q3" not in provider.calls[4]["questions"]
