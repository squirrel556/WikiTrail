# -*- coding: utf-8 -*-
# ============== 测试：切片体检与参数推荐的口径 ==============
# 对应这轮钉死的四条（都是"文档说一套、代码做另一套"踩出来的）：
#   1. 分位数用 nearest-rank，不用线性插值（插值会算出库里不存在的块长：569）
#   2. 块长管碎片率与 p25，节长管上限推荐（579 是块长，不能当节长 p90 用）
#   3. 节长扣掉相邻块的重叠，同一段字只算一次
#   4. 推荐值夹取后取整（上限到 50、合并下限到 10），精确值另存
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_chunk_health.py -q

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import chunk_health as H  # noqa: E402

# W10 测试分账：本文件属于 RAG 线（kb_search 包/kb_answer/kb_agent）。
pytestmark = pytest.mark.rag_line

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE files (id INTEGER PRIMARY KEY, rel_path TEXT);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY, file_id INTEGER, seq INTEGER, heading_path TEXT,
    start_line INTEGER, end_line INTEGER, text TEXT
);
"""


def _db(tmp_path, rows, meta=None, files=(("a.md",),)):
    """造一个最小索引库：rows = [(file_id, seq, heading_path, text), ...]。"""
    path = tmp_path / "idx.db"
    conn = sqlite3.connect(str(path))
    conn.executescript(SCHEMA)
    for (rel,) in files:
        conn.execute("INSERT INTO files (rel_path) VALUES (?)", (rel,))
    for i, (file_id, seq, heading, text) in enumerate(rows):
        conn.execute(
            "INSERT INTO chunks (file_id, seq, heading_path, start_line, end_line, text) "
            "VALUES (?,?,?,?,?,?)", (file_id, seq, heading, i + 1, i + 2, text))
    for key, value in (meta or {}).items():
        conn.execute("INSERT INTO meta (key, value) VALUES (?,?)", (key, value))
    conn.commit()
    conn.close()
    return str(path)


def test_percentile_is_nearest_rank_not_interpolated():
    """1..10 的 p90 必须是 9（第 9 个），不是线性插值的 9.1。"""
    values = list(range(1, 11))
    assert H.percentile(values, 0.10) == 1
    assert H.percentile(values, 0.25) == 3
    assert H.percentile(values, 0.50) == 5
    assert H.percentile(values, 0.90) == 9
    # 结果一定来自样本本身：插值会给出库里不存在的数
    assert H.percentile([569, 579, 566], 0.90) in (566, 569, 579)


def test_round_to_half_up():
    """546 和 697 是实测节长 p90，必须落到 550 / 700（这是 579→600 断层的替代规则）。"""
    assert H._round_to(546, H.UPPER_STEP) == 550
    assert H._round_to(697, H.UPPER_STEP) == 700
    assert H._round_to(525, H.UPPER_STEP) == 550
    assert H._round_to(124, H.MERGE_STEP) == 120
    assert H._round_to(199, H.MERGE_STEP) == 200


def test_overlap_prefix_len_recomputes_chunker_tail():
    """重叠长度按 kb_chunker._apply_overlap 的算法反推：整行起点、最多 150 字。"""
    prev = "第一行\n第二行这一句会被复制过去"
    assert H.overlap_prefix_len(prev, prev[-12:]) == 12     # 从换行后开始，整段都是重叠
    assert H.overlap_prefix_len(prev, "完全不相干的开头") == 0
    assert H.overlap_prefix_len("", "任意") == 0


def test_metrics_dedupe_overlap_and_keep_block_vs_section_apart(tmp_path):
    """手算得出来的小库：块长 100/150/80，节长 150/80。"""
    first = "0123456789" * 10                     # 100 字
    second = first + "x" * 50                     # 150 字，开头 100 字是重叠
    db = _db(tmp_path, [
        (1, 0, "A", first),
        (1, 1, "A", second),
        (1, 2, "B", "y" * 80),
    ])
    report = H.health_report(db)
    m = report["metrics"]
    assert m["blocks"] == 3 and m["sections"] == 2
    assert m["block_len"]["p50"] == 100 and m["block_len"]["p90"] == 150
    # 节长 A = 100 + (150-100) = 150，B = 80；不扣重叠会算成 250
    assert m["section_len"]["p90"] == 150
    assert m["total_chars"] == 230
    assert m["single_chunk_ratio"] == 0.5
    assert m["frag_rate"] == pytest.approx(2 / 3, abs=1e-4)


def test_recommend_clamps_and_rounds(tmp_path):
    """三段夹取：碎片多→只在 H2 切；上限夹在 500~1200；合并下限夹在 100~250。"""
    db = _db(tmp_path, [
        (1, 0, "A", "0" * 100),
        (1, 1, "A", "x" * 150),
        (1, 2, "B", "y" * 80),
    ])
    rec = H.health_report(db)["recommend"]
    assert rec["split_level"] == 1                 # 碎片率 67% > 25%
    assert rec["target_chars"] == 500              # 节长 p90 = 150，被下限夹住
    assert rec["target_chars_exact"] == 500
    assert rec["merge_min"] == 100                 # 块长 p25 = 80，被下限夹住
    assert rec["overlap"] == 150


def test_recommend_is_reproducible(tmp_path):
    """同一库跑两次必须完全一致（验收要求：推荐值可复现）。"""
    db = _db(tmp_path, [
        (1, 0, "A", "0" * 300),
        (1, 1, "A", "1" * 400),
        (1, 2, "B", "2" * 1200),
    ])
    a, b = H.health_report(db), H.health_report(db)
    a.pop("generated_at")
    b.pop("generated_at")
    assert json.dumps(a, sort_keys=True, ensure_ascii=False) == json.dumps(b, sort_keys=True, ensure_ascii=False)


def test_over_limit_counts_own_text_only(tmp_path):
    """1300 字的块但其中 150 字是重叠 → 自己只有 1150 字，不算超限。"""
    head = "0" * 1150
    db = _db(tmp_path, [
        (1, 0, "A", head),
        (1, 1, "A", head[-150:] + "1" * 10),
    ])
    m = H.health_report(db)["metrics"]
    assert m["over_limit"] == 0
    assert m["block_len"]["max"] == 1150


def test_default_config_means_rebuild_needed(tmp_path):
    """库里没有参数记录时，current.source 必须是 default（不能假装知道按多少字切的）。"""
    db = _db(tmp_path, [(1, 0, "A", "0" * 600)])
    report = H.health_report(db)
    assert report["current"]["source"] == "default"
    assert report["current"]["target_chars"] == 800
    assert report["needs_rebuild"] is True


def test_save_advice_writes_five_keys_and_keeps_recommendation(tmp_path):
    """用户填 600 时：chunk_source=user、chunk_target=600，但 advice 里仍留推荐值。"""
    db = _db(tmp_path, [(1, 0, "A", "0" * 600), (1, 1, "B", "1" * 700)])
    report = H.health_report(db, target_override=600)
    H.save_advice(db, report, source="user", target=600)

    conn = sqlite3.connect(db)
    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    conn.close()
    assert meta["chunk_source"] == "user"
    assert meta["chunk_target"] == "600"
    assert set(["chunk_merge_min", "chunk_split_level", "chunk_advice"]) <= set(meta)
    # 建库流程读的是 chunking_config，必须同步，否则"体检说 600、重建还按 800 跑"
    assert json.loads(meta["chunking_config"])["target_chars"] == 600
    advice = json.loads(meta["chunk_advice"])
    assert advice["recommend"]["target_chars"] == report["recommend"]["target_chars"]

    # 再体检：当前值 600 ≠ 推荐值 → 提示需要重建（"推荐值已变为 X" 的数据来源）
    again = H.health_report(db)
    assert again["current"]["source"] == "user"
    assert again["current"]["target_chars"] == 600
    assert again["needs_rebuild"] is True


def test_estimate_blocks_merges_back_below_merge_min():
    """估算按"每节切几块"算，切完小于合并下限就往回并。"""
    assert H.estimate_blocks([1000], 550, 120) == 2      # 1000/550 → 2 块，每块 500 ≥ 120
    assert H.estimate_blocks([600], 550, 120) == 2       # 600 切成 2 块各 300，仍 ≥ 120
    assert H.estimate_blocks([560], 550, 400) == 1       # 各 280 < 400，并回 1 块
    assert H.estimate_blocks([100], 550, 120) == 1
