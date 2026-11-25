# -*- coding: utf-8 -*-
"""RAG 线切片体检：只读统计 + 参数推荐（零 token，不调模型）。

为什么需要这个脚本
------------------
"单块上限设 500 还是 800"这个问题不能靠拍数字回答：实测两个库，95~98% 的"节"只有一块，
块的大小由**作者的标题结构**决定，不由 target_chars 决定。所以参数只能按每个库自己的语料
算出来。这个脚本只读索引库，把分布打出来，按三段夹取给出推荐值，供界面显示、供用户覆盖。

只读约定
--------
默认不写库（连 SQLite 都是 mode=ro 打开）。要落盘必须显式 --save，或由建库/接口调用
save_advice()，因为它们才是"决定参数"的场合。

口径（写死在这里，避免文档与实现各说一套）
------------------------------------------
1. 分位数一律用 **nearest-rank**：index = ceil(p * n) - 1，取排序后的第 index 个。
   不用线性插值——线性插值会给出 569 这种"库里不存在的块长"，没法用来解释推荐值。
2. **块长**和**节长**是两个东西：块长决定"碎片率/超限"（碎片率与 p25 用它），
   节长决定上限推荐（upper_bound = 节长 p90）。文档里 579 是块长 p90，不能拿去当
   节长 p90 用，两者差 30 字左右。
3. 节长按 heading_path 分组求和，**扣掉相邻块之间的重叠**：重叠是复制进下一块的开头，
   不扣就会把同一段文字算两遍，节长虚高、推荐上限跟着虚高。
   重叠长度按 kb_chunker._apply_overlap 的同一套算法反推（整行起点、最多 CHUNK_OVERLAP 字）。
4. 推荐值夹取后**取整**：上限到 50（550 / 700），合并下限到 10（120 / 200）。
   不取整会得到 546 这种"能算出来但没法当参数用"的数，587→600 的断层就是这么来的。
   精确值仍保留在 advice["metrics"] 里，界面上两个都给。

用法
----
    python tools/chunk_health.py                                  # 体检 data/kb_index.db
    python tools/chunk_health.py --db data/eval_work/kb_index.db  # 体检评测库
    python tools/chunk_health.py --json                           # 给接口/前端用
    python tools/chunk_health.py --json --target 600              # 顺带估算改成 600 的块数
    python tools/chunk_health.py --save                           # 把推荐写进 meta（显式）
"""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
from collections import OrderedDict, defaultdict
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from kb_chunker import CHUNK_OVERLAP, CHUNK_SECTION_SPLIT_LEVEL  # noqa: E402

DEFAULT_DB = os.path.join(PROJECT_ROOT, "data", "kb_index.db")

# 体检阈值：改这些数之前先想清楚会对两个库的推荐值产生什么影响
FRAG_CHARS = 150          # 少于这么多字的块算碎片（送进模型说明不了事）
TINY_CHARS = 100          # 更极端的碎片，单独报一个数
OVER_LIMIT_CHARS = 1200   # 超过它说明上限失守，是 bug 不是配置
FRAG_RATE_FOR_DEEP = 0.25 # 碎片率高于它就把切点做粗（只在 H2 切）

# 推荐值夹取范围（SPEC 4.1.1 定的三段夹取）
UPPER_CLAMP = (500, 1200)
MERGE_CLAMP = (100, 250)
TARGET_MIN, TARGET_MAX = 400, 1600   # 用户可覆盖范围

# 取整档位
UPPER_STEP = 50
MERGE_STEP = 10

# 重建耗时粗估：来自 2026-11-25 实测，评测库 1,196 块重建 chunks + 重跑向量约 27 分钟。
# 明显是机器相关的常数，改了机器要重新标定；界面必须写"粗估"。
SECONDS_PER_BLOCK = 1.35

PERCENTILES = (("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p90", 0.90))


# ============== 分布统计 ==============

def percentile(values, p):
    """nearest-rank 分位数：取排序后第 ceil(p*n) 个，绝不插值。"""
    if not values:
        return 0
    vals = sorted(values)
    rank = max(1, min(len(vals), int(math.ceil(p * len(vals)))))
    return vals[rank - 1]


def distribution(values):
    """一个序列的分布摘要（len/p10/p25/p50/p90/max）。"""
    stats = OrderedDict()
    stats["n"] = len(values)
    for name, p in PERCENTILES:
        stats[name] = percentile(values, p)
    stats["max"] = max(values) if values else 0
    return stats


def overlap_prefix_len(prev_text, cur_text, overlap=CHUNK_OVERLAP):
    """反推 cur_text 开头有多少字是从 prev_text 尾巴复制过来的重叠。

    照着 kb_chunker._apply_overlap 的算法重算：取上一块最后 overlap 个字，从第一个换行处
    往后截（避免从半句开始），然后整段贴到下一块开头。所以只要 next.startswith(tail) 成立，
    这段就是重叠。重算而不是"猜最长公共前后缀"，是因为语句里本来就有重复的长短语，
    猜法会误判。
    """
    if not prev_text or not cur_text or overlap <= 0:
        return 0
    tail = prev_text[-overlap:]
    nl = tail.find("\n")
    if nl >= 0:
        tail = tail[nl + 1:]
    if not tail or not tail.strip():
        return 0
    return len(tail) if cur_text.startswith(tail) else 0


def collect_rows(conn):
    """按文件、按块序读出全部块（不读 files 表的其他列，够用就好）。"""
    sql = ("SELECT file_id, seq, heading_path, start_line, end_line, text "
           "FROM chunks ORDER BY file_id, seq")
    return conn.execute(sql).fetchall()


def build_metrics(conn, raw_sections=None, over_limit=None):
    """从索引库算出全部体检指标（纯读）。

    参数 raw_sections：索引器建库时记下的「合并前、无重叠」原始节长（meta.chunk_section_lens
      拍平成一张列表）。传了就**以它为准**算 sections / section_len / total_chars，因为节长只由
      标题结构与 split_level 决定；从 chunks 反推出来的那份会随 target、merge_min 变，等于拿
      上一次的输出当这一次的输入，推荐值会一路棘轮（550→1000→1200）。
      不传则退回按 chunks 反推（老库、测试库），口径退化但结果仍然自洽。

    返回 dict：
      files_with_body / blocks / sections / single_chunk_ratio / section_source
      block_len {n,p10,p25,p50,p90,max} / section_len {...}
      frag_rate / tiny_rate / over_limit / over_limit_samples
      total_chars（扣重叠后的正文字数）
    """
    # 超限判定的门槛：默认 1,200 字（文档里的硬线）；索引记着上次重建的上限时，
    # 用「上限 + 重叠」——否则按 1,200 字重建、块尾叠 150 字重叠，立刻会有几十块"超限"。
    limit = int(over_limit or OVER_LIMIT_CHARS)
    rows = collect_rows(conn)
    blocks = [len(r[5] or "") for r in rows]
    over = [(r[0], r[1], r[2], len(r[5] or ""), r[3], r[4])
            for r in rows if len(r[5] or "") > limit]

    files_with_body = conn.execute(
        "SELECT COUNT(DISTINCT file_id) FROM chunks").fetchone()[0]

    # 节长：同文件内按 seq 顺序扫，遇到同一个 heading_path 就继续累加；
    # 每个块的**开头重叠**一律扣掉（那部分字已经在上一块里算过），
    # 这样 sum(节长) == 全库去重正文字数。
    sec_len = defaultdict(int)
    sec_blocks = defaultdict(int)
    prev_text = ""
    for file_id, _seq, path, _sl, _el, text in rows:
        text = text or ""
        cut = overlap_prefix_len(prev_text, text)
        key = (file_id, path or "")
        sec_len[key] += len(text) - cut
        sec_blocks[key] += 1
        prev_text = text

    section_lens = list(sec_len.values())
    single = sum(1 for v in sec_blocks.values() if v == 1)
    total = sum(section_lens)
    # 有原始节长就换掉「从块反推」的那份：single_chunk_ratio 仍然只能从块上量（它问的正是
    # 「哪些节最后只落了一个块」），其余分节指标一律用原始结构，保证调参不改变推荐输入。
    section_source = "derived"
    if raw_sections:
        section_lens = list(raw_sections)
        total = sum(section_lens)
        section_source = "raw"

    metrics = OrderedDict()
    metrics["files_with_body"] = files_with_body
    metrics["blocks"] = len(rows)
    metrics["sections"] = len(section_lens)
    # 分母用「从块反推出来的节数」：这个比值的问法是「哪些节最后只落了一个块」，
    # 只能从块上量；原始节数是另一个口径，两者相除会得到 >1 的数（实测 1.40）。
    metrics["single_chunk_ratio"] = round(single / len(sec_len), 4) if sec_len else 0.0
    metrics["block_len"] = distribution(blocks)
    metrics["section_len"] = distribution(section_lens)
    metrics["frag_rate"] = round(sum(1 for b in blocks if b < FRAG_CHARS) / len(blocks), 4) if blocks else 0.0
    metrics["tiny_rate"] = round(sum(1 for b in blocks if b < TINY_CHARS) / len(blocks), 4) if blocks else 0.0
    metrics["over_limit"] = len(over)
    metrics["over_limit_chars"] = limit
    metrics["over_limit_samples"] = [
        OrderedDict([("rel_path", _rel_path(conn, f)), ("seq", s), ("heading_path", h),
                     ("chars", n), ("start_line", a), ("end_line", b)])
        for f, s, h, n, a, b in sorted(over, key=lambda x: -x[3])[:10]
    ]
    metrics["total_chars"] = total
    metrics["section_source"] = section_source
    metrics["_section_lens"] = section_lens   # 内部用，输出前删掉
    return metrics


def _rel_path(conn, file_id):
    row = conn.execute("SELECT rel_path FROM files WHERE id = ?", (file_id,)).fetchone()
    return row[0] if row else str(file_id)


# ============== 推荐 ==============

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _round_to(v, step):
    """四舍五入到档位（0.5 向上），不向偶数取整——556 和 546 都该落到 550。"""
    return int(math.floor(v / step + 0.5) * step)


def recommend(metrics):
    """三段夹取 + 取整，返回推荐参数与逐条理由。"""
    frag = metrics["frag_rate"]
    split_level = CHUNK_SECTION_SPLIT_LEVEL if frag <= FRAG_RATE_FOR_DEEP else 1

    sec_p90 = metrics["section_len"]["p90"]
    upper_exact = _clamp(sec_p90, *UPPER_CLAMP)
    upper = _round_to(upper_exact, UPPER_STEP)

    # 合并下限取「节的短尾」而不是「块的短尾」：块长随 target 变，用它当输入同样会棘轮
    # （按 550 建完 p25=270，推荐就跳到 250，再建再跳）。节的 p25 只由标题结构决定，稳定。
    sec_p25 = metrics["section_len"]["p25"]
    merge_exact = _clamp(sec_p25, *MERGE_CLAMP)
    merge = _round_to(merge_exact, MERGE_STEP)

    reasons = [
        "小节长度中位 %d 字、90%% 的节短于 %d 字，取整后推荐单块上限 %d 字" % (
            metrics["section_len"]["p50"], sec_p90, upper),
        "%d%% 的块不足 %d 字，%s" % (
            round(frag * 100), FRAG_CHARS,
            "碎片偏多，切点做粗（只在 H2 切）" if split_level == 1
            else "碎片在可接受范围，切到 H3 以下"),
        "节长 p25 = %d 字，短于它的碎片并入同节相邻块（合并下限 %d 字）" % (sec_p25, merge),
        "%d%% 的节只有一块：块大小由标题结构决定，调上限影响很小，真正影响检索的是碎片合并" % (
            round(metrics["single_chunk_ratio"] * 100)),
    ]
    if metrics["over_limit"]:
        reasons.append("有 %d 块超过 %d 字（最长 %d）：上限加重叠之后的正常水位，"
                       "若重建后仍超，说明切块没真正卡住上限" % (
                           metrics["over_limit"], metrics.get("over_limit_chars", OVER_LIMIT_CHARS),
                           metrics["block_len"]["max"]))

    return OrderedDict([
        ("target_chars", upper),
        ("target_chars_exact", int(upper_exact)),
        ("merge_min", merge),
        ("merge_min_exact", int(merge_exact)),
        ("split_level", split_level),
        ("overlap", CHUNK_OVERLAP),
        ("reasons", reasons),
    ])


def advice_text(metrics, rec):
    """界面上那句"经过检测与计算"，不许出现"最优"。"""
    return ("经过检测与计算：本库 %d 篇 / %s，小节长度中位 %d 字、90%% 的节短于 %d 字，"
            "因此推荐单块上限 %d 字（可调整 %d–%d）。" % (
                metrics["files_with_body"], _wan(metrics["total_chars"]),
                metrics["section_len"]["p50"], metrics["section_len"]["p90"],
                rec["target_chars"], TARGET_MIN, TARGET_MAX))


def _wan(n):
    """带单位的字数：>=1 万走"x.x 万字"，否则"1234 字"（避免出现"5.2 万 字"这种中缝空格）。"""
    if n >= 10000:
        return "%.1f 万字" % (n / 10000.0)
    return "%d 字" % n


def fingerprint(metrics):
    """语料指纹：语料变了就该重新体检。只看规模与分布，不看文件名（改名不该触发重算）。"""
    raw = "%d|%d|%d|%d|%d" % (
        metrics["files_with_body"], metrics["blocks"], metrics["sections"],
        metrics["total_chars"], metrics["section_len"]["p90"])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


# ============== 重建估算 ==============

def estimate_blocks(section_lens, target, merge_min):
    """改上限后的块数粗估。

    算法：每节按 target 切开，块数 = ceil(节长/target)；若切开后的单块小于合并下限，
    就往回并（块数减一），直到不低于下限或只剩一块。标题结构优先于长度，所以有子标题的节
    实际会切得更碎——这就是估计值只能写"预计"的原因，验收允许 20% 误差。

    实测偏差（2026-11-25）：主库 829 估 / 790 实（+4.9%）；企业库 1,191 估 / 987 实（+20.6%）。
    企业库偏高的原因是它节多而短（节长 p25 253），实际切块时大量小节被 merge_min 并掉了，
    而这里只在节内往回并、不跨节合并。曾经试过"逐文件模拟合并"的版本，反而把主库低估 20%
    （主库长节多，段落装填会额外多切出块）。两个方向的误差互相抵消不了，所以留这个保守值。
    """
    total = 0
    for length in section_lens:
        if length <= 0:
            continue
        k = max(1, int(math.ceil(length / float(target))))
        while k > 1 and length / float(k) < merge_min:
            k -= 1
        total += k
    return total


def estimate_seconds(blocks):
    return int(round(blocks * SECONDS_PER_BLOCK))


# ============== 组装 / 落盘 ==============

def _display_path(path: str) -> str:
    """库路径的展示形式：能相对项目根就相对化，跨盘符则保留绝对路径。"""
    try:
        return os.path.relpath(path, PROJECT_ROOT).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def health_report(db_path, target_override=None, split_level_override=None):
    """体检 + 推荐，返回可直接 JSON 化的 dict（同时用于 CLI 与接口）。"""
    # 路径展示在 Windows 上要防跨盘符（tmp_path 在 C:、项目在 E: 时 relpath 会抛 ValueError）

    conn = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
    try:
        conn.row_factory = None
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall()) if _has_table(conn, "meta") else {}
        built_cfg = _built_config(meta)
        limit = OVER_LIMIT_CHARS
        if built_cfg and built_cfg.get("target_chars"):
            limit = int(built_cfg["target_chars"]) + CHUNK_OVERLAP
        metrics = build_metrics(conn, _raw_section_lens(meta), limit)
    finally:
        conn.close()

    section_lens = metrics.pop("_section_lens")
    rec = recommend(metrics)

    report = OrderedDict()
    report["db"] = _display_path(db_path)
    report["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    report["metrics"] = metrics
    report["recommend"] = rec
    report["text"] = advice_text(metrics, rec)
    report["fingerprint"] = fingerprint(metrics)
    report["current"] = _current_config(meta)
    report["built"] = built_cfg
    needs_rebuild, rebuild_reason = _rebuild_status(meta)
    report["needs_rebuild"] = needs_rebuild
    report["rebuild_reason"] = rebuild_reason

    target = int(target_override or rec["target_chars"])
    target = _clamp(target, TARGET_MIN, TARGET_MAX)
    split_level = int(split_level_override or rec["split_level"])
    est_blocks = estimate_blocks(section_lens, target, rec["merge_min"])
    report["estimate"] = OrderedDict([
        ("target_chars", target),
        ("split_level", split_level),
        ("blocks", est_blocks),
        ("seconds", estimate_seconds(est_blocks)),
        # 估算是照着「当前索引里的分节结构」推算的：原文新增或改动过的文件会多切出块，
        # 久未重建的库（索引落后于磁盘）实际块数会明显高于这个数字。
        ("note", "按当前索引的分节结构推算；原文有新增或改动时，实际块数会更多。"),
    ])
    return report


def _raw_section_map(meta):
    """读 meta.chunk_section_lens（rel_path -> [节长,...]）；老库返回 {}。"""
    try:
        stored = json.loads(meta.get("chunk_section_lens") or "null")
    except ValueError:
        return {}
    if not isinstance(stored, dict):
        return {}
    return {k: v for k, v in stored.items() if isinstance(v, list) and v}


def _raw_section_lens(meta):
    """把 meta.chunk_section_lens（rel_path -> [节长,...]）拍平成一张列表；老库返回 []。"""
    try:
        stored = json.loads(meta.get("chunk_section_lens") or "null")
    except ValueError:
        return []
    if not isinstance(stored, dict):
        return []
    lens = [n for values in stored.values() if isinstance(values, list)
            for n in values if isinstance(n, int)]
    return lens


def _has_table(conn, name):
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return row is not None


def _current_config(meta):
    """库里现在实际生效的参数。没有记录 = 全是默认值，别假装知道。"""
    if "chunk_target" not in meta and "chunking_config" not in meta:
        return OrderedDict([("source", "default"), ("target_chars", 800),
                            ("merge_min", None), ("split_level", None)])
    if "chunking_config" in meta:
        try:
            cfg = json.loads(meta["chunking_config"] or "{}")
        except ValueError:
            cfg = {}
        # source 优先取记录里的来源（auto/user），没有该键才退化成"来自 chunking_config"
        return OrderedDict([("source", cfg.get("source") or "chunking_config"),
                            ("target_chars", cfg.get("target_chars", 800)),
                            ("merge_min", cfg.get("merge_min")),
                            ("split_level", cfg.get("split_level"))])
    return OrderedDict([("source", meta.get("chunk_source", "auto")),
                        ("target_chars", int(meta.get("chunk_target", 800))),
                        ("merge_min", int(meta["chunk_merge_min"]) if meta.get("chunk_merge_min") else None),
                        ("split_level", int(meta["chunk_split_level"]) if meta.get("chunk_split_level") else None)])


def _built_config(meta):
    """上次重建实际用的参数（索引事实）；老库没有这条记录时返回 None。"""
    raw = meta.get("chunk_built_config")
    if not raw:
        return None
    try:
        built = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(built, dict):
        return None
    return OrderedDict([
        ("target_chars", built.get("target_chars")),
        ("merge_min", built.get("merge_min")),
        ("split_level", built.get("split_level")),
        ("blocks", built.get("blocks")),
        ("built_at", built.get("built_at")),
    ])


def _rebuild_status(meta):
    """返回 (是否需要重建, 原因)。判断的是「配置的参数」与「索引里实际切的参数」是否一致。

    这里刻意不跟"推荐值"比较：用户把上限设成 550 且已经按 550 重建过，就不需要重建，
    哪怕体检推荐 1000。早先版本比的是推荐值，于是刚重建完也会一直提示"需要重建"。
    """
    cur = _current_config(meta)
    if cur["source"] == "default":
        return True, "库里没有切片参数记录，索引是按默认值切的"
    built = _built_config(meta)
    if built is None:
        return True, "上次重建用的参数没有记录，无法确认索引与新参数是否一致"
    for key in ("target_chars", "merge_min", "split_level"):
        want = cur.get(key)
        if want is None:
            continue
        if built.get(key) != want:
            return True, "参数已改（%s：%s → %s），重建后才会生效" % (
                key, built.get(key), want)
    if not meta.get("chunk_section_lens"):
        # 旧版建的库没有原始分节统计：此时体检只能从块反推，推荐值会随上次参数漂移。
        # 重建一次就把这份结构记录补上，之后调参不再改变推荐输入。
        return True, "索引里没有分节结构记录（旧版建的），重建一次体检才准"
    return False, ""


def _needs_rebuild(meta):
    """兼容旧调用点的薄封装：只要布尔值。"""
    return _rebuild_status(meta)[0]


def save_advice(db_path, report, source="auto", target=None):
    """把参数与体检结论写进 meta。由建库流程或 POST /api/chunk/config 调用，CLI 默认不写。

    参数 source：auto = 用推荐值；user = 用用户填的值（此时 target 是用户填的数）。
    chunking_config 一并更新——建库流程是读这个键决定 target_chars 的，只写 chunk_target
    会出现"体检说 600、重建还按 800 跑"的两张皮。
    chunk_advice 里始终保留**推荐值**与体检统计，所以用户改用 600 之后再体检，
    界面仍然能说"推荐值已变为 550"。
    """
    target = int(target or report["recommend"]["target_chars"])
    target = _clamp(target, TARGET_MIN, TARGET_MAX)
    cfg = OrderedDict([
        ("strategy", "auto"),
        ("target_chars", target),
        ("merge_min", report["recommend"]["merge_min"]),
        ("split_level", report["recommend"]["split_level"]),
        ("source", source),
    ])
    payload = dict(report)
    payload.pop("db", None)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        rows = [
            ("chunking_config", json.dumps(cfg, ensure_ascii=False)),
            ("chunk_target", str(target)),
            ("chunk_merge_min", str(report["recommend"]["merge_min"])),
            ("chunk_split_level", str(report["recommend"]["split_level"])),
            ("chunk_source", source),
            ("chunk_advice", json.dumps(payload, ensure_ascii=False)),
        ]
        conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", rows)
        conn.commit()
    finally:
        conn.close()


# ============== CLI ==============

def _print_report(report):
    m = report["metrics"]
    rec = report["recommend"]
    bl, sl = m["block_len"], m["section_len"]
    print("库：%s" % report["db"])
    print("规模：%d 篇有正文 / %d 块 / %d 节 / 正文 %s 字（已扣重叠）" % (
        m["files_with_body"], m["blocks"], m["sections"], _wan(m["total_chars"])))
    print("单块节占比：%d%%" % round(m["single_chunk_ratio"] * 100))
    print("块长：p10 %d | 中位 %d | p90 %d | 最长 %d" % (bl["p10"], bl["p50"], bl["p90"], bl["max"]))
    print("节长：p10 %d | 中位 %d | p90 %d | 最长 %d" % (sl["p10"], sl["p50"], sl["p90"], sl["max"]))
    print("碎片率 <%d 字：%d%%（<%d 字：%d%%）" % (
        FRAG_CHARS, round(m["frag_rate"] * 100), TINY_CHARS, round(m["tiny_rate"] * 100)))
    print("超限块 >%d 字：%d" % (OVER_LIMIT_CHARS, m["over_limit"]))
    for s in m["over_limit_samples"][:5]:
        print("  - %s #%d %s：%d 字（行 %d-%d）" % (
            s["rel_path"], s["seq"], s["heading_path"], s["chars"], s["start_line"], s["end_line"]))
    print("")
    print("推荐：上限 %d（精确 %d）/ 合并下限 %d（精确 %d）/ split_level %d / 重叠 %d" % (
        rec["target_chars"], rec["target_chars_exact"], rec["merge_min"],
        rec["merge_min_exact"], rec["split_level"], rec["overlap"]))
    for r in rec["reasons"]:
        print("  · %s" % r)
    print("")
    print(report["text"])
    cur = report["current"]
    built = report.get("built")
    print("当前配置：%s，上限 %s%s" % (
        cur["source"], cur["target_chars"],
        "（%s）" % report["rebuild_reason"] if report["needs_rebuild"] else "（与索引一致）"))
    if built:
        print("上次重建：上限 %s / 合并下限 %s / split_level %s / %s 块 @ %s" % (
            built["target_chars"], built["merge_min"], built["split_level"],
            built["blocks"], built["built_at"]))
    est = report["estimate"]
    print("若改为上限 %d：预计 %d 块，粗估 %d 秒（约 %.1f 分钟）" % (
        est["target_chars"], est["blocks"], est["seconds"], est["seconds"] / 60.0))
    if est.get("note"):
        print("  · %s" % est["note"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="RAG 线切片体检（只读）")
    ap.add_argument("--db", default=DEFAULT_DB, help="索引库路径，默认 data/kb_index.db")
    ap.add_argument("--json", action="store_true", help="输出 JSON（给接口/前端用）")
    ap.add_argument("--target", type=int, default=None, help="顺带估算改成该上限后的块数")
    ap.add_argument("--save", action="store_true", help="把推荐写进 meta（显式开启）")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.db):
        print("找不到索引库：%s" % args.db, file=sys.stderr)
        return 2

    report = health_report(args.db, target_override=args.target)
    if args.save:
        save_advice(args.db, report)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
