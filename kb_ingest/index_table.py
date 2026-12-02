# -*- coding: utf-8 -*-
# ============== 模块名称：index_table（索引表：给程序用的"目录卡片柜"）==============
# 模块名由来：index = 索引，table = 表。把 223 个页面压成一张能秒查的表。
#
# 它和另外两个东西的区别（这三个最容易混）：
#   枢纽页   —— 一个概念一页，有正文，给人读
#   目录.md  —— 一份清单，给人翻
#   索引表   —— 一张 SQLite 表，给程序查（本模块）
#
# 为什么不能直接扫 markdown：
#   用户问「LLM 是什么」，程序得知道 LLM 对应哪一页。扫 223 个文件、解析 223 段 YAML，
#   每次查询都要重来一遍；索引表一条 SQL 就回来了。
#   而且"别名 → 正名"是多对一关系，文件里存不了这种结构。
#
# 放在笔记库外面（用户定的）：
#   这是可重建的缓存，放库内会被 Obsidian 同步或 git 当成冲突文件。
#   默认落在 %LOCALAPPDATA%/kb_wiki/ 下，跟着"某个笔记库"走，但不进库。
#
# 匹配的三层（这一轮先做前两层）：
#   1. 精确：忽略大小写与空格的完全相等
#   2. 包含：索引词出现在问题里（有下限，见下）
#   3. 向量：前两层都不中时兜底（待接，接口已留）
#
# 包含匹配为什么要设下限（用户补充的第 1 条）：
#   只写"索引词是问题的一部分"会误伤——库里有「检索」页，用户问「检索增强是什么」，
#   就会错命中「检索」而不是「检索增强生成」。所以三条一起用：
#     · 索引词至少 2 个字
#     · 命中多个时取最长的那个
#     · 索引词要占问题长度的 30% 以上（2 字词命中 8 字问题，比例 25%，不采用）

"""索引表：构建、查询、以及"找不到"的判定。

用法：
    python -m kb_ingest.index_table --groups data/refined_groups.json --out <库外路径>
    python -m kb_ingest.index_table --query "LLM 是什么"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

# W23：重复页闸门要复用 refine 的归一函数（会去英文复数尾 s），不重写一份。
# 注意别名：下面 :74 还有一个查询用的本地 _norm（只做去空白+小写），会覆盖同名 import。
from kb_ingest.refine import _norm as _dup_norm
from kb_ingest.render import DIR_BY_TYPE, _safe_filename
from kb_ingest.schema import RefinedGroup

# 索引词最短长度：单字几乎全是噪音（"值""度"），且一定会误命中
MIN_TERM_LEN = 2

# 索引词至少要占查询长度的比例。
# 0.3 的依据：2 字词命中 8 字问题（0.25）会被拦掉，3 字命中 8 字（0.375）放行。
# 这条专治「检索」吃掉「检索增强」这类上位词误命中。
MIN_COVER_RATIO = 0.3

# 默认查询返回几条候选：决策模型一次看到 3-5 个够判断，多了反而干扰
DEFAULT_LIMIT = 5

# 默认数据库位置：笔记库外面，可重建的缓存
DEFAULT_DB = Path(os.environ.get("LOCALAPPDATA", ".")) / "kb_wiki" / "index.db"


# 问题里的词块切分：空格、标点、括号都当分隔符。
# 为什么需要（实测打回来的）：用户问「RAG 和 LLM 什么关系」，
# 整句算比例时 RAG(3 字) / 13 字 = 0.23，被比例规则误杀，一个实体都召回不到。
# 先切词块、逐块精确匹配，就不会被整句长度拖累。
_TOKEN_SPLIT = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]+")


def _norm(text: str) -> str:
    """归一化：去首尾空格、转小写、压掉中间空白。

    「大模型 」「大 模型」「LLM」「llm」要能命中同一条。
    """
    return "".join((text or "").split()).lower()


def connect(db_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    """打开（必要时创建）索引库。"""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def build_index(
    groups: dict[str, RefinedGroup],
    db_path: Path = DEFAULT_DB,
    *,
    wiki_root: Path | None = None,
    bodies: dict[str, str] | None = None,
) -> dict:
    """把页面集合写进索引表，返回统计。

    参数 groups：refine 的产出（键是 canonical）；
    参数 db_path：索引库路径（库外）；
    参数 wiki_root：产物根目录，用于写相对路径与校验文件是否存在；
    pages.sources 直接取 RefinedGroup.sources（W6：建库阶段由 render.fill_group_sources
    回填的聚合数据；此前的 sources 参数与 getattr 兜底已删）；
    参数 bodies：{canonical: 页面综述}，W4 的 generate 产出（WikiPage.summary）。
      导航（navigator）读页摘要靠它把 definition 升级成 definition+正文首段；
      不传则写空串，navigator 自动退回 definition-only（旧库行为）。

    为什么每次都全量重建而不是增量更新：
      223 条记录、重建不到 100 毫秒。增量要做 diff 与墓碑标记，复杂度远高于收益。
      等实体规模上万再考虑增量。
    """
    stats = {"pages": 0, "aliases": 0, "missing_pages": 0, "alias_conflicts": 0,
             "blocks": 0, "duplicate_pages": 0}
    # ---- 闸门（W23）：宁可建库失败，不可写出一库重复页 ----
    # 为什么在函数体而不是 CLI 层：能直接吃 refined_groups.json 的入口有四个
    # （build.py 的增量复用路径 + render.py / index_table.py / generate.py 的 CLI），
    # 它们全部汇合到 build_index()。闸门放这里才管得住全部入口。
    # 为什么必须在 with conn 之前（连 connect 都在闸门之后）：下面第一批语句就是
    # DROP TABLE pages，DROP 之后再检查，原库已经没了——拒绝也救不回来；
    # 顺带也避免被拒绝的建库在磁盘上留下一个空 db 文件。
    duplicate_buckets: dict[str, list[str]] = {}
    for canonical in groups:
        duplicate_buckets.setdefault(_dup_norm(canonical), []).append(canonical)
    duplicate_groups = [names for names in duplicate_buckets.values() if len(names) > 1]
    if duplicate_groups:
        duplicate_detail = "；".join(" / ".join(names) for names in duplicate_groups)
        raise ValueError(
            f"建库前发现 {len(duplicate_groups)} 组字面重复页：{duplicate_detail}"
            "（_norm 归一后相同，必须合成一个枢纽页。检查 refined_groups.json 是否绕过归并）"
        )
    stats["duplicate_pages"] = 0

    # 闸门通过后才打开（必要时创建）库文件：被拒绝的建库不该留下一个空 db。
    conn = connect(db_path)
    with conn:
        conn.executescript("""
            DROP TABLE IF EXISTS pages;
            DROP TABLE IF EXISTS alias_index;
            CREATE TABLE pages (
                canonical TEXT PRIMARY KEY,
                page_path TEXT NOT NULL,
                page_type TEXT NOT NULL,
                degree    INTEGER NOT NULL,
                definition TEXT NOT NULL,
                summary   TEXT NOT NULL DEFAULT '',
                aliases   TEXT NOT NULL,
                links     TEXT NOT NULL,
                sources   TEXT NOT NULL,
                backlinks TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TABLE alias_index (
                norm      TEXT NOT NULL,
                canonical TEXT NOT NULL,
                PRIMARY KEY (norm, canonical)
            );
            CREATE INDEX idx_alias_norm ON alias_index(norm);
            DROP TABLE IF EXISTS topology;
            CREATE TABLE topology (
                key   TEXT PRIMARY KEY,
                value REAL NOT NULL
            );
            DROP TABLE IF EXISTS blocks;
            CREATE TABLE blocks (
                page_path    TEXT PRIMARY KEY,
                source_file  TEXT NOT NULL,
                start_line   INTEGER NOT NULL,
                end_line     INTEGER NOT NULL,
                seq          INTEGER NOT NULL,
                heading_path TEXT NOT NULL,
                prev_page    TEXT NOT NULL,
                next_page    TEXT NOT NULL,
                links        TEXT NOT NULL DEFAULT '[]',
                digest       TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX idx_blocks_source ON blocks(source_file, seq);
        """)

        for canonical, g in groups.items():
            rel = f"{DIR_BY_TYPE[g.type]}/{_safe_filename(canonical)}.md"
            if wiki_root is not None and not (wiki_root / rel).exists():
                stats["missing_pages"] += 1

            conn.execute(
                "INSERT INTO pages (canonical, page_path, page_type, degree, definition, summary, "
                "aliases, links, sources, backlinks) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (canonical, rel, g.type, len(g.links), g.definition,
                 ((bodies or {}).get(canonical) or "").strip(),
                 json.dumps(g.aliases, ensure_ascii=False),
                 json.dumps(g.links, ensure_ascii=False),
                 json.dumps(g.sources, ensure_ascii=False),
                 "[]"),
            )
            # 正名和每个别名都进别名表：查「LLM」和查「大语言模型」都能找到同一页
            for word in [canonical, *g.aliases]:
                key = _norm(word)
                if not key:
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO alias_index (norm, canonical) VALUES (?, ?)",
                    (key, canonical),
                )
                stats["aliases"] += 1
            stats["pages"] += 1

        # 一个归一化词指向两个不同正名 = 别名冲突（同一个词能召回两页，决策模型会被干扰）。
        # 不在这里自动丢弃，只计数并交给 T22 的冲突检测流程处理。
        stats["alias_conflicts"] = int(conn.execute(
            "SELECT COUNT(*) FROM ("
            "  SELECT norm FROM alias_index GROUP BY norm HAVING COUNT(DISTINCT canonical) > 1"
            ")"
        ).fetchone()[0] or 0)

        # 拓扑指标（W7）：建库时把「有没有可导航的 Wiki 图」量化写盘。
        # kb_web 的引擎选择读它做自动路由：有出链 → navigator（多跳导航），
        # 无出链（如企业库：卡片页之间没有双链）→ cards（卡片层路线）。
        # pages_with_bodies_ratio 是诊断指标（正文覆盖度），不参与路由。
        bodies_total = sum(
            1 for canonical in groups
            if ((bodies or {}).get(canonical) or "").strip()
        )
        # 知识页的块索引（T16 的产物）。数据在磁盘页面的 frontmatter 里，直接扫盘回填。
        # W18：回填时顺带把知识页的「## 关联」双链登记到 pages 两侧（links / backlinks），
        # 所以拓扑的出链总数必须放在它之后按库里实数统计，否则统计不到知识页那一半。
        stats["blocks"] = _fill_blocks(conn, wiki_root)
        out_links_total = int(conn.execute(
            "SELECT COALESCE(SUM(json_array_length(links)), 0) FROM pages"
        ).fetchone()[0] or 0)
        conn.executemany(
            "INSERT OR REPLACE INTO topology (key, value) VALUES (?, ?)",
            [
                ("pages_total", float(len(groups))),
                ("pages_with_bodies_ratio",
                 (bodies_total / len(groups)) if groups else 0.0),
                ("out_links_total", float(out_links_total)),
            ],
        )
        stats["out_links_total"] = out_links_total

    conn.close()
    return stats


def read_topology(db_path: Path = DEFAULT_DB) -> dict[str, float] | None:
    """读建库时写下的拓扑指标（W7）。

    返回 {"pages_total": …, "pages_with_bodies_ratio": …, "out_links_total": …}；
    topology 表不存在（W7 之前的旧库，或从没建过 Wiki 线的库如企业库）返回 None，
    调用方按旧库兜底逻辑处理，不在这里抛异常。
    """
    conn = connect(db_path)
    try:
        rows = conn.execute("SELECT key, value FROM topology").fetchall()
    except sqlite3.OperationalError:  # no such table: topology
        return None
    finally:
        conn.close()
    return {row["key"]: float(row["value"]) for row in rows}


def _split_frontmatter(text: str) -> dict[str, str]:
    """读知识页 frontmatter，返回键值字典（只取值，不解析 YAML 嵌套结构）。

    为什么不用 PyYAML：知识页的 frontmatter 是我们自己渲染的扁平键值，
    解析 200 多个文件时少一层依赖更稳；值里的引号由渲染端保证可去。
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta


def _to_int(value: str, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


# 知识页里的双链写法：[[目标]] 或 [[目标|原词]]（W18「## 关联」段 + 上下段导航都用这个）
_WIKI_LINK_RE = re.compile(r"\[\[([^\]\|#]+)(?:\|[^\]]*)?\]\]")


def _body_after_frontmatter(text: str) -> str:
    """取 frontmatter 之后的正文（frontmatter 里也有 [[..]]，扫链时必须排除）。"""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return text
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return "\n".join(lines[i + 1:])
    return text


def _block_links(body: str) -> list[str]:
    """正文里 [[目标]] 的目标清单（去重保序）。导航/关联段都算，后续只保留真页名。"""
    out: list[str] = []
    for name in _WIKI_LINK_RE.findall(body):
        name = name.strip()
        if name and name not in out:
            out.append(name)
    return out


def _block_digest(body: str, limit: int = 120) -> str:
    """块摘要：正文首段压成一行（markdown 标记去掉），给候选卡片显示用。

    为什么存摘要：知识页一旦能进候选池，决策模型只看到「知识页片段」五个字是没法判断
    要不要读的；给它开头 120 字，等于给它「这段讲什么」的唯一线索，零模型成本。
    """
    flat = " ".join(body.split())
    for mark in ("#", ">", "*", "`"):
        flat = flat.replace(mark, "")
    flat = flat.strip()
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _collect_blocks(wiki_root: Path) -> list[tuple]:
    """扫描 <wiki_root>/知识页/ 的知识页，返回 blocks 表待写入的行（W18 起带 links/digest）。"""
    folder = Path(wiki_root) / "知识页"
    if not folder.is_dir():
        return []
    rows: list[tuple] = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        meta = _split_frontmatter(text)
        if meta.get("类型") != "知识页":
            continue
        body = _body_after_frontmatter(text)
        start_s, _sep, end_s = meta.get("起止行", "").partition("-")
        start_line = _to_int(start_s)
        rows.append((
            path.relative_to(Path(wiki_root)).as_posix(),
            meta.get("源文件", ""),
            start_line,
            _to_int(end_s, start_line),
            _to_int(meta.get("块序号", "0")),
            meta.get("标题路径", ""),
            meta.get("上一段", "").strip("[]"),
            meta.get("下一段", "").strip("[]"),
            json.dumps(_block_links(body), ensure_ascii=False),
            _block_digest(body),
        ))
    return rows


def _register_knowledge_links(conn: sqlite3.Connection, rows: list[tuple]) -> dict:
    """W18：把知识页正文里的双链双向登记到 pages 表，返回统计。

    知识页 K 提到枢纽页 E，两边都要记：
      - E.backlinks += K —— 谁在讲我（原来的孤立判断就看这个）；
      - E.links += K —— 从我这里能跳到讲我的原文片段（孤儿页根治：微调/多智能体
        自身没有任何互链，但语料里到处在讲它们，这条边让导航从枢纽页直接走到片段）；
      - degree 重算为 links + backlinks：出链翻倍以后旧的定义（只算出链）就不对了。
    只登记 pages 表里真实存在的目标：知识页末尾的「上一段/下一段」是兄弟知识页，
    不在 pages 里，直接丢掉（它们的连通由 blocks 表的 prev/next 负责）。
    """
    stats = {"knowledge_links": 0, "linked_pages": 0}
    known = {row["canonical"] for row in conn.execute("SELECT canonical FROM pages")}
    mentions: dict[str, list[str]] = {}
    for row in rows:
        page_path, links_json = row[0], row[8]
        title = Path(page_path).stem
        for target in json.loads(links_json or "[]"):
            if not target or target == title or target not in known:
                continue
            names = mentions.setdefault(target, [])
            if title not in names:
                names.append(title)
                stats["knowledge_links"] += 1
    for target in sorted(mentions):
        titles = mentions[target]
        cur = conn.execute(
            "SELECT links, backlinks FROM pages WHERE canonical = ?", (target,)
        ).fetchone()
        if cur is None:
            continue
        links = json.loads(cur["links"] or "[]")
        backs = json.loads(cur["backlinks"] or "[]")
        for title in titles:
            if title not in links:
                links.append(title)
            if title not in backs:
                backs.append(title)
        conn.execute(
            "UPDATE pages SET links = ?, backlinks = ?, degree = ? WHERE canonical = ?",
            (json.dumps(links, ensure_ascii=False), json.dumps(backs, ensure_ascii=False),
             len(links) + len(backs), target),
        )
        stats["linked_pages"] += 1
    return stats


def _fill_blocks(conn: sqlite3.Connection, wiki_root: Path | None) -> int:
    """把知识页的块索引写进 blocks 表并登记知识页↔枢纽页双链，返回块行数。"""
    if wiki_root is None:
        return 0
    rows = _collect_blocks(Path(wiki_root))
    if rows:
        conn.executemany(
            "INSERT OR REPLACE INTO blocks "
            "(page_path, source_file, start_line, end_line, seq, heading_path, prev_page, next_page, "
            " links, digest) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    _register_knowledge_links(conn, rows)  # 双向登记，统计明细只用于日志
    return len(rows)


def lookup_blocks(source_file: str | None = None, db_path: Path = DEFAULT_DB) -> list[dict]:
    """按源文件取块索引（按块序号排），用于"顺链接读下一段"。

    参数 source_file：源笔记 rel_path；传 None 表示取全部。
    """
    conn = connect(db_path)
    try:
        if source_file:
            rows = conn.execute(
                "SELECT * FROM blocks WHERE source_file = ? ORDER BY seq", (source_file,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM blocks ORDER BY source_file, seq").fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def _row_to_ref(row: sqlite3.Row) -> dict:
    return {
        "canonical": row["canonical"],
        "page_path": row["page_path"],
        "page_type": row["page_type"],
        "degree": row["degree"],
        "aliases": json.loads(row["aliases"] or "[]"),
        "links": json.loads(row["links"] or "[]"),
    }


def lookup(
    query: str,
    db_path: Path = DEFAULT_DB,
    *,
    limit: int = DEFAULT_LIMIT,
    min_cover_ratio: float = MIN_COVER_RATIO,
) -> list[dict]:
    """按名字找页面，返回候选列表（按可靠度从高到低）。

    参数 query：用户问句或抽出来的实体词；
    参数 limit：最多返回几条；
    参数 min_cover_ratio：包含匹配时索引词至少要占查询长度的比例。

    三层匹配的取舍：
      精确命中直接返回——没有比"完全一样"更可靠的证据；
      精确不中才做包含匹配，且**一个查询里只认最长的那个命中**，
      否则「检索」会把「检索增强生成」挤掉。

    长度比例分母用"归一化后的查询长度"：中文按字符数算，
    2 字词命中 8 字问题 = 0.25 < 0.3，拦掉。
    """
    q = _norm(query)
    if not q:
        return []

    conn = connect(db_path)
    try:
        # canonical -> (优先级, 命中长度, 结果)
        # 优先级：3 = 精确（整句或词块），1 = 包含。同一页被多处命中时留更好的那条。
        found: dict[str, tuple[int, int, dict]] = {}

        def add(rows, priority: int, hit_len: int) -> None:
            for row in rows:
                ref = _row_to_ref(row)
                prev = found.get(ref["canonical"])
                if prev is None or (priority, hit_len) > (prev[0], prev[1]):
                    found[ref["canonical"]] = (priority, hit_len, ref)

        # 第 1 层：整句精确
        add(conn.execute(
            "SELECT p.* FROM alias_index a JOIN pages p ON p.canonical = a.canonical "
            "WHERE a.norm = ? LIMIT ?", (q, limit),
        ).fetchall(), 3, len(q))

        # 第 1.5 层：词块精确。解决长问句里短实体被比例规则误杀的问题
        for token in {_norm(t) for t in _TOKEN_SPLIT.split(query)}:
            if len(token) < MIN_TERM_LEN:
                continue
            add(conn.execute(
                "SELECT p.* FROM alias_index a JOIN pages p ON p.canonical = a.canonical "
                "WHERE a.norm = ? LIMIT ?", (token, limit),
            ).fetchall(), 3, len(token))

        # 第 2 层：包含，两个方向。
        # 正向（索引词出现在问题里）解决「检索增强生成和向量检索的关系」→ RAG；
        # 反向只认**前缀**（问题词是索引词的开头）：「检索增强」→「检索增强生成」应该命中，
        # 但「LLM」不该命中「vLLM」——那只是恰好共享三个字母，不是同一个东西。
        rows = conn.execute(
            "SELECT a.norm AS hit, p.* FROM alias_index a JOIN pages p ON p.canonical = a.canonical "
            "WHERE instr(?, a.norm) > 0 OR a.norm LIKE ? || '%'", (q, q),
        ).fetchall()
        for row in rows:
            hit = row["hit"]
            if len(hit) < MIN_TERM_LEN:
                continue
            smaller, larger = sorted((len(hit), len(q)))
            if larger and smaller < larger * min_cover_ratio:
                continue
            add([row], 1, len(hit))
    finally:
        conn.close()

    # 先按优先级（精确在包含之前），再按命中长度（长词比短词更可能说对了）
    ordered = sorted(found.values(), key=lambda x: (-x[0], -x[1]))
    return [ref for _p, _n, ref in ordered[:limit]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建或查询索引表")
    parser.add_argument("--groups", help="refined_groups.json（构建时用）")
    parser.add_argument("--wiki-root", help="产物根目录，用于校验页面文件是否存在")
    parser.add_argument("--notes", help="源笔记目录，给了就重算每页的来源笔记（pages.sources）")
    parser.add_argument("--out", default=str(DEFAULT_DB), help="索引库路径（库外）")
    parser.add_argument("--query", help="查询一个名字，看命中哪一页")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    args = parser.parse_args(argv)

    db = Path(args.out)

    if args.groups:
        groups = {g["canonical"]: RefinedGroup.model_validate(g)
                  for g in json.loads(Path(args.groups).read_text(encoding="utf-8"))["groups"]}
        if args.notes:
            from kb_ingest.render import fill_group_sources
            from pathlib import Path as _P
            root = _P(args.notes)
            notes = [(str(p.relative_to(root)), p.read_text(encoding="utf-8", errors="ignore"))
                     for p in sorted(root.rglob("*.md"))]
            fill_group_sources(groups, notes)
        stats = build_index(groups, db, wiki_root=Path(args.wiki_root) if args.wiki_root else None)
        print(f"索引已建：{stats['pages']} 页 / {stats['aliases']} 条别名记录 / {stats['blocks']} 个知识页块")
        if stats["alias_conflicts"]:
            print(f"⚠ 有 {stats['alias_conflicts']} 个词指向多页（别名冲突，见 T22）")
        if stats["missing_pages"]:
            print(f"⚠ 有 {stats['missing_pages']} 页在磁盘上不存在（索引与产物脱节）")
        print(f"位置：{db}")

    if args.query:
        hits = lookup(args.query, db, limit=args.limit)
        if not hits:
            print(f"「{args.query}」→ 无匹配（知识库没有这个概念页）")
        else:
            print(f"「{args.query}」→ {len(hits)} 个候选：")
            for h in hits:
                print(f"  {h['canonical']}  [{h['page_type']}]  {h['page_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
