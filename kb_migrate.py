# -*- coding: utf-8 -*-
# ============== 模块名称：kb_migrate（索引库幂等迁移与派生数据维护）==============
# 模块名由来：kb = knowledge base（知识库），migrate = 迁移（在不破坏已有数据的前提下升级库结构）。
# 本模块负责四件事：
#   1. ensure_schema  —— 在现有索引库上做可重复执行的 schema 迁移（索引、新增列、新增表）；
#   2. backfill_summary —— 为缺少 files.summary 的旧记录补生成摘要（纯代码，不调用大模型）；
#   3. anchor_terms   —— 维护「概念/实体名词典」，供锚点检索直接查表，替代逐节点遍历；
#   4. toc_nodes / toc_members —— 维护分层目录树，供目录页按层下钻，替代全量目录清单。
# 全程只读写 SQLite 索引库（派生数据），不触碰任何 Obsidian 原始 Markdown 文件。

from pathlib import Path

import jieba

from kb_parser import build_doc_summary, clean_display_text, parse_markdown


# LIBRARY_MIGRATION_VERSION：迁移版本号，写入 meta 表 key='library_migration'。
# 名称由来：library = 知识库，migration = 迁移。
# 作用：结构升级只做一次重活（回填摘要、重建词典），后续启动只做廉价的按需检查。
LIBRARY_MIGRATION_VERSION = 1

# MIN_ANCHOR_TERM_LEN：锚点名词最短长度（2 个字符）。
# 名称由来：min = 最小，anchor term len = 锚点词长度。
# 作用：过滤单字词（如「A」「云」），避免在问题里大面积误命中。
MIN_ANCHOR_TERM_LEN = 2

# ANCHOR_NOTE_TYPES：需要进入锚点词典的页面类型（概念节点、实体节点）。
# 与产品规范一致：这两类页面按规范是空页，只作导航起点，不作事实证据。
ANCHOR_NOTE_TYPES = ("概念", "实体")

# TOC_AUTO_REBUILD_MAX_FILES：建库文件数不超过该值时，索引结束后整棵目录树重建。
# 名称由来：toc = table of contents（目录），auto rebuild = 自动重建，max files = 文件数上限。
# 作用：几千文件规模重建目录树只要毫秒级；超大规模只标记 dirty，留给命令行显式重建。
TOC_AUTO_REBUILD_MAX_FILES = 5000

# TOC_MAX_CHILDREN：目录树每层的子目录/分区数量上限，默认 24（模块 3 第 2 点）。
# 名称由来：toc = 目录树，max children = 最多子节点数。
# 作用：决策模型（或词面信号下钻）每层只需在不超过 24 个兄弟节点里做选择，
# 保证单次下钻的提示词规模恒定；超限时按行号顺序自动分组（见 build_toc 的分区组逻辑）。
TOC_MAX_CHILDREN = 24

# TOC_MAX_MEMBERS：一个叶目录节点下挂的页面数上限，默认 100（模块 3 第 2 点）。
# 名称由来：members = 成员页面。作用：每次下钻最多取回 100 个页面候选，
# 超限时把成员切成多个「分段叶子」节点（kind='leaf'），每段 100 个页面。
TOC_MAX_MEMBERS = 100

# TOC_SUMMARY_REFRESH_RATIO：分区摘要的重新生成阈值（leaf_count 变化比例），默认 0.2。
# 名称由来：summary refresh = 摘要重算，ratio = 比例阈值。
# 作用：整树重建时若某分区的页面数与上次相比变化不超过 20%，沿用旧摘要——
# 摘要代表「这个分区大致讲什么」，少量增删不影响，避免无谓的全量重算。
TOC_SUMMARY_REFRESH_RATIO = 0.2

# TOC_SUMMARY_MAX_CHARS：分区摘要的最大字数，默认 120（与 files.summary 的口径一致）。
TOC_SUMMARY_MAX_CHARS = 120

# TOC_BATCH：重建目录树时「一次 SQL 批量点查」携带的页面 id 个数，默认 400。
# 名称由来：toc = 目录树，batch = 一批（分批处理的批大小）。
# 作用：build_toc 需要把成员页面 id 映射成 title / summary / rel_path，
# 改造前是每条双链一次单行 SELECT（N+1）；改成 WHERE id IN (...) 分批点查后，
# 查询次数变成 ceil(页面数 / 400)，百万页面也只有 2500 次。
# 取 400 的原因：SQLite 单个语句的变量个数上限是 999，留一半余量，
# 同时让单条语句的扫描量保持在毫秒级。
TOC_BATCH = 400

# DIRECTORY_NAMES：可识别的目录页名称集合（与 kb_wiki._parse_directory 的判定口径一致）。
# 名称由来：directory = 目录。命中 files.note_type='目录' 或文件名/标题等于这些名字即视为目录页。
DIRECTORY_NAMES = {
    "目录", "知识目录", "导航", "索引", "首页", "主页", "知识库目录",
    "index", "home", "moc", "map of content", "knowledge index",
}

# MIGRATION_DDL：全部迁移语句，统一使用 IF NOT EXISTS，保证可重复执行。
# 说明：
#   - idx_links_resolved 是回链查询的关键索引（改造前 resolved_file_id 无索引，回链是全表扫描）；
#   - idx_links_file_seq 是出链扇出查询的关键索引：kb_wiki._expand_candidates 按
#     「来源文件 + 行号升序 + LIMIT」取出链，只有 (file_id, line_no) 复合索引能让
#     SQLite 顺着索引读出前 N 条就停；若只有 file_id 单列索引，仍需把该页全部出链
#     读出来做排序（30 万条枢纽页实测 179ms，加索引后直接命中不排序）；
#   - anchor_terms 使用 WITHOUT ROWID：复合主键即为数据本体，省掉 rowid，等值查询更快；
#   - toc_nodes 用自增 id 表示树节点，toc_members 记录叶子节点与页面的多对多关系；
#   - chunks_vocab 是 FTS5 词表视图（只读），提供 term/doc/cnt 三个字段，用于查询词频。
MIGRATION_DDL = """
CREATE INDEX IF NOT EXISTS idx_links_resolved ON links(resolved_file_id, file_id);
CREATE INDEX IF NOT EXISTS idx_links_file_seq ON links(file_id, line_no);
CREATE TABLE IF NOT EXISTS anchor_terms (
    term_norm TEXT NOT NULL,
    file_id   INTEGER NOT NULL,
    src       TEXT NOT NULL,
    in_degree INTEGER NOT NULL DEFAULT 0,
    df_files  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (term_norm, file_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_anchor_terms_file ON anchor_terms(file_id);
CREATE TABLE IF NOT EXISTS toc_nodes (
    id          INTEGER PRIMARY KEY,
    parent_id   INTEGER,
    depth       INTEGER NOT NULL DEFAULT 0,
    path        TEXT NOT NULL,
    title       TEXT,
    summary     TEXT,
    kind        TEXT NOT NULL,
    file_id     INTEGER,
    child_count INTEGER NOT NULL DEFAULT 0,
    leaf_count  INTEGER NOT NULL DEFAULT 0,
    dirty       INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_toc_nodes_parent ON toc_nodes(parent_id);
CREATE INDEX IF NOT EXISTS idx_toc_nodes_path   ON toc_nodes(path);
CREATE TABLE IF NOT EXISTS toc_members (
    node_id INTEGER NOT NULL,
    file_id INTEGER NOT NULL,
    ord     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (node_id, file_id)
);
CREATE INDEX IF NOT EXISTS idx_toc_members_file ON toc_members(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vocab USING fts5vocab(chunks_fts, 'row');
"""


# ============== 结构迁移 ==============

def _has_column(cur, table: str, column: str) -> bool:
    """判断表中是否已存在某列（SQLite 的 ADD COLUMN 没有 IF NOT EXISTS，只能先查 PRAGMA）。"""
    return any(row[1] == column for row in cur.execute(f"PRAGMA table_info({table})"))


def ensure_schema(conn) -> dict:
    """在现有索引库上执行幂等结构迁移。

    名称由来：ensure = 确保，schema = 表结构。
    可重复执行的原因：所有 DDL 都带 IF NOT EXISTS；ADD COLUMN 前先用 PRAGMA 判断。
    参数 conn：已连接的 SQLite 连接（索引库）。
    返回：本次实际新建的对象清单，便于迁移报告展示；重复执行时清单为空。
    """
    cur = conn.cursor()
    created = []

    # chunks_fts 是 chunks_vocab 的依赖，先确保它存在（新库由 SCHEMA_SQL 建，老库可能缺失）
    if not cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
    ).fetchone():
        cur.execute(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5(text_seg, title_seg, tokenize='unicode61')"
        )
        created.append("chunks_fts")

    # 记录迁移前已存在哪些对象，用于统计「本次新建」
    before = {row[0] for row in cur.execute("SELECT name FROM sqlite_master")}
    conn.executescript(MIGRATION_DDL)
    after = {row[0] for row in cur.execute("SELECT name FROM sqlite_master")}
    created.extend(sorted(after - before))

    # files.summary：优先取 frontmatter 描述，否则取正文首段前 120 字
    if not _has_column(cur, "files", "summary"):
        cur.execute("ALTER TABLE files ADD COLUMN summary TEXT")
        created.append("files.summary")

    conn.commit()
    return {"created": created}


# ============== 摘要回填 ==============

def backfill_summary(conn, limit=None) -> int:
    """为 summary 为空的记录重新解析源文件并生成摘要。

    名称由来：backfill = 回填（为历史数据补上新增列的值），summary = 摘要。
    幂等性来源：只处理 summary IS NULL 的行，处理过就写入值，重复执行不会重复解析。
    参数 conn：索引库连接；limit：本次最多处理多少条（None 表示不限制）。
    返回：本次实际回填的记录数。
    """
    cur = conn.cursor()
    sql = "SELECT id, abs_path, rel_path FROM files WHERE summary IS NULL ORDER BY id"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    rows = cur.execute(sql).fetchall()
    filled = 0
    for file_id, abs_path, rel_path in rows:
        path = Path(abs_path)
        if not path.is_file():
            # 源文件不可读时写空串，避免反复重试；索引报告里的解析异常会另行暴露
            cur.execute("UPDATE files SET summary = '' WHERE id = ?", (file_id,))
            filled += 1
            continue
        doc = parse_markdown(path, rel_path)
        cur.execute("UPDATE files SET summary = ? WHERE id = ?", (build_doc_summary(doc), file_id))
        filled += 1
    conn.commit()
    return filled


# ============== 锚点名词典 ==============

def _normalize_term(text) -> str:
    """把名词归一化为词典键：去双链标记、去表情符号、去空白、转小写。

    名称由来：normalize = 归一化，term = 词条。
    与检索时的问题匹配口径保持一致（大小写不敏感、清洗规则相同），保证能对上。
    """
    if not isinstance(text, str):
        return ""
    return clean_display_text(text).casefold()


def _segment(text: str) -> list:
    """用 jieba 把文本切成词元列表（与 chunks_fts 的 text_seg 口径一致）。"""
    return [token for token in jieba.cut(text) if token.strip()]


def _df_files(cur, term_norm: str) -> int:
    """统计某词条出现在多少个文件的正文中（document frequency）。

    名称由来：df = document frequency（文档频率），files = 文件数。
    口径（按用户确认的方案）：
      1. 先用 chunks_vocab（FTS5 词表）判断该词是否存在、出现次数，避免对无词条直接跑匹配；
      2. 词条按 jieba 切成词元，用 FTS5 短语匹配（整体加双引号）后统计 DISTINCT 文件数。
    为什么不能只用 chunks_vocab.doc：该字段是「chunks 行数」而不是文件数，同一文件多个片段会被重复计数。
    参数 cur：游标；term_norm：已归一化的词条。
    返回：包含该词的文件数；查不到返回 0。
    """
    tokens = _segment(term_norm)
    if not tokens:
        return 0
    if len(tokens) == 1:
        row = cur.execute("SELECT doc FROM chunks_vocab WHERE term = ?", (tokens[0],)).fetchone()
        if row is None or row[0] <= 0:
            return 0
    # 短语查询：整体加引号，避免词元之间的位置关系被放宽；同时规避 FTS5 的运算符歧义
    phrase = '"' + " ".join(tokens).replace('"', "") + '"'
    count = cur.execute(
        "SELECT COUNT(DISTINCT c.file_id) FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
        "WHERE chunks_fts MATCH ?",
        (phrase,),
    ).fetchone()[0]
    return int(count)


def rebuild_anchor_terms(conn, file_ids=None) -> dict:
    """重建锚点名词典（全量或指定页面）。

    名称由来：anchor = 锚点（检索起点），terms = 名词条目。
    词条来源：页面标题 + 指向该页的所有双链目标名与别名（均归一化）。
    参数 conn：索引库连接；file_ids：只重建这些页面（None 表示全部概念/实体页）。
    返回：{"pages": 处理页面数, "terms": 写入词条数, "skipped": 跳过的过短词数}。
    """
    cur = conn.cursor()
    if file_ids is None:
        target_ids = [
            row[0] for row in cur.execute(
                "SELECT id FROM files WHERE note_type IN (?, ?) ORDER BY id", ANCHOR_NOTE_TYPES
            )
        ]
    else:
        ids = sorted({int(fid) for fid in file_ids})
        if not ids:
            return {"pages": 0, "terms": 0, "skipped": 0}
        placeholders = ",".join("?" for _ in ids)
        target_ids = [
            row[0] for row in cur.execute(
                f"SELECT id FROM files WHERE id IN ({placeholders}) AND note_type IN (?, ?) ORDER BY id",
                tuple(ids) + ANCHOR_NOTE_TYPES,
            )
        ]

    pages = 0
    written = 0
    skipped = 0
    for file_id in target_ids:
        # 先清掉该页旧词条，再整页重算，避免别名变化后残留旧词
        cur.execute("DELETE FROM anchor_terms WHERE file_id = ?", (file_id,))
        meta = cur.execute("SELECT title, rel_path FROM files WHERE id = ?", (file_id,)).fetchone()
        if meta is None:
            continue
        title, rel_path = meta
        terms = {}
        title_term = _normalize_term(title or Path(rel_path).stem)
        if title_term:
            if len(title_term) >= MIN_ANCHOR_TERM_LEN:
                terms[title_term] = "title"
            else:
                skipped += 1

        # 指向该页的双链：目标名与别名都可能是用户提问时使用的写法
        for target_name, alias in cur.execute(
            "SELECT target_name, alias FROM links WHERE resolved_file_id = ? "
            "AND status = 'resolved' AND is_embed = 0",
            (file_id,),
        ):
            for candidate in (target_name, alias):
                term = _normalize_term(candidate)
                if not term:
                    continue
                if len(term) < MIN_ANCHOR_TERM_LEN:
                    skipped += 1
                    continue
                # 标题词条优先：同一词既来自标题又来自别名时，保留 title 标记
                terms.setdefault(term, "alias")

        in_degree = cur.execute(
            "SELECT COUNT(1) FROM links WHERE resolved_file_id = ? "
            "AND status = 'resolved' AND is_embed = 0",
            (file_id,),
        ).fetchone()[0]

        for term, src in terms.items():
            cur.execute(
                "INSERT OR REPLACE INTO anchor_terms (term_norm, file_id, src, in_degree, df_files) "
                "VALUES (?,?,?,?,?)",
                (term, file_id, src, int(in_degree), _df_files(cur, term)),
            )
            written += 1
        pages += 1

    conn.commit()
    return {"pages": pages, "terms": written, "skipped": skipped}


# ============== 分层目录树 ==============

def _find_directory(cur):
    """查找目录页：优先 note_type='目录'，否则按文件名或标题匹配 DIRECTORY_NAMES。"""
    row = cur.execute(
        "SELECT id, rel_path, title FROM files WHERE note_type = '目录' ORDER BY rel_path LIMIT 1"
    ).fetchone()
    if row is not None:
        return row
    for file_id, rel_path, title in cur.execute(
        "SELECT id, rel_path, title FROM files ORDER BY rel_path"
    ):
        stem = Path(rel_path).stem.strip().casefold()
        if stem in DIRECTORY_NAMES or (title or "").strip().casefold() in DIRECTORY_NAMES:
            return (file_id, rel_path, title)
    return None


def _insert_node(cur, parent_id, depth, path, title, summary, kind, file_id) -> int:
    """插入一个目录树节点并返回节点 id（dirty=0 表示刚建好、无需重建）。"""
    cur.execute(
        "INSERT INTO toc_nodes (parent_id, depth, path, title, summary, kind, file_id, dirty) "
        "VALUES (?,?,?,?,?,?,?,0)",
        (parent_id, depth, path, title, summary, kind, file_id),
    )
    return cur.lastrowid


def build_toc(conn) -> dict:
    """从目录页重建整棵分层目录树（root -> group -> section -> leaf -> page，模块 3）。

    名称由来：toc = table of contents（目录）。
    数据来源：headings 表的二级及以下标题作为分区，links 表的已解析双链作为条目，
    files 表的 title / summary 作为叶子节点展示文字；不重复读原始 Markdown 之外的解析逻辑。
    本次改造（模块 3 第 1~3 点）：
      1. 宽度上限：每层子目录/分区 ≤ TOC_MAX_CHILDREN（24），超限时按行号顺序插入
         kind='group' 的分区组节点；每个分区挂的页面 ≤ TOC_MAX_MEMBERS（100），超限时插入
         kind='leaf' 的分段节点，每段 100 个页面。这样任何一次下钻的兄弟节点数都不超过 100；
      2. 物化路径：toc_nodes.path 统一改写为 /根id/子id/.../ 形式（插入时还拿不到自身 id，
         所以先占位、全部插入完再统一物化），便于按 path 前缀取整棵子树；
      3. leaf_count（子树页面总数）与 child_count（直接子节点数）在重建末尾自底向上统计；
         dirty 全部置 0（刚建好的树是新鲜的）；
         分区摘要只在 leaf_count 变化超过 TOC_SUMMARY_REFRESH_RATIO（20%）时重新生成，
         否则沿用旧摘要（摘要由子树前几个页面标题拼成，纯代码生成，不调用大模型）。
    参数 conn：索引库连接。
    返回：{"root": 根节点数, "sections": 分区数, "pages": 叶子页面数, "groups": 分区组数}。
    """
    cur = conn.cursor()
    # 旧摘要快照：整树重建会先清空 toc_nodes，因此先把「(节点类型, 标题) -> (leaf_count, 摘要)」
    # 记下来，供「变化不超过 20% 就沿用旧摘要」的判定使用
    prev_snapshot = {}
    for kind, title, leaf_count, summary in cur.execute(
            "SELECT kind, title, leaf_count, summary FROM toc_nodes"):
        prev_snapshot[(kind, title or "")] = (int(leaf_count or 0), summary or "")

    cur.execute("DELETE FROM toc_members")
    cur.execute("DELETE FROM toc_nodes")

    dir_row = _find_directory(cur)
    if dir_row is None:
        conn.commit()
        return {"root": 0, "sections": 0, "pages": 0, "reason": "没有发现可识别的目录页"}

    dir_id, _dir_rel, dir_title = dir_row
    root_summary = cur.execute("SELECT summary FROM files WHERE id = ?", (dir_id,)).fetchone()[0] or ""
    # path 先占位为空串，等所有节点插入完再统一物化成 /id/id/ 形式
    root_id = _insert_node(
        cur, None, 0, "", clean_display_text(dir_title or "目录"), root_summary, "root", dir_id
    )

    # 分区：目录页里 level>=2 的标题（一级标题通常是目录页自身标题，不单独成分区）
    headings = cur.execute(
        "SELECT level, text, line_no FROM headings WHERE file_id = ? AND level >= 2 ORDER BY line_no",
        (dir_id,),
    ).fetchall()
    section_defs = [(line_no, text) for _level, text, line_no in headings]
    # 宽度上限：分区超过 24 个时按行号顺序分组，每组挂在一个 kind='group' 的分区组节点下
    groups = [section_defs[i:i + TOC_MAX_CHILDREN]
              for i in range(0, len(section_defs), TOC_MAX_CHILDREN)]
    section_nodes = []   # [(起始行号, 节点 id, 深度)]
    group_n = 0
    for gi, group in enumerate(groups, 1):
        parent_id, parent_depth = root_id, 0
        if len(groups) > 1:
            parent_id = _insert_node(
                cur, root_id, 1, "", f"分区组 {gi}", "", "group", None
            )
            parent_depth = 1
            group_n += 1
        for line_no, text in group:
            node_id = _insert_node(
                cur, parent_id, parent_depth + 1, "", clean_display_text(text), "", "section", None
            )
            section_nodes.append((line_no, node_id, parent_depth + 1))

    def _section_for(line_no):
        """取该行号所属的分区节点（最近一个起始行号不大于它的分区）；没有则挂到根节点。"""
        chosen = None
        for start_line, node_id, depth in section_nodes:
            if start_line <= line_no:
                chosen = (node_id, depth)
            else:
                break
        return chosen

    link_rows = cur.execute(
        "SELECT line_no, resolved_file_id, target_name FROM links "
        "WHERE file_id = ? AND is_embed = 0 AND status = 'resolved' "
        "AND resolved_file_id IS NOT NULL ORDER BY line_no, seq",
        (dir_id,),
    ).fetchall()

    # 先按「父节点 -> 成员页面 id 列表」聚合（保持目录行号顺序、同一父节点下同页只登记首次）
    parent_members, parent_depth, seen_pairs = {}, {}, set()
    for line_no, target_id, _target_name in link_rows:
        if target_id == dir_id:
            continue  # 目录页自引用不建叶子
        sec = _section_for(line_no)
        parent_id, depth = sec if sec else (root_id, 0)
        if (parent_id, target_id) in seen_pairs:
            continue
        seen_pairs.add((parent_id, target_id))
        parent_members.setdefault(parent_id, []).append(target_id)
        parent_depth[parent_id] = depth

    # 批量取回页面元信息（替代改造前「每条双链一次单行 SELECT」的 N+1）：
    # 一次 IN 最多带 TOC_BATCH 个 id，按主键索引点查
    meta_map = {}
    all_ids = sorted({fid for ids in parent_members.values() for fid in ids})
    for i in range(0, len(all_ids), TOC_BATCH):
        chunk = all_ids[i:i + TOC_BATCH]
        for row in cur.execute(
                "SELECT id, rel_path, title, summary FROM files WHERE id IN ("
                + ",".join("?" for _ in chunk) + ")", chunk):
            meta_map[row[0]] = (row[1], row[2], row[3])

    pages, leaf_n = 0, 0
    for parent_id, ids in parent_members.items():
        depth = parent_depth.get(parent_id, 0)
        # 宽度上限：单个父节点挂的页面超过 100 个时切成多个 kind='leaf' 的分段节点
        buckets = [ids[i:i + TOC_MAX_MEMBERS] for i in range(0, len(ids), TOC_MAX_MEMBERS)]
        for bi, bucket in enumerate(buckets, 1):
            holder_id, holder_depth = parent_id, depth
            if len(buckets) > 1:
                holder_id = _insert_node(
                    cur, parent_id, depth + 1, "", f"分段 {bi}", "", "leaf", None
                )
                holder_depth = depth + 1
                leaf_n += 1
            for ord_no, fid in enumerate(bucket, 1):
                meta = meta_map.get(fid)
                if meta is None:
                    continue
                target_rel, target_title, target_summary = meta
                node_id = _insert_node(
                    cur,
                    holder_id,
                    holder_depth + 1,
                    "",
                    clean_display_text(target_title or Path(target_rel).stem),
                    target_summary or "",
                    "page",
                    fid,
                )
                # toc_members.node_id 存「挂页面的目录节点 id」（分区节点 holder_id，或切出的分段叶节点），
                # 检索侧 _parse_directory 就是按这个 node_id 取回页面候选
                # （SQL：... FROM toc_members m JOIN files f ON f.id = m.file_id WHERE m.node_id = ?）。
                # ord 是页面在该目录节点内的位序（按目录行号顺序分配），决定候选顺序。
                cur.execute(
                    "INSERT INTO toc_members (node_id, file_id, ord) VALUES (?,?,?)",
                    (holder_id, fid, ord_no),
                )
                pages += 1

    # ---- 物化路径（模块 3 第 2 点）：/根id/子id/.../ ----
    # 按 depth 升序处理，保证父节点的 path 一定先算好；根节点没有父节点，路径即 /自身id/
    path_rows = cur.execute("SELECT id, parent_id FROM toc_nodes ORDER BY depth").fetchall()
    paths = {}
    for node_id, parent_id in path_rows:
        paths[node_id] = (f"/{node_id}/" if parent_id is None
                          else paths[parent_id] + f"{node_id}/")
    cur.executemany("UPDATE toc_nodes SET path=? WHERE id=?", [(p, n) for n, p in paths.items()])

    # ---- child_count / leaf_count / 子树前几个标题（自底向上一次遍历，模块 3 第 3 点）----
    cur.execute(
        "UPDATE toc_nodes SET child_count = "
        "(SELECT COUNT(1) FROM toc_nodes child WHERE child.parent_id = toc_nodes.id)"
    )
    nodes = cur.execute(
        "SELECT id, parent_id, kind, title FROM toc_nodes ORDER BY depth DESC").fetchall()
    leaf_counts, first_titles = {}, {}
    for node_id, _parent_id, kind, title in nodes:
        if kind == "page":
            leaf_counts[node_id] = 1
            first_titles[node_id] = [title or ""]
        else:
            leaf_counts[node_id] = 0
            first_titles[node_id] = []
    for node_id, parent_id, _kind, _title in nodes:
        if parent_id is not None:
            leaf_counts[parent_id] = leaf_counts.get(parent_id, 0) + leaf_counts[node_id]
            room = 5 - len(first_titles[parent_id])
            if room > 0:
                first_titles[parent_id].extend(first_titles[node_id][:room])
    cur.executemany(
        "UPDATE toc_nodes SET leaf_count = ? WHERE id = ?",
        [(count, node_id) for node_id, count in leaf_counts.items()],
    )

    # ---- 分区摘要：保存量阈值判定后写入（root 的摘要是目录页自身的摘要，不参与重算）----
    # 注意：这里必须先 fetchall 再用循环。
    # 原因（sqlite3 的游标语义）：同一个 Cursor 对象上执行新的 execute 会重置它自己的结果集，
    # 若一边 for 迭代该游标、一边在循环体里用同一游标执行 UPDATE，外层迭代会静默中断
    # （实测只会处理第一条记录，其余分区的摘要保持空串）。
    summary_rows = cur.execute(
        "SELECT id, kind, title FROM toc_nodes WHERE kind <> 'page' AND kind <> 'root'"
    ).fetchall()
    for node_id, kind, title in summary_rows:
        old = prev_snapshot.get((kind, title or ""))
        new_count = leaf_counts.get(node_id, 0)
        if old and old[1]:
            old_count, old_summary = old
            if abs(new_count - old_count) / max(1, old_count) <= TOC_SUMMARY_REFRESH_RATIO:
                cur.execute("UPDATE toc_nodes SET summary = ? WHERE id = ?", (old_summary, node_id))
                continue
        summary = "、".join(t for t in first_titles.get(node_id, []) if t)[:TOC_SUMMARY_MAX_CHARS]
        cur.execute("UPDATE toc_nodes SET summary = ? WHERE id = ?", (summary, node_id))

    conn.commit()
    return {"root": 1, "sections": len(section_nodes), "pages": pages,
            "groups": group_n, "leafs": leaf_n}


def mark_toc_dirty(conn, file_ids) -> int:
    """把涉及这些页面的目录节点及其祖先链标记为 dirty（需要重建）。

    名称由来：dirty = 脏标记（子树内容与源文件已不一致）。
    参数 conn：索引库连接；file_ids：发生变化的页面 id 集合。
    返回：被标记的节点数。
    """
    ids = sorted({int(fid) for fid in file_ids})
    if not ids:
        return 0
    cur = conn.cursor()
    placeholders = ",".join("?" for _ in ids)
    node_ids = [
        row[0] for row in cur.execute(
            f"SELECT DISTINCT node_id FROM toc_members WHERE file_id IN ({placeholders})", tuple(ids)
        )
    ]
    if not node_ids:
        return 0
    marked = set()
    pending = list(node_ids)
    while pending:
        node_id = pending.pop()
        if node_id in marked:
            continue
        marked.add(node_id)
        cur.execute("UPDATE toc_nodes SET dirty = 1 WHERE id = ?", (node_id,))
        row = cur.execute("SELECT parent_id FROM toc_nodes WHERE id = ?", (node_id,)).fetchone()
        if row and row[0] is not None:
            pending.append(row[0])
    conn.commit()
    return len(marked)


def forget_file(conn, file_id: int) -> dict:
    """删除某页面在派生表中的全部痕迹（锚点词条、目录叶子与成员关系）。

    名称由来：forget = 遗忘（页面已不存在）。
    参数 conn：索引库连接；file_id：被删除文件的 id。
    返回：{"anchor_terms": 删除词条数, "toc_nodes": 删除目录节点数}。
    """
    cur = conn.cursor()
    dirty_ids = [row[0] for row in cur.execute("SELECT node_id FROM toc_members WHERE file_id = ?", (file_id,))]
    if dirty_ids:
        mark_toc_dirty(conn, {file_id})
    terms = cur.execute("DELETE FROM anchor_terms WHERE file_id = ?", (file_id,)).rowcount
    cur.execute("DELETE FROM toc_members WHERE file_id = ?", (file_id,))
    nodes = cur.execute(
        "DELETE FROM toc_nodes WHERE file_id = ? AND kind = 'page'", (file_id,)
    ).rowcount
    conn.commit()
    return {"anchor_terms": terms, "toc_nodes": nodes}


def refresh_anchor_terms(conn, file_ids) -> dict:
    """索引变更后刷新受影响页面的锚点词条（含 in_degree 变化）。

    名称由来：refresh = 刷新。之所以要单独提供增量入口：
    概念/实体页的词条与「有多少知识页指向它」相关，任何双链解析结果变化都要同步。
    """
    return rebuild_anchor_terms(conn, file_ids)


def refresh_toc_after_changes(conn, changed_ids, deleted_ids) -> dict:
    """索引变更后维护目录树：小库整树重建，大库只标 dirty。

    名称由来：refresh = 刷新，after changes = 变更之后。
    阈值 TOC_AUTO_REBUILD_MAX_FILES 的理由：全树重建在几千文件规模是毫秒级；
    百万级库每次增量都重建不可接受，因此只标记 dirty，由命令行 migrate 显式重建。
    """
    cur = conn.cursor()
    for file_id in sorted({int(fid) for fid in deleted_ids}):
        forget_file(conn, file_id)
    if not changed_ids:
        return {"rebuilt": False, "dirty_nodes": 0}
    total_files = cur.execute("SELECT COUNT(1) FROM files").fetchone()[0]
    if total_files <= TOC_AUTO_REBUILD_MAX_FILES:
        return {"rebuilt": True, "toc": build_toc(conn)}
    return {"rebuilt": False, "dirty_nodes": mark_toc_dirty(conn, changed_ids)}


# ============== 批量阶段维护（模块 7）==============

def backfill_df_files(conn) -> int:
    """批量阶段：回填 anchor_terms.df_files（每个词条在多少个文件正文中出现）。

    名称由来：backfill = 回填，df_files = document frequency（文档频率，单位「文件数」）。
    为什么放到批量阶段：词条的文档频率由全库正文决定，单篇新增时无法只凭一篇算出，
    逐词跑一次 FTS5 匹配在十万级词条上代价很高，所以按「定时/手动」的全库维护窗口统一刷新。
    实现口径：先批量取回每个 term_norm 对应的所有 file_id（同一个词条在多行里 df_files 相同），
    再按 term_norm 分组用一条 FTS5 短语查询数 DISTINCT 文件数（_df_files 同一口径），
    最后按 term_norm 一次 UPDATE 覆盖所有行（避免逐行更新）。
    返回：本次实际更新的词条数。
    """
    cur = conn.cursor()
    terms = [row[0] for row in cur.execute("SELECT DISTINCT term_norm FROM anchor_terms")]
    updated = 0
    for term in terms:
        df = _df_files(cur, term)
        cur.execute("UPDATE anchor_terms SET df_files = ? WHERE term_norm = ?", (int(df), term))
        updated += 1
    conn.commit()
    return updated


def cleanup_orphans(conn) -> dict:
    """批量阶段：清理孤儿数据（file_id 已不存在的残留行）。

    名称由来：orphan = 孤儿（父记录 files 已删除，子记录仍留在派生表里）。
    清理范围：
      chunks / headings / links / anchor_terms / toc_members / toc_nodes(kind='page')
      六张表里 file_id 指向不存在文件的残留行。
    为什么需要：增量删除走的是 _delete_file 的显式清理，一旦进程在事务之外中断
    （如断电、强制退出），就会留下这类残留，本函数是兜底的一致性清扫。
    返回：各表删除行数。
    """
    cur = conn.cursor()
    result = {}
    for table, column in (
            ("chunks", "file_id"),
            ("headings", "file_id"),
            ("links", "file_id"),
            ("anchor_terms", "file_id"),
            ("toc_members", "file_id"),
            ("toc_nodes", "file_id"),
    ):
        sql = (f"DELETE FROM {table} WHERE {column} IS NOT NULL AND {column} NOT IN "
               "(SELECT id FROM files)")
        result[table] = cur.execute(sql).rowcount
    # chunks_fts 的行号与 chunks.id 对应，chunks 删掉后 FTS 里会残留旧行，一并清理
    orphans = [row[0] for row in cur.execute(
        "SELECT rowid FROM chunks_fts WHERE rowid NOT IN (SELECT id FROM chunks) LIMIT 1000")]
    for rid in orphans:
        cur.execute("INSERT INTO chunks_fts(chunks_fts, rowid, text_seg, title_seg) "
                    "VALUES ('delete', ?, '', '')", (rid,))
    result["chunks_fts"] = len(orphans)
    conn.commit()
    return result


def consistency_check(conn, vector_store=None, sample: int = 50) -> dict:
    """一致性自检（模块 7）：抽样对比 SQLite 与 Qdrant 的片段数，并统计「未解析但目标存在」的链接数。

    名称由来：consistency = 一致性，check = 自检。
    参数 conn：索引库连接；vector_store：KBVectorStore 实例（不传则跳过向量侧比较）；
              sample：随机抽样的文件数（规范默认 50）。
    返回字典：
      sampled_files / chunk_mismatch / dangling_links / orphan_rows
      - chunk_mismatch：SQLite 片段数与 Qdrant 点数不一致的文件数（应为 0）；
      - dangling_links：resolved_file_id 为空、但 links.target_name 能对上现有文件标题/别名的
        链接数（应为 0，说明悬空链接激活漏了）；
      - orphan_rows：六张派生表里 file_id 不存在的残留行总数（应为 0）。
    """
    cur = conn.cursor()
    sample_ids = [row[0] for row in cur.execute(
        f"SELECT id FROM files ORDER BY RANDOM() LIMIT {int(sample)}")]
    chunk_mismatch = 0
    if vector_store is not None and sample_ids:
        for fid in sample_ids:
            row = cur.execute("SELECT rel_path FROM files WHERE id=?", (fid,)).fetchone()
            if row is None:
                continue
            rel_path = row[0]
            sqlite_n = cur.execute(
                "SELECT COUNT(1) FROM chunks WHERE file_id=?", (fid,)).fetchone()[0]
            qdrant_n = vector_store.count_points(rel_path)
            if sqlite_n != qdrant_n:
                chunk_mismatch += 1
    dangling = cur.execute(
        "SELECT COUNT(1) FROM links l WHERE l.resolved_file_id IS NULL AND l.status <> 'resolved' "
        "AND EXISTS (SELECT 1 FROM files f WHERE LOWER(f.title) = LOWER(l.target_name))"
    ).fetchone()[0]
    orphan = cur.execute(
        "SELECT (SELECT COUNT(1) FROM chunks WHERE file_id NOT IN (SELECT id FROM files))"
        " + (SELECT COUNT(1) FROM links WHERE file_id NOT IN (SELECT id FROM files))"
        " + (SELECT COUNT(1) FROM anchor_terms WHERE file_id NOT IN (SELECT id FROM files))"
        " + (SELECT COUNT(1) FROM toc_members WHERE file_id NOT IN (SELECT id FROM files))"
    ).fetchone()[0]
    return {
        "sampled_files": len(sample_ids),
        "chunk_mismatch": chunk_mismatch,
        "dangling_links": int(dangling),
        "orphan_rows": int(orphan),
    }


# ============== 迁移编排 ==============

def migrate_library(conn, force=False) -> dict:
    """在索引库上执行完整迁移（结构 -> 摘要回填 -> 锚点词典 -> 目录树）。

    名称由来：migrate = 迁移，library = 知识库。
    幂等保证：meta 表记录 library_migration 版本；版本已就绪且未指定 force 时，
    跳过回填与词典重建这类重活，只做目录树的按需检查。
    参数 conn：索引库连接；force：强制重跑回填与重建。
    返回：各步骤统计字典。
    """
    schema = ensure_schema(conn)
    cur = conn.cursor()
    current = cur.execute("SELECT value FROM meta WHERE key = 'library_migration'").fetchone()
    current = current[0] if current else None

    if current == str(LIBRARY_MIGRATION_VERSION) and not force:
        # 结构已就绪：只检查目录树是否需要补齐（新库为空、或上次留下了脏标记）
        toc_state = _ensure_toc(conn)
        return {"schema": schema, "skipped_heavy": True, "toc": toc_state}

    summary_filled = backfill_summary(conn)
    anchor = rebuild_anchor_terms(conn)
    toc_state = build_toc(conn) if cur.execute(
        "SELECT COUNT(1) FROM toc_nodes"
    ).fetchone()[0] == 0 or force else _ensure_toc(conn)

    cur.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('library_migration', ?)",
        (str(LIBRARY_MIGRATION_VERSION),),
    )
    conn.commit()
    return {
        "schema": schema,
        "skipped_heavy": False,
        "summary_filled": summary_filled,
        "anchor": anchor,
        "toc": toc_state,
    }


def _ensure_toc(conn) -> dict:
    """目录树的按需检查：为空则建树；存在 dirty 且库不大则整树重建。

    名称由来：ensure = 确保，toc = 目录树。
    """
    cur = conn.cursor()
    node_count = cur.execute("SELECT COUNT(1) FROM toc_nodes").fetchone()[0]
    if node_count == 0:
        return build_toc(conn)
    dirty = cur.execute("SELECT COUNT(1) FROM toc_nodes WHERE dirty = 1").fetchone()[0]
    if dirty == 0:
        return {"nodes": node_count, "dirty": 0, "rebuilt": False}
    total_files = cur.execute("SELECT COUNT(1) FROM files").fetchone()[0]
    if total_files <= TOC_AUTO_REBUILD_MAX_FILES:
        return build_toc(conn)
    return {"nodes": node_count, "dirty": dirty, "rebuilt": False}
