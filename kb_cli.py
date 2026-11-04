# -*- coding: utf-8 -*-
# ============== 模块名称：kb_cli（知识库检索系统命令行入口）==============
# 模块名由来：kb = knowledge base（知识库），CLI = Command Line Interface（命令行界面）。
# 本模块是阶段 1 的可执行入口：
#   python kb_cli.py index
# 执行索引构建（含增量更新），打印统计摘要，并把完整报告写入 data/索引报告.md。
# 报告是系统自动生成的运行输出（放在 data 目录），不是项目说明文档。

import sqlite3
import sys
from datetime import datetime

from kb_config import DB_PATH, REPORT_PATH, VAULT_ROOT
from kb_answer import KBAnswer
from kb_indexer import KBIndexer
from kb_library import get_searchable_bases, resolve_search_base
from kb_migrate import migrate_library
from kb_query import KBSearch
from kb_vector import KBVectorStore


def build_report_md(stats: dict) -> str:
    """把索引统计字典拼装成 Markdown 报告文本。

    参数 stats：KBIndexer.build() 返回的统计字典。
    返回：Markdown 文本（UTF-8 写入文件）。
    """
    s = stats["summary"]
    lines = []
    app = lines.append  # 名称由来：append = 追加一行到列表

    app("# 知识库索引报告（阶段 1：读取与索引基础）")
    app("")
    app(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    app(f"- 知识库根目录：`{VAULT_ROOT}`")
    app(f"- 索引数据库：`{stats['db_path']}`")
    app("")

    app("## 一、文件统计")
    app("")
    app(f"- 发现 Markdown 笔记：**{stats['scanned_md']}** 篇")
    app(f"- 跳过的非 Markdown 文件（图片、.json 索引等）：{stats['non_md_count']} 个")
    app(f"- 被排除的目录（配置/数据目录，不参与索引）：{', '.join(stats['excluded_dirs']) or '无'}")
    app("")
    app("按笔记类型统计：")
    app("")
    app("| 笔记类型 | 数量 | 说明 |")
    app("| --- | --- | --- |")
    type_desc = {
        "知识页": "有正文的知识整理页，可作为证据来源",
        "概念": "空概念节点页，仅作检索词/关联线索",
        "实体": "空实体节点页，仅作检索词/关联线索",
        "目录": "导航目录页，不作主要证据",
        "原始笔记": "抓取的原始笔记，有正文可作为证据来源",
    }
    for note_type, cnt in sorted(s["by_type"].items()):
        app(f"| {note_type} | {cnt} | {type_desc.get(note_type, '')} |")
    app("")

    app("## 二、空页处理")
    app("")
    app(f"- 识别为空文件（去掉 frontmatter 后无实质正文）的页面共 **{len(s['empty_files'])}** 篇。")
    app("- 这些页面（空概念页/空实体页）已标记 `is_empty=1` 且 `is_evidence=0`，")
    app("  不参与内容召回、不作为答案证据；其文件名和双链只作检索词与关联线索。")
    app(f"- 具备证据资格的页面（`is_evidence=1`）共 **{s['evidence_count']}** 篇。")
    app("")
    if s["empty_files"]:
        app("<details><summary>空页清单（点击展开）</summary>")
        app("")
        for p in s["empty_files"]:
            app(f"- `{p}`")
        app("")
        app("</details>")
        app("")

    app("## 三、解析异常")
    app("")
    if stats["parse_errors"]:
        app(f"- 共 {len(stats['parse_errors'])} 个文件解析异常（不中断整体索引）：")
        for rel, err in stats["parse_errors"]:
            app(f"  - `{rel}`：{err}")
    else:
        app("- 无解析异常，全部文件解析成功。")
    app("")

    lk = stats["links"]
    app("## 四、双链报告")
    app("")
    app(f"- 双链总数：**{lk['total']}** 条（含 frontmatter 属性区内的双链）")
    app(f"- 已解析（唯一命中目标文件）：{lk['resolved']} 条")
    app(f"- 自引用（唯一候选是来源文件自身，见下方说明）：{len(lk['self_link'])} 条")
    app(f"- 断链（目标文件不存在）：{len(lk['broken'])} 条")
    app(f"- 多义未解析（多个同名文件，无法确定目标）：{len(lk['ambiguous'])} 条")
    app(f"- 锚点未命中（目标文件存在，但 [[页名#标题]] 中的标题在目标页找不到）：{len(lk['anchor_missing'])} 条")
    app("")
    app("自引用说明：知识页 frontmatter 的「来源笔记」双链原本指向「WiKi/Agent，抓20篇笔记」目录下的同名原始笔记，")
    app("该目录按用户要求不参加索引，这些链接的唯一候选变为知识页自身，故标记 self_link，不参与关联扩展。")
    app("")

    def _dump_links(title, items, fmt):
        app(f"### {title}")
        app("")
        if not items:
            app("无。")
        else:
            for item in items:
                app("- " + fmt(item))
        app("")

    _dump_links(
        "断链清单",
        lk["broken"],
        lambda it: f"`[[{it[0]}]]` 出现在第 {it[1]} 行"
                   + ("（frontmatter 属性区）" if it[2] else "")
                   + "，未找到同名文件",
    )
    _dump_links(
        "自引用清单",
        lk["self_link"],
        lambda it: f"`[[{it[0]}]]` 出现在第 {it[1]} 行"
                   + ("（frontmatter 属性区）" if it[2] else "")
                   + "，目标为来源文件自身（原指向未索引的原始笔记）",
    )
    _dump_links(
        "多义未解析清单",
        lk["ambiguous"],
        lambda it: f"`[[{it[0]}]]` 出现在第 {it[1]} 行"
                   + ("（frontmatter 属性区）" if it[2] else "")
                   + f"，候选文件：{', '.join('`' + p + '`' for p in it[3])}",
    )
    _dump_links(
        "锚点未命中清单",
        lk["anchor_missing"],
        lambda it: f"`[[{it[0]}#{it[1]}]]`（第 {it[2]} 行）的目标页中未找到同名标题",
    )

    inc = stats
    app("## 五、增量更新记录（本次运行）")
    app("")
    app(f"- 新增索引：{len(inc['added'])} 篇")
    app(f"- 内容变化重新索引：{len(inc['updated'])} 篇")
    app(f"- 仅元数据变化（内容哈希一致，未重新解析）：{len(inc['hash_only'])} 篇")
    app(f"- 未变化跳过：{inc['unchanged']} 篇")
    app(f"- 从索引中删除（文件已删除或移动）：{len(inc['deleted'])} 篇")
    app("")
    app("增量更新标识设计：以相对路径为文件标识，先比较「修改时间 + 字节大小」快速跳过未变化文件，")
    app("再用 SHA-256 内容哈希确认内容是否真的变化（避免 touch 类操作触发无谓的重新解析）。")
    app("文件移动/改名在索引中表现为「删除 + 新增」。")
    app("")

    app("## 六、索引追溯")
    app("")
    app("索引库 SQLite 中每条 files 记录都保存了 `abs_path`（绝对路径）、`rel_path`（相对路径）、")
    app("`content_hash`（内容哈希）与 frontmatter 原文 JSON，可随时回链到原始文件核验。")
    app("查看示例（在 kb_search 目录下执行）：")
    app("")
    app("```powershell")
    app("python -c \"import sqlite3; con=sqlite3.connect('data/kb_index.db'); ")
    app("print(con.execute('SELECT rel_path, title, note_type, is_evidence FROM files LIMIT 5').fetchall())\"")
    app("```")
    app("")
    app("原始 Markdown 文件全程只读，未做任何修改。")

    return "\n".join(lines)


def _print_hit(hit: dict, prefix: str = ""):
    """打印一条命中结果：标题、类型、路径、标题路径、行号与原文片段（可回链核验）。"""
    ev = "是" if hit["is_evidence"] else "否"
    via = f"（经节点 [[{hit['expand_via']}]] 关联）" if hit.get("expand_via") else ""
    print(f"{prefix}[{hit['match_type']}] {hit['title']}{via}")
    print(f"{prefix}  类型={hit['note_type']} | 证据资格={ev} | 路径={hit['rel_path']}")
    print(f"{prefix}  位置：{hit['heading_path']}（第 {hit['start_line']}-{hit['end_line']} 行）")
    for line_no, line_text in hit["snippet"]:
        snippet = line_text if len(line_text) <= 80 else line_text[:80] + "..."
        print(f"{prefix}    L{line_no}: {snippet}")


def _print_search(result: dict):
    """打印完整检索结果：问题解析、直接命中、空节点线索、双链扩展。"""
    q = result["query"]
    print("===== 检索解析 =====")
    print(f"关键词：{' / '.join(q['keywords']) or '（无）'}")
    if q["entity_hints"]:
        hints = "、".join(f"{h['rel_path']}（{h['note_type']}）" for h in q["entity_hints"])
        print(f"实体线索（仅辅助，不作证据）：{hints}")
    print(f"问题类型：{q['question_type']}")
    print()

    has_any = False

    if result["direct_hits"]:
        has_any = True
        print(f"===== 直接命中（{len(result['direct_hits'])} 条）=====")
        for hit in result["direct_hits"]:
            _print_hit(hit)
            print()

    if result["node_hits"]:
        has_any = True
        print(f"===== 命中空节点（{len(result['node_hits'])} 个，线索不作证据）=====")
        for node in result["node_hits"]:
            print(f"[节点] {node['rel_path']}（{node['note_type']}，空页）")
            if node["expand_hits"]:
                print("  经此节点索引到的知识页（从其正文取证据）：")
                for hit in node["expand_hits"]:
                    _print_hit(hit, prefix="  ")
            else:
                print("  知识库未找到足够依据：没有知识页链向此节点。")
            print()

    if result["link_expansions"]:
        has_any = True
        print(f"===== 双链扩展（一跳，{len(result['link_expansions'])} 条）=====")
        for hit in result["link_expansions"]:
            _print_hit(hit)
            print()

    if not has_any:
        print("知识库未找到足够依据：没有匹配的笔记片段，请尝试更换关键词。")


def _run_search(args: list):
    """执行 search 命令。用法：python kb_cli.py search <查询词> [--type X] [--tag X] [--dir X] [--limit N]"""
    # 解析参数：-- 开头的是过滤选项，其余参数用空格拼接成查询词
    opts = {"--type": None, "--tag": None, "--dir": None, "--limit": "10"}
    words = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in opts and i + 1 < len(args):
            opts[arg] = args[i + 1]
            i += 2
        else:
            words.append(arg)
            i += 1
    query = " ".join(words).strip()
    if not query:
        print("用法：python kb_cli.py search <查询词> [--type 笔记类型] [--tag 标签] [--dir 目录前缀] [--limit N]")
        sys.exit(1)

    engine = KBSearch()
    try:
        result = engine.search(
            query,
            note_type=opts["--type"],
            tag=opts["--tag"],
            dir_prefix=opts["--dir"],
            limit=int(opts["--limit"]),
        )
    finally:
        engine.close()
    _print_search(result)


def _run_vector(args: list):
    """执行 vector 命令：把切片向量化写入 Qdrant。
    用法：python kb_cli.py vector [--full]（--full = 全量重建，删除集合后重新向量化）"""
    full = "--full" in args
    store = KBVectorStore()
    try:
        stats = store.build(full=full)
    finally:
        store.close()
    print("===== 向量化完成 =====")
    print(f"embedding 模型：{stats['model']}（本地 ONNX 推理，不调外部 API）")
    print(f"模式：{stats['mode']}")
    print(f"本次向量化：{stats['vectorized_files']} 篇 / {stats['vectorized_chunks']} 个片段")
    print(f"内容未变化跳过：{stats['skipped_files']} 篇；清理已删除文件的向量：{stats['deleted_files']} 篇")
    if stats["errors"]:
        print(f"向量化失败：{len(stats['errors'])} 篇（已记录到 data/向量日志.md，不中断）：")
        for rel, err in stats["errors"]:
            print(f"  - {rel}：{err}")


def _run_vsearch(args: list):
    """执行 vsearch 命令：语义（向量）检索。
    用法：python kb_cli.py vsearch <查询句> [--type 笔记类型] [--limit N]"""
    opts = {"--type": None, "--limit": "10"}
    words = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in opts and i + 1 < len(args):
            opts[arg] = args[i + 1]
            i += 2
        else:
            words.append(arg)
            i += 1
    query = " ".join(words).strip()
    if not query:
        print("用法：python kb_cli.py vsearch <查询句> [--type 笔记类型] [--limit N]")
        sys.exit(1)

    store = KBVectorStore()
    try:
        hits = store.search(query, limit=int(opts["--limit"]), note_type=opts["--type"])
    finally:
        store.close()

    if not hits:
        print("知识库未找到足够依据：向量库中没有匹配的片段（请先执行 python kb_cli.py vector）。")
        return

    print(f"===== 语义检索：{query}（{len(hits)} 条，按相似度排序）=====")
    for hit in hits:
        ev = "是" if hit["is_evidence"] else "否"
        print(f"[语义 相似度={hit['score']:.3f}] {hit['title']}")
        print(f"  类型={hit['note_type']} | 证据资格={ev} | 路径={hit['rel_path']}")
        print(f"  位置：{hit['heading_path']}（第 {hit['start_line']}-{hit['end_line']} 行）")
        # 片段预览：取片段正文前两行，每行最多 80 字
        for line in hit["text"].splitlines()[:2]:
            snippet = line if len(line) <= 80 else line[:80] + "..."
            print(f"    {snippet}")
        print()


def _print_ask(result: dict):
    """打印 ask 命令的完整输出：问题解析、检索路径、融合排序证据、证据型回答、引用来源。

    参数 result：KBAnswer.ask() 返回的结果字典（含 query/path/text_result/vec_hits/fused/evidence/answer）。
    """
    q = result["query"]
    path = result["path"]
    answer = result["answer"]

    # ----- 问题解析 -----
    print("===== 问题解析 =====")
    print(f"问题：{q['raw']}")
    print(f"关键词：{' / '.join(q['keywords']) or '（无）'}")
    if q["entity_hints"]:
        hints = "、".join(f"{h['rel_path']}（{h['note_type']}）" for h in q["entity_hints"])
        print(f"实体线索（仅辅助，不作证据）：{hints}")
    print(f"问题类型：{path['question_type_label']}（{path['question_type']}）")
    print(f"双链扩展跳数：{path['hops']}（默认 1 跳，多跳问题自动加深到 2 跳）")
    print()

    # ----- 检索路径（各路召回摘要）-----
    print("===== 检索路径 =====")
    tr = result["text_result"]
    print(f"1) 全文检索（KBSearch.search）：直接命中 {path['text_direct']} 条 / "
          f"空节点 {path['text_nodes']} 个（线索）/ 双链扩展 {path['text_expansions']} 条")
    for hit in tr["direct_hits"][:5]:
        via = f"（经节点 [[{hit['expand_via']}]] 关联）" if hit.get("expand_via") else ""
        print(f"     - {hit['title']}（{hit['match_type']}）{via}")
    for node in tr["node_hits"][:5]:
        print(f"     - [节点] {node['rel_path']}（{node['note_type']}，空页不作证据，"
              f"索引到 {len(node['expand_hits'])} 个知识页）")
    for hit in tr["link_expansions"][:5]:
        via = f"（经节点 [[{hit['expand_via']}]] 关联）" if hit.get("expand_via") else ""
        print(f"     - {hit['title']}（双链扩展）{via}")
    print(f"2) 向量语义检索（KBVectorStore.search）：召回 {path['vector_hits']} 条，"
          f"有效（相似度 >= 0.35）{path['vector_effective']} 条")
    for hit in result["vec_hits"][:5]:
        if hit["score"] >= 0.35:
            print(f"     - {hit['title']}（相似度 {hit['score']:.3f}）")
    print(f"3) 融合去重排序（文本得分 x 问题词覆盖率 + 语义相似度，权重按问题类型区分，"
          f"来源衰减：直接 1.0 / 扩展 0.75）：{path['fused']} 条候选，取证据 {path['evidence_used']} 条作答")
    print()

    # ----- 融合排序后的证据 -----
    print(f"===== 融合排序证据（用于回答，共 {len(result['evidence'])} 条）=====")
    for ev in result["evidence"]:
        print(f"[{ev['score']:.3f}] {ev['match_type']} | {ev['source']} | "
              f"问题词覆盖 {ev['coverage']:.2f} | {ev['title']}")
        print(f"     路径={ev['rel_path']} | 类型={ev['note_type']} | 证据资格=是")
        print(f"     位置：{ev['heading_path']}（第 {ev['start_line']}-{ev['end_line']} 行）"
              f" | 通道={' + '.join(ev['channels'])}")
        for line in ev["text"].splitlines()[:2]:
            snippet = line.strip()
            if snippet:
                print("     " + (snippet if len(snippet) <= 80 else snippet[:80] + "..."))
        print()

    # ----- 证据型回答 -----
    print("===== 证据型回答 =====")
    print(answer["text"])
    print()
    print(f"回答类型：{answer['answer_type']}")
    for note in answer["notes"]:
        print(f"- {note}")
    print()

    # ----- 引用来源（可回链核验）-----
    if answer["citations"]:
        print("===== 引用来源 =====")
        for c in answer["citations"]:
            via = f"（经节点 [[{c['expand_via']}]] 关联）" if c.get("expand_via") else ""
            print(f"[{c['n']}] {c['evidence_type']}{via} | {c['title']} | 得分 {c['score']:.3f}")
            print(f"     {c['rel_path']}")
            print(f"     位置：{c['heading_path']}（第 {c['start_line']}-{c['end_line']} 行）")
        print()
    print("证据类型说明：直接命中=问题直接命中的片段；双链扩展=经空节点/双链关联找到的片段；")
    print("跨笔记归纳=回答综合多篇笔记；模型推断=LLM 增强开启时才会出现（默认关闭，不产生）。")


def _run_ask(args: list):
    """执行 ask 命令：混合检索与证据型问答（阶段 4）。
    用法：python kb_cli.py ask <问题> [--limit N]"""
    opts = {"--limit": "10"}
    words = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in opts and i + 1 < len(args):
            opts[arg] = args[i + 1]
            i += 2
        else:
            words.append(arg)
            i += 1
    query = " ".join(words).strip()
    if not query:
        print("用法：python kb_cli.py ask <问题> [--limit N]")
        sys.exit(1)

    qa = KBAnswer()
    try:
        result = qa.ask(query, limit=int(opts["--limit"]))
    finally:
        qa.close()
    _print_ask(result)


def _run_migrate(args) -> None:
    """对所有已登记的知识库执行幂等结构迁移（只改索引库，不重建、不碰原始笔记）。

    名称由来：migrate = 迁移。命令形式：python kb_cli.py migrate [--force]
    参数 args：命令后面的参数列表；--force 表示强制重跑摘要回填与词典重建（默认只在首次执行）。
    """
    force = "--force" in args
    targets = []
    if DB_PATH.is_file():
        targets.append(("primary（主知识库）", DB_PATH))
    else:
        print(f"跳过主知识库：索引文件不存在 {DB_PATH}")

    # 已登记的本机知识库：只处理索引已就绪的，避免对未建库目录做无意义迁移
    for base in get_searchable_bases():
        if base["id"] == "primary" or not base.get("queryable"):
            continue
        resolved = resolve_search_base(base["id"])
        targets.append((base.get("name") or base["id"], resolved["db_path"]))

    if not targets:
        print("没有可迁移的索引库。")
        return

    for label, db_path in targets:
        print(f"===== 迁移：{label} =====")
        print(f"索引库：{db_path}")
        conn = sqlite3.connect(str(db_path))
        try:
            result = migrate_library(conn, force=force)
        finally:
            conn.close()
        created = (result.get("schema") or {}).get("created") or []
        print(f"新建结构：{', '.join(created) if created else '无（结构已就绪）'}")
        if result.get("skipped_heavy"):
            print("重活已跳过：摘要回填与锚点词典此前已完成（如需重跑加 --force）")
        else:
            print(f"摘要回填：{result.get('summary_filled', 0)} 条")
            anchor = result.get("anchor") or {}
            print(f"锚点词典：{anchor.get('pages', 0)} 个页面，{anchor.get('terms', 0)} 条词条"
                  f"（过短跳过 {anchor.get('skipped', 0)}）")
        toc = result.get("toc") or {}
        print(f"目录树：根 {toc.get('root', 0)} 个，分区 {toc.get('sections', 0)} 个，"
              f"叶子页面 {toc.get('pages', 0)} 个，脏节点 {toc.get('dirty', 0)} 个")
        print("")


def main():
    """命令行入口。
    用法：
      python kb_cli.py index    （增量更新索引并生成报告）
      python kb_cli.py rebuild  （删除索引库后全量重建）
      python kb_cli.py search <查询词> [--type X] [--tag X] [--dir X] [--limit N]（全文检索）
      python kb_cli.py vector [--full]（向量化写入 Qdrant；--full 全量重建）
      python kb_cli.py vsearch <查询句> [--type X] [--limit N]（语义/向量检索）
      python kb_cli.py ask <问题> [--limit N]（混合检索与证据型问答，阶段 4）
      python kb_cli.py migrate [--force]（幂等迁移索引库结构：回链索引、摘要列、锚点词典、目录树）
    """
    commands = ("index", "rebuild", "search", "vector", "vsearch", "ask", "migrate")
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print("用法：python kb_cli.py index|rebuild|search|vector|vsearch|ask|migrate")
        print("  index=增量更新索引；rebuild=全量重建索引；search=全文检索；")
        print("  vector=向量化写入 Qdrant（--full 全量重建）；vsearch=语义检索；")
        print("  ask=混合检索与证据型问答；migrate=幂等迁移索引库结构")
        sys.exit(1)

    if sys.argv[1] == "migrate":
        _run_migrate(sys.argv[2:])
        return

    if sys.argv[1] == "search":
        _run_search(sys.argv[2:])
        return
    if sys.argv[1] == "vector":
        _run_vector(sys.argv[2:])
        return
    if sys.argv[1] == "vsearch":
        _run_vsearch(sys.argv[2:])
        return
    if sys.argv[1] == "ask":
        _run_ask(sys.argv[2:])
        return

    if sys.argv[1] == "rebuild" and DB_PATH.exists():
        # 全量重建：删除现有索引库文件，从原始 Markdown 完全重建。
        # 索引只是派生数据，可随时从原始文件重建，删除是安全操作。
        DB_PATH.unlink()
        print(f"已删除旧索引库，开始全量重建：{DB_PATH}")

    indexer = KBIndexer()
    try:
        stats = indexer.build()
    finally:
        indexer.close()

    # 控制台打印摘要
    s = stats["summary"]
    print("===== 索引完成 =====")
    print(f"Markdown 笔记：{stats['scanned_md']} 篇（新增 {len(stats['added'])}，"
          f"更新 {len(stats['updated'])}，元数据变化 {len(stats['hash_only'])}，"
          f"跳过 {stats['unchanged']}，删除 {len(stats['deleted'])}）")
    print(f"非 Markdown 文件跳过：{stats['non_md_count']} 个；排除目录：{', '.join(stats['excluded_dirs'])}")
    print(f"空页：{len(s['empty_files'])} 篇（不作证据）；证据页：{s['evidence_count']} 篇")
    print(f"解析异常：{len(stats['parse_errors'])} 个")
    lk = stats["links"]
    print(f"双链：共 {lk['total']} 条，已解析 {lk['resolved']}，自引用 {len(lk['self_link'])}，"
          f"断链 {len(lk['broken'])}，多义 {len(lk['ambiguous'])}，锚点未命中 {len(lk['anchor_missing'])}")

    # 完整报告写入 data/索引报告.md
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report_md(stats), encoding="utf-8")
    print(f"完整报告已写入：{REPORT_PATH}")


if __name__ == "__main__":
    main()
