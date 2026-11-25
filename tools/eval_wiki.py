# -*- coding: utf-8 -*-
# ============== 模块名称：eval_wiki（Wiki 检索系统评测脚本，模块 6）==============
# 模块名由来：eval = evaluation（评测），wiki = 本系统的 Wiki 目录驱动检索模式。
# 用途：对指定索引库跑一批问题，量化「召回归中率、决策后命中率、引用正确率、耗时、token」，
#      并输出 Markdown 评测报告与机器可读的指标 JSON（用于和基线对比判断退化）。
# 运行方式（在 kb_search 目录下，均为企业库场景的实测命令）：
#   1) 生成问题集（只读索引库，不调模型）：
#      python tools\eval_wiki.py --db "data\eval_lib\kb_index.db" --cases data\eval_cases_enterprise.json --gen-cases
#   2) 只重算候选召回（零 token，读第 3 步留下的缓存快照）：
#      python tools\eval_wiki.py --db "data\eval_lib\kb_index.db" --qdrant "data\eval_lib\qdrant" \
#          --cases data\eval_cases_enterprise.json --recall-only
#   3) 跑完整流程（调用 LingDT 决策模型 + DeepSeek 作答模型，产出报告与指标）：
#      python tools\eval_wiki.py --db "data\eval_lib\kb_index.db" --qdrant "data\eval_lib\qdrant" \
#          --cases data\eval_cases_enterprise.json --out data\评测报告.md --metrics-out data\评测指标.json
# 说明：脚本只读索引库与原始 Markdown，不写生产库；每题完整结果缓存在 data\eval_runs\ 下，
#      重复运行默认复用缓存（避免重复消耗模型 token），加 --no-cache 可强制重跑。
# 为什么用 data\eval_lib 副本：Qdrant 本地模式是「单进程独占目录锁」，LLMWiki 应用（kb_web.py）
#      运行时一直持有生产库的 qdrant 目录锁，评测进程无法同时打开；副本由 py 脚本用 SQLite
#      backup API 复制并在副本上重建目录树，既避开锁也不改动用户生产库。

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

# 把脚本所在目录的上一级（kb_search 项目根）加入 import 路径，保证能 import 同目录的模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import sqlite3

import jieba.posseg as pseg      # pseg = postag segment（带词性标注的分词），用于筛「专有名词」
import kb_agent                  # kb_agent 模块：用于读取 LAST_LLM_USAGE 作答 token 快照
from kb_answer import KBAnswer
from kb_wiki import KBWikiAgent


def open_db(db_path: Path):
    """打开索引库并把行工厂设为 sqlite3.Row（可按列名取值，避免下标错位）。"""
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    return con


# ============== 问题集自动生成 ==============

def _doc_type_groups(con) -> dict:
    """按「文档类型」把有正文的页面分组（类型名取自文件名的第 3 段）。

    名称由来：doc type = 文档类型（如技术方案、需求规格说明书、客户项目验收），groups = 分组。
    企业库的原始文档命名规则是「客户_项目_文档类型_日期.md」，因此第 3 段天然就是文档类型；
    用它可以生成两类很有代表性的题：
      - 对比型：同一文档类型下两份不同客户的文档有什么不同；
      - 统计穷尽型：某一类文档一共有多少篇。
    只保留「至少 2 篇」的分组；文件名不符合四段命名规则的文档（len < 4）直接跳过，不猜类型。
    返回：{类型名: [(rel_path, title), ...]}，组内按文件名（日期升序）排序。
    """
    groups = {}
    rows = con.execute(
        "SELECT rel_path, title FROM files WHERE is_evidence=1 ORDER BY rel_path").fetchall()
    for r in rows:
        stem = Path(r["rel_path"]).stem
        parts = stem.split("_")
        if len(parts) < 4:
            continue
        key = parts[2].strip()
        if not key:
            continue
        groups.setdefault(key, []).append((r["rel_path"], r["title"] or stem))
    return {k: v for k, v in groups.items() if len(v) >= 2}


def _body_mention_pages(con, term: str, limit: int = 3) -> list:
    """取「正文里确实出现该词」的有正文页面，按出现片段数降序。

    名称由来：body = 正文，mention = 提及，pages = 页面。
    为什么用 chunks 表的 instr 子串匹配而不是 links：概念页之间的双链只说明「写了这个词」，
    而定义型问题需要的是「正文里解释或使用了它」的页面；子串匹配（instr，非 LIKE）不区分大小写、
    也不受双链写法影响，能覆盖「[[微服务]]」和「微服务」两种出现方式。
    多个概念名共用一个概念的派生词（如「微服务」与「微服务架构」）都会被命中，
    题目金标准因此更贴近「真正讨论这个概念」的页面集合。
    参数 term：概念词条；limit：返回页面数上限。返回 rel_path 列表。
    """
    rows = con.execute(
        "SELECT f.rel_path FROM chunks c JOIN files f ON f.id = c.file_id "
        "WHERE f.is_evidence=1 AND instr(lower(c.text), lower(?)) > 0 "
        "GROUP BY f.rel_path ORDER BY COUNT(1) DESC, f.rel_path LIMIT ?",
        (term, limit)).fetchall()
    return [r["rel_path"] for r in rows]


def _body_only_term(con) -> tuple:
    """找「只出现在正文、标题零命中」的专有名词，用于规范模块 6 的必过用例（已知真实故障场景）。

    名称由来：body = 正文，only = 仅，term = 词条。
    选词口径（四道筛子，任一条不满足就换下一个词）：
      1) 词条来自 chunks_vocab（FTS5 词表），且只出现在 2~12 个片段里——低频，泛词先被排除大半；
      2) 词性必须是专名：用 jieba.posseg 对「含该词的原文片段」做词性标注，
         只接受 nr（人名）系或 nz（其他专有名词）——像「一份」「存在」这类数词/动词直接丢弃，
         否则必过用例会变成「问一个毫无意义的泛词」，测不出任何东西；
      3) 没有任何文件标题包含它（统一转小写比较，避免「UAT 页面存在但 uat 查不到」的误判）；
      4) 它不是锚点词条（锚点词条本身就有对应页面，不算「只出现在正文」）。
    返回：(词条, 提到它的正文页列表)；找不到满足条件的词时返回 (None, [])。
    """
    # 中文词条才参与（英文缩写常被写成大写标题，不易构成「标题零命中」场景）
    cjk = re.compile(r"^[\u4e00-\u9fff]{2,3}$")
    # 专名词性标签：nr=人名，nrfg/nrt 是人名的细分标签，nz=其他专有名词
    proper_flags = ("nr", "nrfg", "nrt", "nz")
    anchor_terms = {r[0] for r in con.execute("SELECT term_norm FROM anchor_terms").fetchall()}
    rows = con.execute(
        "SELECT term, doc FROM chunks_vocab WHERE doc BETWEEN 2 AND 12 "
        "AND length(term) BETWEEN 2 AND 3 ORDER BY doc ASC LIMIT 3000").fetchall()
    for r in rows:
        term = r["term"]
        if not cjk.match(term) or term in anchor_terms:
            continue
        # 标题零命中（统一小写比较，英文词条也能正确判断）
        if con.execute("SELECT COUNT(1) FROM files WHERE instr(lower(title), lower(?)) > 0",
                       (term,)).fetchone()[0] > 0:
            continue
        # 取一段含该词的原文做词性标注：只有专名才可能是「正文里的专有名词」故障场景
        sample = con.execute(
            "SELECT text FROM chunks WHERE instr(lower(text), lower(?)) > 0 LIMIT 1",
            (term,)).fetchone()
        if not sample:
            continue
        flags = {w.flag for w in pseg.cut(sample["text"][:200]) if w.word == term}
        if not flags & set(proper_flags):
            continue
        pages = _body_mention_pages(con, term, 2)
        if len(pages) >= 2:
            return term, pages
    return None, []


def _noise_limit(con) -> int:
    """算出与检索侧同口径的「噪声阈值」（泛词过滤线）。

    名称由来：noise = 噪声（没有区分度的高频泛词），limit = 上限。
    口径与 kb_wiki._match_anchor_pages 完全一致：min(max(10, 文件总数 x 15%), WIKI_NOISE_ABS_MAX)。
    评测集若选了 df_files 超过该阈值的词条（如「验收」「采购」这类库内泛词），
    检索侧会把它们当噪声剔除，题目就测不到锚点路，所以生成用例时要先按同一口径筛。
    """
    from kb_config import WIKI_NOISE_ABS_MAX
    total_files = con.execute("SELECT COUNT(1) FROM files").fetchone()[0]
    return min(max(10, int(total_files * 0.15)), WIKI_NOISE_ABS_MAX)


def _anchor_terms(con, limit: int = 12) -> list:
    """取「能真正触发锚点路」的词条（概念/实体页标题），按 in_degree 降序。

    名称由来：anchor = 锚点（概念/实体页），terms = 词条。
    入度 = 有多少条双链指向该词条对应页面（anchor_terms.in_degree 由迁移/索引阶段维护）。
    过滤条件：
      - in_degree > 0：没有任何页面指向它的空页不会成为检索起点；
      - df_files <= 噪声阈值：超过阈值的泛词在检索侧被当噪声剔除，选进用例也测不到锚点路；
      - 词条长度 2~12：与检索侧的子串枚举窗口 WIKI_ANCHOR_MAX_TERM_LEN 对齐。
    """
    noise_limit = _noise_limit(con)
    rows = con.execute(
        "SELECT a.term_norm, a.file_id, a.in_degree, a.df_files, f.rel_path, f.title, f.note_type "
        "FROM anchor_terms a JOIN files f ON f.id = a.file_id "
        "WHERE a.in_degree > 0 AND a.df_files <= ? AND length(a.term_norm) BETWEEN 2 AND 12 "
        "GROUP BY a.term_norm ORDER BY a.in_degree DESC LIMIT ?", (noise_limit, limit)).fetchall()
    return [(r["term_norm"], r["rel_path"], r["title"] or r["term_norm"], r["note_type"],
             r["file_id"], r["in_degree"])
            for r in rows]


def _backlink_pages(con, file_id: int, limit: int = 3) -> list:
    """取指向某锚点页、且有正文的页面（回链页），按引用次数降序。

    名称由来：backlink = 回链（反向链接），pages = 页面。
    为什么要回链页：锚点页本身（概念/实体页）常常没有正文，不能作证据；
    真正能回答问题的是「正文里提到这个词」的页面，检索侧也是沿回链扩展来找证据的。
    """
    rows = con.execute(
        "SELECT f.rel_path FROM links l JOIN files f ON f.id = l.file_id "
        "WHERE l.resolved_file_id=? AND f.is_evidence=1 "
        "GROUP BY f.rel_path ORDER BY COUNT(1) DESC, f.rel_path LIMIT ?",
        (file_id, limit)).fetchall()
    return [r["rel_path"] for r in rows]


def _ambiguous_terms(con, limit: int = 3) -> list:
    """找同名多实体的词条（同一个 term_norm 指向多个页面），用于「同名实体消歧」专项用例。

    名称由来：ambiguous = 有歧义的（一问多答），terms = 词条。
    """
    rows = con.execute(
        "SELECT term_norm, COUNT(DISTINCT file_id) AS n FROM anchor_terms "
        "GROUP BY term_norm HAVING n >= 2 ORDER BY n DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        pages = con.execute(
            "SELECT f.rel_path FROM anchor_terms a JOIN files f ON f.id = a.file_id "
            "WHERE a.term_norm=? ORDER BY f.rel_path", (r["term_norm"],)).fetchall()
        out.append((r["term_norm"], [p["rel_path"] for p in pages]))
    return out


def generate_cases(db_path: Path, out_path: Path) -> list:
    """从索引库自动生成复杂检索问题集（30~50 条），写入 JSON 供人工修订与复用。

    名称由来：generate = 生成，cases = 用例集。
    题型与金标准（gold 字段 = 期望命中的页面相对路径列表）：
      definition —— 「X 是什么 / 怎么用」，gold = 该概念的回链正文页（定义型，考察锚点路 + 向量）
      compare    —— 「A 和 B 有什么不同」，gold = 同文档类型的两页（对比型，考察多页召回）
      stat       —— 「某类文档一共有多少篇」，gold = 该类前几页（统计穷尽型，考察清单口径）
      proper     —— 「X 主要出现在哪些页面」，gold = 锚点页 + 回链页（专有名词型，考察锚点路）
      multihop   —— 「围绕 X 的相关内容还涉及哪些页面」，gold = X 页 + 出链页 + 下一跳（多跳型）
      disambig   —— 「X 是什么（同名实体请分别说明）」，gold = 全部同名页（消歧专项）
    每条用例含 id / type / query / gold / note 五个字段，note 写明该考察点与金标准出处。
    重要口径：概念/实体页常常没有正文（is_evidence=0），不能作证据，因此定义型与专有名词型的
    gold 一律取「有正文的回链页」，而不是概念页本身，否则决策后命中率会被无正文页拖成 0。
    """
    con = open_db(db_path)
    cases = []
    try:
        # ---- 0) 预取素材：锚点词条（已按噪声阈值筛过）、文档类型分组、同名实体 ----
        anchors = _anchor_terms(con, 30)
        doc_groups = _doc_type_groups(con)
        # 有正文的页面数（用于报告里交代库的规模口径）
        evidence_total = con.execute(
            "SELECT COUNT(1) FROM files WHERE is_evidence=1").fetchone()[0]

        # ---- 1) 定义型（10 条）：问题里出现概念名，检索应从锚点/回链或目录找到正文页 ----
        n = 0
        for term, rel, title, ntype, file_id, in_degree in anchors:
            # 金标准取「正文里真正提到该词的页面」：定义型问题要的是解释该概念的原文，
            # 双链回链只能说明页面互相引用，正文匹配更贴近「讨论这个概念」的页面集合。
            backs = _body_mention_pages(con, term, 3)
            if not backs:
                continue
            n += 1
            cases.append({
                "id": f"D{n:02d}", "type": "definition",
                "query": f"「{term}」是什么意思？请结合知识库中的项目文档说明它的含义与典型做法，并注明出处。",
                "gold": backs,
                "note": f"锚点词条「{term}」（{ntype}页，入度 {in_degree}），"
                        f"gold = 正文提到该词的正文页（概念页无正文不作证据）",
            })
            if n >= 10:
                break

        # ---- 2) 专有名词型（6 条）：换用入度较低、更专有的词条，考察锚点路而不是高频泛词 ----
        # 措辞刻意避开 kb_wiki.COVERAGE_TRIGGER_RE 的触发词（哪些页面/全部有哪些/清单/统计…），
        # 否则会被判定成「覆盖性问题」走目录枚举旁路，测不到决策模型的选页循环。
        n = 0
        for term, rel, title, ntype, file_id, in_degree in anchors[10:]:
            backs = _backlink_pages(con, file_id, 3)
            if not backs:
                continue
            n += 1
            cases.append({
                "id": f"P{n:02d}", "type": "proper",
                "query": f"知识库里关于「{term}」的内容分布在哪些文档里？请汇总各文档要点并注明出处。",
                "gold": [rel] + backs,
                "note": f"专有词条「{term}」（{ntype}页，入度 {in_degree}），gold = 锚点页 + 回链页",
            })
            if n >= 6:
                break

        # ---- 3) 对比型（8 条）：同一文档类型下两份不同客户的文档做对比（考察多页召回）----
        # 只选「类型名里不含覆盖性触发词」的分组（例如排除「项目人员清单」，它含「清单」二字，
        # 会让问题被当作清单枚举题），保证对比题走「决策模型选页 + 逐页阅读」的正常链路。
        coverage_words = ("清单", "统计", "总数", "多少", "所有", "全部", "哪些", "列举")
        compare_groups = {k: v for k, v in doc_groups.items()
                          if not any(w in k for w in coverage_words)}
        n = 0
        for dtype, pages in sorted(compare_groups.items(), key=lambda kv: -len(kv[1])):
            if n >= 8:
                break
            for i in range(0, len(pages) - 1, 2):
                if n >= 8:
                    break
                (r1, t1), (r2, t2) = pages[i], pages[i + 1]
                n += 1
                cases.append({
                    "id": f"C{n:02d}", "type": "compare",
                    "query": f"同为「{dtype}」的两份文档《{t1}》和《{t2}》，在内容重点与做法上有什么差异？"
                             f"请结合各自正文说明并注明出处。",
                    "gold": [r1, r2],
                    "note": f"文档类型「{dtype}」（共 {len(pages)} 篇）内两页对比，考察多页召回",
                })

        # ---- 4) 统计穷尽型（6 条）：整类文档清点（这里是有意走「覆盖性问题」旁路的样例）----
        # 措辞带「关于 X + 多少篇」，会被 kb_wiki 判定为覆盖性统计题：全量枚举 + 提及核验，
        # 不经决策模型抽样（因此 token 为 0，耗时毫秒级），用来验证统计口径的正确性。
        stat_groups = sorted(doc_groups.items(), key=lambda kv: -len(kv[1]))[:6]
        for i, (dtype, pages) in enumerate(stat_groups, start=1):
            cases.append({
                "id": f"S{i:02d}", "type": "stat",
                "query": f"关于「{dtype}」，知识库一共有多少篇文档？请给出总数并列出前几篇标题。",
                "gold": [p[0] for p in pages[:3]],
                "note": f"文档类型「{dtype}」共 {len(pages)} 篇，考察统计口径与列表回答（覆盖性问题旁路）",
            })

        # ---- 5) 多跳型（4 条）：从一篇长文档出发，顺其出链找到概念/实体页，再回到正文页 ----
        # 措辞同样避开触发词：用「哪些文档中」而不是「哪些页面」，避免被当作覆盖性问题。
        rows = con.execute(
            "SELECT f.id, f.rel_path, f.title, f.size FROM files f "
            "WHERE f.is_evidence=1 ORDER BY f.size DESC LIMIT 8").fetchall()
        n = 0
        for row in rows:
            if n >= 4:
                break
            title = row["title"] or Path(row["rel_path"]).stem
            # 出链目标在本库里是概念/实体页（导航枢纽），它们本身没有正文，所以再沿其回链取正文页
            nxt = con.execute(
                "SELECT f2.rel_path FROM links l JOIN files f2 ON f2.id = l.resolved_file_id "
                "WHERE l.file_id=? AND l.is_embed=0 AND l.status='resolved' "
                "GROUP BY f2.rel_path ORDER BY COUNT(1) DESC, f2.rel_path LIMIT 2",
                (row["id"],)).fetchall()
            if not nxt:
                continue
            hop1 = [r["rel_path"] for r in nxt]
            hop2 = []
            for rel in hop1[:1]:
                fid = con.execute("SELECT id FROM files WHERE rel_path=?", (rel,)).fetchone()
                if fid:
                    hop2 = _backlink_pages(con, fid[0], 1)
            n += 1
            cases.append({
                "id": f"M{n:02d}", "type": "multihop",
                "query": f"从《{title}》出发，顺着它引用的概念继续往下找，相关信息落在哪些文档中？"
                         f"请给出关联链条并注明出处。",
                "gold": [row["rel_path"]] + hop1 + hop2,
                "note": f"以长文知识页为起点（{row['size']} 字节），gold = 本页 + 出链概念/实体页 + 下一跳正文页",
            })

        # ---- 6) 同名实体消歧专项（最多 3 条）：必须按实体分别列出，不得合并 ----
        n = 0
        for term, rels in _ambiguous_terms(con, 3):
            n += 1
            cases.append({
                "id": f"A{n:02d}", "type": "disambig",
                "query": f"「{term}」是什么？如果知识库里有多个同名实体，请按实体分别列出各自结论并标明所属页面。",
                "gold": rels,
                "note": f"同名实体 {len(rels)} 个，考察消歧与分实体结论（模块 4 同名实体消歧单列指标）",
            })

        # ---- 7) 必过用例（规范模块 6 第 5 点「已知真实故障用例」）----
        # 故障现象：专有名词（典型是人名/工号）只出现在正文里，任何页面标题都匹配不到，
        # 旧逻辑按标题检索会连续 5 轮多选为空、最后答复「未找到」。
        # 选词由 _body_only_term 用三道筛子保证场景成立；gold 取「正文里提到该词的页面」。
        # must_pass 标记让汇总单独给出必过用例通过率。
        body_term, body_pages = _body_only_term(con)
        if body_term:
            cases.append({
                "id": "B01", "type": "proper", "must_pass": True,
                "query": f"「{body_term}」在知识库里出现在哪些正文段落中？请结合原文说明并注明出处。",
                "gold": body_pages,
                "note": "必过用例：该词只出现在正文、标题零命中（旧逻辑连续空选的真实故障）",
            })
        else:
            print("警告：本库找不到「只出现在正文」的词条，必过用例 B01 未生成")
        print(f"素材：锚点词条 {len(anchors)} 个、文档类型分组 {len(doc_groups)} 个、"
              f"有正文页面 {evidence_total} 篇")
    finally:
        con.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    return cases


# ============== 单题评测 ==============

def eval_recall(run: dict, gold: list) -> dict:
    """计算 recall@24：决策模型各轮真正看到的候选里是否覆盖金标准页面。

    名称由来：recall = 召回率（候选池里有没有金标准页），@24 = 每轮候选上限
    （与 WIKI_BATCH_SIZE 一致）；多轮时取各轮候选的并集（决策模型在整次检索中
    看到过的所有候选），这与「模型有没有机会选到它」的实际语义一致。

    改造说明（2026-11-19，T1C 评测口径校准）：
      旧实现自己去调 `_parse_directory` + `_match_anchor_pages` + `_rank_options`
      复现一遍候选构造。复现必然与生产漂移——实测漂在锚点页：评测把空锚点页
      直接塞进候选，生产代码则明确只收非空锚点页（kb_wiki.py 第 772-775 行），
      于是 A01 在评测里「Docker 实体页排第 1 位 → 召回命中」，生产里那 13 个候选
      全是提及 Docker 的原始笔记，Docker 两页一个都没有。
      现在改为只读生产流程自己记录的 `candidate_snapshot`（kb_wiki.run_events 每轮
      组装完选项就追加），脚本里不再有任何候选构造逻辑。

    返回：recall_hit / coverage / options / rounds_seen；
          老缓存没有 candidate_snapshot 时返回 recall_state="无快照"（不计入分母，
          不当作未命中，避免用缺失数据伪造指标）。
    """
    snapshots = run.get("candidate_snapshot")
    if not snapshots:
        return {"recall_hit": None, "coverage": 0.0, "options": 0,
                "rounds_seen": 0, "recall_state": "无快照"}
    visible = set()
    for snap in snapshots:
        visible.update(snap.get("paths") or [])
    gold_set = set(gold or [])
    covered = len(gold_set & visible)
    return {
        "recall_hit": covered > 0,
        "coverage": (covered / len(gold_set)) if gold_set else 0.0,
        "options": len(visible),
        "rounds_seen": len(snapshots),
        "recall_state": "有快照",
    }


def eval_full(agent: KBWikiAgent, query: str, timeout_note: str = "") -> dict:
    """跑完整 wiki 检索流程（run_events），收集证据页面、引用、耗时与 token。

    名称由来：full = 完整流程（含决策模型逐轮选页与最终作答模型）。
    run_events 是生成器：逐条 yield 进度消息，最后一条 type='result' 携带最终结果字典
    （结构见 kb_wiki.run_events：query/mode/coverage/directory/rounds/stop_reason/
     completeness/evidence/answer/trace/decision_api）。
    口径说明：
      - 决策 token 取 result["decision_api"]["usage"]（kb_wiki 在每轮 LingDT 调用后累加）；
      - 作答 token 取 kb_agent.LAST_LLM_USAGE 快照（chat_completion 每次调用时写入，
        一次问答只有一次作答调用，所以在 run_events 结束后立刻读取就是本题的作答用量）。
    返回：evidence_paths / citations / elapsed_ms / decision_tokens / answer_tokens / rounds
          / candidate_snapshot（每轮送给决策模型的候选，recall 的唯一数据来源）。
    """
    # 每次读取前先把作答用量快照清零，避免上一题的残留混进本题
    kb_agent.LAST_LLM_USAGE["input_tokens"] = 0
    kb_agent.LAST_LLM_USAGE["output_tokens"] = 0
    started = time.perf_counter()
    result = None
    for event in agent.run_events(query):
        if event.get("type") == "result":
            result = event.get("data")
    elapsed_ms = (time.perf_counter() - started) * 1000
    if not result:
        return {"error": "检索流程没有产出结果", "elapsed_ms": elapsed_ms}
    evidence = result.get("evidence") or []
    answer = result.get("answer") or {}
    citations = answer.get("citations") or []
    # decision_api.usage 为 None 表示本次问答一次决策调用都没有发生（如目录回退路径）
    decision_usage = ((result.get("decision_api") or {}).get("usage")) or {}
    return {
        "evidence_paths": [e.get("rel_path") for e in evidence if e.get("rel_path")],
        "citations": [{"n": c.get("n"), "rel_path": c.get("rel_path"),
                       "title": c.get("title")} for c in citations],
        "answer_text": answer.get("text") or "",
        "insufficient": bool(answer.get("insufficient")),
        "evidence_count": answer.get("evidence_count"),
        "evidence_chars": answer.get("evidence_chars"),
        "rounds": result.get("rounds") or [],
        # 生产流程记录的候选快照：recall 只读这一份，不再由评测脚本自己复现候选
        "candidate_snapshot": result.get("candidate_snapshot") or [],
        "stop_reason": result.get("stop_reason"),
        "elapsed_ms": elapsed_ms,
        "decision_tokens": {"input": int(decision_usage.get("input_tokens") or 0),
                            "output": int(decision_usage.get("output_tokens") or 0)},
        "answer_tokens": {"input": int(kb_agent.LAST_LLM_USAGE["input_tokens"]),
                          "output": int(kb_agent.LAST_LLM_USAGE["output_tokens"])},
    }


def judge_disambig(case: dict, run: dict) -> dict:
    """同名实体消歧专项判定（规范模块 6 第 3 点：是否全部列出且不合并）。

    名称由来：disambig = disambiguation（消歧），judge = 判定。
    判定口径（只对 type=disambig 的用例调用，其余题型返回空字典）：
      listed —— 同名实体中「被引用或被回答文本按页面标题点名」的个数；
      listed_ratio —— listed / 同名实体数；
      all_listed —— 是否全部实体都被分别说明（这是规范要求的「全部列出」）；
      distinct_cited —— 被引用的不同实体页数（=1 说明很可能被合并成一个结论，需要人工复核）。
    注意：标题匹配用文件名词干（Path(rel_path).stem），概念页与实体页的文件名相同
    （如 Wiki/concept/Docker.md 与 Wiki/entity/Docker.md），所以「点名」只能保证提到该实体，
    「不合并」由 distinct_cited 与 all_listed 两个指标共同体现。
    返回字典，字段写进逐题明细与汇总。
    """
    gold = case.get("gold") or []
    if case.get("type") != "disambig" or not gold:
        return {}
    cited = {c.get("rel_path") for c in (run.get("citations") or []) if c.get("rel_path")}
    text = run.get("answer_text") or ""
    listed = 0
    for rel in gold:
        stem = Path(rel).stem
        if rel in cited or stem in text:
            listed += 1
    return {
        "disambig_listed": listed,
        "disambig_listed_ratio": listed / len(gold),
        "disambig_all_listed": listed == len(gold),
        "disambig_distinct_cited": len(cited & set(gold)),
    }


def judge(case: dict, run: dict) -> dict:
    """按金标准判定命中与引用正确率。

    名称由来：judge = 判定。
    判定口径：
      - decision_hit（决策后命中）：实际读取到的证据页里包含任一 gold 页面；
      - evidence_coverage：证据页对 gold 的覆盖率（分母 = gold 页数）；
      - citation_accuracy：引用条目中 rel_path 落在 gold 集合内的比例
        （金标准只给了关键页，因此引用指向金标准之外的页面记为「未验证」，不直接判错，
         报告里同时给出「引用页在证据池内」的自洽率）；
      - citation_self_consistent：引用页都是实际读过的证据页（防止编造出处）。
    返回字典，字段用于逐题明细与汇总。
    """
    gold = set(case.get("gold") or [])
    ev = set(run.get("evidence_paths") or [])
    cites = run.get("citations") or []
    covered = len(gold & ev)
    cite_in_gold = sum(1 for c in cites if c.get("rel_path") in gold)
    cite_in_ev = sum(1 for c in cites if c.get("rel_path") in ev)
    return {
        "decision_hit": bool(covered),
        "evidence_coverage": (covered / len(gold)) if gold else 0.0,
        "citation_total": len(cites),
        "citation_accuracy": (cite_in_gold / len(cites)) if cites else 0.0,
        "citation_self_consistent": (cite_in_ev / len(cites)) if cites else 0.0,
    }


# ============== 汇总与报告 ==============

def summarize(rows: list) -> dict:
    """把逐题结果汇总成指标（含消歧专项单列）。

    名称由来：summarize = 汇总。
    指标：recall@24 命中率、决策后命中率、引用正确率、引用自洽率、平均/中位耗时、
          决策与作答 token 合计、各分项耗时分布、消歧专项（type=disambig）单独一组。
    """
    def agg(items):
        if not items:
            return {}
        # recall 的样本只统计「有候选快照」的题：旧缓存没有快照，硬算成未命中会伪造退化
        recall_pool = [r for r in items if r.get("recall_hit") is not None]
        out = {
            "count": len(items),
            "recall_measured": len(recall_pool),
            "recall@24": ((sum(1 for r in recall_pool if r["recall_hit"]) / len(recall_pool))
                          if recall_pool else 0.0),
            "decision_hit": sum(1 for r in items if r.get("decision_hit")) / len(items),
            "citation_accuracy": sum(r.get("citation_accuracy", 0) for r in items) / len(items),
            "citation_self_consistent": sum(r.get("citation_self_consistent", 0) for r in items) / len(items),
            "elapsed_ms_mean": statistics.mean([r.get("elapsed_ms", 0) for r in items]),
            "elapsed_ms_median": statistics.median([r.get("elapsed_ms", 0) for r in items]),
            "decision_tokens": sum(r.get("decision_tokens", {}).get("input", 0)
                                   + r.get("decision_tokens", {}).get("output", 0) for r in items),
            "answer_tokens": sum(r.get("answer_tokens", {}).get("input", 0)
                                 + r.get("answer_tokens", {}).get("output", 0) for r in items),
        }
        # 消歧专项指标只在含 disambig_* 字段的分组里出现（避免其它分组被除零污染）
        dis = [r for r in items if "disambig_all_listed" in r]
        if dis:
            out["disambig_all_listed"] = sum(1 for r in dis if r["disambig_all_listed"]) / len(dis)
            out["disambig_listed_ratio"] = sum(r.get("disambig_listed_ratio", 0) for r in dis) / len(dis)
            out["disambig_distinct_cited"] = statistics.mean(
                [r.get("disambig_distinct_cited", 0) for r in dis])
        return out

    out = {"all": agg(rows)}
    for t in ("definition", "compare", "stat", "proper", "multihop", "disambig"):
        subset = [r for r in rows if r.get("type") == t]
        if subset:
            out[t] = agg(subset)
    # 必过用例单列（规范模块 6 第 5 点）：这类题命中与否直接说明旧故障是否复发
    must = [r for r in rows if r.get("must_pass")]
    if must:
        out["must_pass"] = agg(must)
    return out


def compare_baseline(metrics: dict, baseline_path: Path) -> list:
    """与基线指标对比：任何指标下降超过 5% 时给出标红提示（规范「退化 >5% 标红」）。

    名称由来：baseline = 基线（改造前或上一次评测的指标快照）。
    返回待写入报告的告警行列表；没有基线文件时返回空列表。
    """
    if not baseline_path or not Path(baseline_path).is_file():
        return []
    base = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    warns = []
    for group, cur in metrics.items():
        old = base.get(group) or {}
        for key in ("recall@24", "decision_hit", "citation_accuracy", "citation_self_consistent"):
            if key in old and old[key] > 0:
                delta = (cur.get(key, 0) - old[key]) / old[key]
                if delta <= -0.05:
                    warns.append(f"**退化 > 5%**：{group}.{key} 由 {old[key]:.2%} 降至 {cur.get(key, 0):.2%}")
    return warns


def render_report(rows: list, metrics: dict, warns: list, db_label: str, cases_path: Path) -> str:
    """生成 Markdown 评测报告（分总表、分题型表、逐题明细、退化告警）。

    名称由来：render = 渲染，report = 报告。
    分组名用中文展示（GROUP_LABEL 映射），保留指标原始键名（recall@24 等）便于基线对比。
    """
    group_label = {"all": "全部", "definition": "定义", "compare": "对比", "stat": "统计穷尽",
                   "proper": "专有名词", "multihop": "多跳", "disambig": "同名消歧",
                   "must_pass": "必过用例"}
    lines = [f"# Wiki 检索系统评测报告", "",
             f"- 评测库：{db_label}",
             f"- 用例集：{cases_path}（共 {len(rows)} 题）",
             f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    if warns:
        lines += ["## 退化告警", ""] + [f"- {w}" for w in warns] + [""]
    must = metrics.get("must_pass")
    if must:
        lines += ["## 必过用例", "",
                  f"- 必过用例命中率（决策后命中）：{must['decision_hit']:.1%}"
                  f"（{must['count']} 题，recall@24 {must['recall@24']:.1%}）", ""]
    # 消歧专项（规范模块 6 第 3 点）：同名实体是否全部列出且不合并
    dis = metrics.get("disambig") or {}
    if "disambig_all_listed" in dis:
        lines += ["## 同名实体消歧专项", "",
                  f"- 全部列出率：{dis['disambig_all_listed']:.1%}（{dis['count']} 题）",
                  f"- 平均实体列出比例：{dis['disambig_listed_ratio']:.1%}",
                  f"- 平均被引用的不同同名实体页数：{dis['disambig_distinct_cited']:.1f}"
                  "（=1 表示很可能把多个实体合并成一个结论，需人工复核）", ""]
    lines += ["## 分题型指标", "",
              "| 分组 | 题数 | recall@24 | 决策后命中率 | 引用正确率 | 引用自洽率 | 平均耗时(ms) | 中位耗时(ms) | 决策 token | 作答 token |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for group, m in metrics.items():
        lines.append(
            f"| {group_label.get(group, group)} | {m['count']} | {m['recall@24']:.1%}"
            f"（n={m.get('recall_measured', m['count'])}） | {m['decision_hit']:.1%} | "
            f"{m['citation_accuracy']:.1%} | {m['citation_self_consistent']:.1%} | "
            f"{m['elapsed_ms_mean']:.0f} | {m['elapsed_ms_median']:.0f} | "
            f"{m['decision_tokens']} | {m['answer_tokens']} |")
    lines += ["", "口径说明：recall@24 = 决策模型在本次检索各轮真正看到的候选（每轮上限 24）",
              "决策后命中率 = 实际读取到的正文证据页里是否包含金标准页面；",
              "引用正确率 = 引用条目落在金标准页内的比例（金标准只标关键页，未标中的记为未验证，不判错）；",
              "引用自洽率 = 引用页确实在本次读过的证据页里（防编造出处）；token 为本题合计值。", ""]
    lines += ["## 逐题明细", "",
              "| 编号 | 类型 | 问题 | gold 页数 | recall@24 | 决策后命中 | 证据覆盖率 | 引用数 | 引用正确率 | 耗时(ms) | 停止原因 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        q = r.get("query", "").replace("|", "／")
        lines.append(
            f"| {r.get('id')}{'（必过）' if r.get('must_pass') else ''} | {group_label.get(r.get('type'), r.get('type'))} | {q[:46]} | "
            f"{len(r.get('gold') or [])} | "
            f"{'是' if r.get('recall_hit') else ('—' if r.get('recall_hit') is None else '否')} | "
            f"{'是' if r.get('decision_hit') else '否'} | "
            f"{r.get('evidence_coverage', 0):.1%} | {r.get('citation_total', 0)} | "
            f"{r.get('citation_accuracy', 0):.1%} | {r.get('elapsed_ms', 0):.0f} | "
            f"{(r.get('stop_reason') or r.get('error') or '')[:30].replace('|', '／')} |")
    return "\n".join(lines) + "\n"


# ============== 命令行入口 ==============

def main():
    """命令行入口：支持三类动作（生成用例 / 只跑召回 / 跑完整流程）。

    参数说明：
      --db      索引库路径（必填，评测企业库时指向 knowledge_bases/<id>/index/kb_index.db）
      --qdrant  向量目录（企业库为 knowledge_bases/<id>/qdrant；不传则用 kb_config 默认值）
      --cases   用例 JSON 路径（--gen-cases 时作为输出路径）
      --gen-cases 只从库里自动生成复杂问题集，不跑评测
      --recall-only 只重算 recall@24：读 data/eval_runs 里已有完整流程缓存的候选快照，
                    不调用任何模型、零 token；缺缓存会明确报错（不再自己造候选）
      --limit   只跑前 N 题（烟测用）
      --out     报告输出路径（默认 data/评测报告.md）
      --metrics-out 指标 JSON 输出路径（默认 data/评测指标.json，供下次 --baseline 对比）
      --baseline    上次指标 JSON，用于退化 >5% 标红
      --no-cache    忽略 data/eval_runs 下的单题缓存，强制重跑
    """
    parser = argparse.ArgumentParser(description="Wiki 检索系统评测（模块 6）")
    parser.add_argument("--db", required=True)
    parser.add_argument("--qdrant", default=None)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--gen-cases", action="store_true")
    parser.add_argument("--recall-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "评测报告.md"))
    parser.add_argument("--metrics-out", default=str(PROJECT_ROOT / "data" / "评测指标.json"))
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    db_path = Path(args.db)
    cases_path = Path(args.cases)
    run_dir = PROJECT_ROOT / "data" / "eval_runs"

    if args.gen_cases:
        cases = generate_cases(db_path, cases_path)
        print(f"已生成 {len(cases)} 条用例：{cases_path}")
        for c in cases[:5]:
            print(f"  [{c['id']}/{c['type']}] {c['query'][:60]}  gold={c['gold'][:2]}")
        return

    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]

    engine = KBAnswer(db_path=db_path,
                      qdrant_path=Path(args.qdrant) if args.qdrant else None)
    agent = KBWikiAgent(engine)
    rows = []
    try:
        for case in cases:
            cache_file = run_dir / f"{case['id']}.json"
            run = None
            if not args.no_cache and cache_file.is_file():
                run = json.loads(cache_file.read_text(encoding="utf-8"))
            if run is None:
                if args.recall_only:
                    # --recall-only 不再自己造候选（那正是口径漂移的根源），改为只读已有
                    # 完整流程缓存里的候选快照：缺缓存就明确报错，不静默给出假数字。
                    raise SystemExit(
                        f"--recall-only 需要完整流程缓存，但 {cache_file} 不存在。\n"
                        f"先去掉 --recall-only 跑一次完整评测（结果会写入 data/eval_runs/），"
                        f"之后即可零 token 复算 recall。")
                run = eval_full(agent, case["query"])
                run_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(run, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
            recall = eval_recall(run, case.get("gold") or [])
            row = {**case, **recall, **judge(case, run), **judge_disambig(case, run),
                   "elapsed_ms": run.get("elapsed_ms", 0),
                   "decision_tokens": run.get("decision_tokens") or {},
                   "answer_tokens": run.get("answer_tokens") or {},
                   "stop_reason": run.get("stop_reason"),
                   "error": run.get("error")}
            rows.append(row)
            _recall_txt = ("—" if row["recall_hit"] is None
                           else ("是" if row["recall_hit"] else "否"))
            print(f"[{row['id']}/{row['type']}] recall@24={_recall_txt} "
                  f"决策后命中={'是' if row['decision_hit'] else '否'} "
                  f"耗时={row['elapsed_ms']:.0f}ms 引用={row['citation_total']}")
    finally:
        engine.close()

    metrics = summarize(rows)
    warns = compare_baseline(metrics, args.baseline)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(render_report(rows, metrics, warns,
                                            str(db_path), cases_path), encoding="utf-8")
    Path(args.metrics_out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"报告已写入 {args.out}；指标已写入 {args.metrics_out}")
    if warns:
        print("退化告警：")
        for w in warns:
            print("  " + w)


if __name__ == "__main__":
    main()
