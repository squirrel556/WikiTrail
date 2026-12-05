# -*- coding: utf-8 -*-
# ============== 模块名称：build（建库编排：一条命令跑完整条链）==============
# 模块名由来：build = 构建。把 T2→T6 六个步骤串成一次可重复执行的流程。
#
# 为什么必须有这一层（用户的原话：项目是拿给别人用的）：
#   别人 clone 下来，不可能记得住四条命令、六个参数、谁依赖谁。
#   有了 build，他只需要一句：
#       python -m kb_ingest.build --source "D:/我的笔记"
#   剩下的抽词、精筛、归并、渲染、建索引，全在这里串好。
#
# 三条硬要求（用户定的）：
#   1. **调用大模型之前先报预计费用并等确认**——精筛是全流程唯一花钱的步骤，
#      不能让人不知不觉花掉一笔钱。--yes 可以跳过确认（脚本/自动化用）。
#   2. **增量**：笔记内容没变就不重新调模型。用内容哈希判断，不用修改时间
#      （改时间不改内容、拷贝文件都会让时间变，但内容哈希不会）。
#   3. **只写 _wiki，不碰原文**。整个流程对 source 目录只读。
#
# 断点续跑的取舍：
#   精筛一批 20 个词、85 批要跑十几分钟。中途断了不想从头再来。
#   做法：每批结果追加进 data/refine_batches.jsonl，重跑时先加载已完成的批次，
#   跳过这些词。批的粒度用"词集合"判断，不依赖顺序——顺序变了也能对上。

"""建库编排：从笔记目录一路跑到 Wiki 页面 + 索引表。

用法：
    python -m kb_ingest.build --source "D:/我的笔记" --wiki-out "D:/我的笔记/_wiki"
    python -m kb_ingest.build --source ... --rebuild --yes     # 全量重建，不问
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from kb_ingest.aggregate import collect
from kb_ingest.blocks import write_knowledge_pages
from kb_ingest.domains import DOMAINS, effective_domain, label_of, list_domains
from kb_ingest.generate import generate_pages
from kb_ingest.index_table import DEFAULT_DB, build_index
from kb_ingest.refine import compensate_failed, merge_by_alias, refine_terms
from kb_ingest.synonym_scan import scan_synonyms
from kb_ingest.render import fill_group_sources, render
from kb_ingest.schema import RefinedGroup, WikiPage
from kb_parser import parse_markdown

# 中间产物的落地目录（项目内，不进笔记库）。
# 做成参数而不是写死全局：测试需要指到临时目录，否则会覆盖项目里的真实产物。
DEFAULT_WORK_DIR = Path("data")

# 单价的默认值，单位「元 / 百万 token」。
# 为什么写成常量而不是硬编码进算式：价格会变，用户也能换模型；
# 这里只是给"心里有个数"用的量级，不是账单。
PRICE_IN_PER_M = 1.0
PRICE_OUT_PER_M = 2.0

# 每个词的 token 消耗，用来估费用。输入相对稳定，输出波动很大：
#   全量 1,684 词实测是 224 / 74（保留率 18%，大部分词被丢掉，输出少）；
#   小批量试跑时保留率能到 90%，输出升到 600 以上（20 词实跑 16,176 token ≈ 809/词）。
# 取 200 是偏保守的中间值——宁可把话说重一点，也不能让人以为花 1 毛结果花了 1 块。
TOKENS_IN_PER_TERM = 224
TOKENS_OUT_PER_TERM = 200

# 正文生成（W4 --with-bodies，默认开）每页的 token 消耗：
#   输入 = 8 条片段（每条约 200 字）+ 提示词与相关词条，约 900；
#   输出 = MAX_OUTPUT_TOKENS=1200 的常见回落值，取 700。
# generate 是建库最贵的一段（每页一次 LLM 调用），同样宁可把话说重一点。
GEN_TOKENS_IN_PER_PAGE = 900
GEN_TOKENS_OUT_PER_PAGE = 700


@dataclass
class BuildStats:
    notes: int = 0
    reused: bool = False
    terms: int = 0
    groups: int = 0
    pages: int = 0
    links: int = 0
    isolated: int = 0
    index_pages: int = 0
    aliases: int = 0
    knowledge_pages: int = 0
    knowledge_blocks: int = 0
    bodies: int = 0
    bodies_reused: bool = False
    gen_tokens: int = 0
    gen_failures: int = 0
    elapsed_s: float = 0.0
    steps: list = field(default_factory=list)


def _fingerprint(notes: list[tuple[str, str]]) -> str:
    """算源笔记的内容指纹：按路径排序后，把"路径 + 内容"逐个喂进 SHA-256。

    为什么用内容哈希而不是修改时间：
      拷贝、解压、同步盘都会改 mtime 但内容没变；反过来，同一秒内改两次内容也可能漏判。
      内容哈希只看"字变没变"，这是增量该有的判据。
    """
    h = hashlib.sha256()
    for rel, text in sorted(notes):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(text.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def estimate_cost(n_terms: int) -> tuple[int, int, float]:
    """按词数估算精筛的 token 与费用，返回 (输入 token, 输出 token, 元)。

    为什么要估：精筛是全流程唯一花钱的步骤，1,684 个词要跑十几分钟、几元钱。
    不提前说明就开跑，等于替用户花钱不打招呼。
    """
    in_tok = n_terms * TOKENS_IN_PER_TERM
    out_tok = n_terms * TOKENS_OUT_PER_TERM
    cost = in_tok / 1_000_000 * PRICE_IN_PER_M + out_tok / 1_000_000 * PRICE_OUT_PER_M
    return in_tok, out_tok, cost


def _refine_progress_line(groups: int, stats) -> str:
    """精筛阶段的一行账（W21）。

    旧写法只报「85/85 批全成」，把「61 批失败、1007 个词消失」藏了起来——
    统计口径必须能看见损失，否则零静默失败就是空话。
    """
    if not stats.failed_batches:
        return (f"精筛完成：{groups} 组（{stats.ok_batches}/{stats.batches} 批成功，"
                f"0 批失败）")
    return (f"精筛完成：{groups} 组（{stats.ok_batches}/{stats.batches} 批成功，"
            f"{stats.failed_batches} 批失败含 {stats.failed_terms} 词→已落盘待补）")


def estimate_cost_generate(n_pages: int) -> tuple[int, int, float]:
    """按页数估算正文生成的 token 与费用，返回 (输入 token, 输出 token, 元)。

    为什么要单独估（W4）：generate 每页一次 LLM 调用，是全流程最贵的一段；
    而且它发生在「精筛已确认」之后（笔记没变、组复用时也要跑），必须有自己的
    费用确认门，不能蹭精筛那道——否则第二次带 --with-bodies 的构建会无声花钱。
    """
    in_tok = n_pages * GEN_TOKENS_IN_PER_PAGE
    out_tok = n_pages * GEN_TOKENS_OUT_PER_PAGE
    cost = in_tok / 1_000_000 * PRICE_IN_PER_M + out_tok / 1_000_000 * PRICE_OUT_PER_M
    return in_tok, out_tok, cost


def _load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_groups(path: Path) -> dict[str, RefinedGroup]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {g["canonical"]: RefinedGroup.model_validate(g) for g in data.get("groups", [])}


def _snapshot_page_keys(db_path) -> dict[str, list[str]]:
    """W16 修复 3 验收钩子：索引重建前的页名快照（canonical → aliases）。

    为什么需要：build_index 每次都 DROP 重建 pages，重建之后就再也看不到旧页名，
    没法回答「这一版到底把哪些页改名了/弄丢了」。所以在 DROP 之前留一份。
    库不存在或读不了时返回空字典（首次建库没有对照对象，不是错误）。
    """
    path = Path(db_path)
    if not path.exists():
        return {}
    conn = None
    try:
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT canonical, aliases FROM pages").fetchall()
    except sqlite3.Error:
        return {}
    finally:
        if conn is not None:
            conn.close()
    out: dict[str, list[str]] = {}
    for row in rows:
        try:
            aliases = json.loads(row["aliases"] or "[]")
        except (TypeError, json.JSONDecodeError):
            aliases = []
        out[str(row["canonical"])] = [str(a) for a in aliases] if isinstance(aliases, list) else []
    return out


def _canonical_drift(old_keys: dict[str, list[str]], groups: dict) -> list[dict]:
    """W16 修复 3 验收钩子：旧库页名 vs 新建 canonical 的变更表。

    status 三态：
      unchanged —— 页名没变（不进表，避免 223 行刷屏）；
      renamed   —— 旧名出现在新组的 aliases 里：页面改名但检索仍可命中，可接受；
      unknown   —— 旧名既不是新 canonical 也不在任何 aliases 里：纯消失，标红。
    """
    new_canon = {g.canonical for g in groups.values()}
    alias_owner = {a: g.canonical for g in groups.values() for a in g.aliases}
    rows: list[dict] = []
    for old in old_keys:
        if old in new_canon:
            continue
        new = alias_owner.get(old, "")
        rows.append({"old": old, "new": new, "status": "renamed" if new else "unknown"})
    return sorted(rows, key=lambda r: (r["status"], r["old"]))


def _read_notes(src: Path) -> list[tuple[str, str]]:
    """读源目录下全部 .md。排除 _wiki 与 .obsidian——产物不能当语料（自我污染）。"""
    notes = []
    for p in sorted(src.rglob("*.md")):
        rel = str(p.relative_to(src))
        if any(part in ("_wiki", ".obsidian") for part in Path(rel).parts[:-1]):
            continue
        notes.append((rel, p.read_text(encoding="utf-8", errors="ignore")))
    return notes


def _parse_notes(src: Path, notes: list[tuple[str, str]]) -> list:
    """把已读入的笔记解析成 ParsedDoc（切知识页要用正文行号与标题结构）。

    单篇解析失败只跳过这一篇：建库不该因为一个坏文件整条链崩掉。
    """
    docs = []
    for rel, _text in notes:
        try:
            docs.append(parse_markdown(src / rel, rel))
        except (OSError, ValueError):
            continue
    return docs


# ============== 领域登记（W22）==============
# 为什么落在 <wiki-out>/domain.json 而不是项目 data/ 或源目录别处：
#   1. 领域是**这个库**的属性，跟着产物走才不会被「换个项目就丢了」；
#   2. 源笔记目录是只读红线（渲染只写 _wiki），所以只能写进 _wiki 这个产物目录；
#   3. 精筛、补偿轮、--rebuild 必须读到同一份 (categories, note)——红线 3。
DOMAIN_FILE = "domain.json"


def _load_domain_file(wiki_out: Path) -> tuple[list[str] | None, str]:
    """读 <wiki-out>/domain.json；不存在/坏了都返回 (None, "")，不阻断建库。"""
    path = Path(wiki_out) / DOMAIN_FILE
    if not path.exists():
        return None, ""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, ""
    if not isinstance(payload, dict):
        return None, ""
    cats = [str(c).strip() for c in payload.get("categories") or [] if str(c).strip()]
    note = str(payload.get("note") or "").strip()
    return (cats or None), note


def _save_domain_file(wiki_out: Path, categories: list[str], note: str) -> Path:
    """把领域登记落盘（唯一的写入口：CLI 给了才写）。"""
    path = Path(wiki_out) / DOMAIN_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "categories": list(categories),
        "note": note,
        "set_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def resolve_domain(
    wiki_out: Path,
    *,
    categories: list[str] | None = None,
    note: str = "",
    progress=print,
) -> str | None:
    """决定本次建库用哪份领域文本（三分支，见 W22 任务书 §1.4）。

    1. 命令行给了 → 用它，并落盘 domain.json；
    2. 没给但 domain.json 存在 → 复用，并打印「沿用已登记领域」；
    3. 都没有 → 按现状跑（无领域），打印一行建议。

    返回：喂给精筛的领域文本，None 表示没登记（提示词与旧版逐字节一致）。
    抛 ValueError：类目 id 不认识（来自 domains.effective_domain，列出合法 id）。
    """
    if categories or (note or "").strip():
        cats = list(categories) if categories else ["custom"]
        text = effective_domain(cats, note)
        _save_domain_file(wiki_out, cats, note)
        labels = "、".join(label_of(c) for c in cats)
        suffix = f"（补充：{note.strip()}）" if (note or "").strip() else ""
        progress(f"[领域] 已登记：{labels}{suffix}")
        return text

    file_cats, file_note = _load_domain_file(wiki_out)
    if file_cats or file_note:
        text = effective_domain(file_cats or ["custom"], file_note)
        labels = "、".join(label_of(c) for c in (file_cats or ["custom"]))
        progress(f"[领域] 沿用已登记领域：{labels}（{file_note or '无补充'}）")
        return text

    progress("[领域] 未登记领域，按现状跑（噪音判定拿不到先验）；"
             "建议用 --category 登记知识库领域，噪音判定会更准")
    return None


def _prompt_categories(prompt=input, echo=print) -> list[str] | None:
    """TTY 下的交互式类目选择：打印带序号表，让用户输「1,4,5」。回车跳过 = custom。

    只在 stdin 是 TTY 且没给 --category 且没带 --yes 时调用——
    脚本/自动化场景不能卡在 input() 上。
    """
    echo("请选择知识库领域（可多选，输入序号如 1,4,5；直接回车 = 其他/自定义）：")
    for idx, (cid, label) in enumerate(list_domains(), 1):
        echo(f"  {idx}. {label}（{cid}）")
    try:
        raw = prompt("      序号：").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    ids: list[str] = []
    for part in raw.replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if part.isdigit():
            idx = int(part)
            if 1 <= idx <= len(DOMAINS):
                cid = list(DOMAINS)[idx - 1]
                if cid not in ids:
                    ids.append(cid)
        elif part in DOMAINS and part not in ids:
            ids.append(part)
    return ids or None


def build(
    source: Path,
    wiki_out: Path,
    *,
    rebuild: bool = False,
    limit: int = 0,
    yes: bool = False,
    with_bodies: bool = True,
    db_path: Path = DEFAULT_DB,
    work_dir: Path = DEFAULT_WORK_DIR,
    categories: list[str] | None = None,
    domain_note: str = "",
    synonym_scan: bool = False,
    progress=print,
) -> BuildStats:
    """跑完整条建库链，返回统计。

    参数 source：笔记目录（只读）；
    参数 wiki_out：产物目录（通常是 <source>/_wiki）；
    参数 rebuild：忽略缓存，从抽词开始重跑；
    参数 limit：只处理前 N 个词（调试/试跑用）；
    参数 yes：跳过费用确认（自动化用）；
    参数 with_bodies：跑正文生成阶段（默认开）。关掉时页面只有一句话定义，
        产物与 T5b 接入前完全一致——留给「不想花这笔钱」的场景；
    参数 db_path：索引库位置（库外）；
    参数 work_dir：中间产物目录（默认项目内 data/）；
    参数 categories：知识库领域类目 id（W22，可多选）；None 表示没在命令行给，
        此时复用 <wiki_out>/domain.json，再没有就按无领域跑；
    参数 domain_note：领域补充描述（与 categories 一起登记并落盘）；
    参数 synonym_scan：精筛后、归并前跑同义词预扫（W24，缺省关）。
    """
    stats = BuildStats()
    t0 = time.time()
    state_path = work_dir / "build_state.json"
    groups_file = work_dir / "refined_groups.json"
    total = 6 if with_bodies else 5  # 阶段总数：默认 6（正文生成占一阶段），--no-bodies 时 5

    # W22：领域必须在精筛之前定下来（精筛、补偿轮、重建共用同一份）
    domain = resolve_domain(wiki_out, categories=categories, note=domain_note, progress=progress)

    notes = _read_notes(source)
    stats.notes = len(notes)
    if not notes:
        raise SystemExit(f"目录里没有 .md 文件：{source}")
    progress(f"[1/{total}] 读入 {len(notes)} 篇笔记")

    fp = _fingerprint(notes)
    state = _load_state(state_path)

    # ---------- 增量判断 ----------
    can_reuse = (
        not rebuild
        and state.get("fingerprint") == fp
        and state.get("limit", 0) == limit
        and groups_file.exists()
    )
    if can_reuse:
        groups = _load_groups(groups_file)
        stats.reused = True
        stats.groups = len(groups)
        progress(f"[2/{total}] 笔记内容未变（指纹 {fp[:8]}），复用已有 {len(groups)} 组，跳过精筛")
    else:
        # ---------- 抽词 ----------
        terms = collect(notes)
        if limit:
            terms = dict(list(terms.items())[:limit])
        stats.terms = len(terms)
        progress(f"[2/{total}] 抽出 {len(terms)} 个候选词")

        in_tok, out_tok, cost = estimate_cost(len(terms))
        progress(f"      预计消耗约 {in_tok + out_tok:,} token（输入 {in_tok:,} / 输出 {out_tok:,}），"
                 f"约 {cost:.2f} 元")
        if not yes:
            answer = input("      继续调用大模型？[y/N] ").strip().lower()
            if answer not in ("y", "yes"):
                progress("已取消，没有花钱。")
                raise SystemExit(1)

        # ---------- 精筛 ----------
        t = time.time()
        kept, refine_stats = refine_terms(terms, progress=False, domain=domain)
        progress(f"[3/{total}] {_refine_progress_line(len(kept), refine_stats)}，"
                 f"{time.time() - t:.0f}s，token {refine_stats.input_tokens + refine_stats.output_tokens:,}")

        # ---------- W21：失败批补偿（默认自动跑；批改小到 10 词重判一轮）----------
        if refine_stats.failed_batches:
            bad_terms = [t for record in refine_stats.failures for t in (record.get("terms") or [])]
            in_tok, out_tok, cost = estimate_cost(len(bad_terms))
            progress(f"      ⚠ {refine_stats.failed_batches} 批失败，{len(bad_terms)} 个词没有判定"
                     f"（清单 data/refine_failed.jsonl）")
            progress(f"      失败批补偿：{len(bad_terms)} 词按 10 词/批重判，"
                     f"预计 {in_tok + out_tok:,} token（输入 {in_tok:,} / 输出 {out_tok:,}），约 {cost:.2f} 元")
            ok_go = yes
            if not yes:
                answer = input("      继续跑失败批补偿？[Y/n] ").strip().lower()
                ok_go = answer in ("", "y", "yes")
            if ok_go:
                t2 = time.time()
                kept, comp_stats, still = compensate_failed(
                    terms, bad_terms, kept=kept, cfg=None, progress=False, domain=domain)
                progress(f"      补偿轮：重判 {comp_stats.batches} 批 → 补回 "
                         f"{len(kept) - refine_stats.kept} 组，仍失败 {len(still)} 词"
                         f"（{time.time() - t2:.0f}s，token "
                         f"{comp_stats.input_tokens + comp_stats.output_tokens:,}）")
                if still:
                    progress(f"      ⚠ 仍判定失败 {len(still)} 词：{'、'.join(still[:10])}"
                             f"{' …' if len(still) > 10 else ''}"
                             f"（清单 data/refine_failed_still.jsonl）")
            else:
                progress("      已跳过补偿：失败批的词本轮建库缺失（不算静默，账已在上行）")

        # ---------- W24：同义词预扫（缺省关；--synonym-scan 才跑） ----------
        # 放在归并前：same=true 的对互写 aliases，由 merge_by_alias 自然执行合并。
        # 只扫本轮精筛产物（can_reuse 复用路径不重扫——组没变，报告还在）。
        if synonym_scan:
            scan_summary = scan_synonyms(kept, progress=progress)
            # W24 落盘补丁：预扫互写的 aliases 只在内存里，归并的写盘点写的是
            # merge 之后的 groups——kept 中间态不落盘的话，后续 can_reuse 复用
            # 路径（不重扫）拿到的 refined_groups.json 永远是预扫前的旧别名，
            # 报告 applied>0 而盘上无痕迹（验收脚本单独跑 scan 时踩过这个坑）。
            # 这里写回的是预扫后、归并前的中间态：merges 用 pre_scan 标记与归并
            # 账本区分；.tmp+replace 原子写盘与归并段同一防御（并发读者防半份）。
            groups_file.parent.mkdir(parents=True, exist_ok=True)
            _tmp_pre = groups_file.with_name(groups_file.name + ".tmp")
            _tmp_pre.write_text(json.dumps(
                {"count": len(kept), "merges": [{"pre_scan": True, "applied": scan_summary["applied"]}],
                 "groups": [g.model_dump() for g in kept.values()]},
                ensure_ascii=False, indent=2), encoding="utf-8")
            _tmp_pre.replace(groups_file)

        # ---------- 归并 ----------
        groups, merges = merge_by_alias(kept)
        stats.groups = len(groups)
        progress(f"[4/{total}] 归并同义写法：{len(kept)} → {len(groups)} 组（合并 {len(merges)} 组）")

        groups_file.parent.mkdir(parents=True, exist_ok=True)
        # W23：原子写盘——先写 .tmp 再 replace，避免并发读者（全仓 pytest 里的
        # 真实数据测试、后台重建与评测同时跑）读到半份 JSON 造成偶发失败。
        _tmp_groups = groups_file.with_name(groups_file.name + ".tmp")
        _tmp_groups.write_text(json.dumps(
            {"count": len(groups), "merges": merges, "groups": [g.model_dump() for g in groups.values()]},
            ensure_ascii=False, indent=2), encoding="utf-8")
        _tmp_groups.replace(groups_file)
        _save_state(state_path, {"fingerprint": fp, "limit": limit, "groups": len(groups),
                                 "updated": time.strftime("%Y-%m-%d %H:%M:%S")})

    # ---------- 正文生成（W4：T5b 孤儿模块接入，默认开） ----------
    # 页面从「一句话定义 + 相关词列表」升级为「综述 + 要点 + 带说明的链接」。
    # 为什么独立缓存：精筛的结果可以复用（笔记没变），但正文是首次接入，
    # 存量库上第一次跑 --with-bodies 时组是复用的——缓存必须按同一指纹走，
    # 否则每次构建都要把 223 页重新生成一遍。
    contents: dict[str, WikiPage] | None = None
    if with_bodies:
        contents_file = work_dir / "page_contents.json"
        cached = None
        if contents_file.exists() and not rebuild:
            try:
                payload = json.loads(contents_file.read_text(encoding="utf-8"))
                if payload.get("fingerprint") == fp:
                    cached = payload
            except (OSError, json.JSONDecodeError):
                cached = None  # 缓存坏了就重新生成，不当失败
        if cached is not None:
            items = {c["canonical"]: WikiPage.model_validate(c) for c in cached.get("items", [])}
            contents = items
            stats.bodies = len(items)
            stats.bodies_reused = True
            progress(f"[5/{total}] 正文缓存命中（指纹 {fp[:8]}），复用 {len(items)} 页")
        else:
            targets = min(len(groups), limit) if limit else len(groups)
            in_tok, out_tok, cost = estimate_cost_generate(targets)
            progress(f"[5/{total}] 生成正文：{targets} 页，预计消耗约 {in_tok + out_tok:,} token"
                     f"（输入 {in_tok:,} / 输出 {out_tok:,}），约 {cost:.2f} 元")
            if not yes:
                answer = input("      继续调用大模型？[y/N] ").strip().lower()
                if answer not in ("y", "yes"):
                    progress("已取消，没有花钱。")
                    raise SystemExit(1)

            t = time.time()
            contents, gen_stats = generate_pages(groups, notes, limit=limit, progress=False)
            stats.bodies = len(contents)
            stats.gen_tokens = gen_stats.input_tokens + gen_stats.output_tokens
            stats.gen_failures = len(gen_stats.failures)
            progress(f"      正文 {len(contents)} 页（有综述 {gen_stats.with_summary} 页，"
                     f"token {stats.gen_tokens:,}，{time.time() - t:.0f}s）")
            if gen_stats.skipped_no_evidence:
                progress(f"      ⚠ {gen_stats.skipped_no_evidence} 个词在全库找不到原文片段，"
                         f"这些页只有一句话定义")
            if gen_stats.failures:
                shown = "、".join(f["term"] for f in gen_stats.failures[:5])
                progress(f"      ⚠ {len(gen_stats.failures)} 页生成失败（{shown}），"
                         f"这些页退回一句话定义")
                if not contents:
                    # 全部失败说明链路坏了（断网/欠费/模型故障），静默产出一库
                    # 没正文的页面等于把故障藏起来——红线：不静默失败。
                    raise SystemExit("正文生成全部失败，已中止（检查决策/生成模型可用性）")
            contents_file.parent.mkdir(parents=True, exist_ok=True)
            contents_file.write_text(json.dumps(
                {"fingerprint": fp, "count": len(contents),
                 "items": [c.model_dump() for c in contents.values()]},
                ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 渲染 ----------
    t = time.time()
    rs = render(groups, notes, wiki_out, contents=contents)
    stats.pages = rs.pages
    stats.links = rs.cooccur_links
    stats.isolated = rs.isolated
    progress(f"[{total}/{total}] 渲染 {rs.pages} 页，双链 {rs.cooccur_links} 条，"
             f"孤立 {rs.isolated} 页（{time.time() - t:.1f}s）")

    # ---------- 知识页（长文切块，2026-11-25 新增） ----------
    # 放在渲染之后：枢纽页的双链依赖 entities 列表，而知识页只是原文副本，
    # 两者互不依赖，谁先谁后都不影响正确性；放这里是为了日志顺序与文档一致。
    t = time.time()
    # W18：知识页正文提到哪些枢纽页，就在页末补「## 关联」双链（正文不动，逐字副本红线）。
    # 候选表口径与 render.py 的正文 linkify 完全一致：正名 + 别名，长词优先。
    link_candidates: dict[str, str] = {}
    for canonical, g in groups.items():
        for word in [canonical, *g.aliases]:
            if word and word not in link_candidates:
                link_candidates[word] = canonical
    link_candidates = dict(sorted(link_candidates.items(), key=lambda kv: -len(kv[0])))
    kp = write_knowledge_pages(_parse_notes(source, notes), wiki_out,
                               link_candidates=link_candidates)
    stats.knowledge_pages = kp["pages"]
    stats.knowledge_blocks = kp["blocks"]
    progress(f"      知识页：{kp['docs']} 篇笔记 → {kp['pages']} 页"
             f"（整篇 {kp['whole']} / 分块 {kp['blocks']}"
             + (f"，清理旧页 {kp['removed']}" if kp.get("removed") else "")
             + f"，{time.time() - t:.1f}s）")

    # ---------- 索引 ----------
    # W6：来源笔记回填进 RefinedGroup.sources（聚合数据，refine 本身不产出）
    fill_group_sources(groups, notes)
    # W5：综述入库（pages.summary），navigator 读页摘要从 definition 升级为 definition+正文首段
    bodies = {c: p.summary for c, p in (contents or {}).items() if getattr(p, "summary", "")}
    # W16 修复 3：DROP 重建前留一份旧页名快照，重建后输出 canonical 变更表
    old_keys = _snapshot_page_keys(db_path)
    idx = build_index(groups, db_path, wiki_root=wiki_out, bodies=bodies)
    stats.index_pages = idx["pages"]
    stats.aliases = idx["aliases"]
    progress(f"      索引：{idx['pages']} 页 / {idx['aliases']} 条别名 / {idx['blocks']} 个知识页块 → {db_path}")
    if idx["missing_pages"]:
        progress(f"      ⚠ {idx['missing_pages']} 个页面文件不存在（索引与产物脱节）")
    drift = _canonical_drift(old_keys, groups)
    if drift:
        renamed = [d for d in drift if d["status"] == "renamed"]
        lost = [d for d in drift if d["status"] == "unknown"]
        progress(f"      ⚠ canonical 变更 {len(drift)} 条（改名 {len(renamed)} / 纯消失 {len(lost)}）")
        for row in drift[:10]:
            progress(f"        {row['status']}: {row['old']} → {row['new'] or '（无）'}")
        drift_file = Path(work_dir) / "canonical_drift.json"
        drift_file.parent.mkdir(parents=True, exist_ok=True)
        drift_file.write_text(json.dumps(drift, ensure_ascii=False, indent=2), encoding="utf-8")
        progress(f"        变更表 → {drift_file}")

    stats.elapsed_s = time.time() - t0
    progress(f"完成，耗时 {stats.elapsed_s:.1f}s")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="一条命令建库：抽词 → 精筛 → 归并 → 正文 → 渲染 → 索引")
    parser.add_argument("--source", required=True, help="笔记目录（只读）")
    parser.add_argument("--wiki-out", help="产物目录，默认 <source>/_wiki")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="索引库路径（默认在笔记库外）")
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR),
                        help="中间产物目录（默认 data/；试跑时指到临时目录，避免覆盖正式产物）")
    parser.add_argument("--rebuild", action="store_true", help="忽略缓存，从抽词重跑")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个词（试跑用）")
    parser.add_argument("--yes", action="store_true", help="跳过费用确认")
    # 正文生成默认开（W4）。--with-bodies 显式声明、--no-bodies 关闭，
    # 两个共用同一个 dest；关掉后页面只有一句话定义，产物与接入前一致。
    parser.add_argument("--with-bodies", dest="with_bodies", action="store_true", default=True,
                        help="生成枢纽页正文（默认开；每页一次 LLM 调用，有独立费用门）")
    parser.add_argument("--no-bodies", dest="with_bodies", action="store_false",
                        help="跳过正文生成，页面只有一句话定义（省 token）")
    # W22：领域登记。不给就沿用 <wiki-out>/domain.json，再没有就按无领域跑。
    parser.add_argument("--category", default=None,
                        help="知识库领域类目，逗号分隔（如 tech,ops；建议 ≤3）。"
                             "可选：" + "、".join(DOMAINS))
    parser.add_argument("--domain-note", default="",
                        help="领域补充描述（如「LLM/Agent 应用开发笔记，偏工程实践」）")
    # W24：跨批次同义词预扫（默认关，不破坏现有行为）。
    parser.add_argument("--synonym-scan", dest="synonym_scan", action="store_true", default=False,
                        help="精筛后归并前，向量预扫候选对送模型判同义（默认关）")
    args = parser.parse_args(argv)

    src = Path(args.source)
    if not src.is_dir():
        print(f"目录不存在：{src}")
        return 2

    out = Path(args.wiki_out) if args.wiki_out else src / "_wiki"

    # 类目解析：命令行优先；没给且是 TTY（且没 --yes）就交互问一次——
    # 交互结果同样是"命令行给的值"，会落盘（下次自动沿用）。
    categories: list[str] | None = None
    if args.category:
        categories = [c.strip() for c in args.category.replace("，", ",").split(",") if c.strip()]
    elif not args.domain_note and not args.yes and sys.stdin.isatty():
        categories = _prompt_categories()

    build(src, out, rebuild=args.rebuild, limit=args.limit, yes=args.yes,
          with_bodies=args.with_bodies, db_path=Path(args.db), work_dir=Path(args.work_dir),
          categories=categories, domain_note=args.domain_note,
          synonym_scan=args.synonym_scan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
