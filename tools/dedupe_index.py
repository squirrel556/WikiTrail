# -*- coding: utf-8 -*-
# ============== 工具：W23 存量修复（重复页归并 + 别名污染清理）==============
# 为什么需要这个脚本：
#   W21 的补偿合并自己拼组、自己写 refined_groups.json，绕过了 merge_by_alias，
#   于是 merges 账本里记着 [LangChain, langchain]、groups 里两条却都还在，
#   索引里长出 21 组字面重复页（python/Python、deepseek/DeepSeek …）。
#   W23 第二步的闸门已经让「再建一次库」会被直接拒绝，这个脚本负责把存量修好。
#
# 三步的顺序（有讲究，别随手调换）：
#   1. 先清别名污染，再归并。别名里出现「另一张独立页的正名」时，若先归并，
#      merge_by_alias 会把那条别名当成同义词边，把独立页整个吞掉
#      （实测 LangChain4j 会并进 Langchain）；先清污染，独立页才留得住。
#   2. 归并本身只调 merge_by_alias，算法一行不改。
#   3. 写回文件时 sources 一律置空——merge_by_alias 合并时只带 aliases/links，
#      会丢掉来源（实测 25 个合并组里 11 组丢来源）。来源由建库时
#      fill_group_sources(groups, notes) 按 canonical+aliases 重扫原文重算，
#      文件里的 sources 不是真相。
#
# 用法：
#   python -m tools.dedupe_index --groups data/refined_groups.json \
#       --out data/w23_dedupe_report.json
#   （--source / --prune-files 属 3.3/3.4，本阶段未启用）

"""W23 存量修复：把绕过归并的重复页修回「一页一行」。

阶段一（当前）：3.1 归并重跑 + 3.2 别名污染清理 + 3.5 共享别名报告。
阶段二（待确认）：3.3 索引重建（需 --source，先 fill_group_sources）、
3.4 页面文件清理（默认 dry-run，--prune-files 才删）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from kb_ingest.index_table import DEFAULT_DB
from kb_ingest.refine import _main_score, _norm, merge_by_alias
from kb_ingest.schema import RefinedGroup

BACKUP_NAME = "refined_groups.pre_w23.json"
SOURCES_NOTE = "sources 由建库时 fill_group_sources 重算，文件里的值不可信"
SHARED_ACTION = "manual"


def load_groups(path: Path) -> tuple[dict[str, RefinedGroup], list[dict]]:
    """读 refined_groups.json，返回 (canonical -> 组, 原 merges 账本)。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    groups = {g["canonical"]: RefinedGroup.model_validate(g) for g in data.get("groups", [])}
    return groups, list(data.get("merges") or [])


def backup_groups(path: Path, *, force: bool = False) -> Path:
    """备份到同目录 refined_groups.pre_w23.json；已存在就报错，绝不覆盖。

    force=True 时沿用已有备份（用于分阶段执行：备份拍的是整个 W23 操作的
    回溯点，阶段一已经拍过，阶段二不必再拍，也不能覆盖它）。
    """
    backup = path.parent / BACKUP_NAME
    if backup.exists():
        if force:
            return backup
        raise FileExistsError(f"备份已存在，拒绝覆盖：{backup}")
    shutil.copy2(path, backup)
    return backup


def polluted_aliases(groups: dict[str, RefinedGroup]) -> list[dict]:
    """列出「别名 = 另一张独立页的正名」的条目（3.2 的判定，先算再看）。"""
    canonical_norms = {_norm(k) for k in groups}
    out: list[dict] = []
    for key, g in groups.items():
        for alias in g.aliases:
            alias_norm = _norm(alias)
            if alias_norm in canonical_norms and alias_norm != _norm(key):
                out.append({"page": key, "removed": alias, "reason": "该词是另一独立页的正名",
                            "phase": "pre-merge"})
    return out


def clean_alias_pollution(groups: dict[str, RefinedGroup], *, phase: str) -> list[dict]:
    """3.2 通用规则：aliases 里凡是等于另一张页正名的，一律移除。

    返回逐条记录（不静默）。原地修改 groups（RefinedGroup 可变）。
    """
    canonical_norms = {_norm(k) for k in groups}
    removals: list[dict] = []
    for key, g in groups.items():
        removed = [a for a in g.aliases
                   if _norm(a) in canonical_norms and _norm(a) != _norm(key)]
        if not removed:
            continue
        g.aliases = [a for a in g.aliases if a not in removed]
        removals.extend({"page": key, "removed": a, "reason": "该词是另一独立页的正名",
                         "phase": phase} for a in removed)
    return removals


def merge_details(records: list[dict], groups: dict[str, RefinedGroup]) -> list[dict]:
    """把 merge_by_alias 的记录翻成可复核的表：谁并进了谁、每个候选词得了多少分。"""
    out: list[dict] = []
    for rec in records:
        members = [rec["main"], *rec["merged"]]
        out.append({
            "from": members,
            "into": rec["main"],
            "scores": {term: round(_main_score(term, groups), 4) for term in members},
        })
    return out


def shared_aliases(groups: dict[str, RefinedGroup]) -> dict[str, dict]:
    """3.5 只出报告：同一个别名仍指向两张以上不同的页（人工判定，不自动处理）。

    为什么要算上「正名的持有者」：一个字面写法常常既挂在 A 页的 aliases 里，
    又是 B 页自己的正名——只看别名表只会看到 A 一个持有者，
    报告会漏掉真正共享的那一半。所以别名命中的正名页也一并计入。
    """
    index: dict[str, set[str]] = {}
    canonical_owner = {_norm(k): k for k in groups}
    for key, g in groups.items():
        key_norm = _norm(key)
        for alias in g.aliases:
            alias_norm = _norm(alias)
            if alias_norm == key_norm:
                continue
            index.setdefault(alias_norm, set()).add(key)
            if alias_norm in canonical_owner:
                index[alias_norm].add(canonical_owner[alias_norm])
    return {alias: {"pages": sorted(pages), "action": SHARED_ACTION}
            for alias, pages in sorted(index.items()) if len(pages) > 1}


def write_groups(path: Path, merged: dict[str, RefinedGroup], merges: list[dict]) -> dict:
    """写回 groups 文件：sources 置空 + 标注来源不可信 + merges 追加本次记录。"""
    payload = {
        "count": len(merged),
        "merges": merges,
        "_note": SOURCES_NOTE,
        "groups": [{**g.model_dump(), "sources": []} for g in merged.values()],
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return payload


def repair(groups_path: Path, out_path: Path, *, manual_path: Path | None = None,
           force: bool = False) -> dict:
    """3.1 + 3.2 + 3.5 + 人工合并：修 groups 文件并出报告（不碰索引、不碰页面文件）。

    manual_path 为空时行为与阶段一完全一致（不读配置、不合并任何东西）——
    开源用户 clone 下来跑的就是干净通用流程。
    """
    groups, old_merges = load_groups(groups_path)
    pages_before = len(groups)

    backup = backup_groups(groups_path, force=force)

    # 3.2 先做（pre-merge）：否则被污染的别名会把独立页当成同义词吞掉
    shared_before = shared_aliases(groups)
    removals = clean_alias_pollution(groups, phase="pre-merge")

    # 3.1 归并重跑（算法不改）
    merged, records = merge_by_alias(groups)
    details = merge_details(records, groups)

    # 3.2 再做一次（post-merge）：归并后若还有污染（理论上没有），一并清掉
    removals += clean_alias_pollution(merged, phase="post-merge")

    # 第二层：人工语义合并（配置驱动）。放在字面归并之后、写回之前——
    # 配置里写的词是「归并之后仍然并存的几张页」，先做会指错对象。
    manual = {"groups": [], "alias_owners": [], "ledger": [], "link_losses": []}
    if manual_path is not None:
        merges_cfg, owners_cfg = load_manual_merges(manual_path)
        manual = apply_manual_merges(merged, merges_cfg, owners_cfg)
        for item in manual["alias_owners"]:
            removals.extend({"page": page, "removed": item["alias"],
                             "reason": f"manual: {item['reason']}（唯一归属 {item['owner']}）",
                             "phase": "manual-owner"} for page in item["removed_from"])

    payload = write_groups(groups_path, merged, [*old_merges, *records, *manual["ledger"]])

    report = {
        "groups_file": str(groups_path),
        "backup": str(backup),
        "pages_before": pages_before,
        "pages_after": len(merged),
        "merged_groups": len(records),
        "merge_records_added": len(records) + len(manual["ledger"]),
        "merge_details": details,
        "manual_merges_file": str(manual_path) if manual_path else None,
        "manual_merges": manual,
        "alias_removals": removals,
        "shared_aliases": shared_aliases(merged),
        "shared_aliases_before_cleanup": shared_before,
        "shared_aliases_action": SHARED_ACTION,
        "ordering_note": ("3.2 的别名清理在 3.1 归并之前先做一遍：别名等于另一张独立页的正名时，"
                          "先归并会把那张页当同义词吞掉（实测 LangChain4j）。"
                          "shared_aliases_before_cleanup 是清理前的快照，供人工复核。"),
        "sources": ("写回的 groups 已把 sources 置空；真正重建索引前必须 "
                    "fill_group_sources(groups, notes) 重算来源"),
        "index_rebuilt": False,
        "stale_files": [],
        "pruned_files": [],
        "groups_written": payload["count"],
        "merges_total": len(payload["merges"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


# ============== 人工语义合并（第二层：配置驱动，代码零本库词汇）==============
# 为什么走配置文件而不是写进代码：项目要开源，代码里出现「某库特有的两个词是同一个东西」
# 只是给别人的仓库留死代码；data/ 不进版本库，别人的合并决定也不该覆盖我们的。
# 三层职责见 docs/W23-REVIEW-CANDIDATES.md §1：
#   一 字面重复（_norm 相等）  自动合并 —— merge_by_alias + build_index 闸门
#   二 人工语义合并（本段）     配置驱动 —— --manual-merges <json>
#   三 向量复核清单            只出清单 —— tools/review_candidates.py

MANUAL_LEDGER_PREFIX = "manual: "


def load_manual_merges(path: Path) -> tuple[list[dict], list[dict]]:
    """读人工合并配置：返回 (merges, alias_owners)，缺字段当空表。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("merges") or []), list(data.get("alias_owners") or [])


def _norm_index(groups: dict[str, RefinedGroup]) -> dict[str, str]:
    """_norm -> 实际 canonical（配置文件里的写法大小写可能和库里不一致）。"""
    return {_norm(name): name for name in groups}


def _manual_missing(groups: dict[str, RefinedGroup], merges: list[dict], owners: list[dict]) -> dict:
    """把配置里所有引用了不存在页的词按用途归组，供报错用（不静默跳过）。

    例外（不算缺失）：主词不在现有页里、但配置显式声明 create_if_missing: true
    且被并词至少有一个存在——这时按配置里的名字新建一页再把被并词并进去
    （配置写「取最完整的规范名为主词」就是这种用法）。
    没声明 create_if_missing（或为 false）而主词缺失 → 报错：新建页是重写库结构
    的大动作，必须显式授权，不能靠隐式行为（W23 第六步）。
    被并词一个都不存在时才算真缺失：那说明配置写错了词，没有依据可依。
    """
    by_norm = _norm_index(groups)
    missing_mains: list[str] = []
    missing_into: list[str] = []
    for item in merges:
        into = list(item.get("into") or [])
        absent = [w for w in into if _norm(w) not in by_norm]
        if _norm(item["main"]) in by_norm:
            # 幂等（W23 收尾轮）：主词在、被并词全部不在 = 这组合并已经做过。
            # 重跑 repair 不该因为配置里的历史决定报错——跳过并在报告里标明已应用。
            if not absent or len(absent) == len(into):
                continue
            missing_into.extend(w for w in absent if w not in missing_into)
            continue
        missing_into.extend(w for w in absent if w not in missing_into)
        explicit_create = item.get("create_if_missing") is True
        if not explicit_create or not into or len(absent) == len(into):
            missing_mains.append(item["main"])
    missing_owners = [o["owner"] for o in owners if _norm(o["owner"]) not in by_norm]
    return {"主词（且无可依据的被并词）": missing_mains, "被并词": missing_into, "别名属主": missing_owners}


def _dedupe_keep_order(words: list[str], exclude_norms: set[str]) -> list[str]:
    """按 _norm 去重保序，并丢掉命中 exclude_norms 的词（用于并别名/链接）。"""
    seen: set[str] = set()
    out: list[str] = []
    for word in words:
        key = _norm(word)
        if not key or key in seen or key in exclude_norms:
            continue
        seen.add(key)
        out.append(word)
    return out


def apply_manual_merges(
    groups: dict[str, RefinedGroup],
    merges: list[dict],
    owners: list[dict],
) -> dict:
    """执行第二层合并：merges 并页、alias_owners 指定别名唯一归属。

    原地修改 groups；返回报告（每组链接数前后对比、任何链接减少都列出）。
    配置引用到不存在的页一律抛 ValueError 并列出缺失词——静默跳过会让
    「我明明配了」和「其实没生效」无法区分。
    """
    missing = _manual_missing(groups, merges, owners)
    if any(missing.values()):
        detail = "；".join(f"{kind}：{'、'.join(words)}" for kind, words in missing.items() if words)
        raise ValueError(f"manual_merges 配置引用了不存在的页（{detail}）")

    by_norm = _norm_index(groups)
    groups_report: list[dict] = []
    ledger: list[dict] = []

    for item in merges:
        main_norm = _norm(item["main"])
        reason = (item.get("reason") or "").strip()
        configured = list(item.get("into") or [])
        into = [by_norm[_norm(word)] for word in configured if _norm(word) in by_norm]
        into = [name for name in into if _norm(name) != main_norm]
        if main_norm in by_norm and not into:
            # 幂等（W23 收尾轮）：整组已应用过——账本里已留痕，重跑不重复报。
            groups_report.append({
                "main": item["main"], "main_created": False,
                "into": [], "already_applied": True, "reason": reason,
                "links_count_before": len(groups[by_norm[main_norm]].links),
                "links_count_after": len(groups[by_norm[main_norm]].links),
                "links_lost": [], "links_collapsed_into_main": [],
                "aliases_added": [], "definition_inherited_from": "",
            })
            continue

        main_created = main_norm not in by_norm
        if main_created:
            # 走到这里必然带 create_if_missing: true（否则 _manual_missing 已经拦下）。
            # 主词是配置里给的新名（比现有名更完整）：以身价最高的被并词拷贝出骨架，
            # 换掉正名后把其余被并词并进来。报告里 main_created 会标出来，不静默。
            seed = into[0]
            main = item["main"].strip()
            target = groups[seed].model_copy(update={"canonical": main, "aliases": [],
                                                    "links": [], "sources": []})
            groups[main] = target
            by_norm[main_norm] = main
        else:
            main = by_norm[main_norm]
            target = groups[main]

        merged_norms = {_norm(name) for name in into}
        own_norm = _norm(main)
        exclude = merged_norms | {own_norm}

        links_before = _dedupe_keep_order(
            [*target.links, *(link for name in into for link in groups[name].links)],
            set(),
        )
        aliases_before = list(target.aliases)

        alias_pool = [*target.aliases]
        for name in into:
            alias_pool.append(groups[name].canonical)
            alias_pool.extend(groups[name].aliases)
        target.aliases = _dedupe_keep_order(alias_pool, {own_norm})
        target.links = _dedupe_keep_order(links_before, exclude)

        inherited_from = ""
        if not target.definition.strip():
            for name in into:
                if groups[name].definition.strip():
                    target.definition = groups[name].definition
                    inherited_from = name
                    break

        target.confidence = max([target.confidence, *(groups[name].confidence for name in into)])
        for name in into:
            groups.pop(name, None)

        links_after = list(target.links)
        after_set = set(links_after)
        lost = [link for link in links_before if link not in after_set]
        groups_report.append({
            "main": main,
            "main_created": main_created,
            "into": into,
            "reason": reason,
            "links_before": links_before,
            "links_after": links_after,
            "links_count_before": len(links_before),
            "links_count_after": len(links_after),
            "links_lost": lost,
            "links_collapsed_into_main": [link for link in lost if _norm(link) in exclude],
            "aliases_added": [a for a in target.aliases if a not in aliases_before],
            "definition_inherited_from": inherited_from,
        })
        ledger.append({"main": main, "merged": into,
                       "reason": f"{MANUAL_LEDGER_PREFIX}{reason}" if reason else MANUAL_LEDGER_PREFIX.strip()})

    owner_report: list[dict] = []
    for item in owners:
        alias = item["alias"]
        owner = by_norm[_norm(item["owner"])]
        alias_norm = _norm(alias)
        removed_from: list[str] = []
        for name, group in groups.items():
            if name == owner:
                continue
            kept = [a for a in group.aliases if _norm(a) != alias_norm]
            if len(kept) != len(group.aliases):
                group.aliases = kept
                removed_from.append(name)
        owner_report.append({"alias": alias, "owner": owner,
                             "reason": (item.get("reason") or "").strip(),
                             "removed_from": sorted(removed_from)})

    return {"groups": groups_report, "alias_owners": owner_report,
            "ledger": ledger, "link_losses": [g for g in groups_report if g["links_lost"]]}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="W23 存量修复：重复页归并 + 别名污染清理")
    ap.add_argument("--groups", type=Path, default=Path("data/refined_groups.json"))
    ap.add_argument("--wiki-out", type=Path, default=None)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--source", type=Path, default=None,
                    help="笔记目录；给了才重建索引（先 fill_group_sources 重算来源）")
    ap.add_argument("--prune-files", action="store_true",
                    help="真的删多余页面文件（缺省只 dry-run 列清单）")
    ap.add_argument("--manual-merges", type=Path, default=None,
                    help="人工语义合并配置（本库决定，进 data/ 不进代码）；不传则不合并任何东西")
    ap.add_argument("--force", action="store_true",
                    help="沿用已有备份（分阶段执行时用；绝不覆盖备份）")
    ap.add_argument("--out", type=Path, default=Path("data/w23_dedupe_report.json"))
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # ---- W23 第三批：--source 给了就只做「正文已对齐」的 3.3/3.4，不再重跑 repair ----
    # （repair 已在前两批跑完：307 组落盘。重跑会在已修好的文件上再执行一遍并要求新备份。）
    if args.source is not None:
        groups, _ledger = load_groups(args.groups)
        contents_path = args.groups.parent / "page_contents.json"
        contents, _fp = load_contents(contents_path)
        validate_contents_alignment(contents, groups)      # 不对齐就拒绝重建
        wiki_out = args.wiki_out or Path(args.source) / "_wiki"

        stats = rebuild_index(groups, contents, db_path=args.db,
                              wiki_out=wiki_out, source=args.source)
        stale = stale_page_files(groups, wiki_out)
        deleted = prune_stale_files(groups, wiki_out, args.db,
                                    actually_delete=args.prune_files)

        report = {
            "step": "steps_3_4_index_rebuild",
            "groups_count": len(groups),
            "contents_count": len(contents),
            "wiki_out": str(wiki_out),
            "notes_scanned": stats["notes"],
            "render_stats": stats.get("render_stats", {}),
            "index_stats": stats["index_stats"],
            "stale_files": stale,
            "pruned_files": deleted,
            "index_rebuilt": True,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        merged_report = {}
        if args.out.exists():
            try:
                merged_report = json.loads(args.out.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                merged_report = {}
        merged_report.update(report)
        args.out.write_text(json.dumps(merged_report, ensure_ascii=False, indent=2),
                             encoding="utf-8")

        idx = report["index_stats"]
        print(f"索引重建：{idx['pages']} 页 / aliases {idx['aliases']} / "
              f"alias_conflicts {idx['alias_conflicts']} / missing_pages {idx['missing_pages']}")
        print(f"页面文件清理：{'已删 ' + str(len(deleted)) + ' 个' if args.prune_files else 'dry-run，' + str(len(stale)) + ' 个待删（--prune-files 才真删）'}")
        for rel in (deleted or stale):
            print(f"  - {rel}")
        print(f"报告：{args.out}")
        return 0

    try:
        report = repair(args.groups, args.out, manual_path=args.manual_merges, force=args.force)
    except FileExistsError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"页数：{report['pages_before']} -> {report['pages_after']}")
    print(f"归并：{report['merged_groups']} 组（明细见报告 merge_details）")
    print(f"别名清理：{len(report['alias_removals'])} 条")
    for item in report["alias_removals"]:
        print(f"  - {item['page']} 移除 {item['removed']}（{item['phase']}）")
    manual = report["manual_merges"]
    if report["manual_merges_file"]:
        print(f"人工合并：{len(manual['groups'])} 组；别名唯一归属：{len(manual['alias_owners'])} 条")
        for item in manual["groups"]:
            flag = "（主词为新建页）" if item.get("main_created") else ""
            print(f"  - {' / '.join(item['into'])} -> {item['main']}{flag}"
                  f"（链接 {item['links_count_before']} -> {item['links_count_after']}）")
        for item in manual["link_losses"]:
            print(f"  ⚠ 链接减少：{item['main']} 丢 {item['links_lost']}")
    print(f"共享别名（剩余，人工判定）：{len(report['shared_aliases'])} 个")
    print(f"备份：{report['backup']}")
    print(f"报告：{args.out}")
    return 0




# ============== W23 第三批 · 正文迁移（3.3 的前置，零模型调用） ==============
# 为什么不重新生成：正文是花钱买的资产（W20/W21 两次生成），合并只是换页名，
# 正文本身不该变。重新生成会花 307 次模型调用，还会改掉 v9 的评测基线（98.21%）
# 是在现有正文上测的）——正文一变，所有对比都失效。
#
# 数据形状：page_contents.json = {"fingerprint", "count", "items": [WikiPage...]}，
# items 是 list（按 canonical 键对不上账），迁移前先按 canonical 建索引。
# 指纹只哈希源笔记（build._fingerprint），正文迁移不碰笔记，指纹保持不变，
# 建库时缓存按同一指纹复用——这是允许的：正文内容变了，但页集与正文是自洽的。

from kb_ingest.schema import WikiPage


def load_contents(path: Path) -> tuple[dict[str, WikiPage], str]:
    """读 page_contents.json，返回（canonical -> WikiPage, 指纹）。

    items 是 list（build 写盘时用 list 保序），这里按 canonical 建索引；
    canonical 重复属于数据损坏（W23 闸门会拦），此处直接以重复为错误。
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    items: list[dict] = list(payload.get("items") or [])
    contents: dict[str, WikiPage] = {}
    for raw in items:
        page = WikiPage.model_validate(raw)
        if page.canonical in contents:
            raise ValueError(f"page_contents 里 canonical 重复：{page.canonical}")
        contents[page.canonical] = page
    return contents, str(payload.get("fingerprint") or "")


def _manual_merge_specs(merges: list[dict]) -> list[dict]:
    """从 merges 账本里取人工合并组：{main, into}（reason 带 manual: 前缀的）。"""
    out: list[dict] = []
    for rec in merges:
        reason = str(rec.get("reason") or "")
        if reason.startswith(MANUAL_LEDGER_PREFIX):
            out.append({"main": rec["main"], "into": list(rec.get("merged") or [])})
    return out


def migrate_page_contents(
    contents: dict[str, WikiPage],
    groups: dict[str, RefinedGroup],
    manual_merges: list[dict],
) -> tuple[dict[str, WikiPage], list[dict]]:
    """把被合并页的正文迁到主词名下（W23 第三批第一步）。

    为什么不重新生成：正文是花钱买的资产，合并只是换页名，正文本身不该变。
    只保留主词应有的正文：主词已有就用它，没有就取被并词里综述最长的。
    """
    owner: dict[str, str] = {}
    for canonical, g in groups.items():
        for w in [canonical, *g.aliases]:
            owner.setdefault(_norm(w), canonical)

    new_contents: dict[str, WikiPage] = {}
    report: list[dict] = []
    consumed: set[str] = set()

    # 1) 人工合并组：主词保留/迁入，被并词条目删除
    for item in manual_merges:
        main = item["main"]
        into = list(item.get("into") or [])
        present = [w for w in into if w in contents]
        consumed.update(present)
        if main in contents:
            new_contents[main] = contents[main]
            report.append({"from": present, "to": main, "source": main,
                           "reason": "主词已有正文"})
        elif present:
            donor = max(present, key=lambda w: len(contents[w].summary or ""))
            moved = contents[donor].model_copy(update={"canonical": main})
            new_contents[main] = moved
            report.append({"from": present, "to": main, "source": donor,
                           "reason": "取综述最长"})
        else:
            report.append({"from": [], "to": main, "source": None,
                           "reason": "被并词均无正文"})

    # 2) 其余页：groups 的 canonical 直取；不在 groups 里的旧键按归属映射迁给主词
    for canonical in groups:
        if canonical in new_contents or canonical in contents:
            page = contents.get(canonical)
            if page is None:
                continue
            new_contents.setdefault(canonical, page)
            continue
        # canonical 本身无正文：别名/旧键里找归属映射
        candidates = [k for k, v in contents.items() if owner.get(_norm(k)) == canonical]
        if candidates:
            donor = max(candidates, key=lambda k: len(contents[k].summary or ""))
            moved = contents[donor].model_copy(update={"canonical": canonical})
            new_contents[canonical] = moved
            consumed.add(donor)
            report.append({"from": candidates, "to": canonical, "source": donor,
                           "reason": "取综述最长（_norm 归并）"})

    # 3) 丢弃：没被任何组认领的旧键（主词已有正文，这些是冗余副本）
    dropped = []
    for key, page in contents.items():
        if key in new_contents or key in consumed:
            continue
        target = owner.get(_norm(key))
        if target is not None and target in new_contents:
            dropped.append({"key": key, "to": target,
                            "reason": "主词已有正文，旧键冗余丢弃"})
        else:
            dropped.append({"key": key, "to": None, "reason": "无归属页，丢弃"})

    return new_contents, report + [{"dropped": dropped, "to": None, "source": None,
                                    "reason": "冗余旧键清单"}] if dropped else report


def validate_contents_alignment(
    contents: dict[str, WikiPage],
    groups: dict[str, RefinedGroup],
) -> None:
    """第二步：正文与 groups 对齐校验（先校验再写盘，别把错的写进去）。"""
    group_keys = set(groups)
    content_keys = set(contents)
    if len(contents) != len(groups) or content_keys != group_keys:
        only_groups = sorted(group_keys - content_keys)
        only_contents = sorted(content_keys - group_keys)
        raise ValueError(
            f"正文与 groups 不对齐：contents {len(contents)} vs groups {len(groups)}；"
            f"只在 groups：{only_groups}；只在 contents：{only_contents}")


def save_contents(path: Path, contents: dict[str, WikiPage], fingerprint: str) -> dict:
    """按 build.py 的缓存格式写回（指纹不变：正文迁移不碰源笔记）。"""
    payload = {
        "fingerprint": fingerprint,
        "count": len(contents),
        "items": [c.model_dump() for c in contents.values()],
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return payload


# ============== W23 第三批 · 第三步（索引重建）+ 第四步（页面文件清理）==============

def _unresolvable_sources(db_path: Path, vault: Path, *, sample: int = 0) -> list[tuple[str, str]]:
    """按检索层同口径抽验 sources：返回 [(canonical, 原样 source)] 断链清单。

    vault 检索层用 wiki_out.parent（即 Obsidian 根）；与 kb_retrieval.nav_adapter
    的 _norm_rel + vault/rel 完全一致，别在这里另写解析规则。
    """
    import sqlite3
    from kb_retrieval.nav_adapter import _norm_rel

    if not db_path.exists():
        return []
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT canonical, sources FROM pages").fetchall()
    finally:
        conn.close()
    broken: list[tuple[str, str]] = []
    for canonical, raw in rows:
        try:
            sources = json.loads(raw) if raw else []
        except json.JSONDecodeError:
            sources = []
        if not sources:
            continue
        if sample and len(broken) >= sample:
            break
        for s in sources:
            rel = _norm_rel(s)
            if rel and not (vault / rel).exists():
                broken.append((canonical, str(s)))
    return broken


def rebuild_index(
    groups: dict[str, RefinedGroup],
    contents: dict[str, WikiPage],
    *,
    db_path: Path,
    wiki_out: Path,
    source: Path,
) -> dict:
    """3.3：fill_group_sources 重算来源 -> build_index 重建（走 W23 闸门，重复即拒绝）。

    顺序不能颠倒：sources 在文件里不可信（写回时置空），必须按 canonical+aliases
    重扫原文；build_index 的闸门在 DROP 之前，307 组里若有重复会直接拒绝——
    这是自动验收，不需要另写检查。
    """
    from kb_ingest.build import _parse_notes, _read_notes
    from kb_ingest.index_table import build_index
    from kb_ingest.render import fill_group_sources, render

    notes = _read_notes(source)
    parsed = _parse_notes(source, notes)
    fill_group_sources(groups, notes)

    # 先渲染（307 页文件重写，新建页落盘），再建索引——
    # 顺序颠倒会让 build_index 的 missing_pages 校验对新页（如布隆过滤器）报缺失。
    rs = render(groups, notes, wiki_out, contents=contents)

    bodies = {c: p.summary for c, p in contents.items()}
    stats = build_index(groups, db_path, wiki_root=wiki_out, bodies=bodies)

    # W23 事故防呆（v10 评测翻车的根因）：--source 传子目录时 _read_notes 产出
    # 裸文件名 sources，检索层按 vault 根解析全部断链，证据材料化全军覆没。
    # 索引建成后立刻按检索层同样的口径（vault = wiki_out.parent）抽验 sources
    # 可解析率，有一条断链就报错——证据回原文是红线，断链不可静默。
    broken = _unresolvable_sources(db_path, wiki_out.parent)
    if broken:
        shown = ", ".join(f"{c}: {s}" for c, s in broken[:5])
        raise SystemExit(
            f"sources 断链 {len(broken)} 条（如 {shown}）：--source 应传笔记库根，"
            f"传子目录会产出裸文件名 sources，检索层按 vault 根解析不到原文")

    return {"notes": len(notes), "render_stats": {"pages": rs.pages,
            "links": rs.cooccur_links, "isolated": rs.isolated},
            "sources_resolvable": True,
            "index_stats": stats}


def _expected_page_files(groups: dict[str, RefinedGroup]) -> set[str]:
    """期望的页面文件相对路径集合（复用渲染的命名规则，不另写一套）。"""
    from kb_ingest.render import DIR_BY_TYPE, _safe_filename

    return {
        f"{DIR_BY_TYPE[g.type]}/{_safe_filename(g.canonical)}.md"
        for g in groups.values()
    }


def stale_page_files(groups: dict[str, RefinedGroup], wiki_out: Path) -> list[str]:
    """3.4：_wiki/{概念,实体}/*.md 里不在期望集合中的文件（dry-run 清单）。

    只列 <wiki-out>/{概念,实体} 两个子目录——根目录的导航页、目录页不是
    枢纽页产物，不归这个清单管。
    """
    from kb_ingest.render import DIR_BY_TYPE

    expected = _expected_page_files(groups)
    out: list[str] = []
    for sub in DIR_BY_TYPE.values():
        d = wiki_out / sub
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.md")):
            rel = f"{sub}/{f.name}"
            if rel not in expected:
                out.append(rel)
    return out


def _file_referenced_by_index(db_path: Path, rel_path: str) -> bool:
    """删前断言：rel_path 是否被 pages/blocks/alias_index 引用。"""
    import sqlite3

    if not Path(db_path).exists():
        return False       # 库还没建（测试/首次运行）：没有引用可言
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = conn.execute("SELECT 1 FROM pages WHERE page_path = ? LIMIT 1", (rel_path,)).fetchone()
        if row:
            return True
        row = conn.execute("SELECT 1 FROM blocks WHERE page_path = ? LIMIT 1", (rel_path,)).fetchone()
        if row:
            return True
        row = conn.execute(
            "SELECT 1 FROM alias_index a JOIN pages p ON p.canonical = a.canonical "
            "WHERE p.page_path = ? LIMIT 1", (rel_path,)).fetchone()
        return bool(row)
    finally:
        conn.close()


def prune_stale_files(
    groups: dict[str, RefinedGroup],
    wiki_out: Path,
    db_path: Path,
    *,
    actually_delete: bool = False,
) -> list[str]:
    """3.4 执行：默认 dry-run 只列清单；actually_delete=True 才真删。

    硬断言：删除路径必须在 <wiki-out> 之下，源笔记目录绝不在范围内。
    删前断言：文件不被新索引的 pages/blocks/alias_index 引用。
    顺序：先建索引，再删文件（反过来会索引指向不存在的文件）。
    """
    from kb_ingest.render import DIR_BY_TYPE

    wiki_root = Path(wiki_out).resolve()
    stale = stale_page_files(groups, wiki_out)
    deleted: list[str] = []
    if not actually_delete:
        return deleted
    for rel in stale:
        target = (wiki_root / rel).resolve()
        if wiki_root not in target.parents:
            raise ValueError(f"删除路径越界（必须在 <wiki-out> 之下）：{target}")
        if _file_referenced_by_index(db_path, rel):
            continue          # 被新索引引用的文件不算 stale（防御，正常不该发生）
        target.unlink()
        deleted.append(rel)
    return deleted


if __name__ == "__main__":
    raise SystemExit(main())
