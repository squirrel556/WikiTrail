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

    例外（不算缺失）：主词不在现有页里、但被并词至少有一个存在——这时按配置里的
    名字新建一页再把被并词并进去（配置写「取最完整的规范名为主词」就是这种用法）。
    被并词一个都不存在时才算真缺失：那说明配置写错了词，没有依据可依。
    """
    by_norm = _norm_index(groups)
    missing_mains: list[str] = []
    missing_into: list[str] = []
    for item in merges:
        into = list(item.get("into") or [])
        absent = [w for w in into if _norm(w) not in by_norm]
        missing_into.extend(w for w in absent if w not in missing_into)
        if _norm(item["main"]) in by_norm:
            continue
        if not into or len(absent) == len(into):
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
        into = [by_norm[_norm(word)] for word in item.get("into") or []]
        into = [name for name in into if _norm(name) != main_norm]

        main_created = main_norm not in by_norm
        if main_created:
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
    if args.source is not None or args.prune_files:
        print("3.3（索引重建）/ 3.4（页面文件清理）尚未启用："
              "先确认 3.1 的主词选择与 3.2 的别名清理结果。", file=sys.stderr)
        return 2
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


if __name__ == "__main__":
    raise SystemExit(main())
