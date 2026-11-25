# -*- coding: utf-8 -*-
# ============== 模块名称：aggregate（按词聚合，把一堆词变成"每个词一份档案"）==============
# 模块名由来：aggregate = 聚合。上游给的是"每篇笔记一堆词"，这里把它们按词归并，
#   变成"一个词一条记录"：全库出现多少次、出现在哪些上下文里。
#
# 为什么需要它（这是 T4 之前的最后一步本地处理）：
#   T2 产出的是一篇篇独立的词列表，同一个词散落在几十篇里。
#   LLM 精筛要判的是"微服务这个词该不该建页"，它需要的不是 37 条重复的"微服务"，
#   而是一条汇总：出现 189 次、来自 12 篇笔记、上下文长这样。
#   没有这一步，就得把全库原文塞给模型——贵，而且模型会迷失在无关内容里。
#
# 两路候选怎么合（T2 是两条平行线路，这里第一次汇合）：
#   jieba 路径  —— 词典认识、切得准的词（含英文）
#   newterms 路径 —— 词典不认识、靠统计捞出来的词（只中文，3 字以上）
#   合并规则：**同名以 jieba 为准**。jieba 切出来的是完整词，newterms 是从连续字串里
#   统计出来的候选，前者更可信；两者都命中时只保留一条，否则页面会重复。
#
# 这一阶段仍然不判断「是不是概念」：
#   只算频次、取上下文。判断交给 T4 的 LLM——本地一旦先筛，漏掉的词模型永远看不到。

"""按词聚合：频次 + 上下文片段。

用法：
    from kb_ingest.aggregate import collect
    terms = collect([("笔记1.md", 原文1), ("笔记2.md", 原文2)])
    terms["微服务"].frequency   # 全库出现次数
    terms["微服务"].contexts    # 最多 20 段，每段含该词
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from kb_ingest.candidates import extract_terms, strip_non_prose
from kb_ingest.newterms import discover_terms
from kb_ingest.schema import TermCandidate

# 频次下限：只出现一次的词不留。
#
# 为什么是 2 而不是 1：单次出现的词绝大多数是笔误、编号、偶然的组合
# （实测 3,606 个不同词里有相当一部分只出现一次）。全留给 LLM，等于把 token 花在噪音上。
#
# 为什么又不敢设更高（比如 5）：**漏掉的词模型永远看不到**（SPEC 7.3 红线）。
# 2 是"几乎不可能是噪音"与"尽量不漏"之间的折中，真正的去噪交给 T4。
DEFAULT_MIN_FREQ = 2

# 每个词最多留几段上下文：
# 20 段足够让模型看出这个词在语料里是什么意思（是不是同义、有没有歧义），
# 再多对判断没有增量，只是把 prompt 撑长。
DEFAULT_MAX_CONTEXTS = 20

# 上下文窗口：词前后各取多少字。
# 100 字大致是一句话到两句话，足以看出搭配（"微服务**架构**改造"）。
DEFAULT_WINDOW = 100

# 单段上下文最长字符数（SPEC 验收项：每条不超过 200 字）。
# 与 window 的关系：前后各 100 字 + 词本身会超过 200，所以实际取窗时按这个上限折算。
DEFAULT_MAX_CONTEXT_LEN = 200


def _prepare(notes: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """剥掉非正文，丢掉空笔记，返回 (路径, 正文) 列表。

    为什么在这里统一剥：上下文片段必须来自**可读正文**，
    否则会出现"……base64,iVBORw0KGgoAAAA……"这种片段，对判断毫无用处。
    """
    prepared = []
    for rel, raw in notes:
        body = strip_non_prose(raw or "")
        if body.strip():
            prepared.append((rel, body))
    return prepared


def _contexts(
    term: str,
    prepared: list[tuple[str, str]],
    max_contexts: int,
    window: int,
    max_len: int,
) -> list[str]:
    """抽出该词最多 max_contexts 段上下文，每段都包含这个词本身。

    参数 term：要取上下文的词；
    参数 prepared：(路径, 正文) 列表；
    参数 max_contexts：最多几段；
    参数 window：词前后各取多少字（上限）；
    参数 max_len：单段最长字符数。
    返回：上下文片段列表（按出现顺序，已压掉换行）。

    取窗为什么要按 max_len 折算：
      「前后各 100 字」+ 词本身 = 超过 200 字，直接截断会把词截掉一半，
      snippet 里看不到词就没法判断。所以先算出留给两侧的总宽度，再均分。
    """
    if not term:
        return []

    # 两侧各留多少：总长（词 + 左 + 右）不超过 max_len，同时不超过 window。
    side = max(0, (max_len - len(term)) // 2)
    reach = min(window, side)

    out: list[str] = []
    seen: set[str] = set()
    # 每篇已取过的字符区间：同一个词在附近连续出现时，两次取窗几乎完全重叠，
    # 两条上下文内容一样，白占 prompt。用区间重叠度过滤，而不是比字符串——
    # 两段文字只要错开一个字，`in` 判断就失效了。
    used: dict[str, list[tuple[int, int]]] = {}

    for rel, body in prepared:
        if len(out) >= max_contexts:
            break
        start = 0
        while len(out) < max_contexts:
            pos = body.find(term, start)
            if pos < 0:
                break
            left = max(0, pos - reach)
            right = min(len(body), pos + len(term) + reach)
            span = right - left
            overlapped = any(
                min(right, e) - max(left, s) > span * 0.5 for s, e in used.get(rel, [])
            )
            if not overlapped:
                # 压掉换行与连续空白：上下文会进 prompt，换行会把一段话切碎、白占行数
                snippet = " ".join(body[left:right].split())
                if snippet and snippet not in seen:
                    seen.add(snippet)
                    used.setdefault(rel, []).append((left, right))
                    out.append(snippet)
            start = pos + len(term)
    return out


def collect(
    notes: list[tuple[str, str]],
    *,
    min_freq: int = DEFAULT_MIN_FREQ,
    max_contexts: int = DEFAULT_MAX_CONTEXTS,
    window: int = DEFAULT_WINDOW,
    max_len: int = DEFAULT_MAX_CONTEXT_LEN,
) -> dict[str, TermCandidate]:
    """把多篇笔记聚合成 {词: TermCandidate}，按频次降序。

    参数 notes：[(相对路径, 原文), ...]——传原文，内部负责剥非正文；
    其余参数见文件头的常量说明。
    返回：dict，键是词，值含 frequency 与 contexts；频次 < min_freq 的词不在里面。

    合并顺序（不能反）：
      1. 先跑 jieba 路径，得到"词典认识的词"及其频次；
      2. 再把这份词表作为 known 传给 newterms，只捞词典外的；
      3. 两者并集，同名以 jieba 为准。
    先跑 newterms 再跑 jieba 也能work，但那样得在合并时反查谁更可信——
    让 newterms 一开始就知道"哪些词已经有了"，后面就不需要这个判断。
    """
    prepared = _prepare(notes)
    if not prepared:
        return {}

    # ---------- 第 1 路：jieba（词典认识的词，含英文）----------
    counter: Counter[str] = Counter()
    for _rel, body in prepared:
        counter.update(extract_terms(body))

    # ---------- 第 2 路：新词发现（词典切不出来的词，只中文）----------
    # known 传全部已收词：newterms 内部会把它们剔除，避免把词典重新发现一遍。
    found = discover_terms([body for _rel, body in prepared], known=set(counter))

    for item in found:
        term = item["term"]
        if term in counter:
            continue                       # 双保险：两边都命中时以 jieba 为准
        # 频次用原文字符计数重新算，而不是用 newterms 的统计值：
        # 两者理论上一致（都等于出现次数），但统一来源才能保证"微服务 189 次"这种
        # 数字在整条链路上只有一种算法，对不上时不会各说各话。
        freq = sum(body.count(term) for _rel, body in prepared)
        if freq:
            counter[term] = freq

    # ---------- 过滤 + 抽取上下文 ----------
    result: dict[str, TermCandidate] = {}
    for term, freq in counter.items():
        if freq < min_freq:
            continue
        contexts = _contexts(term, prepared, max_contexts, window, max_len)
        if not contexts:
            continue
        result[term] = TermCandidate(term=term, frequency=freq, contexts=contexts)

    # 按频次降序：T4 要按顺序送模型，高频的先判（也方便人看前几十个对不对）
    return dict(sorted(result.items(), key=lambda kv: -kv[1].frequency))


def _load_notes(root: Path, exclude: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """读目录下所有 .md，返回 [(相对路径, 原文)]。

    参数 exclude：要跳过的目录名（如 `_wiki`、`.obsidian`）。
                  **产物必须排除**：否则下次建库会把自己的输出当语料（自我污染，见 SPEC 第 6 节）。
    """
    notes = []
    for path in sorted(root.rglob("*.md")):
        rel_parts = path.relative_to(root).parts
        if any(part in exclude for part in rel_parts[:-1]):
            continue
        try:
            notes.append((str(path.relative_to(root)), path.read_text(encoding="utf-8", errors="ignore")))
        except OSError:
            continue
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按词聚合：统计词频并抽取上下文")
    parser.add_argument("--dir", required=True, help="笔记目录")
    parser.add_argument("--exclude", default="_wiki,.obsidian", help="要跳过的子目录名，逗号分隔")
    parser.add_argument("--min-freq", type=int, default=DEFAULT_MIN_FREQ, help="频次下限")
    parser.add_argument("--top", type=int, default=20, help="打印前多少个词")
    parser.add_argument("--out", help="把结果写成 JSON（可选）")
    args = parser.parse_args(argv)

    root = Path(args.dir)
    if not root.is_dir():
        print(f"目录不存在：{root}")
        return 2

    exclude = tuple(s.strip() for s in args.exclude.split(",") if s.strip())
    notes = _load_notes(root, exclude)

    t0 = time.time()
    terms = collect(notes, min_freq=args.min_freq)
    cost = time.time() - t0

    total_chars = sum(len(body) for _rel, body in _prepare(notes))
    print(f"笔记 {len(notes)} 篇 | 正文 {total_chars:,} 字")
    print(f"进入聚合的词 {len(terms):,} 个（频次 ≥ {args.min_freq}）| 耗时 {cost:.2f}s")

    items = list(terms.items())
    print(f"\n前 {min(args.top, len(items))} 个：")
    for term, cand in items[: args.top]:
        snippet = cand.contexts[0] if cand.contexts else ""
        print(f"  {term:12} {cand.frequency:5} 次 | {snippet[:40]}")

    if args.out:
        payload = {
            "count": len(terms),
            "total_chars": total_chars,
            "terms": [
                {"term": c.term, "frequency": c.frequency, "contexts": c.contexts}
                for c in terms.values()
            ],
        }
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
