# -*- coding: utf-8 -*-
# ============== 模块名称：generate（给每个枢纽页写正文）==============
# 模块名由来：generate = 生成。上游给的是"这页叫什么、有哪些来源"，这里补上"这页写什么"。
#
# 为什么必须单独一步（T5 第一版只有一句话定义）：
#   一句话定义等于只有目录条目。读者点进来想知道"这东西在我笔记里是怎么用的"，
#   答案只能来自原文片段——而且必须先攒片段、再概括，不能让模型凭常识编。
#   调研两家同类项目都是这么做的：kytmanov 的 compile 阶段「聚合所有提到该概念的源笔记再写词条」，
#   LightRAG 的 profiling 阶段「收集该实体在各 chunk 里的相关片段，合成一段描述」。
#
# 三条纪律（来自用户明确要求）：
#   1. **只能用给定片段**——模型不许引入片段之外的知识，否则页面上会出现原文没有的说法；
#   2. **综述 3-5 句、150 字内**；每条链接的说明 40 字内——页面是索引，不是长文；
#   3. **只有 1 篇来源的词不写综述**——那不是概括，只是复述，没有增量价值。
#
# 引用怎么保证对不对得上：
#   模型输出的每条要点必须带 `[n]`，n 是片段编号；程序检查编号有效，
#   无效的整条丢掉。这样页面上每一句都能在原文里找到出处。

"""给枢纽页生成正文（综述 + 要点 + 链接说明）。

用法：
    from kb_ingest.generate import generate_pages
    contents, stats = generate_pages(groups, notes)      # 需要 llm key
    # 再把 contents 交给 render.render()
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from kb_ingest.render import _mentions, _collect_sources
from kb_ingest.schema import RefinedGroup

# 每页最多取多少条原文片段送模型。
# 8 条足够看出这个词在库里怎么用；再多只是把 prompt 撑长，判断不会有增量。
MAX_EVIDENCE = 8

# 片段截断长度：一句话前后各取一点，200 字大致覆盖完整语境。
EVIDENCE_CHARS = 200

# 综述上限与要点条数（用户定的：3-5 句、150 字内）
MAX_SUMMARY = 150
MAX_POINTS = 5

# 链接说明上限（用户定的 40 字，给 10 字余量防止因标点被判超）
MAX_LINK_NOTE = 50

# 单页输出上限
MAX_OUTPUT_TOKENS = 1200

# 「只有 1 篇来源就不写综述」这条的用户理由：那只是复述原文，没有增量
MIN_SOURCES_FOR_SUMMARY = 2


class LinkNote(BaseModel):
    """一条链接的说明：为什么这两页相关，40 字内。"""

    target: str
    note: str

    @field_validator("note")
    @classmethod
    def _trim(cls, v: str) -> str:
        return (v or "").strip()[:MAX_LINK_NOTE]


class PageContent(BaseModel):
    """一个页面的正文内容（T5b 产出，render 消费）。

    字段来历：
      summary    —— 综述，3-5 句；来源不足 2 篇时为空（不硬凑）
      points     —— 关键要点，每条形如「结论（来源 [n]）」；n 由程序校验
      link_notes —— 每条相关链接的一句话说明
    """

    canonical: str
    summary: str = ""
    points: list[str] = Field(default_factory=list)
    link_notes: list[LinkNote] = Field(default_factory=list)
    # 片段来源，按送模型的顺序排——要点里的 [n] 就指向这里第 n 条。
    # 不存这个的话，页面上「[3]」和「来源笔记」列表第 3 条可能是两篇不同的文章。
    sources: list[str] = Field(default_factory=list)

    @field_validator("summary")
    @classmethod
    def _cap_summary(cls, v: str) -> str:
        """超长时按句截断，绝不留半句。

        为什么要这样（实测打回来的）：直接 `[:150]` 会把综述切成
        「它也是入门 Agent 开发必须顺利」这种断头句，读起来像页面坏了。
        宁可少一句，也不能给半句。
        """
        s = (v or "").strip()
        if len(s) <= MAX_SUMMARY:
            return s
        cut = s[:MAX_SUMMARY]
        for i in range(len(cut) - 1, 0, -1):
            if cut[i] in "。！？；":
                return cut[: i + 1]
        return cut.rstrip("，、,;； ") + "…"


@dataclass
class GenerateStats:
    pages: int = 0
    with_summary: int = 0
    skipped_short: int = 0
    dropped_points: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    failures: list = field(default_factory=list)


SYSTEM_PROMPT = """你在给一个个人知识库写词条。用户会给你：
- 词条名和别名
- 若干条**原文片段**（带编号），全部来自他自己的笔记
- 这份知识库里与之相关的其他词条

请输出三样东西，只能依据给定片段，不许使用片段以外的知识：

1. summary：3-5 句、150 字以内的概述。说清"在这个知识库里它指什么、用来做什么"。
   如果片段不足以支撑概括，就写短一点，不要硬凑。
2. points：3-5 条关键要点，每条 40 字以内，**必须以 [编号] 结尾标注出处**，
   编号必须是给定片段的编号。写不出带出处的要点就不要写。
3. link_notes：给每个相关词条一句说明（40 字以内），说清"它和本词条是什么关系"。
   关系看不清就不要写这一条。

输出只给 JSON：
{"summary":"...","points":["先检索再生成，解决知识过时 [1]"],"link_notes":[{"target":"大语言模型","note":"被检索增强的那一端"}]}"""


def _split_sentences(text: str) -> list[str]:
    """按句号/问号/换行切句，丢掉太短的碎片。"""
    parts = re.split(r"(?<=[。！？!?])|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) >= 8]


def collect_evidence(
    canonical: str,
    aliases: list[str],
    notes: list[tuple[str, str]],
    limit: int = MAX_EVIDENCE,
    per_note: int = 2,
) -> list[dict]:
    """收集提到这个词的原文片段，返回 [{来源, 文本, 行号}]。

    参数 canonical / aliases：词条名与别名；
    参数 notes：[(相对路径, 原文)]；
    参数 limit：最多几条；
    参数 per_note：同一篇笔记最多贡献几条。

    为什么要限制每篇条数（实测打回来的）：
      不限制时，一篇长笔记能占满全部 8 条，于是「来源数」看起来只有 1 篇，
      综述被误判成"来源不足"直接不写。可这个词其实在 5 篇笔记里都出现过。
      每篇最多 2 条，8 条就能覆盖 4 篇，语义也更全面。

    为什么按句子取而不是按块取：块可能几千字，塞进 prompt 会挤掉别的来源；
    一句带上下文的句子足够判断"这个词在库里怎么用"。
    """
    probes = [w for w in [canonical, *aliases] if w]
    out: list[dict] = []
    for rel, text in notes:
        if len(out) >= limit:
            break
        taken = 0
        for sent in _split_sentences(text):
            if len(out) >= limit or taken >= per_note:
                break
            if any(_mentions(sent, p) for p in probes):
                pos = text.find(sent)
                line_no = text.count("\n", 0, pos) + 1 if pos >= 0 else 0
                out.append({"source": rel, "text": sent[:EVIDENCE_CHARS], "line": line_no})
                taken += 1
    return out


def _format_prompt(
    g: RefinedGroup,
    evidence: list[dict],
    neighbors: list[str],
) -> str:
    """拼 user 消息。片段带编号，方便模型在要点里标 [n]。"""
    lines = [f"词条：{g.canonical}"]
    if g.aliases:
        lines.append(f"别名：{'、'.join(g.aliases)}")
    lines.append("")
    lines.append("原文片段：")
    for i, ev in enumerate(evidence, 1):
        lines.append(f"[{i}] （{ev['source']}）{ev['text']}")
    if neighbors:
        lines.append("")
        lines.append(f"相关词条：{'、'.join(neighbors)}")
    return "\n".join(lines)


def _validate(
    content: str,
    canonical: str,
    evidence: list[dict],
    neighbors: list[str],
    allow_summary: bool,
) -> tuple[PageContent, int]:
    """校验模型输出，返回 (内容, 被丢弃的要点数)。

    校验三件事：
      1. points 里的 [n] 必须落在 1..片段数 之间——引用不到出处的句子一律丢弃；
      2. link_notes 的 target 必须是给定的相关词条，模型自创的一律丢弃；
      3. summary 超长就截断（不重试，长一点不影响正确性）。
    """
    payload = json.loads(content)
    dropped = 0

    points: list[str] = []
    for raw in payload.get("points") or []:
        text = str(raw).strip()
        if not text:
            continue
        refs = [int(x) for x in re.findall(r"\[(\d+)\]", text)]
        if not refs or any(not 1 <= r <= len(evidence) for r in refs):
            dropped += 1          # 没有出处、或出处编号不存在 → 这句话不能上页面
            continue
        points.append(text[:120])
    points = points[:MAX_POINTS]

    notes: list[LinkNote] = []
    allowed = set(neighbors)
    for item in payload.get("link_notes") or []:
        if not isinstance(item, dict):
            continue
        target = str(item.get("target") or "").strip()
        if target in allowed:
            notes.append(LinkNote(target=target, note=str(item.get("note") or "")))

    summary = str(payload.get("summary") or "").strip() if allow_summary else ""
    # 来源按片段顺序去重，供页面上 [n] 对照
    ordered_sources = list(dict.fromkeys(e["source"] for e in evidence))
    return PageContent(canonical=canonical, summary=summary, points=points,
                       link_notes=notes, sources=ordered_sources), dropped


def generate_for_group(
    g: RefinedGroup,
    evidence: list[dict],
    neighbors: list[str],
    cfg: dict,
    *,
    source_count: int = 0,
    max_retries: int = 2,
) -> tuple[PageContent, int, int]:
    """给一个词条生成正文，返回 (内容, 丢弃要点数, token 数)。

    参数 source_count：这个词在**全库**出现过几篇笔记（不是证据条数）。
    为什么单独传：证据只取前 8 条，条数不等于来源数；用条数判断"来源不足"会误伤。
    """
    from kb_agent import LAST_LLM_USAGE, chat_completion

    allow_summary = source_count >= MIN_SOURCES_FOR_SUMMARY
    user = _format_prompt(g, evidence, neighbors)
    last_error = ""
    in_tok = out_tok = 0

    for attempt in range(1, max_retries + 1):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        if last_error:
            messages.append({"role": "user",
                             "content": f"上一次输出有问题：{last_error}，请修正后重新输出。"})
        try:
            payload = chat_completion(messages, cfg, temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS)
            in_tok += LAST_LLM_USAGE.get("input_tokens", 0)
            out_tok += LAST_LLM_USAGE.get("output_tokens", 0)
            content, dropped = _validate(
                json.dumps(payload, ensure_ascii=False), g.canonical, evidence, neighbors, allow_summary
            )
            return content, dropped, in_tok + out_tok
        except Exception as exc:                     # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(2)

    raise RuntimeError(f"生成失败：{last_error}")


def generate_pages(
    groups: dict[str, RefinedGroup],
    notes: list[tuple[str, str]],
    *,
    only: list[str] | None = None,
    limit: int = 0,
    cfg: dict | None = None,
    progress: bool = True,
) -> tuple[dict[str, PageContent], GenerateStats]:
    """批量生成正文，返回 ({canonical: 内容}, 运行账)。

    参数 only：只生成这些词条（调试用，挑代表性样本）；
    参数 limit：只生成前 N 个（按传入顺序）；
    """
    if cfg is None:
        from kb_agent import load_llm_config

        cfg = load_llm_config()

    targets = [t for t in groups if not only or t in only]
    if limit:
        targets = targets[:limit]

    results: dict[str, PageContent] = {}
    stats = GenerateStats(pages=len(targets))
    t0 = time.time()
    # 全库来源数一次算好：用来判断"只有 1 篇来源就不写综述"，比看证据条数准
    all_sources = _collect_sources(groups, notes)

    for i, canonical in enumerate(targets, 1):
        g = groups[canonical]
        evidence = collect_evidence(canonical, g.aliases, notes)
        if not evidence:
            continue
        neighbors = [x for x in g.links if x in groups]
        try:
            content, dropped, tokens = generate_for_group(
                g, evidence, neighbors, cfg,
                source_count=len(all_sources.get(canonical, [])),
            )
        except Exception as exc:                     # noqa: BLE001
            stats.failures.append({"term": canonical, "error": str(exc)})
            continue

        results[canonical] = content
        stats.dropped_points += dropped
        stats.output_tokens += tokens
        if content.summary:
            stats.with_summary += 1
        else:
            stats.skipped_short += 1
        if progress:
            head = content.summary[:24] if content.summary else "（来源不足，不写综述）"
            print(f"  {i}/{len(targets)} {canonical} → {head}")

    stats.elapsed_s = time.time() - t0
    return results, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="给枢纽页生成正文")
    parser.add_argument("--groups", default="data/refined_groups.json")
    parser.add_argument("--dir", required=True, help="源笔记目录")
    parser.add_argument("--only", help="只生成这些词条，逗号分隔")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="data/page_contents.json")
    args = parser.parse_args(argv)

    src = Path(args.dir)
    groups = {g["canonical"]: RefinedGroup.model_validate(g)
              for g in json.loads(Path(args.groups).read_text(encoding="utf-8"))["groups"]}
    notes = [
        (str(p.relative_to(src)), p.read_text(encoding="utf-8", errors="ignore"))
        for p in sorted(src.rglob("*.md"))
        if not any(part in ("_wiki", ".obsidian") for part in p.relative_to(src).parts[:-1])
    ]

    only = [s.strip() for s in args.only.split(",")] if args.only else None
    contents, stats = generate_pages(groups, notes, only=only, limit=args.limit)

    print(f"\n生成 {len(contents)} 页 | 有综述 {stats.with_summary} | 来源不足 {stats.skipped_short}")
    print(f"丢弃无出处要点 {stats.dropped_points} 条 | 失败 {len(stats.failures)}")
    print(f"耗时 {stats.elapsed_s:.1f}s")

    payload = {"count": len(contents), "items": [c.model_dump() for c in contents.values()]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
