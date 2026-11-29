# -*- coding: utf-8 -*-
# ============== 模块名称：render（把"组"写成 Obsidian 能打开的 Markdown 页面）==============
# 模块名由来：render = 渲染。上游给的是数据结构（组：标题/别名/定义/建议链接），
# 这里把它落成 .md 文件，并补上 Obsidian 真正需要的那些东西：双链、反向链接、来源笔记。
#
# 为什么补链要在这里做（T4 给的 links 不够用）：
#   T4 判词时模型一次只看得到 20 个词，跨批的相关词它根本看不见。
#   实测 223 页里 91 页零出链、88 页两边都没有——不是实体没识别出来，
#   是**页面正文还没生成**，没有东西可以扫。所以补链必须在正文落盘时做：
#     1. 共同来源：两页都出现在同一篇笔记里 → 互链（统计证据，不靠模型）
#     2. 标题/别名命中正文：正文里提到别的页的名字 → 自动加 [[双链]]
#   这两条都是确定性的，跟模型判断无关，可复现。
#
# 页面长什么样（一页 = 一个组）：
#   frontmatter: type / title / aliases / confidence / degree / sources / backlinks
#   正文: 定义 → 别名 → 相关实体 → 相关概念 → 来源笔记
#
# 纪律：枢纽页的概要可以是 LLM 写的，但它**不进证据池**（SPEC 第 6 节）。
# 页面上任何一句话都不能当作"原文说过"来引用，证据永远只认原始笔记。

"""把精筛结果渲染成 Markdown 页面。

用法：
    python -m kb_ingest.render --groups data/refined_groups.json \
        --dir "E:/Obsidian Vault/小红书/Agent，抓20篇笔记" \
        --out "E:/Obsidian Vault/小红书/_wiki"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from kb_ingest.schema import RefinedGroup

# 每页最多补多少条"共同来源"链接。太大页面会变成清单，太小又连不上。
# 8 是经验值：一页通常关联 3-8 个概念，超过这个数说明关系已经松到没有意义。
COOCCUR_LIMIT = 8

# 每页最多补多少条「共现」链接。用户定的是 5：共现关系噪声大（同篇提到就链），
# 多了会把页面变成清单，而且决策模型调用时有选项数量限制，链接不能无限多。
WEAK_LIMIT = 5

# Windows 文件名禁用字符。canonical 已拦了路径分隔符，这里补齐其余几个。
# 不清洗的后果：`C++: 现代做法` 这种标题会让写文件直接抛 OSError。
_INVALID_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# 页面分类目录名与属性名都用中文：这些文件是给人看的（Obsidian 图谱里点开），
# 一路 type / sources / backlinks 会让人觉得这是程序吐出来的中间产物。
# 属性名用中文在 Obsidian 的属性面板里完全可用，YAML 的 key 允许中文。
DIR_BY_TYPE = {"concept": "概念", "entity": "实体"}
LABEL_BY_TYPE = {"concept": "概念", "entity": "实体"}


@dataclass
class RenderStats:
    pages: int = 0
    cooccur_links: int = 0
    body_links: int = 0
    isolated: int = 0
    skipped_manual: int = 0
    out_dir: Path | None = None


def _safe_filename(title: str) -> str:
    """把标题变成合法的 Windows 文件名。

    参数 title：组的主写法；
    返回：清洗后的文件名（不含扩展名）。
    """
    cleaned = _INVALID_FILENAME.sub("_", title).strip().strip(".")
    return cleaned or "未命名"


def _mentions(text: str, word: str) -> bool:
    """判断 text 里是否真的提到了 word。

    中文直接找子串（中文没有词边界）；英文必须卡词边界。

    为什么必须卡边界（实测打回来的，很严重）：
      别名里有 `rag`、`API`、`AI` 这种短英文。用 `in` 判断的话，
      `rag` 会命中 `storage`、`average`、`paragraph`，于是 RAG 页把全库 21 篇笔记
      都算成来源，再通过"共同来源"和 Twitter、小红书 连在一起——整张图变成一团乱麻。
    """
    if not word:
        return False
    if any("\u4e00" <= ch <= "\u9fff" for ch in word):
        return word in text
    pattern = rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _replace_once(text: str, token: str, replacement: str) -> tuple[str, bool]:
    """把 text 里第一次出现的 token 换成 replacement，返回 (新文本, 是否替换了)。

    与 _mentions 同一套边界规则：英文卡边界，中文直接找。
    """
    if any("\u4e00" <= ch <= "\u9fff" for ch in token):
        if token not in text:
            return text, False
        return text.replace(token, replacement, 1), True
    pattern = rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])"
    new, n = re.subn(pattern, lambda _m: replacement, text, count=1, flags=re.IGNORECASE)
    return new, bool(n)


def _anchors(text: str) -> list[tuple[int, str]]:
    """抽出文中所有标题的 (行号, 标题文本)。"""
    out: list[tuple[int, str]] = []
    for i, line in enumerate(text.splitlines(), 1):
        m = re.match(r"^#{1,6}\s+(.+)$", line)
        if m:
            out.append((i, m.group(1).strip()))
    return out


# 采集工具加的骨架标题。锚点不能指向它们：这些小节里的内容已经被清洗掉了，
# 链过去会落到一片空白（实测 RAG 页的来源链到了「#🖼️ 图片」，点开什么都没有）。
_SKELETON_HEADINGS = ("正文", "图片", "图片文字")


def _anchor_for(text: str, probes: list[str], heads: list[tuple[int, str]]) -> str:
    """找出这些词第一次出现时所属的最近上级标题。

    为什么要这个：页面上给来源笔记的链接要能**直接跳到那一段**，
    写成 `[[笔记#第二周]]`，Obsidian 点一下就落到对应小节。
    只写 `[[笔记]]` 的话，读者还得自己在长文里翻。
    骨架标题（正文/图片）不算，返回空串表示"不指定小节"。
    """
    pos = -1
    for p in probes:
        idx = text.find(p)
        if idx >= 0 and (pos < 0 or idx < pos):
            pos = idx
    if pos < 0:
        return ""
    line = text.count("\n", 0, pos) + 1
    best = ""
    for hline, title in heads:
        if hline <= line:
            best = title
        else:
            break
    if not best or any(s in best for s in _SKELETON_HEADINGS):
        return ""
    return best


def _collect_sources(
    groups: dict[str, RefinedGroup],
    notes: list[tuple[str, str]],
) -> dict[str, list[tuple[str, str]]]:
    """算每个页面出现在哪些笔记里，以及落在哪个小节，返回 {canonical: [(笔记, 标题)]}。

    做法：对每个组的 canonical 和全部别名，在每篇笔记正文里找一次。
    为什么用字符串匹配而不是复用 T3 的词频：T3 只统计了词，没记"出现在哪个文件哪个小节"，
    而来源笔记是页面上必须有的东西（点得回原文，这是证据红线）。
    """
    sources: dict[str, list[tuple[str, str]]] = {}

    for canonical, g in groups.items():
        probes = [w for w in [canonical, *g.aliases] if w]
        hit: list[tuple[str, str]] = []
        for rel, text in notes:
            if any(_mentions(text, p) for p in probes):
                hit.append((rel, _anchor_for(text, probes, _anchors(text))))
        sources[canonical] = hit
    return sources


def fill_group_sources(
    groups: dict[str, RefinedGroup],
    notes: list[tuple[str, str]],
) -> None:
    """W6：把聚合出的来源笔记回填进 RefinedGroup.sources。

    来源由 _collect_sources 算出（扫每篇笔记里出现过 canonical/别名的，归到页面名下），
    但此前只以 build_index 参数的形式存在——绕过了 schema，历史产物里字段一直是空的，
    index_table 只能 getattr 兜底。回填进字段后，序列化的 refined_groups.json、
    渲染层、索引层看到的是同一份数据，没有第二真相源。
    """
    for canonical, hits in _collect_sources(groups, notes).items():
        g = groups.get(canonical)
        if g is not None:
            g.sources = [rel for rel, _a in hits]


def _cooccur_links(
    sources: dict[str, list[str]],
    limit: int = COOCCUR_LIMIT,
) -> dict[str, list[str]]:
    """两页出现在同一篇笔记里就互链，返回 {canonical: [对方标题]}。

    参数 sources：{canonical: [笔记路径]}；
    参数 limit：每页最多补几条；
    返回：补链结果（不含原有 links）。

    为什么按"共享笔记数"排序而不是随机：共享 5 篇的关系比共享 1 篇强得多，
    名额有限时必须先连强的。
    """
    sets = {k: {rel for rel, _anchor in v} for k, v in sources.items()}
    pairs: dict[str, list[tuple[int, str]]] = defaultdict(list)

    terms = [t for t in sets if sets[t]]          # 没有来源的页不参与
    for i, a in enumerate(terms):
        for b in terms[i + 1:]:
            shared = len(sets[a] & sets[b])
            if shared:
                pairs[a].append((shared, b))
                pairs[b].append((shared, a))

    out: dict[str, list[str]] = {}
    for term, cands in pairs.items():
        cands.sort(key=lambda x: (-x[0], x[1]))   # 共享多的优先，其次是字典序（保证可复现）
        out[term] = [b for _n, b in cands[:limit]]
    return out


def _linkify(text: str, candidates: dict[str, str], exclude: str = "",
             picked: list[str] | None = None) -> tuple[str, int]:
    """把正文里出现的其他页名字替换成 [[双链]]，返回 (新文本, 加了几条)。

    参数 text：正文；
    参数 candidates：{可匹配的写法: 目标页标题}，已按长度降序排好；
    参数 exclude：不参与链接的页（页面自己）——否则正文第一句就会出现
                  `[[RAG|检索增强生成]]` 这种自己链自己；
    参数 picked：传入列表就把链接到了哪些页按顺序塞进去（算对方页的 backlinks 用）；
    返回：替换后的文本 + 新增链接数。

    为什么要按长度降序：不然「大模型」会先命中「模型」那一页，把词切坏。
    为什么用占位符而不是直接替换：直接换的话，下一步匹配短词时会把刚插进去的
    `[[大模型]]` 里的「模型」再换一遍，变成 `[[大[[模型]]]]` 这种嵌套垃圾。
    先把命中位置挖成占位符，全部匹配完再统一还原，就不会自己咬自己。
    为什么要写 `[[目标|原词]]`：别名命中时（如「检索」指向 Retrieval 页），
    只写目标名会把原文的「检索」改成「Retrieval」，读起来就别扭了。
    为什么同一页只链一次：Obsidian 图谱里一条边就够，重复链接只会让正文难读。
    """
    used: set[str] = set()
    slots: list[tuple[str, str]] = []
    for token, target in candidates.items():
        if target in used or (exclude and target == exclude):
            continue
        marker = f"\x00{len(slots)}\x00"          # \x00 不会出现在正常正文里
        new_text, replaced = _replace_once(text, token, marker)
        if not replaced:
            continue
        text = new_text
        slots.append((marker, f"[[{target}]]" if token == target else f"[[{target}|{token}]]"))
        used.add(target)
        if picked is not None:
            picked.append(target)
    for marker, link in slots:
        text = text.replace(marker, link)
    return text, len(slots)


def linkify_text(text: str, candidates: dict[str, str], exclude: str = "",
                 picked: list[str] | None = None) -> tuple[str, int]:
    """公开入口（W18）：知识页也要用同一套「英文卡边界 / 中文子串 / 占位符防嵌套」规则。

    为什么开这个口子而不是让 blocks.py 自己写一遍：边界规则只要出现第二份实现，
    迟早会出现「枢纽页链得住、知识页链不住」这种两套口径（W13 的别名/双链分叉就是这么来的）。
    调用方传 picked 时也可以只取命中清单、丢掉改写后的文本（W18 的关联段就是这么用的）。
    """
    return _linkify(text, candidates, exclude=exclude, picked=picked)


def _yaml_list(name: str, values: list[str]) -> list[str]:
    """输出 YAML 分片列表。

    为什么不用 `name: [a, b]` 的行内写法：中文值里出现逗号（如「模型，大模型」）
    会让 YAML 解析出错，Obsidian 的属性面板会显示乱码。分行最稳。
    """
    if not values:
        return [f"{name}: []"]
    lines = [f"{name}:"]
    lines.extend(f"  - {v}" for v in values)
    return lines


def _short(text: str, limit: int = 40) -> str:
    """把一段定义压成目录行/清单里的简介：去换行、折叠空格、超长截断。

    为什么截 40 字：目录页有 223 行，一行超过 40 字就会折行，一眼扫不完；
    想读全文点进去看。
    """
    flat = " ".join((text or "").split())
    if not flat:
        return "（暂无定义）"
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _source_link(rel: str, anchor: str = "") -> str:
    """来源笔记的链接：能定位到小节就带上锚点。

    写成 `[[笔记#第二周]]`，Obsidian 点一下直接跳到那一段；
    只写 `[[笔记]]` 的话，读者还得自己在长文里翻。
    """
    stem = Path(rel).stem
    return f"[[{stem}#{anchor}]]" if anchor else f"[[{stem}]]"


def render(
    groups: dict[str, RefinedGroup],
    notes: list[tuple[str, str]],
    out_dir: Path,
    *,
    cooccur_limit: int = COOCCUR_LIMIT,
    contents: dict | None = None,
    force: bool = False,
) -> RenderStats:
    """渲染全部页面，返回统计。

    参数 groups：refine 的产出（键是 canonical）；
    参数 notes：[(相对路径, 原文)]，用于算来源与共同来源补链；
    参数 out_dir：产物根目录（通常是 <源库>/_wiki）；
    参数 cooccur_limit：每页最多补几条共同来源链接；
    参数 contents：generate 的产出（{canonical: WikiPage}）。没有就退回一句话定义。
    """
    stats = RenderStats(pages=len(groups), out_dir=out_dir)
    if not groups:
        return stats

    contents = contents or {}
    sources = _collect_sources(groups, notes)
    cooccur = _cooccur_links(sources, cooccur_limit)

    # 强链接 = 模型判定的语义相关；弱链接 = 同篇出现（共现）。
    # 两者必须分开展示：共现关系里常有「RAG ↔ Java」这种噪声，混在一起会误导读者。
    strong: dict[str, list[str]] = {}
    weak: dict[str, list[str]] = {}
    final_links: dict[str, list[str]] = {}
    for canonical, g in groups.items():
        s = [l for l in g.links if l in groups and l != canonical]
        w = [l for l in cooccur.get(canonical, []) if l not in s][:WEAK_LIMIT]
        strong[canonical] = s
        weak[canonical] = w
        final_links[canonical] = s + w

    # 可匹配的写法表：标题 + 别名 → 目标页。长词优先，避免「大模型」被「模型」截胡
    candidates: dict[str, str] = {}
    for canonical, g in groups.items():
        for word in [canonical, *g.aliases]:
            if word and word not in candidates:
                candidates[word] = canonical
    ordered = dict(sorted(candidates.items(), key=lambda kv: -len(kv[0])))

    # 正文先统一 linkify 一遍：正文里的 [[..]] 也是真链接（Obsidian 图里看得见），
    # 所以它们指向的页必须把本页记进 backlinks，否则「别人点了我的名，我却不知道」。
    body_texts: dict[str, str] = {}
    body_targets: dict[str, list[str]] = {}
    for canonical, g in groups.items():
        content = contents.get(canonical)
        # W20 批 4：综述就是定义句，正文开头这段直接用 summary，不再"定义一段 + 综述一段"；
        #   refine 给的 definition 只在没有综述时兜底（单来源页按设计不写综述）。
        raw_body = content.summary if content and content.summary else g.definition
        picked: list[str] = []
        body_texts[canonical], added = _linkify(raw_body, ordered, exclude=canonical, picked=picked)
        body_targets[canonical] = picked
        stats.body_links += added

    # 反向链接、出链都算上正文链接，并且**双向都写进页面**：
    # 只算 degree 的旧写法等于「人看得见、程序看不见」，机器读文件时用不上回链（T17 修的）。
    out_links: dict[str, list[str]] = {}
    backlinks: dict[str, list[str]] = defaultdict(list)
    for canonical in groups:
        merged: list[str] = []
        for target in [*final_links[canonical], *body_targets.get(canonical, [])]:
            if target != canonical and target in groups and target not in merged:
                merged.append(target)
        out_links[canonical] = merged
        for target in merged:
            if canonical not in backlinks[target]:
                backlinks[target].append(canonical)

    for canonical, g in groups.items():
        links = final_links[canonical]
        if not links and not backlinks.get(canonical):
            stats.isolated += 1

        content = contents.get(canonical)
        body_text = body_texts[canonical]

        note_map = {n.target: n.note for n in content.link_notes} if content else {}
        entities = [l for l in strong[canonical] if groups[l].type == "entity"]
        concepts = [l for l in strong[canonical] if groups[l].type == "concept"]

        lines = ["---"]
        # generated 标记：重新生成时只覆盖带这个标记的页面，你手写的页面不会被冲掉
        lines.append("generated: true")
        lines.append(f"类型: {LABEL_BY_TYPE[g.type]}")
        lines.append(f"标题: {canonical}")
        # aliases 必须是英文字段名——Obsidian 只认这个键做别名跳转，改成中文别名就失效了
        lines.extend(_yaml_list("aliases", g.aliases))
        lines.append(f"置信度: {g.confidence}")
        lines.append(f"连接数: {len(out_links[canonical]) + len(backlinks.get(canonical, []))}")
        lines.extend(_yaml_list("来源", [rel for rel, _a in sources.get(canonical, [])][:20]))
        # 反向链接必须写进 frontmatter：机器读文件时看不到 Obsidian 的反链面板，
        # 只算 degree 等于「人看得见、程序看不见」（T17 修的正是这条）。
        lines.extend(_yaml_list("backlinks", sorted(backlinks.get(canonical, []))))
        lines.append("---")
        lines.append("")
        lines.append(f"# {canonical}")
        lines.append("")
        lines.append(body_text)
        lines.append("")

        if g.aliases:
            lines.append(f"**别名**：{'、'.join(g.aliases)}")
            lines.append("")

        if content and content.points:
            lines.append("## 要点")
            lines.append("")
            lines.extend(f"- {p}" for p in content.points)
            lines.append("")

        def _link_line(target: str) -> str:
            note = note_map.get(target, "")
            return f"- [[{target}]]" + (f" —— {note}" if note else "")

        if entities:
            lines.append("## 相关实体")
            lines.append("")
            lines.extend(_link_line(e) for e in entities)
            lines.append("")

        if concepts:
            lines.append("## 相关概念")
            lines.append("")
            lines.extend(_link_line(c) for c in concepts)
            lines.append("")

        if weak[canonical]:
            lines.append("## 共现")
            lines.append("")
            lines.append("同一篇笔记里出现过，未确认语义关系：")
            lines.append("")
            lines.extend(f"- [[{w}]]" for w in weak[canonical])
            lines.append("")

        # 回链清单：谁在正文里点了我的名。与上面的「出链」互补——
        # 选页的人（人或模型）落到一页后，能顺着这里继续往下走，而不是只看到往外指的方向。
        back = sorted(backlinks.get(canonical, []))
        if back:
            lines.append("## 提到我的知识页")
            lines.append("")
            lines.append("这些页面的正文里点了我的名（反向链接，写进文件，机器也读得到）：")
            lines.append("")
            for b in back:
                lines.append(f"- [[{b}]] — {_short(groups[b].definition)}")
            lines.append("")

        src = sources.get(canonical, [])
        if src:
            lines.append("## 来源笔记")
            lines.append("")
            anchor_map = {rel: anchor for rel, anchor in src}
            if content and content.evidence:
                # 要点里的 [n] 指向「送模型时排第 n 位的片段」：per_note=2 时
                # 一篇笔记占两个片段号，按去重笔记编号会让 [5][6] 落在只有
                # 4 条的列表外面（Agent.md 实测踩过）。必须按同一顺序编号。
                for i, ev in enumerate(content.evidence, 1):
                    anchor = anchor_map.get(ev.source, "")
                    where = f"（第 {ev.line} 行）" if ev.line else ""
                    lines.append(f"{i}. {_source_link(ev.source, anchor)}{where}")
            else:
                ordered_src = ([rel for rel in content.sources] if content and content.sources else [])
                shown = [(rel, anchor_map.get(rel, "")) for rel in ordered_src] or src[:20]
                for i, (rel, anchor) in enumerate(shown, 1):
                    lines.append(f"{i}. {_source_link(rel, anchor)}")
                if not ordered_src and len(src) > 20:
                    lines.append(f"- …另有 {len(src) - 20} 篇")
            lines.append("")

        sub = DIR_BY_TYPE[g.type]
        target = out_dir / sub / f"{_safe_filename(canonical)}.md"
        target.parent.mkdir(parents=True, exist_ok=True)

        # 手写保护：目标已存在且不是我们生成的，就别覆盖。
        # force=True 用于首次迁移（旧版本产物没有 generated 标记，会被误判成手写）
        if target.exists() and not force:
            head = target.read_text(encoding="utf-8", errors="ignore")[:400]
            if "generated: true" not in head:
                stats.skipped_manual += 1
                continue

        target.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    stats.cooccur_links = sum(len(v) for v in final_links.values())

    # 目录页：人看的总入口
    idx = ["# 知识库目录", "", f"共 {len(groups)} 页（以来源笔记生成，只读参考）", ""]
    for label, key in (("实体", "entity"), ("概念", "concept")):
        members = sorted([c for c, g in groups.items() if g.type == key])
        idx.append(f"## {label}（{len(members)}）")
        idx.append("")
        for m in members:
            # 每行带三样东西：一句介绍（选自读就能判断要不要点进去）、
            # 连接数（这张网里有多靠中心）、来源篇数（证据有多厚）。
            deg = len(out_links.get(m, [])) + len(backlinks.get(m, []))
            src_n = len(sources.get(m, []))
            idx.append(f"- [[{m}]] — {_short(groups[m].definition)}（连接 {deg}，来源 {src_n} 篇）")
        idx.append("")
    (out_dir / "目录.md").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "目录.md").write_text("\n".join(idx).rstrip() + "\n", encoding="utf-8")

    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把精筛结果渲染成 Obsidian 页面")
    parser.add_argument("--groups", default="data/refined_groups.json", help="refine 的产出")
    parser.add_argument("--dir", required=True, help="源笔记目录（算来源与补链用）")
    parser.add_argument("--out", required=True, help="产物目录，通常是 <源库>/_wiki")
    parser.add_argument("--contents", help="generate 的产出（data/page_contents.json），不传就只有一句话定义")
    parser.add_argument("--cooccur-limit", type=int, default=COOCCUR_LIMIT)
    parser.add_argument("--force", action="store_true",
                        help="覆盖没有 generated 标记的页面（首次迁移用；平时别开，会冲掉手写内容）")
    args = parser.parse_args(argv)

    src = Path(args.dir)
    if not src.is_dir():
        print(f"笔记目录不存在：{src}")
        return 2

    data = json.loads(Path(args.groups).read_text(encoding="utf-8"))
    groups = {g["canonical"]: RefinedGroup.model_validate(g) for g in data["groups"]}

    notes = [
        (str(p.relative_to(src)), p.read_text(encoding="utf-8", errors="ignore"))
        for p in sorted(src.rglob("*.md"))
        if not any(part in ("_wiki", ".obsidian") for part in p.relative_to(src).parts[:-1])
    ]

    out_dir = Path(args.out)
    contents = None
    if args.contents:
        from kb_ingest.schema import WikiPage

        raw = json.loads(Path(args.contents).read_text(encoding="utf-8"))
        contents = {c["canonical"]: WikiPage.model_validate(c) for c in raw["items"]}

    stats = render(groups, notes, out_dir, cooccur_limit=args.cooccur_limit,
                   contents=contents, force=args.force)

    print(f"页面 {stats.pages} 篇 | 来源笔记 {len(notes)} 篇")
    print(f"双链 {stats.cooccur_links} 条（其中正文自动 {stats.body_links} 条）")
    print(f"仍然孤立（既无出链也无入链）{stats.isolated} 篇")
    if stats.skipped_manual:
        print(f"跳过手写页 {stats.skipped_manual} 篇（没有 generated 标记）")
    print(f"已写入 {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
