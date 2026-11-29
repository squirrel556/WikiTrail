"""Wiki 线切块：把源笔记切成「知识页」的落盘单位（整篇 / 块序号 N）。

与 RAG 线的切片是**两个函数、两套参数**，不能互相调用：
  RAG 线（kb_chunker.build_chunks）：500 字块 + 真重叠，只进索引，不落盘，块是"检索单元"；
  Wiki 线（本模块）：3000 字门槛 / 1600 字块 / 0 重叠（400 字回溯窗口），落盘成独立 md，
                    块是"给人看、给证据"的页面。

三条硬约束（用户明确要求，改之前先问）：
  1. 原文档不拆：源笔记只读、保持单文件，切出来的块只是 _wiki/知识页/ 下的副本；
  2. 块间不复制文本：0 重叠，把同源的块按序拼接必须**逐字还原**原文正文；
     W18 的「## 关联」段加在正文之后、上下段导航之前——它不在 page.text 里，
     所以正文仍是逐字副本（不要改成往正文里插 [[..]]，那会破证据核对）；
  3. 切点要落在语义边界：优先标题 / 空行（段落、列表、表格）边界，
     单段超长时才退到句末标点，且最多往回退 400 字。

为什么用"字符偏移"而不是"行号"来做切分（实现选择的理由）：
  行内也可能需要切（一个 3000 字没有换行的长段落），用偏移表示页面区间后，
  "拼接即原文"天然成立（页面就是原文的连续子串），行号由偏移反算即可。
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from pathlib import Path

from kb_chunker import fold_inline_images, heading_text, split_blocks
from kb_parser import ParsedDoc

# 正文（折叠图片后）不超过它就整篇一页，不做切分
WIKI_PAGE_MAX = 3000
# 单块上限：块要能整个放进模型上下文
WIKI_BLOCK_MAX = 1600
# 句末回溯窗口：切点最多往回退这么多字去找句号，找不到就硬切
WIKI_BACKTRACK = 400
# 在块边界切分时，至少要有这么多字才值得单独成页；
# 否则（比如标题行只有几个字）就把这块和下一块合起来，再在块内回溯切，
# 避免产出「一整页只有一个标题」这种废页。
_MIN_BLOCK_SPLIT = 400

_IMAGE_MARK = "data:image"
_SENTENCE_END = "。！？；!?;"
_LINE_BREAK = "\n"

# Windows 非法文件名字符（与 kb_ingest/render.py:51 口径一致）
_INVALID_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# frontmatter 里用于区分"整篇知识页"与"块知识页"的字段（0 = 整篇）
FRONTMATTER_BLOCK_KEY = "块序号"

# YAML 里需要加引号的字符（含反引号，用 \x60 写，避免源码里出现裸反引号）
_QUOTE_CHARS = ":{}[],&*?|>-<>=!%@'\"\x60"


@dataclass
class WikiPageBlock:
    """一个知识页（整篇或一块）。

    属性：
      seq          —— 块序号；0 表示整篇（原文 <= WIKI_PAGE_MAX），1..N 表示第 N 块；
      text         —— 页面正文，原文连续子串（折叠了内联图片 base64），不做任何改写；
      heading_path —— 页面开头的标题路径（页面标题 > 章节链），给人看上下文；
      start_line   —— 正文起始行号（源文件行号，1 起始）；
      end_line     —— 正文结束行号（含）；
      image_lines  —— 本页里出现过内联图片的源文件行号列表。
    """

    seq: int
    text: str
    heading_path: str
    start_line: int
    end_line: int
    image_lines: list[int] = field(default_factory=list)

    @property
    def is_whole(self) -> bool:
        """是否"整篇一页"（未切分）。"""
        return self.seq == 0


def safe_filename(name: str) -> str:
    """把标题/文件名清洗成合法的 Windows 文件名（不含扩展名）。

    口径与 kb_ingest/render.py 的 _safe_filename 一致：非法字符换下划线，
    去掉首尾空格与结尾的点（Windows 上结尾的点会静默丢失）。
    """
    cleaned = _INVALID_FILENAME.sub("_", name or "").strip().strip(".")
    return cleaned or "未命名"


def page_filename(rel_path: str, seq: int) -> str:
    """知识页文件名：整篇（块序号 0）叫 <原文件名>.md，块序号 N 的页叫 <原文件名>·NN.md。"""
    stem = safe_filename(Path(rel_path).stem)
    return f"{stem}.md" if seq == 0 else f"{stem}·{seq:02d}.md"


def _char_offsets(lines: list[str]) -> list[int]:
    """每行起始字符偏移（长度 = 行数 + 1，最后一项是全文长度）。"""
    offsets = [0]
    total = 0
    for line in lines:
        total += len(line)
        offsets.append(total)
    return offsets


def _line_index(offsets: list[int], pos: int) -> int:
    """字符偏移 → 行下标（0 起始）。pos 落在某行内时返回该行。"""
    if pos <= 0:
        return 0
    return max(0, bisect.bisect_right(offsets, pos) - 1)


def _backtrack_cuts(flat: str, lo: int, hi: int, limit: int, backtrack: int) -> list[int]:
    """把 [lo, hi) 超长文本切成若干页，返回每页的结束偏移（不含 hi）。

    先取 lo + limit 作上界，再往回退最多 backtrack 字找句末标点或换行；
    找不到就硬切在上界（宁可断在句中，也不让页面超上限）。
    """
    cuts: list[int] = []
    cur = lo
    while hi - cur > limit:
        upper = cur + limit
        floor = max(cur + 1, upper - backtrack)
        cut = -1
        for pos in range(upper, floor - 1, -1):
            ch = flat[pos - 1]
            if ch in _SENTENCE_END or ch == _LINE_BREAK:
                cut = pos
                break
        if cut <= cur:
            cut = upper
        cuts.append(cut)
        cur = cut
    return cuts


def _block_heading_paths(blocks: list, doc_title: str) -> list[str]:
    """给每个块算标题路径（与 kb_chunker._make_chunk 的拼法一致）。"""
    paths: list[str] = []
    stack: list[tuple[int, str]] = []
    for block in blocks:
        if block["kind"] == "heading":
            while stack and stack[-1][0] >= block["level"]:
                stack.pop()
            stack.append((block["level"], heading_text(block)))
        parts = [text for _level, text in stack]
        if parts and (parts[0] == doc_title or parts[0].startswith(doc_title)):
            parts = parts[1:]
        paths.append(" > ".join([doc_title] + parts) if parts else doc_title)
    return paths


def build_wiki_blocks(
    doc: ParsedDoc,
    *,
    page_max: int = WIKI_PAGE_MAX,
    block_max: int = WIKI_BLOCK_MAX,
    backtrack: int = WIKI_BACKTRACK,
) -> list[WikiPageBlock]:
    """把一篇笔记切成知识页列表。

    参数 doc：kb_parser 解析出的 ParsedDoc（需要 body_lines / body_start_line / title）；
    参数 page_max：正文不超过它整篇一页（默认 3000）；
    参数 block_max：单块上限（默认 1600）；
    参数 backtrack：句末回溯窗口（默认 400 字）。
    返回：WikiPageBlock 列表；空页/无正文返回空列表；未切分时只有一个 seq=0 的页。
    """
    if doc.is_empty or not doc.body_lines:
        return []

    folded = [fold_inline_images(line) for line in doc.body_lines]
    flat = "".join(folded)
    if not flat.strip():
        return []

    blocks = split_blocks(folded, doc.body_start_line)
    if not blocks:
        return []

    offsets = _char_offsets(folded)
    base = doc.body_start_line
    paths = _block_heading_paths(blocks, doc.title)

    def _make(seq: int, lo: int, hi: int, heading_path: str) -> WikiPageBlock:
        first = _line_index(offsets, lo)
        last = _line_index(offsets, max(lo, hi - 1))
        img_lines = [
            base + i for i in range(first, last + 1)
            if _IMAGE_MARK in doc.body_lines[i]
        ]
        return WikiPageBlock(
            seq=seq,
            text=flat[lo:hi],
            heading_path=heading_path,
            start_line=base + first,
            end_line=base + last,
            image_lines=img_lines,
        )

    # 规则 1：正文不超过门槛 → 整篇一页（块序号 0）
    if len(flat) <= page_max:
        return [_make(0, 0, len(flat), paths[0] if paths else doc.title)]

    # 规则 2：按块边界聚合到 block_max；单块自身超限时退到句末回溯切
    block_starts = [offsets[b["start_line"] - base] for b in blocks]
    cuts: list[int] = []
    lo = 0
    i = 0
    n = len(blocks)
    while i < n:
        hi = block_starts[i + 1] if i + 1 < n else len(flat)
        if hi - lo <= block_max:
            i += 1
            continue
        block_start = block_starts[i]
        if lo < block_start:
            span = block_start - lo
            # 块边界优先，但只在"够长又没超上限"时才用它切页：
            #   太短（< 400）不值得单独成页，跳过边界让回溯切把它带走；
            #   span 正常不会超过 block_max（上一个块的结束点通过过长度检查），
            #   这一条是防御：真超了就走回溯切，绝不能切出超限巨页。
            if _MIN_BLOCK_SPLIT <= span <= block_max:
                cuts.append(block_start)
                lo = block_start
                continue
        pieces = _backtrack_cuts(flat, lo, hi, block_max, backtrack)
        cuts.extend(pieces)
        lo = pieces[-1] if pieces else hi
        i += 1

    bounds = [0] + cuts + [len(flat)]
    pages: list[WikiPageBlock] = []
    seq = 0
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end <= start:
            continue
        seq += 1
        idx = bisect.bisect_right(block_starts, start) - 1
        pages.append(_make(seq, start, end, paths[max(0, idx)]))
    return pages


def plan_pages(doc: ParsedDoc, **kwargs) -> list[WikiPageBlock]:
    """build_wiki_blocks 的语义化别名：先规划要落哪些页。"""
    return build_wiki_blocks(doc, **kwargs)


def _yaml_str(value: str) -> str:
    """frontmatter 里的字符串值：含特殊字符就加双引号并转义。"""
    if not value:
        return '""'
    if any(ch in value for ch in _QUOTE_CHARS):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return value


def _related_targets(text: str, candidates: dict[str, str] | None, title: str) -> list[str]:
    """扫正文里提到了哪些枢纽页（概念/实体），返回目标正名（按命中顺序去重）。

    W18：只取命中清单，**不改写正文**。知识页正文是原文逐字副本（ENTERPRISE-SCALE-PLAN
    第 9 条、SPEC.md 的「知识页=逐字副本」红线），把 [[目标|原词]] 插进正文就等于
    改了原文——证据一落到知识页就会带出方括号。所以这里借 render.linkify_text 的
    边界/占位符规则跑一遍，只留 picked，渲染时把链接放到页末「## 关联」段。
    参数 title：本页标题，命中它自己时跳过（防自链）。
    """
    if not candidates:
        return []
    from kb_ingest.render import linkify_text  # 延迟导入：render 依赖 schema，靠后引入避免包初始化顺序问题

    picked: list[str] = []
    linkify_text(text, candidates, exclude=title, picked=picked)
    return picked


def render_page(page: WikiPageBlock, doc: ParsedDoc, *, prev_title: str = "", next_title: str = "",
                link_candidates: dict[str, str] | None = None,
                related_out: list[str] | None = None) -> str:
    """把一个知识页渲染成 markdown 文本（frontmatter + 正文 + 关联段 + 上下段双链）。

    参数 prev_title / next_title：同源文件里上一块 / 下一块的页面标题，
    空字符串表示没有（整篇页或首尾块）。双链用来顺链接连续读下去。
    参数 link_candidates：{写法: 目标页正名}（W18，已按长度降序）；正文提到哪些枢纽页，
    就在页末「## 关联」段列出 [[目标]] 双链——正文一个字都不动（逐字副本红线）。
    """
    title = Path(page_filename(doc.rel_path, page.seq)).stem
    lines = [
        "---",
        "generated: true",
        "类型: 知识页",
        f"标题: {_yaml_str(title)}",
        f"源文件: {_yaml_str(doc.rel_path)}",
        f"起止行: {page.start_line}-{page.end_line}",
        f"{FRONTMATTER_BLOCK_KEY}: {page.seq}",
        f"标题路径: {_yaml_str(page.heading_path)}",
        "图片位置: [" + ", ".join(str(x) for x in page.image_lines) + "]",
    ]
    if prev_title:
        lines.append(f"上一段: {_yaml_str('[[' + prev_title + ']]')}")
    if next_title:
        lines.append(f"下一段: {_yaml_str('[[' + next_title + ']]')}")
    # 正文本身已以 H1 开头（整篇页保留原文档大标题）时不再加一个，否则一页两个 H1
    first_line = next((ln for ln in page.text.splitlines() if ln.strip()), "")
    lines.extend(["---", ""])
    if not first_line.lstrip().startswith("# "):
        lines.extend([f"# {title}", ""])
    if page.seq:
        lines.append(f"> 源文件 {doc.rel_path} 第 {page.start_line}-{page.end_line} 行")
        lines.append("")
    lines.append(page.text.rstrip())
    lines.append("")
    related = _related_targets(page.text, link_candidates, title)
    if related:
        if related_out is not None:
            related_out.extend(related)
        lines.append("## 关联")
        lines.append("")
        lines.append(" ".join(f"[[{target}]]" for target in related))
        lines.append("")
    nav = []
    if prev_title:
        nav.append(f"← 上一段 [[{prev_title}]]")
    if next_title:
        nav.append(f"下一段 [[{next_title}]] →")
    if nav:
        lines.append(" / ".join(nav))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _prune_stale(target_dir: Path, written: set[str]) -> int:
    """删掉"上次生成过、这次没再生成"的知识页，返回删了几个。

    为什么必须删：切块阈值一改（3000/1600 一变），旧的块页就和新的重叠，
    同一段文字会出现在两个页面里，证据核对的"逐字还原"也立刻不成立。
    只删带 generated: true 与 类型: 知识页 的文件，用户手写的东西永不碰。
    """
    removed = 0
    for path in sorted(target_dir.glob("*.md")):
        if path.name in written:
            continue
        try:
            head = path.read_text(encoding="utf-8", errors="replace")[:400]
        except OSError:
            continue
        if "generated: true" in head and "类型: 知识页" in head:
            path.unlink()
            removed += 1
    return removed


def write_knowledge_pages(
    docs: list[ParsedDoc],
    out_dir: Path,
    *,
    page_max: int = WIKI_PAGE_MAX,
    block_max: int = WIKI_BLOCK_MAX,
    backtrack: int = WIKI_BACKTRACK,
    prune: bool = True,
    link_candidates: dict[str, str] | None = None,
) -> dict:
    """把多篇笔记的知识页写进 <out_dir>/知识页/，返回统计。

    参数 out_dir：产物根目录（通常是 <源库>/_wiki）；本函数只写 知识页/ 子目录。
    参数 prune：写完删掉本次没生成的旧知识页（默认开，见 _prune_stale）；
    参数 link_candidates：{写法: 目标页正名}（W18）；传了就按正文命中给每页补「## 关联」段，
                          正文不动（逐字副本红线），链接总数记在 stats["links"]；
    返回：{"docs", "pages", "blocks", "whole", "removed", "links"}。
    """
    target_dir = Path(out_dir) / "知识页"
    target_dir.mkdir(parents=True, exist_ok=True)
    stats = {"docs": 0, "pages": 0, "blocks": 0, "whole": 0, "removed": 0, "links": 0}
    for doc in docs:
        pages = build_wiki_blocks(doc, page_max=page_max, block_max=block_max, backtrack=backtrack)
        if not pages:
            continue
        stats["docs"] += 1
        titles = [Path(page_filename(doc.rel_path, p.seq)).stem for p in pages]
        for i, page in enumerate(pages):
            prev_title = titles[i - 1] if i > 0 else ""
            next_title = titles[i + 1] if i + 1 < len(pages) else ""
            related: list[str] = []
            text = render_page(page, doc, prev_title=prev_title, next_title=next_title,
                               link_candidates=link_candidates, related_out=related)
            stats["links"] += len(related)
            (target_dir / page_filename(doc.rel_path, page.seq)).write_text(text, encoding="utf-8")
            stats["pages"] += 1
            if page.seq == 0:
                stats["whole"] += 1
            else:
                stats["blocks"] += 1
    if prune:
        written = {
            page_filename(doc.rel_path, p.seq)
            for doc in docs
            for p in build_wiki_blocks(doc, page_max=page_max, block_max=block_max, backtrack=backtrack)
        }
        stats["removed"] = _prune_stale(target_dir, written)
    return stats
