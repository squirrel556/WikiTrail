# -*- coding: utf-8 -*-
# ============== 模块名称：kb_chunker（Markdown 结构感知切片器）==============
# 模块名由来：kb = knowledge base（知识库），chunker = 切片器（把长文切成检索单元的组件），
# chunk（切片/片段）是检索领域的常用术语，指作为检索单元的文本块。
# 本模块把一篇笔记按 Markdown 结构切成检索单元（片段），规则（对应切片策略要求）：
#   1. 很短、主题单一的笔记整页作为一个片段；
#   2. 有多个主题/标题的长笔记按标题章节拆分；
#   3. 章节仍过长再按自然段（以空行分隔的块）拆分；
#   4. 列表、表格、连续步骤是同一个「块」，绝不从中间截断；
#   5. 超长单块（长列表/大表格）按行边界二次拆分，每片重复携带标题路径；
#   6. 不按固定字符数硬切，标题上下文（标题路径）始终随片段携带。
# 每个片段保留：文件路径（在上层入库时关联）、页面标题、标题路径、片段序号、原文行号范围。

import re
from dataclasses import dataclass

import kb_tables
from kb_parser import FENCE_RE, HEADING_RE, ParsedDoc, clean_display_text


# ============== 切片长度参数（单位：字符，可按需要调整）==============

# CHUNK_PAGE_MAX：整页阈值。去掉 frontmatter 后正文不超过该长度、且结构简单的笔记，
# 整页作为单一检索单元（很短、主题单一的笔记不强行拆散）。
CHUNK_PAGE_MAX = 1000

# CHUNK_SECTION_MAX：章节阈值。单个标题章节超过该长度时，继续向下拆分。
# 取值依据：本知识库知识页的章节（一句话总结/核心要点等）多在数百字符内，
# 1200 字符留出余量，同时保证片段对后续 embedding 模型输入长度友好。
CHUNK_SECTION_MAX = 1200

# CHUNK_SECTION_SPLIT_LEVEL：主分节的标题层级。层级 <= 该值的标题开启新章节
# （本库知识页用一级标题 + 二级小节组织，二级即主要章节边界）。
CHUNK_SECTION_SPLIT_LEVEL = 2

# CHUNK_PARAGRAPH_MAX：单块阈值。一个自然段/列表/表格本身超过该长度时，
# 按行边界二次拆分（不从行中间截断，保持每一行完整）。
CHUNK_PARAGRAPH_MAX = 2000

# CHUNK_OVERLAP：相邻片段的文字重叠量（字符）。
# 为什么要有重叠：一句话被切在片段边界上时，两个片段各拿到半句，谁都检索不出完整语义。
# 留 150 字符（约一到两句）的重叠，让边界附近的内容在两个片段里都完整出现。
# 代价是索引里有一部分重复文字，这是检索领域的常规取舍。
CHUNK_OVERLAP = 150

# CHUNK_LOGIC_VERSION：切块逻辑本身的版本号。改了切块行为（新增/修改分块规则、
# 表格处理、重叠规则……）就必须 +1。
# 为什么需要它：build() 是增量更新，文件 mtime/size 没变就整批跳过，
# 于是「切块代码改好了、重建索引，结果一个块都没变」——2026-11-25 撞到过：
# 修好重叠污染后重建，库里的 1904 个脏片段原样留着，只能手删库才重切。
# 把它并进 _chunk_signature()，代码一改就自动整体重切，不用记得删库。
CHUNK_LOGIC_VERSION = 2

# 句末标点：拆超长段落时优先在这些字符后面下刀，而不是数够字数就切。
_SENTENCE_END = "。！？；!?;\n"

# 内联图片的 base64 数据。两种写法都要认：
#   1. Markdown 图片语法：![图片2](data:image/webp;base64,xxxx)
#   2. 裸 data URI：data:image/webp;base64,xxxx（笔记里被截断的残留）
# 为什么必须处理（实测撞出来的）：一篇正文 5 千字的笔记，因为内联了 3 张图，
# 被切出 300 个片段，其中 290 多个是 `8AcgBMAEMARAAgAG...` 这种编码碎片。
# 这些片段进索引就是纯噪音，检索时还会被召回。
_MD_IMAGE_RE = re.compile(r"!\[[^\]\n]{0,120}\]\(\s*data:image/[^)\n]*\)", re.IGNORECASE)
_BARE_DATA_RE = re.compile(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]{80,}", re.IGNORECASE)

# 折叠后用的占位符。按 4 个字符参与长度统计（用户要求「算作几个字」），
# 既不会撑出片段，也保留了「这里原本有张图」的位置信息。
IMAGE_PLACEHOLDER = "〔图片〕"


def _fold_inline_images(text: str) -> str:
    """把内联图片的 base64 数据折成占位符，其余文字原样保留。

    为什么在切片阶段折、而不在解析阶段删：
      原文文件一个字都不改，行号仍然对得上（替换只发生在同一行内，不改行数），
      引用点开原文照样能核对。折的只是"切片单元里的长度"，不是原文。
    """
    if "data:image" not in text:
        return text
    text = _MD_IMAGE_RE.sub(IMAGE_PLACEHOLDER, text)
    return _BARE_DATA_RE.sub(IMAGE_PLACEHOLDER, text)


# ============== 数据结构定义 ==============

@dataclass
class Chunk:
    """检索单元（片段）。名称由来：chunk = 大块/片段，检索系统的最小检索单元。

    属性：
      seq          —— 片段在本篇笔记内的序号（0 起始，按原文顺序）；
      heading_path —— 标题路径（如 「页面标题 > 一句话总结」），把标题上下文随片段携带；
      start_line   —— 片段起始行号（原文件行号，1 起始，用于回链核验原文位置）；
      end_line     —— 片段结束行号（含）；
      text         —— 片段原文（不改写、不摘要，保留原始 Markdown 文本）。
    """
    seq: int
    heading_path: str
    start_line: int
    end_line: int
    text: str


# ============== 内部辅助函数 ==============

def _split_blocks(body_lines: list, body_start_line: int) -> list:
    """把正文切成结构块。

    块的类型：
      heading —— 标题行（单独成块，携带层级）；
      para    —— 内容块：连续的非空、非标题行（段落、列表、表格、连续步骤），
                以空行或标题为界，整体保留不拆开。
    参数 body_lines：正文行列表；body_start_line：正文第一行行号（1 起始）。
    返回：块字典列表，每块含 kind、level（仅标题块）、text、start_line、end_line。
    """
    blocks = []
    in_fence = False
    cur_lines = []   # 当前内容块累积的 (行号, 原文行)
    cur_table = []   # 当前表格块累积的 (行号, 原文行)

    def _flush():
        # 名称由来：flush = 把缓冲区内容写出去。把累积的内容块收尾成一个 para 块。
        if cur_lines:
            text = "".join(line for _, line in cur_lines)
            blocks.append({
                "kind": "para",
                "level": 0,
                "text": text,
                "start_line": cur_lines[0][0],
                "end_line": cur_lines[-1][0],
            })
            cur_lines.clear()

    def _flush_table():
        # 表格单独成块：kind=table 的块在 _emit_blocks 里整块不拆，
        # 文本在这里就转成 HTML（一行原文对应一行 HTML，行号不漂移）。
        if cur_table:
            raw = "".join(line for _, line in cur_table)
            text, converted = kb_tables.block_html(raw)
            blocks.append({
                "kind": "table" if converted else "para",
                "level": 0,
                "text": text,
                "start_line": cur_table[0][0],
                "end_line": cur_table[-1][0],
            })
            cur_table.clear()

    for offset, line in enumerate(body_lines):
        abs_line = body_start_line + offset  # 原文件绝对行号
        # 代码块围栏行：归入当前内容块，且围栏内的 # 行不当标题、| 行不当表格
        if FENCE_RE.match(line):
            _flush_table()
            in_fence = not in_fence
            cur_lines.append((abs_line, line))
            continue
        if not in_fence and kb_tables.TABLE_LINE_RE.match(line):
            _flush()
            cur_table.append((abs_line, line))
            continue
        _flush_table()
        if not in_fence:
            m = HEADING_RE.match(line)
            if m:
                _flush()
                blocks.append({
                    "kind": "heading",
                    "level": len(m.group(1)),
                    "text": line.strip(),
                    "start_line": abs_line,
                    "end_line": abs_line,
                })
                continue
        if line.strip() == "":
            # 空行是块分隔符，不归入内容块（片段文本里不携带块间空行）
            _flush()
            continue
        cur_lines.append((abs_line, line))
    _flush_table()
    _flush()
    return blocks


def _heading_text(block: dict) -> str:
    """从标题块中取出标题文字（去掉 # 号，并去掉表情符号与 [[双链]] 标记），供标题路径拼装使用。

    清洗规则与 kb_parser 的标题清洗一致（用户要求标题不带表情包）；
    片段 text 字段仍保留原文，回链核验不受影响。
    """
    m = HEADING_RE.match(block["text"])
    raw = m.group(2).strip() if m else block["text"].strip()
    return clean_display_text(raw)


def _make_chunk(blocks: list, path: list, doc_title: str) -> Chunk:
    """把若干连续块拼成一个片段（seq 稍后统一编号，这里先置 0）。

    参数 blocks：连续的块列表；path：标题文字列表（标题路径）；doc_title：页面标题。
    """
    # 块之间补一个换行：原来直接 "".join，标题和正文会粘成「## 关键数据无。」，
    # 引用回链时读不出结构，FTS 也把标题和正文当成一个词。
    text = "\n".join(b["text"].rstrip("\r\n") for b in blocks)
    # 标题路径：页面标题 + 章节标题链；若章节链首项与页面标题重复则去重。
    # 部分笔记的一级标题写作「标题> 一句话描述」（标题与描述同一行），
    # 清洗后仍以页面标题开头，故用「等于或以页面标题开头」判断重复。
    parts = list(path)
    if parts and (parts[0] == doc_title or parts[0].startswith(doc_title)):
        parts = parts[1:]
    heading_path = " > ".join([doc_title] + parts) if parts else doc_title
    return Chunk(
        seq=0,
        heading_path=heading_path,
        start_line=blocks[0]["start_line"],
        end_line=blocks[-1]["end_line"],
        text=text,
    )


def _split_long_text(text: str, limit: int) -> list[str]:
    """把一段超长文本切成若干片，每片不超过 limit，且尽量落在句末。

    参数 text：要切的文本（通常是一整段没有换行的长段落）；
    参数 limit：单片上限字符数。
    返回：切好的文本片列表。

    为什么不能直接按字数切：一整段 3,000 字的正文按 800 字硬切，
    会在句子中间下刀，切出「模型被迫用一组权重去概」这种半句，检索时两边都读不通。

    做法：先按 limit 取一个大致位置，再往前找最近的句末标点（最多回退到 limit 的 60%）。
    找不到句末才硬切，保证不会因为一句话特别长而无限回退。
    """
    out: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        if start + limit >= n:
            out.append(text[start:])
            break
        floor = start + int(limit * 0.6)          # 最多回退到这里的下一刀不能再往前
        cut = -1
        for i in range(start + limit - 1, floor - 1, -1):
            if text[i] in _SENTENCE_END:
                cut = i + 1
                break
        if cut <= start:
            cut = start + limit                    # 整段没有句末标点，只能硬切
        out.append(text[start:cut])
        start = cut
    return out


def _split_block_by_lines(block: dict, limit: int) -> list:
    """超长单块按行边界二次拆分，每片不超过 limit 字符。

    保证每一行完整（不在行中间截断）；**单行超长时先按句末切**，
    避免一整段正文被硬切成半句。
    返回：块字典列表（结构与原块相同）。
    """
    lines = block["text"].splitlines(keepends=True)
    pieces = []
    cur = []
    cur_len = 0
    for line in lines:
        if len(line) > limit:
            # 单行就超过上限：当前累积先收尾，这一行按句子切
            if cur:
                pieces.append((cur, cur_len))
                cur = []
                cur_len = 0
            for seg in _split_long_text(line, limit):
                pieces.append(([seg], len(seg)))
            continue
        if cur and cur_len + len(line) > limit:
            pieces.append((cur, cur_len))
            cur = []
            cur_len = 0
        cur.append(line)
        cur_len += len(line)
    if cur:
        pieces.append((cur, cur_len))

    out = []
    line_no = block["start_line"]
    for piece_lines, _ in pieces:
        out.append({
            "kind": "para",
            "level": 0,
            "text": "".join(piece_lines),
            "start_line": line_no,
            "end_line": line_no + len(piece_lines) - 1,
        })
        line_no += len(piece_lines)
    return out


def _join_chunks(a: Chunk, b: Chunk) -> Chunk:
    """把相邻两个片段拼成一个（前后顺序由调用方保证）。

    拼接口只补一个换行，不删原文、不改写；heading_path 取正文更长的那一侧——
    读者要知道"这段字属于哪一节"，而给下文做引子的空标题行不该抢走归属。
    行号取两者的包络。
    """
    left = a.text if a.text.endswith("\n") else a.text + "\n"
    body = a if len(a.text) >= len(b.text) else b
    return Chunk(
        seq=a.seq,
        heading_path=body.heading_path,
        start_line=min(a.start_line, b.start_line),
        end_line=max(a.end_line, b.end_line),
        text=left + b.text,
    )


def _merge_short(chunks: list, merge_min: int, limit: int) -> list:
    """把过短的片段并进邻居，返回新列表（不改动传入的 chunks）。

    碎片从哪来：规则 3「标题结构优先于长度」让「## 📊 关键数据」这种只有标题
    没有正文的小节、以及「# 标题 + > 一句话总结」的页首摘要各自成块。实测当前库
    169 块里 64 块不足 150 字、38% 低于 150，这类块单独被召回时几乎不带证据，
    还白占一个候选位。

    三条同时成立才合并：
      1. 自身长度 < merge_min 才算碎片（此时还没加尾部重叠，量的是自己的正文）；
      2. 优先并进**后一块**（页首摘要、空标题行都是给下文做引子的）；
         并进后一块会超过 limit 时，改并进**前一块**；
      3. 两边都放不下就原样保留——宁可留一个碎片，也不许单块超过上限。

    这里只并"短块"，所以不会把「### 周一」「### 周二」这种长兄弟节揉在一起
    （用户明确反对那种混读）；同一碎片链会反复合并到不再变短为止。
    """
    if merge_min <= 0 or len(chunks) < 2:
        return list(chunks)
    out = list(chunks)
    changed = True
    while changed and len(out) > 1:
        changed = False
        i = 0
        while i < len(out):
            cur = out[i]
            if len(cur.text) >= merge_min:
                i += 1
                continue
            if i + 1 < len(out) and len(cur.text) + len(out[i + 1].text) <= limit:
                out[i] = _join_chunks(cur, out[i + 1])
                del out[i + 1]
                changed = True
                continue
            if i > 0 and len(out[i - 1].text) + len(cur.text) <= limit:
                out[i - 1] = _join_chunks(out[i - 1], cur)
                del out[i]
                changed = True
                continue
            i += 1
    return out


def _apply_overlap(chunks: list, overlap: int = CHUNK_OVERLAP) -> None:
    """给相邻片段加上尾部重叠（原地修改）。

    为什么在最后统一加，而不是切的时候就带上：
      切的时候每个片段还不知道自己前后是谁；等全部切完再补，
      逻辑只有一处，也不会影响"按标题分节"的规则。

    行号处理：重叠部分来自上一片段，所以新片段的 start_line 按重叠行数前移，
    但不越过上一片段的起点（否则会指向上一节的标题）。
    """
    if overlap <= 0:
        return
    for i in range(1, len(chunks)):
        prev, cur = chunks[i - 1], chunks[i]
        if not prev.text or not cur.text:
            continue
        start = len(prev.text) - overlap
        # 重叠不许切进表格：窗口只要碰到上一片段里的任何一张表，这一对就干脆不加重叠。
        # 原来的做法是「从最后一张表的结尾之后取」——只用 tail 窗口内的 <table 判断，
        # 于是上一片段以表格正文（<tr>…）结尾时看不出来，半张表被整段贴进下一片段，
        # 实测把企业库 672 个片段污染成了以「<tr><td>」开头的假表格片段。
        if any(m.end() > start for m in kb_tables.HTML_TABLE_RE.finditer(prev.text)):
            continue
        tail = prev.text[start:]
        nl = tail.find("\n")             # 只取整行，避免从半句开始
        if nl >= 0:
            tail = tail[nl + 1:]
        if not tail.strip():
            continue
        cur.text = tail + cur.text
        cur.start_line = max(prev.start_line, cur.start_line - tail.count("\n"))


def _emit_blocks(blocks: list, path: list, doc_title: str, out: list,
                 section_max: int = CHUNK_SECTION_MAX,
                 paragraph_max: int = CHUNK_PARAGRAPH_MAX):
    """把一组连续块按长度阈值聚合成片段，追加到 out 列表。

    聚合规则：
      - 总长 <= CHUNK_SECTION_MAX：整组一个片段；
      - 否则按块顺序累积，尽量接近 CHUNK_SECTION_MAX 但不超；
      - 单块超过 CHUNK_PARAGRAPH_MAX：先收尾当前片段，该块按行边界二次拆分。
    """
    # 拼接时块之间要多一个换行（见 _make_chunk），量长度时一并算上：
    # 少算这几行，最后一块就会踩着上限多出几个字。
    total = sum(len(b["text"].rstrip("\r\n")) for b in blocks) + max(0, len(blocks) - 1)
    if total <= section_max:
        out.append(_make_chunk(blocks, path, doc_title))
        return

    acc = []
    acc_len = 0
    for b in blocks:
        b_len = len(b["text"].rstrip("\r\n"))
        if b["kind"] == "table":
            # 表格永不拆：整块自成一个片段，哪怕超过 target_chars（要求「识别表格不能切」）
            if acc:
                out.append(_make_chunk(acc, path, doc_title))
                acc = []
                acc_len = 0
            out.append(_make_chunk([b], path, doc_title))
            continue
        if len(b["text"]) > paragraph_max:
            # 超长单块：先按行拆。若当前累积只是标题行，就让它跟着第一片走——
            # 否则会切出「## 长节」这种 5 字孤块：既不是证据，正文还丢了归属。
            room = max(200, paragraph_max - acc_len)
            pieces = _split_block_by_lines(b, room)
            if acc and all(x["kind"] == "heading" for x in acc):
                out.append(_make_chunk(acc + [pieces[0]], path, doc_title))
                pieces = pieces[1:]
            elif acc:
                out.append(_make_chunk(acc, path, doc_title))
            acc = []
            acc_len = 0
            for piece in pieces:
                out.append(_make_chunk([piece], path, doc_title))
            continue
        sep = 1 if acc else 0
        if acc and acc_len + sep + b_len > section_max:
            out.append(_make_chunk(acc, path, doc_title))
            acc = []
            acc_len = 0
            sep = 0
        acc.append(b)
        acc_len += sep + b_len
    if acc:
        out.append(_make_chunk(acc, path, doc_title))


# ============== 主切片函数 ==============

def build_chunks(doc: ParsedDoc, options: dict = None, stats: dict = None) -> list:
    """对一篇笔记做结构感知切片，返回 Chunk 列表。

    参数 doc：kb_parser 解析出的 ParsedDoc（需含 body_lines / headings 等字段）。
    参数 stats：可选的口袋字典。传进来时会写入 stats["section_lens"]（本文件的原始节长，
      合并前、未加重叠），供 build() 汇总成体检用的分节分布。
      为什么要单独交出去：体检原来是从 chunks 按 heading_path 反推节长，可 merge_min 会把
      短节并进邻居、target 又改变分组，量到的其实是「块」；于是推荐值自我指涉——按 550 建完
      推 1000，按 1000 建完推 1200，一路往上棘轮。原始节长只由标题结构和 split_level 决定，
      与 target / merge_min 无关，拿它当体检输入，同一份原文无论怎么调参算出来的推荐值都一样。
    返回：Chunk 列表（seq 从 0 连续编号）；空页无正文，返回空列表。

    切片流程：
      1. 正文很短（<= CHUNK_PAGE_MAX）：整页一个片段；
      2. 否则按「层级 <= split_level 的标题」划分主章节（split_level 由体检推荐，默认 2）；
      3. 章节内若还有更深的子标题且超长，先按子标题再分组；
      4. 仍超长则按块（自然段/列表/表格）聚合，超长单块按行拆分。
    """
    options = options or {}
    strategy = options.get("strategy", "auto")
    target_chars = int(options.get("target_chars", 800))
    target_chars = max(400, min(1600, target_chars))
    # 上限就是上限：单块正文不得超过 target_chars。
    # 这里原来写的是 paragraph_max = max(1200, min(2400, target_chars * 2))，
    # 等于给"单个自然段"开了 2~3 倍的后门：target=800 时一段 1,600 字的正文原样成块，
    # 再叠上 150 字重叠就成了 1,986 字的块（实测当前库最长块就是它），上限形同虚设。
    # 现在段落上限 = 上限本身，超长的段落在 _split_block_by_lines 里按句末/行边界切开。
    section_max = target_chars
    paragraph_max = section_max
    # 章节切分层级 split_level（1~3）：体检推荐的"切到第几级标题"。
    # 这个选项以前只被写进 meta、从来没有被读——面板能填但切块不认，推荐值等于摆设。
    # 未传或非法时退回模块常量，老库行为不变。
    try:
        split_level = int(options.get("split_level", CHUNK_SECTION_SPLIT_LEVEL))
    except (TypeError, ValueError):
        split_level = CHUNK_SECTION_SPLIT_LEVEL
    split_level = max(1, min(3, split_level))

    if doc.is_empty or not doc.body_lines:
        return []

    # 内联图片的 base64 先折成「〔图片〕」：一行几个字符，不再撑出几百个编码碎片。
    # 只影响切片单元的长度，原文文件不动，行号也不变。
    body_lines = [_fold_inline_images(line) for line in doc.body_lines]
    blocks = _split_blocks(body_lines, doc.body_start_line)
    if not blocks:
        return []

    # 规则 1：很短的笔记整页作为检索单元
    total_chars = sum(len(b["text"]) for b in blocks)
    if strategy == "auto" and total_chars <= min(CHUNK_PAGE_MAX, target_chars):
        # 短页整页成块，但它照样是一个「节」——体检要算上它，否则小笔记多的库分节统计会漏一截。
        if stats is not None:
            stats.setdefault("section_lens", []).append(total_chars)
        chunks = [_make_chunk(blocks, [], doc.title)]
        for i, c in enumerate(chunks):
            c.seq = i
        return chunks

    # 规则 2：按主标题（层级 <= split_level）划分章节
    sections = []   # 每节：{'path': [标题文字链], 'blocks': [...]}
    stack = []      # 标题栈：(层级, 标题文字)，用于拼装标题路径
    cur = None
    for b in blocks:
        if b["kind"] == "heading":
            # 出栈到层级更高的标题之下，维护「标题路径」的父子关系
            while stack and stack[-1][0] >= b["level"]:
                stack.pop()
            stack.append((b["level"], _heading_text(b)))
            if b["level"] <= split_level:
                # 主章节边界：开启新章节
                cur = {"path": [t for _, t in stack], "blocks": []}
                sections.append(cur)
        if cur is None:
            # 标题前的引导段落：自成一节
            cur = {"path": [], "blocks": []}
            sections.append(cur)
        cur["blocks"].append(b)

    # 体检口径：记下每节在「合并前、无重叠」时的原始长度（含节内标题行）。
    if stats is not None:
        stats.setdefault("section_lens", []).extend(
            sum(len(b["text"]) for b in sec["blocks"]) for sec in sections
        )

    chunks = []
    for sec in sections:
        # 规则 3：**标题结构优先于长度**。
        # 只要这一节里有子标题（层级 > split_level），就按子标题分组切开，
        # 不再等"超长才拆"。
        #
        # 为什么改（用户明确要求「有父子标题就按父子标题切」）：
        #   原逻辑是 sec_total <= section_max 就整节合成一片，于是
        #   「## 第二周」下面三个「### 周一/周二/周三」会被揉成一个片段。
        #   检索命中其中某一天时，召回的是整周内容，回答里就会混进别的天。
        #   标题是作者自己划的语义边界，比任何长度阈值都可靠，不该被长度规则覆盖。
        has_sub = any(
            b["kind"] == "heading" and b["level"] > split_level
            for b in sec["blocks"]
        )
        if has_sub:
            groups = []   # 每组：{'path': [...], 'blocks': [...]}
            sub_stack = []
            gcur = {"path": list(sec["path"]), "blocks": []}
            groups.append(gcur)
            for b in sec["blocks"]:
                if b["kind"] == "heading" and b["level"] > split_level:
                    # 新子标题开启新组，标题路径在章节路径基础上追加
                    while sub_stack and sub_stack[-1][0] >= b["level"]:
                        sub_stack.pop()
                    sub_stack.append((b["level"], _heading_text(b)))
                    gcur = {
                        "path": sec["path"] + [t for _, t in sub_stack],
                        "blocks": [],
                    }
                    groups.append(gcur)
                gcur["blocks"].append(b)
        else:
            groups = [sec]

        for grp in groups:
            # 规则 4/5：组内按自然段聚合，超长单块按句末/行边界拆
            _emit_blocks(grp["blocks"], grp["path"], doc.title, chunks, section_max, paragraph_max)

    # 规则 6：碎片合并。标题优先会切出「只有标题没有正文」的小块，
    # 它们检索时几乎不带证据，所以把短于 merge_min 的块并进邻居（见 _merge_short）。
    # merge_min=0 表示不合并（旧行为），老库和未体检过的库不受影响。
    merge_min = max(0, min(600, int(options.get("merge_min", 0) or 0)))
    chunks = _merge_short(chunks, merge_min, section_max)

    for i, c in enumerate(chunks):
        c.seq = i
    # 相邻片段加尾部重叠：边界上的句子在两个片段里都完整，检索不会两头落空
    _apply_overlap(chunks)
    return chunks
