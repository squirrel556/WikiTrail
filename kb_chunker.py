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

from dataclasses import dataclass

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
    cur_lines = []  # 当前内容块累积的 (行号, 原文行)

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

    for offset, line in enumerate(body_lines):
        abs_line = body_start_line + offset  # 原文件绝对行号
        # 代码块围栏行：归入当前内容块，且围栏内的 # 行不当标题
        if FENCE_RE.match(line):
            in_fence = not in_fence
            cur_lines.append((abs_line, line))
            continue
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
    text = "".join(b["text"] for b in blocks)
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


def _split_block_by_lines(block: dict, limit: int) -> list:
    """超长单块（长列表/大表格）按行边界二次拆分，每片不超过 limit 字符。

    保证每一行完整（不在行中间截断）；单行超过 limit 时该行独立成片（无法再拆）。
    返回：块字典列表（结构与原块相同）。
    """
    lines = block["text"].splitlines(keepends=True)
    pieces = []
    cur = []
    cur_len = 0
    for line in lines:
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


def _emit_blocks(blocks: list, path: list, doc_title: str, out: list,
                 section_max: int = CHUNK_SECTION_MAX,
                 paragraph_max: int = CHUNK_PARAGRAPH_MAX):
    """把一组连续块按长度阈值聚合成片段，追加到 out 列表。

    聚合规则：
      - 总长 <= CHUNK_SECTION_MAX：整组一个片段；
      - 否则按块顺序累积，尽量接近 CHUNK_SECTION_MAX 但不超；
      - 单块超过 CHUNK_PARAGRAPH_MAX：先收尾当前片段，该块按行边界二次拆分。
    """
    total = sum(len(b["text"]) for b in blocks)
    if total <= section_max:
        out.append(_make_chunk(blocks, path, doc_title))
        return

    acc = []
    acc_len = 0
    for b in blocks:
        if len(b["text"]) > paragraph_max:
            # 超长单块：当前累积先收尾，再按行拆分该块
            if acc:
                out.append(_make_chunk(acc, path, doc_title))
                acc = []
                acc_len = 0
            for piece in _split_block_by_lines(b, paragraph_max):
                out.append(_make_chunk([piece], path, doc_title))
            continue
        if acc and acc_len + len(b["text"]) > section_max:
            out.append(_make_chunk(acc, path, doc_title))
            acc = []
            acc_len = 0
        acc.append(b)
        acc_len += len(b["text"])
    if acc:
        out.append(_make_chunk(acc, path, doc_title))


# ============== 主切片函数 ==============

def build_chunks(doc: ParsedDoc, options: dict = None) -> list:
    """对一篇笔记做结构感知切片，返回 Chunk 列表。

    参数 doc：kb_parser 解析出的 ParsedDoc（需含 body_lines / headings 等字段）。
    返回：Chunk 列表（seq 从 0 连续编号）；空页无正文，返回空列表。

    切片流程：
      1. 正文很短（<= CHUNK_PAGE_MAX）：整页一个片段；
      2. 否则按「层级 <= CHUNK_SECTION_SPLIT_LEVEL 的标题」划分主章节；
      3. 章节内若还有更深的子标题且超长，先按子标题再分组；
      4. 仍超长则按块（自然段/列表/表格）聚合，超长单块按行拆分。
    """
    options = options or {}
    strategy = options.get("strategy", "auto")
    target_chars = int(options.get("target_chars", 800))
    target_chars = max(400, min(1600, target_chars))
    section_max = target_chars
    paragraph_max = max(1200, min(2400, target_chars * 2))

    if doc.is_empty or not doc.body_lines:
        return []

    blocks = _split_blocks(doc.body_lines, doc.body_start_line)
    if not blocks:
        return []

    # 规则 1：很短的笔记整页作为检索单元
    total_chars = sum(len(b["text"]) for b in blocks)
    if strategy == "auto" and total_chars <= min(CHUNK_PAGE_MAX, target_chars):
        chunks = [_make_chunk(blocks, [], doc.title)]
        for i, c in enumerate(chunks):
            c.seq = i
        return chunks

    # 规则 2：按主标题（层级 <= CHUNK_SECTION_SPLIT_LEVEL）划分章节
    sections = []   # 每节：{'path': [标题文字链], 'blocks': [...]}
    stack = []      # 标题栈：(层级, 标题文字)，用于拼装标题路径
    cur = None
    for b in blocks:
        if b["kind"] == "heading":
            # 出栈到层级更高的标题之下，维护「标题路径」的父子关系
            while stack and stack[-1][0] >= b["level"]:
                stack.pop()
            stack.append((b["level"], _heading_text(b)))
            if b["level"] <= CHUNK_SECTION_SPLIT_LEVEL:
                # 主章节边界：开启新章节
                cur = {"path": [t for _, t in stack], "blocks": []}
                sections.append(cur)
        if cur is None:
            # 标题前的引导段落：自成一节
            cur = {"path": [], "blocks": []}
            sections.append(cur)
        cur["blocks"].append(b)

    chunks = []
    for sec in sections:
        sec_total = sum(len(b["text"]) for b in sec["blocks"])
        if sec_total <= section_max:
            _emit_blocks(sec["blocks"], sec["path"], doc.title, chunks, section_max, paragraph_max)
            continue

        # 规则 3：章节超长，先看内部是否有更深子标题，有则按子标题分组
        has_sub = any(
            b["kind"] == "heading" and b["level"] > CHUNK_SECTION_SPLIT_LEVEL
            for b in sec["blocks"]
        )
        if has_sub:
            groups = []   # 每组：{'path': [...], 'blocks': [...]}
            sub_stack = []
            gcur = {"path": list(sec["path"]), "blocks": []}
            groups.append(gcur)
            for b in sec["blocks"]:
                if b["kind"] == "heading" and b["level"] > CHUNK_SECTION_SPLIT_LEVEL:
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
            # 规则 4/5：按块聚合，超长单块按行拆分
            _emit_blocks(grp["blocks"], grp["path"], doc.title, chunks, section_max, paragraph_max)

    for i, c in enumerate(chunks):
        c.seq = i
    return chunks
