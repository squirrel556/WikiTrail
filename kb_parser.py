# -*- coding: utf-8 -*-
# ============== 模块名称：kb_parser（Markdown 笔记解析器）==============
# 模块名由来：kb = knowledge base（知识库），parser = 解析器（把文本解析成结构化数据的工具）。
# 本模块负责把一篇 Obsidian Markdown 笔记解析成结构化的 ParsedDoc 对象，包括：
#   - Frontmatter（YAML 前置元数据区）
#   - 标题层级（ATX 风格的 # 标题）及行号
#   - 标签（frontmatter 的 tags 属性 + 正文内联 #标签）
#   - Obsidian 双链（[[链接]] / [[链接|别名]] / [[链接#锚点]] / ![[嵌入]]）
#   - 空文件识别（区分空概念/实体页与有正文的页面）
# 全程只读原文件，不做任何写回。

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from kb_config import classify_note_type


# ============== 数据结构定义 ==============

@dataclass
class Heading:
    """标题节点。字段名由来：heading 即 Markdown 标题（# 号开头的行）。

    属性：
      level   —— 标题层级（1~6，对应 # 的个数）；
      text    —— 标题文字（去掉 # 号和前后空白）；
      line_no —— 标题所在的原文行号（1 起始，便于回链核验原文位置）。
    """
    level: int
    text: str
    line_no: int


@dataclass
class Wikilink:
    """Obsidian 双链节点。字段名由来：wikilink（wiki 链接），是 Obsidian 用 [[...]] 表示的页间链接。

    属性：
      raw_target     —— 链接方括号内的原始目标文本（如 「概念/Agent」 或 「Agent」）；
      target_name    —— 规范化后的目标名（去掉 .md 后缀，取路径末段），用于解析到具体文件；
      target_path    —— 规范化后的目标路径（保留目录前缀，去掉 .md 后缀），用于精确路径匹配；
      anchor         —— 标题锚点（[[页名#标题]] 中 # 后面的部分），可为空；
      alias          —— 显示别名（[[页名|别名]] 中 | 后面的部分），可为空；
      line_no        —— 链接所在原文行号（1 起始）；
      is_embed       —— 是否为嵌入语法 ![[...]]（Obsidian 用 ! 前缀把目标内容嵌入当前页）；
      in_frontmatter —— 是否出现在 Frontmatter 属性区（如 所属专题: [[Agent]]），
                        报告中把 frontmatter 双链与正文双链分开统计，方便判断断链来源。
    """
    raw_target: str
    target_name: str
    target_path: str
    anchor: Optional[str]
    alias: Optional[str]
    line_no: int
    is_embed: bool
    in_frontmatter: bool


@dataclass
class ParsedDoc:
    """单篇笔记的解析结果。字段名由来：ParsedDoc = Parsed Document（已解析的文档）。

    属性：
      rel_path           —— 相对 vault 根目录的相对路径（/ 分隔）；
      abs_path           —— 绝对路径，供回链核验时直接打开原文件；
      title              —— 页面标题（优先级：frontmatter 的 title 属性 > 第一个一级标题 > 文件名）；
      note_type          —— 笔记类型（知识页/概念/实体/目录/原始笔记）；
      frontmatter        —— YAML 前置元数据解析出的字典（无 frontmatter 时为空字典）；
      tags               —— 标签列表（frontmatter tags + 正文内联标签，已去掉 # 前缀并去重）；
      headings           —— 标题列表（含层级与行号，保留原文顺序）；
      links              —— 双链列表（含行号与上下文标记）；
      is_empty           —— 是否为空文件（去掉 frontmatter 后没有实质正文）；
      content_hash       —— 全文内容的 SHA-256 哈希（十六进制），用于增量更新时确认内容是否真的变化；
      mtime              —— 文件修改时间（Unix 时间戳，float）；
      size               —— 文件字节大小；
      frontmatter_end_line —— frontmatter 区结束的行号（无 frontmatter 时为 0），
                            便于后续切片时定位正文起点；
      body_lines         —— 正文原始行列表（去掉 frontmatter 后的部分，含换行符），
                            供结构感知切片（kb_chunker）使用；
      body_start_line    —— 正文第一行在原文件中的行号（1 起始），切片定位原文位置的基准；
      parse_error        —— 解析异常信息（正常解析时为 None），出现异常也不中断整体索引。
    """
    rel_path: str
    abs_path: str
    title: str
    note_type: str
    frontmatter: dict = field(default_factory=dict)
    tags: list = field(default_factory=list)
    headings: list = field(default_factory=list)
    links: list = field(default_factory=list)
    is_empty: bool = False
    content_hash: str = ""
    mtime: float = 0.0
    size: int = 0
    frontmatter_end_line: int = 0
    body_lines: list = field(default_factory=list)
    body_start_line: int = 1
    parse_error: Optional[str] = None


# ============== 正则表达式定义 ==============

# WIKILINK_RE：匹配 Obsidian 双链 [[目标]]、[[目标|别名]]、[[目标#锚点]]、[[目标#锚点|别名]]，
# 以及嵌入形式 ![[目标]]。名称由来：wikilink = wiki 链接。
# 正则说明：!?\[\[ ... \]\]，中间不允许出现方括号（Obsidian 链接本身不含方括号）。
WIKILINK_RE = re.compile(r"(!?)\[\[([^\[\]]+?)\]\]")

# HEADING_RE：匹配 ATX 风格标题（1~6 个 # 号 + 空格 + 标题文字）。名称由来：ATX 是一种 Markdown 标题格式的代称。
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")

# INLINE_TAG_RE：匹配正文内联标签（如 #Agent、#小红书运营）。
# 名称由来：tag = 标签。负向后顾 (?<![\w#/\\]) 避免误匹配：
#   - 标题行的 # 号（后面单独处理）；
#   - 链接 URL 片段（如 https://x.com/#frag）里的 #；
#   - 连续多个 # 中的后一个 #。
INLINE_TAG_RE = re.compile(r"(?<![\w#/\\])#([A-Za-z0-9_\-/\u4e00-\u9fff]+)")

# FENCE_RE：匹配代码块围栏（``` 或 ~~~ 开头的行）。名称由来：fence = 围栏，代码块的起止标记。
# 代码块内的 [[链接]]、#标签 不应被解析为双链或标签。
FENCE_RE = re.compile(r"^\s*(```|~~~)")

# EMOJI_RE：匹配表情符号（emoji）。名称由来：emoji 即表情符号的日语借词。
# 覆盖范围：杂项符号 2600-27BF、几何形状 2B00-2BFF、表情扩展 1F000-1FAFF、
# 变体选择符 FE0F（让符号显示为彩色表情的修饰符）、零宽连接符 200D（组合型 emoji 的胶水）。
# 用户要求：标题中的表情符号（表情包）要去掉，索引中保留纯文字标题。
EMOJI_RE = re.compile(
    "[\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\U0001F000-\U0001FAFF]+"
)

# FM_KEY_KEEP_RE：frontmatter 键名归一化时保留的字符（中日韩文字、英文字母、数字、下划线）。
# 本知识库的 frontmatter 键名带 emoji 前缀（如 「📌 页面标题」「🏷️ 关键标签」），
# 归一化时把这些装饰字符去掉，方便用统一的名字查找属性。
FM_KEY_KEEP_RE = re.compile(r"[^0-9A-Za-z_\u4e00-\u9fff]+")

# FM_TITLE_KEYS / FM_TAG_KEYS：归一化后用于识别「标题」「标签」属性的键名集合。
# 中英文写法都兼容（title / 页面标题 / 标题；tags / tag / 标签 / 关键标签）。
FM_TITLE_KEYS = {"title", "标题", "页面标题"}
FM_TAG_KEYS = {"tags", "tag", "标签", "关键标签"}

# FM_SUMMARY_KEYS：归一化后用于识别「摘要」类属性的键名集合。
# 名称由来：summary = 摘要。作用是给索引库 files.summary 列提供「优先取 frontmatter 描述」的取值口径，
# 中英文写法都兼容（description / summary / 摘要 / 简介 / 描述 / 简述）。
FM_SUMMARY_KEYS = {"description", "summary", "摘要", "简介", "描述", "简述"}

# SUMMARY_MAX_CHARS：摘要最大字数（120 字）。
# 名称由来：max chars = 最大字符数。摘要只用于候选页面的简短说明，过长会挤占决策提示词。
SUMMARY_MAX_CHARS = 120


# ============== 内部辅助函数 ==============

def _normalize_fm_key(key) -> str:
    """归一化 frontmatter 键名：去掉 emoji 前缀、空格等装饰字符。

    参数 key：frontmatter 原始键名（如 「📌 页面标题」）。
    返回：归一化后的键名（如 「页面标题」），便于用统一集合 FM_TITLE_KEYS / FM_TAG_KEYS 查找。
    """
    return FM_KEY_KEEP_RE.sub("", str(key))


def strip_wikilink_markup(text: str) -> str:
    """把文字中的 [[双链]] 标记还原为纯文字（导出函数，供索引模块消歧匹配时复用）。

    规则：[[目标]] -> 目标；[[目标|别名]] -> 别名（别名是显示文本）；[[目标#锚点]] -> 目标。
    参数 text：可能含双链标记的文本（如标题 「28天[[Agent]]开发学习计划」）。
    返回：纯文字（如 「28天Agent开发学习计划」）。
    """
    def _repl(m):
        inner = m.group(2)
        if "|" in inner:
            return inner.split("|", 1)[1]
        return inner.split("#", 1)[0]

    return WIKILINK_RE.sub(_repl, text)


def clean_display_text(text: str) -> str:
    """清洗显示文本：去掉双链标记（还原为纯文字）再去掉表情符号（导出函数）。

    名称由来：display text = 展示用文本。索引中存储的标题/标题层级文字统一用本函数清洗，
    满足「标题的表情包要去掉」的要求；原文位置由行号保留，回链核验不受影响。
    参数 text：原始文本。返回：清洗后的文本（首尾空白已去除）。
    """
    return EMOJI_RE.sub("", strip_wikilink_markup(text)).strip()


def extract_frontmatter_summary(frontmatter: dict) -> str:
    """从 frontmatter 中提取摘要文字（导出函数，供摘要生成复用）。

    名称由来：extract = 提取，frontmatter summary = 前置元数据里的摘要。
    做法：遍历 frontmatter 的键值对，先用 _normalize_fm_key 去掉 emoji 前缀与装饰字符，
    命中 FM_SUMMARY_KEYS 且值是非空字符串时，返回清洗后的文字（去双链标记、去表情符号）。
    参数 frontmatter：parse_markdown 解析出的 frontmatter 字典。
    返回：摘要文字；没有描述类属性时返回空字符串。
    """
    for raw_key, value in frontmatter.items():
        # 键名归一化后再匹配，兼容「📝 description」「📌 简介」这类带装饰前缀的写法
        if _normalize_fm_key(raw_key) not in FM_SUMMARY_KEYS:
            continue
        if not isinstance(value, str):
            continue
        cleaned = clean_display_text(value)
        if cleaned:
            return cleaned
    return ""


# MARKDOWN_LINK_RE：匹配 Markdown 行内链接与图片语法，形如 [文字](地址) 或 ![说明](地址)。
# 名称由来：link = 链接。摘要里保留链接语法会让文字变得嘈杂，生成摘要前先整段去掉。
MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\([^)]*\)")


def build_doc_summary(doc) -> str:
    """为文档生成一句摘要（纯代码，不调用大模型）。

    名称由来：build = 构建，doc summary = 文档摘要。
    取值优先级（与用户要求一致）：
      1. frontmatter 的描述类属性（description / summary / 摘要 / 简介 / 描述 / 简述）；
      2. 否则取正文首段前 120 字。
    为什么要跳过开场骨架：正文首段若是标题行、代码块、表格或分隔线，直接截取只会得到
    「# 项目名称」「| 字段 | 值 |」这类无信息量文字，因此跳过这些行，取第一个真正的段落。
    参数 doc：kb_parser.ParsedDoc 实例（读取 frontmatter 与 body_lines 两个属性）。
    返回：摘要文字（最多 SUMMARY_MAX_CHARS 字，超长时末尾加省略号）；取不到时返回空字符串。
    """
    fm_summary = extract_frontmatter_summary(doc.frontmatter)
    if fm_summary:
        return fm_summary[:SUMMARY_MAX_CHARS]

    parts = []
    total = 0
    for raw_line in doc.body_lines:
        line = raw_line.strip()
        if not line:
            # 空行代表段落结束：已经收集到内容就收工，否则继续向下找第一段
            if parts:
                break
            continue
        # 跳过开场骨架行：标题、代码块围栏、表格行、图片、分割线
        if (line.startswith("#") or line.startswith("```") or line.startswith("|")
                or line.startswith("![") or re.fullmatch(r"[-*_]{3,}", line)):
            if parts:
                break
            continue
        text = clean_display_text(line)
        text = re.sub(r"^[\s>*\-+]+", "", text)          # 去掉引用符号与列表符号
        text = MARKDOWN_LINK_RE.sub("", text)            # 去掉行内链接与图片
        text = re.sub(r"[`*_]+", "", text).strip()       # 去掉强调与代码标记
        if not text:
            if parts:
                break
            continue
        parts.append(text)
        total += len(text)
        if total >= SUMMARY_MAX_CHARS:
            break

    summary = " ".join(parts).strip()
    if len(summary) > SUMMARY_MAX_CHARS:
        summary = summary[:SUMMARY_MAX_CHARS] + "…"
    return summary


def _normalize_target(raw_target: str) -> tuple:
    """规范化双链目标，拆出「目标路径」和「目标名」。

    参数 raw_target：方括号内的原始目标文本。
    返回：(target_path, target_name)
      target_path —— 去掉 .md 后缀、统一 / 分隔的完整目标路径；
      target_name —— 目标路径的最后一段（Obsidian 解析 [[...]] 时以文件名匹配为主）。

    例：「概念/Agent.md」 -> target_path='概念/Agent'，target_name='Agent'
        「Agent」        -> target_path='Agent'，target_name='Agent'
    """
    target = raw_target.strip().replace("\\", "/")
    # 去掉 .md / .markdown 后缀（Obsidian 允许带后缀书写链接）
    for suffix in (".md", ".markdown"):
        if target.lower().endswith(suffix):
            target = target[: -len(suffix)]
            break
    # 取路径末段作为目标名
    name = target.split("/")[-1]
    return target, name


def _extract_frontmatter(lines: list) -> tuple:
    """提取 YAML Frontmatter（Obsidian 的前置元数据区）。

    Frontmatter 是文件开头由两行 --- 包裹的 YAML 区块，存放标题、标签、所属专题等属性。
    参数 lines：按行拆分的文件内容列表。
    返回：(frontmatter 字典, frontmatter 结束行号（1 起始，指第二条 --- 所在行）)
    无 frontmatter 时返回 ({}, 0)。

    解析失败（YAML 格式错误）时返回 ({}，结束行号)，不抛异常，保证单文件异常不影响整体索引。
    """
    if not lines or lines[0].strip() != "---":
        return {}, 0
    # 找第二条 --- 作为结束标记
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            yaml_text = "".join(lines[1:i])
            try:
                data = yaml.safe_load(yaml_text)
                # yaml.safe_load 是 PyYAML 库的安全加载方法（不执行任意 Python 对象构造）
                if isinstance(data, dict):
                    return data, i + 1  # 行号 1 起始，i 是 0 起始下标
                return {}, i + 1
            except yaml.YAMLError:
                # YAML 格式错误：放弃 frontmatter 内容，但行号照常返回，正文解析不受影响
                return {}, i + 1
    # 没有第二条 ---，视为没有 frontmatter
    return {}, 0


def _extract_tags(frontmatter: dict, body_lines: list) -> list:
    """提取标签：frontmatter 的 tags 属性 + 正文内联 #标签。

    参数 frontmatter：frontmatter 字典；body_lines：正文行列表。
    返回：去重后的标签列表（已去掉 # 前缀，保持出现顺序）。
    """
    tags = []

    def _add(tag: str):
        # 名称由来：add = 添加。去 # 前缀、去空白，空标签与重复标签不加入。
        t = tag.strip().lstrip("#").strip()
        if t and t not in tags:
            tags.append(t)

    # frontmatter 中的标签属性（键名带 emoji 前缀，先归一化再匹配 FM_TAG_KEYS）：
    # 值可能写作列表（tags: [a, b] 或 - a 换行 - b），也可能写作逗号/顿号分隔字符串（如 「🏷️ 关键标签」）
    for raw_key, fm_value in frontmatter.items():
        if _normalize_fm_key(raw_key) not in FM_TAG_KEYS:
            continue
        if isinstance(fm_value, list):
            for t in fm_value:
                _add(str(t))
        elif isinstance(fm_value, str):
            # 按中英文逗号、顿号、分号切分（标签内部可能含空格如 Hermes Agent，故不按空格切）
            for t in re.split(r"[,,，、;；]+", fm_value):
                _add(t)

    # 正文内联标签：跳过代码块和标题行（标题行的 # 是标题标记，不是标签）
    in_fence = False
    for line in body_lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.lstrip().startswith("#"):
            # 标题行不提取内联标签，避免把标题标记误判为标签
            continue
        for m in INLINE_TAG_RE.finditer(line):
            _add(m.group(1))

    return tags


def _extract_wikilinks(lines: list, frontmatter_end_line: int) -> list:
    """提取全文（含 frontmatter 区）中的 Obsidian 双链。

    参数 lines：按行拆分的文件内容；frontmatter_end_line：frontmatter 结束行号（用于标注链接是否在 frontmatter 内）。
    返回：Wikilink 对象列表（保持出现顺序）。
    注意：代码块内的 [[...]] 不算双链，会被跳过。
    """
    links = []
    in_fence = False
    for i, line in enumerate(lines):
        line_no = i + 1  # 行号 1 起始
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in WIKILINK_RE.finditer(line):
            is_embed = m.group(1) == "!"
            inner = m.group(2)
            # 先按 | 拆出别名（[[目标|别名]]），再按第一个 # 拆出锚点（[[目标#锚点]]）
            if "|" in inner:
                link_part, alias = inner.split("|", 1)
            else:
                link_part, alias = inner, None
            if "#" in link_part:
                target_raw, anchor = link_part.split("#", 1)
            else:
                target_raw, anchor = link_part, None
            target_path, target_name = _normalize_target(target_raw)
            links.append(Wikilink(
                raw_target=target_raw.strip(),
                target_name=target_name,
                target_path=target_path,
                anchor=anchor.strip() if anchor else None,
                alias=alias.strip() if alias else None,
                line_no=line_no,
                is_embed=is_embed,
                in_frontmatter=(frontmatter_end_line > 0 and line_no <= frontmatter_end_line),
            ))
    return links


def _extract_headings(body_lines: list, body_start_line: int) -> list:
    """提取正文中的标题层级。

    参数 body_lines：正文行列表；body_start_line：正文起始行号（1 起始）。
    返回：Heading 对象列表。代码块内的 # 行不算标题。
    """
    headings = []
    in_fence = False
    for offset, line in enumerate(body_lines):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = HEADING_RE.match(line)
        if m:
            level = len(m.group(1))  # # 的个数即标题层级
            # 标题文字清洗：去掉表情符号与 [[双链]] 标记（用户要求标题不要表情包），
            # 原文位置由行号保留，回链核验不受影响
            text = clean_display_text(m.group(2))
            headings.append(Heading(level=level, text=text, line_no=body_start_line + offset))
    return headings


# ============== 主解析函数 ==============

def parse_markdown(abs_path: Path, rel_path: str) -> ParsedDoc:
    """解析一篇 Markdown 笔记，返回 ParsedDoc 结构化结果。

    参数 abs_path：文件绝对路径（Path 对象）；rel_path：相对 vault 根目录的相对路径。
    返回：ParsedDoc 对象。读取或解析出错时 parse_error 字段记录异常信息，其余字段尽量填充。

    解析步骤：
      1. 读取文件字节并计算 SHA-256 内容哈希（增量更新的可靠依据）；
      2. 解码为 UTF-8 文本（Obsidian 笔记统一是 UTF-8），按行拆分；
      3. 提取 frontmatter、标题、标签、双链；
      4. 判断是否为空文件（去掉 frontmatter 后没有实质正文）；
      5. 组装 ParsedDoc。
    """
    # 先取文件的修改时间与大小，供增量更新做快速比较
    stat = abs_path.stat()
    mtime = stat.st_mtime
    size = stat.st_size

    doc = ParsedDoc(
        rel_path=rel_path.replace("\\", "/"),
        abs_path=str(abs_path),
        title=Path(rel_path).stem,
        note_type=classify_note_type(rel_path),
        mtime=mtime,
        size=size,
    )

    try:
        raw = abs_path.read_bytes()
        # SHA-256：密码学哈希算法，把任意长度内容映射为 64 位十六进制指纹，
        # 内容有一点变化指纹就完全不同，适合判断文件内容是否真的被修改。
        doc.content_hash = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        lines = text.splitlines(keepends=True)

        # 步骤 1：frontmatter
        frontmatter, fm_end_line = _extract_frontmatter(lines)
        doc.frontmatter = frontmatter
        doc.frontmatter_end_line = fm_end_line

        # 步骤 2：正文（去掉 frontmatter 区之后的部分）
        body_lines = lines[fm_end_line:]
        body_start_line = fm_end_line + 1  # 正文第一行的行号（1 起始）
        doc.body_lines = body_lines
        doc.body_start_line = body_start_line

        # 步骤 3：标题 / 标签 / 双链
        doc.headings = _extract_headings(body_lines, body_start_line)
        doc.tags = _extract_tags(frontmatter, body_lines)
        # 双链从全文提取（frontmatter 里的 [[专题]] 类双链也是有效的关联线索）
        doc.links = _extract_wikilinks(lines, fm_end_line)

        # 步骤 4：空文件判定。去掉 frontmatter 后，只要有任何一行非空白内容就算有正文。
        # 空概念页/空实体页正是靠这一条被识别出来，从而不参与内容召回、不作为答案证据。
        doc.is_empty = all(line.strip() == "" for line in body_lines)

        # 步骤 5：标题确定。优先级：frontmatter 的标题属性（title/页面标题/标题）> 第一个一级标题 > 文件名（stem）。
        # 标题统一用 clean_display_text 清洗（去表情符号、去 [[双链]] 标记），满足用户「标题不要表情包」的要求。
        fm_title = None
        for raw_key, fm_value in frontmatter.items():
            if _normalize_fm_key(raw_key) in FM_TITLE_KEYS and isinstance(fm_value, str) and fm_value.strip():
                fm_title = fm_value
                break
        if fm_title is not None:
            doc.title = clean_display_text(fm_title)
        else:
            h1 = next((h for h in doc.headings if h.level == 1), None)
            if h1 is not None:
                doc.title = h1.text  # 标题在 _extract_headings 中已清洗
        # 兜底：清洗后标题可能变空（原标题只有表情符号），此时回退为文件名主干
        if not doc.title:
            doc.title = Path(rel_path).stem

    except Exception as exc:  # noqa: BLE001 —— 单文件异常只记录，不中断整体索引流程
        doc.parse_error = f"{type(exc).__name__}: {exc}"

    return doc
