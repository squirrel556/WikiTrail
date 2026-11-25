# -*- coding: utf-8 -*-
# ============== 模块名称：kb_tables（Markdown 表格 → HTML）==============
"""把 Markdown 管道表格转成 HTML 再入库，并保证表格不被切片拆开。

为什么要转：
  1. 管道表格在纯文本里全靠「|」分隔，抽句时整行会变成一句话——实测答案里出现过
     「[[中国移动]][[智能客服系统]]项目需求规格说明书 客户 | [[中国移动]]通信集团有限公司 |」
     这种没人读得下去的句子；
  2. HTML 的 <tr>/<td> 边界让下游能还原成「列：值」的可读句子，也能让界面直接渲染；
  3. 表格仍是一段文本，FTS 与向量都照吃（FTS 入库前用 strip_tags 取纯文本，免得把
     table/td 这类标签词也建进索引）。

行号约定：**一行原文对应一行 HTML**（表头那一行内联 <table><thead>…<tbody>，最后一行内联
</tbody></table>），这样切片后的行号范围仍能回原文核对。
"""

import html as _html
import re

# TABLE_LINE_RE：管道表格的一行（首尾都有竖线，或形如 | a | b |
TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
# SEPARATOR_CELL_RE：分隔行的单元格，如 --- / :---: / -------
SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")
# TAG_RE：任意 HTML 标签
TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
# INLINE_IMAGE_RE：内联图片（转 HTML 前去掉，Base64 会撑爆单元格）
INLINE_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
# WIKILINK_RE：[[目标]] 或 [[目标|别名]]
WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
# HTML_ROW_RE / HTML_CELL_RE / HTML_TABLE_RE：还原表格用
HTML_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.S)
HTML_CELL_RE = re.compile(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", re.S)
HTML_TABLE_RE = re.compile(r"<table\b.*?</table>", re.S)


def split_row(line: str) -> list:
    """把一行管道表格拆成单元格；[[目标|别名]] 与行内代码里的竖线不算分隔符。"""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells, buf, i = [], [], 0
    in_link = in_code = False
    while i < len(s):
        if not in_code and s.startswith("[[", i):
            in_link = True
            buf.append("[[")
            i += 2
            continue
        if in_link and s.startswith("]]", i):
            in_link = False
            buf.append("]]")
            i += 2
            continue
        ch = s[i]
        if ch == "`" and not in_link:
            in_code = not in_code
        if ch == "|" and not in_link and not in_code:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def is_separator_row(cells: list) -> bool:
    """分隔行（| --- | :--: |）判定。"""
    return bool(cells) and all(SEPARATOR_CELL_RE.match(c or "") for c in cells)


def _cell_text(cell: str) -> str:
    """单元格转可读文本：去图片、双链只留显示名、去掉加粗标记。"""
    s = INLINE_IMAGE_RE.sub("", cell)
    s = WIKILINK_RE.sub(lambda m: (m.group(2) or m.group(1)).strip(), s)
    s = s.replace("**", "").replace("__", "").strip()
    s = s.strip("`").strip()
    return s


def convert_table(run_lines: list) -> list:
    """把一段表格原始行（首行表头、第二行分隔）转成 HTML 行列表；非法表格返回 []。"""
    rows = [split_row(line) for line in run_lines]
    if len(rows) < 2 or not is_separator_row(rows[1]):
        return []
    header, body = rows[0], rows[2:]

    def th(cell):
        return "<th>%s</th>" % _html.escape(_cell_text(cell))

    def td(cell):
        return "<td>%s</td>" % _html.escape(_cell_text(cell))

    head = "".join(th(c) for c in header)
    if not body:
        return ["<table><thead><tr>%s</tr></thead></table>" % head]
    out = ["<table><thead><tr>%s</tr></thead><tbody>" % head]
    for row in body:
        row = list(row) + [""] * max(0, len(header) - len(row))
        out.append("<tr>%s</tr>" % "".join(td(c) for c in row))
    out[-1] += "</tbody></table>"
    return out


def block_html(text: str):
    """把一个内容块的原文转成 HTML 文本。

    返回 (text, converted)：converted=True 表示块里至少有一张合法表格被转换过，
    调用方据此把该块标成 table（切片时整块不拆）。
    """
    lines = text.splitlines(keepends=True)
    out, i, converted = [], 0, False
    while i < len(lines):
        if TABLE_LINE_RE.match(lines[i]):
            j = i
            while j < len(lines) and TABLE_LINE_RE.match(lines[j]):
                j += 1
            run = [line.rstrip("\r\n") for line in lines[i:j]]
            html_lines = convert_table(run)
            if html_lines:
                out.extend(line + "\n" for line in html_lines)
                converted = True
                i = j
                continue
        out.append(lines[i])
        i += 1
    return "".join(out), converted


def has_table(text: str) -> bool:
    return "<table" in (text or "")


def table_rows(text: str) -> list:
    """从 HTML 片段里取出表格：返回 [表头单元格列表, 行1, 行2, ...]（无表返回 []）。"""
    m = HTML_TABLE_RE.search(text or "")
    if not m:
        return []
    rows = []
    for row_html in HTML_ROW_RE.findall(m.group(0)):
        cells = [_html.unescape(TAG_RE.sub("", c)).strip() for c in HTML_CELL_RE.findall(row_html)]
        rows.append(cells)
    return rows


def strip_tags(text: str) -> str:
    """HTML → 纯文本：单元格用「｜」连接、行内换行，供 FTS 建索引与界面展示。"""
    if not text:
        return ""
    s = re.sub(r"</t[hd]>\s*<t[hd]\b[^>]*>", " ｜ ", text)
    s = s.replace("</tr>", "\n").replace("<br />", "\n").replace("<br/>", "\n")
    s = TAG_RE.sub(" ", s)
    s = _html.unescape(s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return "\n".join(line.strip() for line in s.splitlines() if line.strip())
