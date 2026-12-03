# -*- coding: utf-8 -*-
# ============== 工具：架构树生成（扫描仓库 → 树状图）==============
# 为什么要有：架构图手画必然过时。这个工具每次从磁盘扫真实文件，
# 模块说明直接取每个 .py 的模块 docstring 首句——改代码时顺手改 docstring，
# 架构图就跟着更新，不需要有人记得去改一张手绘图。
#
# 输出两段（Markdown）：
#   1. ASCII 树：文件层级 + 首行说明，适合贴在文档里
#   2. Mermaid 图：两条流水线的模块依赖，适合在 GitHub 上直接渲染
#
# 用法：
#   python -m tools.arch_tree            # 打印到终端
#   python -m tools.arch_tree --out docs/ARCHITECTURE.md

from __future__ import annotations

import argparse
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 手写补充说明：只给「没有注释头」的模块用。
# 为什么允许例外：架构图要能看懂，不能因为某个文件没写注释就留空。
# 每次手补一个新文件就该顺手给它加注释头，这里的条目应当越来越少。
MANUAL_NOTES = {
    "navigator.py": "多跳导航状态机（DAG 三问：够不够 / 值不值 / 读哪页）",
    "calls.py": "决策模型一次性调用入口（kb_wiki 与 kb_agent 共用）",
}

# 参与架构树的目录（顶层模块单独列）。tests/tools 不画——它们不是运行时架构。
PACKAGES = ["kb_ingest", "kb_retrieval", "kb_search", "kb_core"]
TOP_LEVEL = ["kb_web.py", "kb_wiki.py", "kb_wiki_search.py"]

# 两条流水线（写死在工具里是刻意的：这是架构共识，不是扫描结果）
PIPELINES = {
    "建库 / Wiki 线": [
        ("kb_ingest/candidates.py", "抽候选词（jieba + 新词发现）"),
        ("kb_ingest/aggregate.py", "聚合计数与上下文"),
        ("kb_ingest/refine.py", "LLM 精筛 keep/reject + 归并（含领域先验）"),
        ("kb_ingest/generate.py", "生成枢纽页正文（综述/要点/链接说明）"),
        ("kb_ingest/render.py", "渲染 Markdown + 双链"),
        ("kb_ingest/blocks.py", "长文切块 → 知识页"),
        ("kb_ingest/index_table.py", "写索引（pages/alias_index/blocks/topology + 重复页闸门）"),
    ],
    "检索 / 问答": [
        ("kb_retrieval/navigator.py", "多跳导航（DAG 三问：够不够/值不值/读哪页）"),
        ("kb_retrieval/answerer.py", "证据组装与作答（引用校验）"),
        ("kb_retrieval/evidence_expand.py", "证据回补原文片段"),
        ("kb_search/retrieve.py", "RAG 线四路召回"),
        ("kb_search/fuse.py", "融合与重排"),
    ],
}


def _first_doc_line(path: Path) -> str:
    """取模块说明的第一句。

    这个项目的说明主要写在文件头的注释块里：
        # ============== 模块名称：answerer（作答与引用校验）==============
        # 模块名由来：answer = 回答。……
    不是 docstring。所以先读注释头，再退回 ast docstring。
    """
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""

    head = text.splitlines()[:12]
    title = ""
    for line in head:
        s = line.strip()
        if s.startswith("#"):
            body = s.lstrip("#").strip().strip("=").strip()
            if body.startswith("模块名称") or body.startswith("模块名由来"):
                # 「模块名称：answerer（作答与引用校验）」→ 取括号里的中文
                if "（" in body and "）" in body:
                    title = body[body.index("（") + 1: body.index("）")]
                elif "：" in body:
                    title = body.split("：", 1)[1].strip()
                if title:
                    return title[:60]

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ""
    doc = ast.get_docstring(tree) or ""
    for line in doc.splitlines():
        line = line.strip().lstrip("=").strip()
        if not line or line.startswith("模块名称"):
            continue
        return line[:60]
    return MANUAL_NOTES.get(path.name, "")


def build_tree() -> str:
    lines = ["```text", "WikiTrail/", "│"]
    lines.append("├── kb_ingest/            # 建库：笔记 → 枢纽页 + 索引")
    for path in sorted((ROOT / "kb_ingest").glob("*.py")):
        if path.name == "__init__.py":
            continue
        lines.append(f"│   ├── {path.name:<20} {_first_doc_line(path)}")

    lines.append("├── kb_retrieval/         # 检索：多跳导航 + 作答")
    for path in sorted((ROOT / "kb_retrieval").glob("*.py")):
        if path.name == "__init__.py":
            continue
        lines.append(f"│   ├── {path.name:<20} {_first_doc_line(path)}")

    lines.append("├── kb_search/            # RAG 线：原文召回独立成包")
    for path in sorted((ROOT / "kb_search").glob("*.py")):
        if path.name == "__init__.py":
            continue
        lines.append(f"│   ├── {path.name:<20} {_first_doc_line(path)}")

    lines.append("├── kb_core/              # 两线共用：配置与决策调用")
    lines.append("│   └── decision/")
    for path in sorted((ROOT / "kb_core" / "decision").glob("*.py")):
        if path.name == "__init__.py":
            continue
        lines.append(f"│       ├── {path.name:<16} {_first_doc_line(path)}")

    lines.append("├── 顶层模块")
    for name in TOP_LEVEL:
        path = ROOT / name
        if path.exists():
            lines.append(f"│   ├── {name:<20} {_first_doc_line(path)}")
    lines.append("└── tests/  tools/  docs/")
    lines.append("```")
    return "\n".join(lines)


def build_mermaid() -> str:
    lines = ["```mermaid", "flowchart LR"]
    for idx, (title, steps) in enumerate(PIPELINES.items()):
        lines.append(f"    subgraph P{idx}[\"{title}\"]")
        lines.append("        direction TB")
        for n, (mod, desc) in enumerate(steps):
            node = f"P{idx}_{n}"
            lines.append(f'        {node}["{Path(mod).stem}<br/><small>{desc}</small>"]')
            if n:
                lines.append(f"        P{idx}_{n-1} --> {node}")
        lines.append("    end")
    lines.append('    P0_6 --> DB[("索引库<br/>pages / alias_index / blocks")]')
    lines.append("    DB --> P1_0")
    lines.append('    P1_0 --> VEC[("实体向量")]')
    lines.append("    VEC --> P1_0")
    lines.append("```")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从仓库扫描生成架构树")
    parser.add_argument("--out", help="写入 Markdown 文件（默认打印到终端）")
    args = parser.parse_args(argv)

    body = "# 架构树\n\n> 本文件由 `python -m tools.arch_tree --out docs/ARCHITECTURE.md` 生成，不要手改。\n\n"
    body += "## 模块树\n\n" + build_tree() + "\n\n## 两条流水线\n\n" + build_mermaid() + "\n"

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        print(f"已写入 {out}")
    else:
        print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())