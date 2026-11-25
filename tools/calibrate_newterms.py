"""标定并验收无监督新词发现：在真实笔记上跑，看它到底长出什么词。

这个脚本回答两个问题：
    1. 参数（凝固度、左右熵阈值）在真实语料上定多少合适
    2. 它能不能捞出 jieba 词典里没有的词

跑法：
    .venv\\Scripts\\python.exe tools\\calibrate_newterms.py
输出：
    data\\_newterms_probe.txt
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kb_ingest.candidates import extract_terms, strip_non_prose  # noqa: E402
from kb_ingest.newterms import discover_terms  # noqa: E402

import jieba  # noqa: E402  isort:skip  —— 只为拿"jieba 认识哪些词"做对照

VAULT = Path(r"E:\Obsidian Vault\小红书")
OUT = ROOT / "data" / "_newterms_probe.txt"
MAX_NOTES = 120

# 这些词是「人一看就知道是概念」的锚点，用来看召回有没有戏。
# 来自笔记主题（AI / Agent），不是凭空写的。
EXPECT = [
    "大模型", "提示词", "向量数据库", "微调", "检索增强生成", "上下文",
    "智能体", "工作流", "推理", "微服务", "容器化", "知识图谱", "语义",
]


def main() -> None:
    notes: list[tuple[Path, str]] = []
    for p in sorted(VAULT.rglob("*.md")):
        try:
            body = strip_non_prose(p.read_text(encoding="utf-8", errors="ignore")).strip()
        except Exception:
            continue
        if len(body) >= 200:
            notes.append((p, body))
        if len(notes) >= MAX_NOTES:
            break

    if not notes:
        print(f"没读到笔记：{VAULT}")
        return

    texts = [body for _, body in notes]
    total_chars = sum(len(t) for t in texts)

    jieba_vocab = set()
    for body in texts:
        jieba_vocab.update(extract_terms(body))

    # 关键对照：jieba 自己"认识"哪些词，作为已知词表传给新词发现。
    # 注意这跟上面的 jieba_vocab 不是一回事——extract_terms 会过滤词性和停用词，
    # 它没输出的词不代表 jieba 不认识。判断"是不是新词"必须用 lcut 的原始结果：
    # 只要 jieba 能整词切出来，这个词就是词典里本来就有的，不算我们发现的。
    known_by_jieba: set[str] = set()
    for body in texts:
        known_by_jieba.update(w for w in jieba.lcut(body) if len(w) >= 2)

    t0 = time.time()
    found = discover_terms(texts, known=known_by_jieba)
    cost = time.time() - t0

    lines: list[str] = []
    lines.append(f"笔记 {len(notes)} 篇 | 正文 {total_chars:,} 字 | 耗时 {cost:.1f}s")
    lines.append(f"新词发现净增量 {len(found)} 个（已剔除 jieba 认识的 {len(known_by_jieba)} 个词）"
                 f"| extract_terms 唯一词 {len(jieba_vocab)} 个")
    lines.append(f"其中 3 字以上 {sum(1 for f in found if len(f['term']) >= 3)} 个")

    lines.append("\n--- 净增量候选（前 80） ---")
    for f in found[:80]:
        lines.append(f"  {f['term']:18} 频{f['freq']:4}  凝固{f['cohesion']:8.1f}  "
                     f"熵{f['entropy']:.2f}(左{f['left_entropy']:.2f}/右{f['right_entropy']:.2f})")

    lines.append("\n--- 锚点词命中情况 ---")
    all_terms = {f["term"] for f in found}
    for w in EXPECT:
        marks = []
        if w in all_terms:
            hit = next(f for f in found if f["term"] == w)
            marks.append(f"新词发现✓(频{hit['freq']},凝固{hit['cohesion']:.0f},熵{hit['entropy']:.2f})")
        if w in jieba_vocab:
            marks.append("jieba✓")
        if not marks:
            marks.append("都没捞到")
        lines.append(f"  {w:8} {' | '.join(marks)}")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:4]))
    print(f"\n报告写入 {OUT}")


if __name__ == "__main__":
    main()
