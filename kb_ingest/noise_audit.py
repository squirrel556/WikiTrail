# -*- coding: utf-8 -*-
# ============== 模块名称：noise_audit（噪音审计：给已建成的库按领域重判一遍）==============
# 为什么需要它：
#   W22 的领域只进精筛——对已经建好的库（当前 332 页）不生效。删页是另一张票的事，
#   但"哪些页其实不该有"必须先有一份可复核的报告，否则退役那票是拍脑袋。
#
# 三条边界（红线）：
#   1. **只读库**：打开 sqlite 用 mode=ro，不写 pages 表、不删页、不动渲染与索引。
#   2. **只出报告**：JSONL 一行一页（canonical/verdict/reason/n_sources/n_links），
#      不发号施令；judgement 留给人复核（误伤检查看这份文件）。
#   3. **没有领域就不跑**：审计的全部意义是"按这个库的用途判断"，
#      没有领域时它只会退化成通用常识，容易误伤，所以直接拒绝运行（非 0 退出）。
#
# unsure 按 keep 处理（宁多勿杀）——模型拿不准时不要制造假阳性。

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

from kb_ingest import refine as R
from kb_ingest.domains import effective_domain, label_of
from kb_ingest.index_table import DEFAULT_DB

# 一批送几页。20 与精筛同量级：系统提示词摊薄，输出也不会被截断。
BATCH_SIZE = 20

# 审计输出上限：20 页 × 一行 JSON 很远到不了，但推理模型会先烧 reasoning token，
# 给足（W15 的教训：推理 token 也算输出，卡太死会 content=""）。
MAX_OUTPUT_TOKENS = 16000

# 每页的 token 估算（跑前打印用）：输入约 90（词条名+定义+计数），输出约 60。
TOKENS_IN_PER_PAGE = 90
TOKENS_OUT_PER_PAGE = 60

DEFAULT_OUT = Path("data/noise_audit_report.jsonl")

VERDICTS = ("keep", "noise", "unsure")


def estimate_tokens(pages: int) -> tuple[int, int]:
    """粗估审计 token（只用于打印，不参与任何决策）。"""
    return pages * TOKENS_IN_PER_PAGE, pages * TOKENS_OUT_PER_PAGE


def _json_list(raw) -> list:
    """pages.links / pages.sources 存的是 JSON 文本；坏值当成空列表（审计不该因脏数据停）。"""
    if isinstance(raw, list):
        return raw
    try:
        out = json.loads(raw or "[]")
    except (TypeError, json.JSONDecodeError):
        return []
    return out if isinstance(out, list) else []


def read_pages(db_path: Path, limit: int = 0) -> list[dict]:
    """从索引库 pages 表读待审页（只读打开，绝不落笔）。"""
    db = Path(db_path)
    if not db.exists():
        raise SystemExit(f"索引库不存在：{db}")
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        sql = "SELECT canonical, definition, sources, links FROM pages ORDER BY canonical"
        if limit:
            sql += f" LIMIT {int(limit)}"
        rows = conn.execute(sql).fetchall()
    finally:
        conn.close()
    return [{
        "canonical": str(r[0]),
        "definition": str(r[1] or ""),
        "n_sources": len(_json_list(r[2])),
        "n_links": len(_json_list(r[3])),
    } for r in rows]


def _format_batch(pages: list[dict]) -> str:
    """拼 user 消息：每页一行，带上定义与两个计数（模型判"顺带提及"要看得到分量）。"""
    lines = [f"待审词条（共 {len(pages)} 个）："]
    for idx, page in enumerate(pages, 1):
        definition = (page["definition"] or "（无定义）").replace("\n", " ")[:80]
        lines.append(f"{idx}. {page['canonical']} | 来源 {page['n_sources']} 篇 | "
                     f"链接 {page['n_links']} 条 | 定义：{definition}")
    return "\n".join(lines)


def _parse_items(payload, batch: list[dict]) -> list[dict]:
    """把模型输出对齐到本批词条：缺的记 unsure，多出来的忽略。

    为什么不直接信模型给的行：模型偶尔漏页或改名词条，直接落盘会让报告
    与库对不上号——缺的页等于"没审"，那是静默失败（红线）。
    """
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError('缺少顶层字段 items（应为 {"items": [...]}）')
    by_name: dict[str, dict] = {}
    for raw in payload["items"]:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("canonical") or "").strip()
        if not name:
            continue
        verdict = str(raw.get("verdict") or "").strip().lower()
        if verdict not in VERDICTS:
            verdict = "unsure"
        by_name[name] = {"verdict": verdict, "reason": str(raw.get("reason") or "").strip()}

    out: list[dict] = []
    for page in batch:
        got = by_name.get(page["canonical"])
        if got is None:
            out.append({**page, "verdict": "unsure",
                        "reason": "模型未给出该词条的判定（按 unsure 保留）"})
        else:
            out.append({**page, **got})
    return out


def audit(
    db_path: Path,
    domain: str,
    out_path: Path = DEFAULT_OUT,
    *,
    limit: int = 0,
    batch_size: int = BATCH_SIZE,
    cfg: dict | None = None,
    progress=print,
) -> dict:
    """按领域审计一遍库，把结果写成 JSONL，返回汇总。

    参数 db_path：索引库（只读）；
    参数 domain：领域文本（domains.effective_domain 的产出，空则调用方该拦住）；
    参数 out_path：报告路径（目录不存在会自动创建）；
    参数 limit：只审前 N 页（验收时先小跑用）；
    返回：{"total","keep","noise","unsure","tokens"}。
    """
    if not (domain or "").strip():
        raise ValueError("审计必须有领域：没有领域就没有判断依据")

    pages = read_pages(db_path, limit=limit)
    if not pages:
        raise SystemExit("pages 表是空的，没有可审的词条")

    in_tok, out_tok = estimate_tokens(len(pages))
    progress(f"      预估：{len(pages)} 页 × {batch_size} 页/批，约 {in_tok + out_tok:,} token"
             f"（输入 {in_tok:,} / 输出 {out_tok:,}）")

    if cfg is None:
        from kb_llm import load_llm_config

        cfg = load_llm_config()

    system_prompt = R.build_noise_prompt(domain)
    batches = [pages[i:i + batch_size] for i in range(0, len(pages), batch_size)]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {"keep": 0, "noise": 0, "unsure": 0}
    tokens = 0
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, batch in enumerate(batches, 1):
            items = _audit_batch(batch, system_prompt, cfg)
            for item in items:
                counts[item["verdict"]] += 1
                fh.write(json.dumps({
                    "canonical": item["canonical"],
                    "verdict": item["verdict"],
                    "reason": item["reason"],
                    "n_sources": item["n_sources"],
                    "n_links": item["n_links"],
                }, ensure_ascii=False) + "\n")
            fh.flush()
            tokens += _LAST_TOKENS[0]
            if progress:
                progress(f"      批次 {idx}/{len(batches)}  keep {counts['keep']} "
                         f"noise {counts['noise']} unsure {counts['unsure']}  token {tokens:,}")

    summary = {"total": len(pages), **counts, "tokens": tokens,
               "elapsed_s": round(time.time() - t0, 1), "out": str(out_path)}
    progress(f"      汇总：{len(pages)} 页 → keep {counts['keep']} / noise {counts['noise']} / "
             f"unsure {counts['unsure']}，token {tokens:,} → {out_path}")
    return summary


# 最近一批的 token 用量（用列表当可变容器，避免 nonlocal 在循环里不好用）
_LAST_TOKENS = [0]


def _audit_batch(batch: list[dict], system_prompt: str, cfg: dict, *, max_retries: int = 2) -> list[dict]:
    """审一批，返回对齐到本批的判定行。重试一次（把错误贴回去）。"""
    from kb_llm import LAST_LLM_USAGE, chat_completion

    user_text = _format_batch(batch)
    last_error = ""
    _LAST_TOKENS[0] = 0
    for attempt in range(1, max_retries + 1):
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text}]
        if last_error:
            messages.append({"role": "user",
                             "content": f"你上一次的输出有问题：{last_error}\n请修正后重新输出完整 JSON。"})
        try:
            payload = chat_completion(messages, cfg, temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS)
            _LAST_TOKENS[0] += (LAST_LLM_USAGE.get("input_tokens", 0)
                                + LAST_LLM_USAGE.get("output_tokens", 0))
            return _parse_items(payload, batch)
        except Exception as exc:                     # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(1.5)
    # 仍失败：整批记 unsure（保留判定痕迹，不让页面悄悄消失）
    return [{**page, "verdict": "unsure", "reason": f"审计模型调用失败：{last_error}"} for page in batch]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按知识库领域审计已建成的枢纽页（只读库、只写报告）")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="索引库路径")
    parser.add_argument("--wiki-out", help="产物目录（读 domain.json，默认 <source>/_wiki 同款约定）")
    parser.add_argument("--category", default=None, help="领域类目，逗号分隔（如 tech,ops）")
    parser.add_argument("--domain-note", default="", help="领域补充描述")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="报告 JSONL 路径")
    parser.add_argument("--limit", type=int, default=0, help="只审前 N 页")
    args = parser.parse_args(argv)

    categories = [c.strip() for c in (args.category or "").replace("，", ",").split(",") if c.strip()]
    note = args.domain_note.strip()

    if not categories and not note and args.wiki_out:
        # 复用建库时登记的领域（同一份措辞，不另写一套）
        from kb_ingest.build import _load_domain_file

        file_cats, file_note = _load_domain_file(Path(args.wiki_out))
        categories = categories or (file_cats or [])
        note = note or file_note

    try:
        domain = effective_domain(categories, note)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if not domain:
        print("审计必须有领域：请给 --category（可选：" + "、".join(
            f"{cid}={label_of(cid)}" for cid in ("tech", "ops", "travel", "medical")) +
            " …）或 --domain-note，或指定 --wiki-out 读已登记的 domain.json。", file=sys.stderr)
        return 2

    audit(Path(args.db), domain, Path(args.out), limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
