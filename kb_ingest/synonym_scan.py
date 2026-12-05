# -*- coding: utf-8 -*-
# ============== 模块名称：synonym_scan（W24：精筛同义词预扫）==============
# 为什么需要它：
#   精筛分批（20 词/批）送模型，模型每批只看到 20 个词。「子空间」在第 3 批、
#   「表示子空间」在第 17 批时，模型根本不知道这两个词同时存在——各自被判为
#   值得建页，各自生成一个页面（W23 用人工合并事后修补过，W24 在源头拦住）。
#
# 做什么：在 merge_by_alias **之前**——
#   1. 复用 kb_retrieval.vectors.page_encoding_text() 把每个组的「正名+别名+定义」
#      编码成向量（红线：不另写一份拼装，口径漂移会让预扫与线上检索看的不一致）；
#   2. 两两余弦相似度，排除 _norm 相同的对（那归第一层字面合并管）；
#   3. 相似度 >= 阈值（默认 0.75，起点非终点：保召回，精度交给模型）的进候选；
#      标定依据：剥离跨页别名后的真实同义对 大语言模型|LLM = 0.7814（0.80 会漏），
#      同库最接近的非同义对 注意力|Transformer = 0.6706（0.75-0.80 之间是干净分离带）；
#   4. 候选对分批（每批最多 10 对）送决策模型判 same true/false + reason；
#   5. same=true 的对互写 aliases（A.aliases.append(B.canonical) 反之亦然），
#      让 merge_by_alias 的别名命中边自然把它们连起来——**不自动合并**：
#      判断权在模型，执行权在归并代码；
#   6. 报告落盘 data/synonym_scan_report.json。
#
# 三条红线（docs/W24-SYNONYM-SCAN-PROMPT.md）：
#   1. 不改 merge_by_alias 算法、不碰精筛提示词；
#   2. 编码必须复用 page_encoding_text()；
#   3. 缺省关闭（build.py --synonym-scan 不传时行为与现状完全一致）。
#
# 幂等：两个词已在对方 aliases 里 → 说明精筛阶段就归好了，跳过不送模型。

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from kb_ingest.refine import RefinedGroup, _norm
from kb_retrieval.vectors import page_encoding_text
from kb_vector import embed_texts

DEFAULT_THRESHOLD = 0.75
PAIRS_PER_BATCH = 10
MAX_OUTPUT_TOKENS = 16000          # 推理模型的 reasoning token 也算输出，卡太死会 content=""
DEFAULT_REPORT = Path("data/synonym_scan_report.json")

# token 预估（跑前打印用）：每对约 100 in + 50 out（W24 任务书口径）
TOKENS_IN_PER_PAIR = 100
TOKENS_OUT_PER_PAIR = 50


SYNONYM_PROMPT = """你是知识库编辑。下面给你几组词对，每组两个词都来自同一个知识库。
请判断每组里的两个词是否指**同一件事**（在这个库的语境里）。

判断标准：
- 同义、简称与全称、中英文对应、缩写与展开，都算同一件事
- 相关但不同的（如「编码器」与「解码器」）不算
- 一个是另一个的特例（如「投影矩阵」是「矩阵」的特例）不算
- 一个是产品、一个是公司（如「Claude」与「Anthropic」）不算

输出 JSON：
{"pairs":[{"a":"词A","b":"词B","same":true,"reason":"一句话理由"}]}

每组词对都必须出现在输出里，same 为 true 或 false，不能漏。"""


def estimate_tokens(pairs: int) -> tuple[int, int]:
    """粗估扫描 token（只用于跑前打印，不参与决策）。"""
    return pairs * TOKENS_IN_PER_PAIR, pairs * TOKENS_OUT_PER_PAIR


def _already_linked(a: RefinedGroup, b: RefinedGroup) -> bool:
    """两词是否已在对方 aliases 里（幂等判定：已归好就不送模型）。"""
    return (a.canonical in b.aliases) or (b.canonical in a.aliases)


def candidate_pairs(kept: dict[str, RefinedGroup], *, threshold: float = DEFAULT_THRESHOLD,
                    embed=embed_texts) -> list[dict]:
    """两两余弦筛出候选对，返回 [{a, b, score}]（分数降序）。

    排除两类：_norm 相同（第一层字面合并管，这里不该重复报）；
    已互为别名（幂等：精筛阶段已归好，送模型是白花钱）。
    """
    names = list(kept.keys())
    if len(names) < 2:
        return []
    texts = [page_encoding_text(g.canonical, g.aliases, g.definition) for g in kept.values()]
    matrix = np.asarray([np.asarray(v, dtype=np.float64) for v in embed(texts)])
    lengths = np.linalg.norm(matrix, axis=1)
    lengths[lengths == 0] = 1.0
    unit = matrix / lengths[:, None]
    sims = unit @ unit.T

    out: list[dict] = []
    for i, j in combinations(range(len(names)), 2):
        ga, gb = kept[names[i]], kept[names[j]]
        if _norm(ga.canonical) == _norm(gb.canonical):
            continue
        if _already_linked(ga, gb):
            continue
        score = float(sims[i, j])
        if score >= threshold:
            out.append({"a": ga.canonical, "b": gb.canonical, "score": round(score, 4)})
    out.sort(key=lambda row: row["score"], reverse=True)
    return out


def _format_batch(pairs: list[dict]) -> str:
    """拼 user 消息：每对一行，带定义让模型看得见语境。"""
    lines = [f"待判词对（共 {len(pairs)} 组）："]
    for idx, p in enumerate(pairs, 1):
        lines.append(f"{idx}. {p['a']} | {p['b']}")
    return "\n".join(lines)


def _parse_pairs(payload, batch: list[dict]) -> list[dict]:
    """把模型输出对齐回本批词对：缺的记 same=false（宁漏勿错合），多余的忽略。

    为什么缺的对判 false 而不是报错重试：报错重试会让整批白烧 token，
    而「模型没答到的对」继续分开建页 = 现状，不会造成新损失；
    报告里 reason 写明「模型未答」，人工看得见。
    """
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict) or not isinstance(payload.get("pairs"), list):
        raise ValueError('输出必须是 {"pairs":[{"a","b","same","reason"}]}')
    got: dict[tuple[str, str], dict] = {}
    for raw in payload["pairs"]:
        if not isinstance(raw, dict):
            continue
        a, b = str(raw.get("a") or "").strip(), str(raw.get("b") or "").strip()
        same = raw.get("same")
        if not isinstance(same, bool):
            raise ValueError(f"same 必须是 true/false：{a} / {b}")
        got[(a, b)] = {"same": same, "reason": str(raw.get("reason") or "").strip()}
    out: list[dict] = []
    for p in batch:
        hit = got.get((p["a"], p["b"])) or got.get((p["b"], p["a"]))
        if hit is None:
            out.append({**p, "same": False, "reason": "模型未答这组（按不合处理）"})
        else:
            out.append({**p, **hit})
    return out


def scan_synonyms(kept: dict[str, RefinedGroup], *, threshold: float = DEFAULT_THRESHOLD,
                  pairs_per_batch: int = PAIRS_PER_BATCH, cfg: dict | None = None,
                  report_path: Path | None = DEFAULT_REPORT, progress=print) -> dict:
    """预扫 + 模型判同义 + 互写 aliases，返回汇总。

    参数 kept：refine_terms 的产出（{canonical: RefinedGroup}）；
    参数 threshold：候选阈值（默认 0.75，标定见模块头注：真同义对 0.78 / 非同义近邻 0.67）；
    参数 report_path：报告落盘位置，None 不写；
    返回：{"candidates", "same_pairs", "applied", "tokens_in", "tokens_out", "pairs"}。
    """
    from kb_llm import LAST_LLM_USAGE, chat_completion

    if cfg is None:
        from kb_llm import load_llm_config

        cfg = load_llm_config()

    candidates = candidate_pairs(kept, threshold=threshold)
    summary = {"candidates": len(candidates), "same_pairs": 0, "applied": 0,
               "tokens_in": 0, "tokens_out": 0, "pairs": []}

    if not candidates:
        progress(f"      同义词预扫：0 候选对（阈值 {threshold}），没有模型调用")
        if report_path is not None:
            _write_report(report_path, summary, [])
        return summary

    in_tok, out_tok = estimate_tokens(len(candidates))
    progress(f"      同义词预扫：{len(candidates)} 候选对，预计 {in_tok + out_tok:,} token"
             f"（输入 {in_tok:,} / 输出 {out_tok:,}）")

    batches = [candidates[i:i + pairs_per_batch] for i in range(0, len(candidates), pairs_per_batch)]
    judged: list[dict] = []
    t0 = time.time()
    for idx, batch in enumerate(batches, 1):
        rows = _judge_batch(batch, cfg)
        summary["tokens_in"] += rows[1]
        summary["tokens_out"] += rows[2]
        judged.extend(rows[0])
        for row in rows[0]:
            if row["same"]:
                summary["same_pairs"] += 1
        progress(f"      批次 {idx}/{len(batches)}  判 same {summary['same_pairs']}  "
                 f"token {summary['tokens_in'] + summary['tokens_out']:,}")

    applied: list[dict] = []
    for row in judged:
        if not row["same"]:
            continue
        ga, gb = kept.get(row["a"]), kept.get(row["b"])
        if ga is None or gb is None:      # 判定后组被删的极端情况：不动，报告可见
            continue
        if _already_linked(ga, gb):
            continue
        if gb.canonical not in ga.aliases:
            ga.aliases.append(gb.canonical)
        if ga.canonical not in gb.aliases:
            gb.aliases.append(ga.canonical)
        summary["applied"] += 1
        applied.append(row)

    summary["pairs"] = judged
    summary["elapsed_s"] = round(time.time() - t0, 1)
    progress(f"      汇总：候选 {len(candidates)} 对 → 判 same {summary['same_pairs']} → "
             f"互写别名 {summary['applied']} 对（交给 merge_by_alias 执行合并）")
    if report_path is not None:
        _write_report(report_path, summary, judged)
    return summary


def _judge_batch(batch: list[dict], cfg: dict, *, max_retries: int = 2) -> tuple[list[dict], int, int]:
    """判一批词对，返回 (判定行, in_tok, out_tok)。失败重试一次（错误贴回去）。"""
    from kb_llm import LAST_LLM_USAGE, chat_completion

    user_text = _format_batch(batch)
    last_error = ""
    in_tok = out_tok = 0
    for attempt in range(1, max_retries + 1):
        messages = [{"role": "system", "content": SYNONYM_PROMPT},
                    {"role": "user", "content": user_text}]
        if last_error:
            messages.append({"role": "user",
                            "content": f"你上一次的输出有问题：{last_error}\n请修正后重新输出完整 JSON。"})
        try:
            payload = chat_completion(messages, cfg, temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS)
            in_tok += LAST_LLM_USAGE.get("input_tokens", 0)
            out_tok += LAST_LLM_USAGE.get("output_tokens", 0)
            return _parse_pairs(payload, batch), in_tok, out_tok
        except Exception as exc:                     # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(1.5)
    # 仍失败：整批按不合处理（宁漏勿错合），报告里可见
    return [{**p, "same": False, "reason": f"模型调用失败：{last_error}"} for p in batch], in_tok, out_tok


def _write_report(path: Path, summary: dict, judged: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in summary.items() if k != "pairs"}
    payload["pairs"] = judged
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path

