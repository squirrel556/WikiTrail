# 评测口径统一（2026-11-24）

背景：用户 m00361「可以，统一标准后再进行后面的步骤」。本文档按红线要求单独说明口径改动——
评测集与阈值一经冻结，改动必须留档。

## 1. 查出的不一致

拿 T11 的 `tools/eval.py` 与冻结基线 `tools/eval_wiki.py` 逐函数对了一遍，发现三处不一致，只有第二处是真偏：

| 项 | 老基线 `eval_wiki.py` | T11 `eval.py`（统一前） | 判定 |
|---|---|---|---|
| `judge()` 主体 | :492-517 `decision_hit/evidence_coverage/citation_accuracy/citation_self_consistent` | :60-75 同公式（多一个 invalid_citation_rate） | ✅ 一致 |
| `judge_disambig()` | :460-489 `rel in cited or stem in answer_text`（引用 **或** 回答文本点名） | :78-93 只看 `gold & evidence_paths` | ❌ **偏了**，但 docstring 自称"口径同老脚本" |
| `summarize()` 分组 | 有 `must_pass` 必过用例组 | 无 | ⚠️ 缺组，无法逐组对比 |
| recall@24 | 自建候选快照 | fused 前 24 条 | ⚠️ 口径本就不同（基线 `observed_inconsistency` 已自标 0.8919 vs 0.9459），两边都只作参考 |

偏掉的那处为什么致命：同名消歧题的 gold 是 `Wiki/concept/Docker.md`、`Wiki/entity/Docker.md` 这类
**空页面**（`is_empty=1`、无 chunks）。证据红线（`kb_wiki.py:763`：「空锚点页…不作证据」）决定它们
永远进不了 evidence，于是 `gold & evidence_paths` 恒为空 → 该指标结构性恒为 0，与基线不可比。
基线同类指标是 0.5（A01 的回答里点了名、A02 没点），差出来的 0.5 不是能力差，是口径差。

## 2. 改了什么（只动 tools/eval.py，18 行）

1. `judge_disambig(case, citations, answer_text)`：判定改为 `rel in cited or Path(rel).stem in answer_text`，
   与 `eval_wiki.py:480-483` 逐字同义；函数名参数随之调整，docstring 写明来历、为什么不能只看证据、
   以及保留的已知弱点（同名页词干相同，"点名"只能证明提到该实体，不能证明分别说明）。
2. `run_case()` 增加 `must_pass` 字段并调用新签名。
3. `summarize()` 补 `must_pass` 分组（与基线 full_run_reproduced 的分组对齐）。
4. 报告头补一行消歧口径说明。

**没动**：`judge()` 公式、用例集 `data/eval_cases_enterprise.json`、任何生产代码（kb_answer/retriever/answerer）、
任何阈值。所以本次改动不会让命中率或引用正确率变化，只恢复消歧专项的可比性。

## 3. 统一后的对照口径（以后就按这个比，别再改）

- decision_hit / citation_accuracy / citation_self_consistent / invalid_citation_rate：`judge()`，公式一字不动。
- 消歧专项：`judge_disambig()`（引用 ∪ 回答文本点名），**且必须跑带回答的完整评测**——`--no-answer` 时
  回答文本为空，消歧指标必然为 0，不可用于对比。
- recall@24：仅参考，不作验收，不与基线比。
- 分组：all / 6 个题型 / must_pass(B01)。

## 4. 仍然不可比的两项（不是靠改脚本能解决的，须在报告里明写）

1. **回答模型不同**：基线用的是 `lingdt-decision-1.1-27b`（2026-11-19 重跑），新链路用 `kb_settings.json`
   里配置的模型。引用正确率对模型敏感，因此"引用正确率 ±X pt"只能算方向性参考，除非用同一模型重跑老链路。
2. **老链路没有逐题明细**：`data/baseline/baseline_before.json` 的 `full_run_reproduced` 只存分组指标，
   所以无法做逐题对齐，只能比分组。

## 5. 已知的结构性缺口（写进结论，不再当 bug 修）

A01/A02 的 `decision_hit` 在**两条链路上都是 0**（老基线 disambig 组 decision_hit=0.0，可查
`baseline_before.json:4058`）。这不是退化，是 gold 选了无正文页。要真正考核消歧能力，只能改用例
（给这两个实体页补正文，或用「回答文本分别点名 concept/entity」这一条作为独立指标），属于新开票的事。

## 6. 统一口径后的实跑结果（`data/eval_runs/t11_unified_37.json/.md`）

37 题、带回答、token 入 41558 / 出 19627。

| 指标 | 老基线 `full_run_reproduced` | 统一口径新跑 | 差 | 可否直接比 |
|---|---:|---:|---:|---|
| decision_hit | 86.5% (32/37) | 81.1% (30/37) | −5.4pt | ✅ 可比（judge 同公式、同一用例集） |
| citation_accuracy | 44.4% | 31.5% | −12.9pt | ⚠️ 方向性参考（回答模型不同；同代码两次跑 38.5%/31.5%，噪声 ±7pt） |
| citation_self_consistent | 80.7% | 97.3% | +16.6pt | ⚠️ 同上 |
| disambig_all_listed | 0.5 | 1.0 | — | ✅ 口径统一后首次可比，新链路不低于基线 |
| disambig_distinct_cited | 0 | 0 | 0 | 两条链路都没引用空页（符合红线） |
| must_pass（B01）命中 | 0.0 | 100% | — | ✅ 必过用例通过 |
| recall@24 | 89.2% | 83.8% | −5.4pt | ❌ 仅参考 |

分组 decision_hit：定义 70.0%、专有名词 71.4%、对比 100%、统计 100%、多跳 100%、同名消歧 0%。
消歧 0% 在两条链路上相同（基线 `baseline_before.json:4058` decision_hit=0.0），属 gold 选空页的结构性结果，不是退化。

### 结论

口径已统一，**考核结论只认 decision_hit 与 disambig_all_listed 两项**；引用正确/自洽因模型与随机性只能看方向。
真实缺口仍是 5 道有正文题（D02、D04、D07、P02、P05）失手，归因见 `docs/notes/p0-1-selection-causes.md`：
根因是打分分辨率不足导致并列按文件名抽签，而非选页逻辑缺陷。
