# T26 执行文档：多跳导航重写 + 遗留 bug 清单 + T11 规格

> 日期：2026-11-25
> 状态：navigator.py 已实现并测试通过（7 条契约测试 + 全仓 290 条全绿），**未提交**
> 给编程智能体的说明：按本文档顺序执行。第 1 节是已完成实现的设计说明（读代码前先读它）；第 2 节是第一轮审查确认的 5 处 bug，需要修复；第 3 节是 T11 的完整规格。

---

## 1. navigator.py 设计说明（已实现，读懂再改）

### 1.1 定位

`kb_retrieval/navigator.py` 恢复「决策模型当导航员」的真·多跳导航，替代 T25 里跑偏的 cards.py「一次全库打分」。两者并存：cards.py 保持不动（企业库那条 flat 路线还有用），navigator 是 Wiki 线的正主。**不要删 cards.py**，等 T11 评测对比后再决定去留。

### 1.2 流程（840 行实现的核心逻辑）

```
navigate(query, provider, retriever, db_path, max_hops=3, max_pages=8,
         pages_per_hop=2, answer_threshold=0.5, expand_threshold=0.3) -> NavState

第 0 步  起始页选择：
    retrieve(query) 粗筛 → 前 10 个候选 → 一次 MULTI_CHOICE 决策
    （criteria = {p0: "canonical：definition 前 60 字", ...}）→ 选 1-2 个起始页
    选不出 → stop_reason="起始页无法确定"，degraded=True，直接返回

第 1 步  读起始页（程序读，不调模型）：
    _load_page 取 definition（导航上下文）+ links（出链）
    visited 登记 {canonical: {hop, via}}；evidence 登记占位
    （rel_path + 行号范围，定义文本绝不写进 evidence——证据红线）
    出链并入候选池 candidate_pool

第 2 步  每跳循环（round 1..max_hops）：
    _collect_candidates：候选池中未访问页 + 上一轮 missed 词补跳，去重取前 12
    一次 decide 带 DAG 三问（edges={"q3": ["q1", "q2"]}）：
      q1 NOUL   「证据是否足够」criteria 给 true/false 两侧标准
      q2 NOUL   「是否还有值得跳的页」同上
      q3 MULTI_CHOICE 「下一跳读哪几页」criteria = {p0: "canonical：60字定义"}
    候选为空时省略 q3（provider 的 check_request 拦不住空字典，导航层自己防）
    _validate_choices：选中页必须在候选集内、不在 visited、不超预算
    （已访问页在候选收集阶段就被过滤，轮不到拒绝分支——这是设计）
    违规选项记进 hop.decision["_rejected"]

第 3 步  停止（顺序固定）：
    p_answer >= 0.5 → "证据足够"
    p_expand < 0.3  → "无值得跳转页"
    页数预算尽     → "页数预算耗尽"
    跳数尽         → "跳数耗尽"
    无合法候选     → "无合法候选页"
    决策异常       → "决策异常：..."（不重试，调用方决定）
    循环结束 q1 仍 < 0.5 → degraded=True，stop_reason 改 "多跳后证据仍不足"
    （调用方走 RAG 原文兜底，回答前注明「没有专门页面，以下来自原文检索」）
```

### 1.3 关键设计决策（为什么这么写）

| 决策 | 理由 |
|---|---|
| q3 选项每次从当前候选池重新编号 p0 起 | 候选池每跳都变，编号是请求内局部的，不能跨请求延续 |
| 已访问页在收集阶段过滤，不是在拒绝分支 | 模型永远看不到已访问页，减少无效选项；_validate_choices 的"已访问"分支是纵深防御 |
| 三问合并一次 decide + edges 表达依赖 | 省请求数（单问 ≤4 次决策调用的验收）；DecisionProvider 协议原生支持 DAG |
| evidence 只登记 (rel_path, start_line, end_line) 占位 | 检索层只导航不取正文；调用方按行号回原文取证据，引用可核对 |
| definition 只进 visited_summaries 当导航上下文 | 枢纽页摘要永不作证据（红线）；LLM 写的定义当证据就是同类项目翻车处 |
| decide 异常不重试 | provider 层（fallback.py）已有重试与切换；导航层再包一层会把降级原因搅浑 |

### 1.4 测试口径（tests/test_navigator.py，7 条）

- 剧本一：第一跳证据就够（stop="证据足够"，decide 调 2 次，usage 累加）
- 剧本二：跳一跳后收敛（hops=2，第二跳读了 RAG）
- 剧本三：跳完仍不足 → 降级（degraded=True，"多跳后证据仍不足"）
- 剧本四：起始选不出 → 直接降级
- 剧本五：已访问页绝不进候选池（红线测试）
- 剧本六：decide 抛异常 → 降级退出
- 证据红线：evidence 里不出现 definition 正文

FakeProvider 按剧本回放 answers，不真调模型。**改 navigator 前先跑这 7 条**：
`python -m pytest tests/test_navigator.py -q`

### 1.5 尚未接线的部分（留给 T11 之后）

- navigator 还没有接进 kb_web 的任何路由——单测跑通但没跑过真模型。
- 起始页粗筛用的是 retrieve() 的默认参数（top_k=50 取前 10），没有用 terms.py 的词项路。
- 真模型验收（5 问 × 小红书库，起始页选对率 ≥80%）在 T11 评测脚本就绪后做。

---

## 2. 第一轮审查确认的 bug（5 处，待修）

DeepSeek 审查 + 我逐条复核行号，以下 5 处为确认问题。修复顺序按严重程度排，每处给出修法：

### 2.1 answerer.py:174 —— insufficient 误判（最严重，直接影响评测指标）

```python
insufficient = bool(action.get("insufficient")) or not used
```

问题：模型给出完整回答但一个 [n] 引用都没标时，`not used` 为 True，整条回答被标"证据不足"。评测的"证据不足"统计因此虚高。

修法：拆开两个概念——
```python
model_says_insufficient = bool(action.get("insufficient"))
zero_citation = not used          # 模型没标引用，是引用问题不是证据问题
insufficient = model_says_insufficient
# zero_citation 单独记一个字段（如 AnswerResult.zero_cited=True），
# 评测时按"引用缺失"统计，不混进"证据不足"
```

### 2.2 retriever.py:200-207 —— merge 丢 confidence 且可能返回空路径

```python
best[ref.canonical] = PageRef(ref.canonical, ref.page_path, ref.page_type,
                              ref.score, ref.via)   # ← confidence 没传，默认 1.0
...
cur.page_path = cur.page_path or ref.page_path     # ← 只在分数更高时才补
```

问题一：terms 全库精筛路给的 confidence 在合并时被静默重置成 1.0。
问题二：第一路候选 page_path 为空且分数更高时，后续路的路径补不上。

修法：
```python
best[ref.canonical] = PageRef(ref.canonical, ref.page_path, ref.page_type,
                              ref.score, ref.via, ref.confidence)
# 补路径的两行移出"分数更高"分支：空就补，不管分数
cur.page_path = cur.page_path or ref.page_path
cur.page_type = cur.page_type or ref.page_type
```

### 2.3 answerer.py:117 vs 169 —— citations 与模型实见文本口径不一致

`build_prompt` 按 `text_limit=600` 截断喂给模型，`citations` 里存的 `text` 是全文。评测拿 citations 的 text 和模型实见文本比对会误判。

修法：`citations.append` 处的 `"text": e.text` 改成 `"text": e.text[:text_limit]`，或者 AnswerResult 里同时记 `text_full` 与 `text_seen`，评测用后者。推荐前者（简单）。

### 2.4 router.py:113-114 —— JSON 损坏的注册表被当空表

```python
except (OSError, json.JSONDecodeError):
    raw = []
```

JSON 损坏与"空注册表"是两回事：前者应报错（数据坏了），后者才是"没有知识库"。现在两者都走 `raw = []`，`auto_register=True` 时损坏的注册表会被 default 覆盖，数据丢失。

修法：JSONDecodeError 单独抛 `ValueError(f"注册表文件损坏：{p}")`；FileNotFoundError 才走空表。

### 2.5 cards.py:338 —— 双倍权重只给了 needles[0]

```python
score += 2.0 if i == 0 else 1.0
```

docstring 说"卡片名命中权重最高"，实现里只有第一张选中卡的标题拿 2.0，第 2、3 张与查询词同权 1.0。

修法：
```python
card_names = {c.title.lower() for c in picked}
for needle in needles:
    weight = 2.0 if needle.lower() in card_names else 1.0
    if needle.lower() in haystack:
        score += weight
```

### 2.6 疑似待验证（不动代码，记录在案）

- terms.py:46 的 `MAX_QUESTIONS_PER_CALL=16`（注释说接口限 16 题）与 T1B 文档的 32 题矛盾——以 LingDT 官方文档实测为准。
- terms.py:103 从旧 kb_query 导 STOPWORDS 的口径一致性。
- entity_criteria 被 cards.py 复用时的字段同构。

---

## 3. T11 规格：统一评测脚本（下一步）

### 3.1 为什么 T11 是下一步

用户已拍板：T25 花 42 万 token 跑的评测结果**不可信**（口径没冻结、候选快照与生产脱节的历史问题刚在 T1C 修过一轮）。T11 要做的是一把**可信的尺子**，之后所有对比（navigator vs cards、修 bug 前后）都以它为准。

### 3.2 做什么

**文件**：`tools/eval.py`（重写，替换 eval_wiki.py 的口径混乱版本，老脚本保留作 T0 基线复现用）

1. **走公开入口**：评测只 import `kb_retrieval.router.route` + `navigator.navigate` + `answerer.answer`，绝不复制内部逻辑（老脚本复现候选构造的历史病根）。
2. **四层指标**（全部从生产流程自带的快照/结果里取，不重算）：
   - recall@K：从 NavState.visited + hops 的候选快照取
   - 决策命中率：从 hops[].decision 取
   - 引用正确率：从 AnswerResult.citations 的行号反查 gold 取
   - 引用自洽率：从 AnswerResult.invalid_citation_rate 取
3. **新增路径质量指标**（本次评测的核心增量，老评测没有）：
   - 起始页选对率：起始页 canonical ∈ gold 页集合的比例
   - 平均跳数：hops 数量的均值（验收 ≤3）
   - 收敛率：stop_reason ∈ {"证据足够"} 的比例（区别于降级/耗尽）
   - 路径污染：每跳读的页里不在 gold 相关集里的比例（误跳率）
4. **输出**：`data/eval_report_v2.json` + Markdown 对照表，含四个维度的旧基线对比（读 `docs/BASELINE.md` 的冻结数字）。
5. **命令行**：`python tools/eval.py --cases data/eval_cases_enterprise.json --limit N --mode navigator|cards|rag`（--limit 控制成本，先 5 题再全量）。

### 3.3 验收

- [ ] 脚本里 grep 不到 `_parse_directory`、`_rank_options` 等内部函数名（只走公开入口）
- [ ] 5 题试跑（--limit 5）产出完整 JSON，费用预估先打印再执行
- [ ] 每题记录：决策调用次数、token 用量、stop_reason、跳数、起始页
- [ ] 指标能与 BASELINE.md 的冻结数字逐项对比
- [ ] navigator 模式的路径质量指标全部产出（起始页选对率/平均跳数/收敛率/误跳率）

### 3.4 执行顺序（给智能体的编排）

```
1. 修 2.1–2.5 的五个 bug（每处一条测试，先红后绿）
2. 写 tools/eval.py（按 3.2 规格）
3. 用 FakeProvider 跑 eval.py 的干跑测试（零 token）
4. 5 题真模型试跑（GLM-5.3 或 DeepSeek，先报费用）
5. 全量 37 题（用户确认费用后）
6. 报告写入 data/，与基线对比表发用户
```

---

## 4. 环境备忘（执行时要用）

- 模型网关（用户提供）：`https://www.qtstiai.com/api/v1`，密钥 `kb_settings.json` 已配。
- 可用模型：`HZTELE/Deepseek-v4.1-flash-1017`（推理型，输出含 reasoning_content）、`HZTELE/kimi-k3`（推理型）、`HZTELE/GLM-5.3`（非推理，直接出 content）。
- 推理型模型的 max_tokens 要给足（30000+），否则 token 全花在推理上、content 为空。
- 评测费用预估口径：T25 实测约 1.1 万 token/题，先按 12k/题报，宁可报高。
