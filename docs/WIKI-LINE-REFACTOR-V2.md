# Wiki 线整改文档 v2（全新修订版）

> 日期：2026-11-26
> 仓库：独立仓库 `E:/ai_code_tool/kb_search`（已从爬取信息浏览器拆分，分支 `refactor/generic-kb`，T27 解耦已完成，329 测试全绿）
> 前版：`WIKI-LINE-REFACTOR.md`（已同步进本仓库）。本版在它基础上按最新扫描**全面重写**：吸收 T27 的解耦成果，修正前版基于旧仓库的行号和状态，新增 T28 接线票。
> 阅读顺序：先读本文档 §0-§1（现状与边界），再按 §4 的顺序执行。每张票都要有测试和验收，不满足"完成定义"不进下一张。

---

## 0. 两线边界（T27 已落地，本文档按它执行）

T27 已把解耦做掉：`kb_llm.py`（两线共用的 LLM 调用层）、`kb_core/decision/calls.py`（决策配置与调用）、`kb_wiki_config.py`（46 个 `WIKI_*` 调参独立成文件）。当前格局：

| 层 | RAG 线 | Wiki 线 |
|---|---|---|
| 入口 | `kb_answer.KBAnswer.ask()` | `/api/wiki` → `kb_wiki.KBWikiAgent`（旧巨石，**待被 navigator 替换**） |
| 检索 | `kb_search/` 包（query/retrieve/fuse/compose/expand，四路直接匹配+章节回补） | `kb_retrieval/` 包（navigator/terms/cards/retriever） |
| LLM/决策 | `kb_llm.py` + `kb_core/decision/`（共用层） | 同左 |
| 调参 | `kb_config.py`（共享常量） | `kb_wiki_config.py`（WIKI_*） |

**红线（继承前版，T27 后重申）：**
1. Wiki 线模块不得 import `kb_search/` 包、`kb_answer`、`kb_agent`。
2. 共用只走 `kb_llm.py`、`kb_core/`、`kb_parser/kb_chunker/kb_indexer/kb_vector`（建库底座，T27 已确认收编为共享）。
3. 融合层（两线答案进同一上下文）是独立后续票，**两边各自达标前不开**。

**已知残留耦合（来自 `docs/notes/rag-wiki-decoupling.md` §3.1，T27 留给本线收口）：**
- 证据资格判定两份实现：`kb_config.is_evidence_page`（建库用）与 `kb_query.py:544/:573` 内联写法——Wiki 线的 kb_query 这份要统一到 kb_config（票 W8）。
- 引用校验两份：`kb_agent._compose` 与 `kb_retrieval/answerer.py` 都还没切到 `kb_citation`——统一到 `kb_citation.compose_with_citations`（票 W2）。
- `kb_retrieval/terms.py:103` `from kb_query import STOPWORDS`——Wiki 线 import 旧巨石依赖，挪到 `kb_wiki_config.py` 或 `kb_core`（票 W1，前版此条仍有效）。

---

## 1. 现状快照（2026-11-26 扫描，全部实测）

**已健壮的部分：**
- `kb_retrieval/navigator.py`（847 行）：多跳导航员已造好，7 条契约测试全绿。**但全仓库只有测试 import 它——一座孤岛。** `/api/wiki` 入口仍走 `kb_wiki.py`（3037 行）的旧 `KBWikiAgent`。
- `kb_wiki.py` 的多跳逻辑本身没跑偏（目录选页→读正文→沿双链扩展→作答），跑偏的只是 T25 给企业库造的 cards 单步打分。
- `kb_search/` 包（RAG 线）已完成 T27 解耦 + 新增 `expand.py`（章节回补/small-to-big，329 测试含它的契约测试）。

**TICKETS 的缺口：** navigator 在 TICKETS.md 里出现 0 次。T26 只在一条注释里被提过。**"把 navigator 接进问答链路"没有任何票。** 这就是本版新增 T28 的原因。

**前版文档的过时点（本版已修正）：**
- 前版写在旧仓库视角（"navigator 未提交"）——实际已随拆分进入本仓库并有提交。
- 前版 §2.2 cards 默认库错位——T27 已修（cards 的 DEFAULT_DB 已指向 RAG 库）。
- 前版执行顺序 W1-W10 里"修 STOPWORDS、answerer bug"等项现在落到本版对应票里，行号按新仓库重核。

---

## 2. 票池（按依赖排序）

### T28 · navigator 接线（新增，本线当前最重要的一张）

**为什么**：navigator 造好了没上墙。`/api/wiki` 还在用旧巨石。不接线，多跳导航的一切验收（5 问真模型、路径质量指标）都无从谈起。

**做什么**：
1. `kb_web.py` 的 `/api/wiki` 增加引擎选择：默认走 `navigator`，`?engine=legacy` 保留旧 `KBWikiAgent`（对照与回退）。
2. navigator 的起始页粗筛接 `kb_wiki_search.WikiSearch`（T27 拆出来的目录页选页检索），替换现在的 `retrieve()` 默认参数——两份起始页候选逻辑收敛为一份。
3. navigator 返回 `NavState` → 组装成 `/api/wiki` 的响应字段（对齐现有响应形状：目录解析状态、每轮选页/读页/扩展溯源、answer、decision_api）——写一个 `kb_retrieval/nav_adapter.py`（薄转换层，只做形状映射，不装业务逻辑）。
4. 降级路径：`NavState.degraded=True` 时走 RAG 原文检索（`kb_answer` 的入口），回答前注明「没有专门页面，以下来自原文检索」——注意这是**路由到 RAG 线入口**，不是 import RAG 线内部函数。

**验收**：
- `pytest tests/test_nav_adapter.py -q` 全绿（FakeProvider，响应形状与旧引擎逐字段对照）。
- 小红书库 `/api/wiki?engine=navigator` 跑通 1 问，trace 里能看到起始页→每跳→停步原因。
- `?engine=legacy` 行为与接线前完全一致（旧路径零改动，只加分支）。

### W1 · STOPWORDS 迁移（解依赖，半小时级，先做）

`kb_retrieval/terms.py:103` 改为从 `kb_wiki_config.py`（或 kb_core）import STOPWORDS。迁移前 diff `kb_query.py` 里它的用法，若 RAG 线的 `parse_query` 对它有增删，分成 `RAG_STOPWORDS` / `WIKI_STOPWORDS` 两个常量。
验收：`grep -rn "from kb_query import" kb_retrieval/ kb_wiki_search.py` 为 0 条。

### W2 · 引用校验统一到 kb_citation

`kb_retrieval/answerer.py` 的 `validate_answer` 与 `kb_agent._compose` 的校验段都切到 `kb_citation.compose_with_citations`。切之前先对齐行为差异（answerer 是"标记不删"，kb_agent 是"静默丢弃"——按 answerer 的口径统一，T10 规格里有用户拍板记录）。
验收：全仓 grep `invalid_citation` 只在 kb_citation 与 answerer 出现；`kb_agent._compose` 删掉校验段后 329 测试零回归。

### W3 · 修三处确认 bug（前版 §2 遗留，行号已按新仓库重核）

1. `kb_retrieval/answerer.py` insufficient 误判（`or not used` 拆成模型声明与零引用两个字段）。
2. `kb_retrieval/retriever.py` merge 丢 confidence（构造 PageRef 传 confidence；补 page_path/page_type 移出分数分支）。
3. `kb_retrieval/answerer.py` citations 存全文 vs 模型实见 600 字（`text` 截断对齐）。
每处先写红测试再修。验收：三条新测试 + 全仓回归绿。

### W4 · T5b 孤儿接入（建库段最重的一张）

`kb_ingest/build.py` 加 `--with-bodies` 阶段（默认开）调 `generate.generate_pages`；给 generate.py 补契约测试（当前 0 条）；费用走 build 已有的预估确认门。`schema.py` 的 `WikiPage` 复活为 generate 的输出契约（`RefinedTerm` 确认删除）。
验收：试跑 `--limit 5 --with-bodies`，产出页面有完整正文；`--yes` 缺失时先打印费用；死链 0。

### W5 · navigator 读页摘要升级（依赖 W4）

`navigator._read_pages` 的 summary 从"definition 截 100 字"升级为"definition + 正文首段"。q1（证据是否足够）的判断力从 60 字摘要升到真实正文，这是真模型验收收敛率的物质基础。
验收：test_navigator 剧本更新 + 起始页选对率不变、（真模型 5 问里）收敛率可测。

### W6 · RefinedGroup 补 sources 字段 + index_table 正常读取

前版 §1.3 不变：字段加进 `kb_ingest/schema.py` 的 RefinedGroup，建库时从聚合数据填，`index_table.py:158` 的 `getattr` 兜底删掉。navigator._load_page 读的 sources 由此变真。

### W7 · cards 分工固化

cards.py 模块头写清"企业库（无拓扑）专用路线"；建库时往索引表写 `topology`（pages 有正文比例 + 出链总数）；T28 的引擎选择读它：有拓扑 → navigator，无拓扑 → cards。**不是删 cards。**

### W8 · 证据资格口径统一

`kb_query.py:544/:573` 的内联判定统一到 `kb_config.is_evidence_page`。改口径前跑一次 5 题对照（两份判定的差异题数），差异写进票的执行记录。

### W9 · 16/32 题量定数

`kb_retrieval/terms.py:46` 的 16 与 T1B 文档的 32 矛盾。查 LingDT 官方文档定死一个数，写进 `kb_core/decision/provider.py` 常量区，terms.py 引用同一个常量。

### W10 · 测试分账 marker

conftest 加 `wiki_line` / `rag_line` marker，存量测试文件头部打标（kb_ingest/kb_retrieval 的 → wiki；kb_search 包/kb_answer 的 → rag；kb_llm/kb_core 的 → 两边都算）。验收命令分开：`pytest -m wiki_line -q`。

### T11 · 统一评测脚本（规格见 `docs/T26-EXECUTION.md` §3，不变）

唯一新增：eval 要支持 `--engine navigator|legacy|cards`，路径质量指标（起始页选对率/平均跳数/收敛率/误跳率）只对 navigator 模式产出。**T28 完成前 T11 跑不了 navigator 模式**——这是依赖关系，不能倒。

### T29 · 真模型验收门（融合前置条件，量化）

| 项 | 门槛 |
|---|---|
| 契约测试 | `pytest -m wiki_line -q` ≥120 条全绿 |
| 真模型导航 | 5 问 × 小红书库：起始页选对率 ≥80%，平均跳数 ≤3，收敛率 ≥60% |
| 路径可解释 | 每问 trace 完整（起始→每跳→停步原因），人工抽查 |
| 证据红线 | evidence 无 definition 正文，引用可反查行号 |
| 对照 | navigator vs legacy（旧 KBWikiAgent）同题对比，navigator 不低于 legacy 的引用正确率 |

**全部达标才开融合票。**

---

## 3. 与旧巨石 kb_wiki.py 的关系（退役路线）

navigator 接线并验收达标后，`kb_wiki.py`（3037 行）进入退役流程：
1. T28 完成后 `/api/wiki` 默认走 navigator，legacy 只是对照分支；
2. T29 验收通过后，legacy 分支删除，`kb_wiki.py` 里的多跳/选页/扩展逻辑随之无人调用；
3. 届时 `kb_wiki.py` 剩下的是可迁内容（覆盖性问题分流 `detect_coverage`、锚点匹配 `_match_anchor_pages`）——逐个判断迁去 `kb_retrieval/` 或直接删，**一次一个函数，一次一个提交**；
4. 最终 `kb_wiki.py` 整文件删除。这是独立票（T30，本版先立名字不展开）。

**退役期间不得"顺手优化"kb_wiki.py**——它是对照基线，动它等于动尺子。

---

## 4. 执行顺序（依赖排定，无回环）

```
W1 (STOPWORDS)     →  W2 (引用统一)  →  W3 (三 bug)
                                          │
T28 (接线) ← 依赖 W3 的 answerer 修复 ←──┘
   │
   ├── W4 (T5b 孤儿)  →  W5 (读页摘要升级)
   ├── W6 (sources 字段)、W7 (topology)、W8 (证据资格)、W9 (题量)、W10 (marker) —— 与 T28 并行皆可
   │
T11 (评测，需 T28)  →  T29 (真模型验收门)  →  达标后 → 融合票（另立）/ T30 (kb_wiki 退役)
```

每个 W/T 独立提交。回滚粒度到单票。

---

## 5. 不做清单（防跑偏）

- 不做融合层（T29 达标前）；
- 不删 cards.py、不动 kb_wiki.py 的行为（退役是 T30 的事，退役前它是对照基线）；
- 共用小工具不抽大层（共用只走 kb_llm/kb_core）；
- 不动 RAG 线任何行为（`kb_search/` 包、kb_answer 归 RAG 线自己的整改文档管）；
- 不提前优化"真模型验收可能暴露的问题"——先跑 T29 拿数据再优化，避免又造出无数据支撑的层。
