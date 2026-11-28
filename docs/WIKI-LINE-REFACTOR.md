# LLM Wiki Wiki 线整改文档（扫描补全版）

> 日期：2026-11-26
> 分支：`refactor/generic-kb`（未提交改动若干）
> 定位：本文档是 Wiki 线（kb_ingest → kb_retrieval/navigator）的整改总纲。两线架构决策已定：RAG 线与 Wiki 线**独立开发、独立验收**，各自健壮后再做融合层。本文档只管 Wiki 线。
> 扫描范围：kb_ingest/（建库）、kb_retrieval/（检索导航）、kb_core/（决策与配置）、tests/、docs/。

---

## 0. 两线边界（先立规矩，防止整改时顺手串线）

| 层 | Wiki 线 | RAG 线 |
|---|---|---|
| 建库 | kb_ingest/（candidates→aggregate→refine→render→blocks→index_table→build） | kb_indexer/kb_vector/kb_chunker/kb_parser |
| 检索 | kb_retrieval/navigator.py + terms.py + retriever.py | kb_query.py + kb_answer.py |
| 作答 | kb_retrieval/answerer.py | kb_agent.py（多轮）+ kb_answer.py（抽取式） |
| 决策 | kb_core/decision/（两线共用，允许） | 同左 |

**整改红线：**
1. Wiki 线模块**不得 import** RAG 线的 kb_answer/kb_agent/kb_query（kb_retrieval/terms.py:103 现在从 kb_query 导 STOPWORDS，是现存违规，见 §2.3）。
2. 共用只允许两处：kb_core/（决策 provider、配置）和 kb_ingest 的分词器（建库查询同口径的正当理由）。
3. 融合层（两边答案进同一上下文）是**独立后续 ticket**，任何"顺手为融合搭桥"的改动都砍掉。

---

## 1. 建库段（kb_ingest/）：结构没跑偏，有三处实质缺口

### 1.1 T5b 孤儿（最要紧）：generate.py 没接进 build.py

`kb_ingest/build.py` 的 T2→T6 编排链里**没有调用 generate_pages**，渲染出的枢纽页只有一句话定义（refine 给的）。generate.py 写好的正文生成（summary/要点/链接说明）成了孤儿模块，零测试。

**整改：**
- build.py 在 render 之后加可选阶段 `--with-bodies`（默认开），调用 generate.generate_pages。
- 给 generate.py 补契约测试（现在一条都没有）：输入固定 RefinedGroup 列表 + FakeLLM，断言正文段落、链接说明的形状与死链为零。
- 成本控制：generate 是建库最贵的一段（每页一次 LLM 调用），必须走 build.py 已有的费用预估与 --yes 确认门。

### 1.2 schema 死代码：WikiPage / RefinedTerm

`schema.py` 的 `WikiPage`（:213-272）和 `RefinedTerm`（:159-210）在生产代码零引用，只有测试和 docstring 用。真实契约是 `RefinedGroup` + `TermCandidate`。schema.py:25 的管线图（refine→RefinedTerm→render→WikiPage）也是过时的。

**整改：** 二选一——(a) 删掉两个死模型和过时管线图，契约文档只认 RefinedGroup；(b) 若 T5b 接入后 generate 的输出需要强校验，把 WikiPage 改造成 generate 的输出契约。推荐 (b)，因为 T5b 接入正好需要它。

### 1.3 index_table 的 sources 字段陷阱

`index_table.py:158` 用 `getattr(g, "sources", [])` 读 RefinedGroup 的 sources——字段不存在，静默返回空，只能靠调用方传 `sources=` 参数。navigator._load_page 读 pages 表的 sources 也依赖这里写入的值。

**整改：** RefinedGroup 加 `sources: list[str] = []` 字段（建库时从聚合数据填），index_table 正常读取；index_table.py:102 的 docstring 里"历史产物里是空的"那段说明同步删掉。

### 1.4 次要项（顺手修，不单独立项）

- `_INVALID_FILENAME` 正则在 render.py:51 与 blocks.py:45 重复定义 → 提到 kb_ingest/_shared.py（或 schema.py）一处。
- kb_ingest 依赖 kb_parser/kb_chunker（build.py:46、blocks.py:26-27）属于建库段共用，**保留不算违规**，但 blocks.py 导私有函数（`_fold_inline_images`/`_heading_text`/`_split_blocks`）是脆弱接口 → 请上游加公开别名再导。
- frontmatter 扁平解析器：渲染只写单行值，暂不动；在 index_table.py 注释里加一行"frontmatter 只支持单行值"的边界声明。

---

## 2. 检索导航段（kb_retrieval/）：navigator 已立正，周边要收口

### 2.1 navigator.py（已完成，7 条契约测试 + 全仓 290 绿）

设计、流程、测试口径见 `docs/T26-EXECUTION.md` 第 1 节，不重复。**尚未接线的部分：**
- 没接进 kb_web 任何路由；
- 起始页粗筛用 retrieve() 默认参数，没用 terms.py 词项路；
- 真模型验收（5 问 × 小红书库，起始页选对率 ≥80%）等 T11。

**整改新增一条：** navigator 读页用 `_load_page` 只拿 definition+links，**没有页正文**——q1"证据是否足够"的判断依据只有 60 字定义摘要，判断力天然偏弱。接入 T5b 正文后，把 `_read_pages` 的 summary 从"definition 截 100 字"升级为"definition + 正文首段"，q1 的判断质量才有实质提升。这是 T5b 接入的第二个理由。

### 2.2 cards.py 定性：不删，降级为"企业库专用路线"

cards 的 flat 打分在**没有 Wiki 拓扑的库**（页空、零出链）上是唯一可用的路线；在有拓扑的库上是跑偏。整改不是删，是**明确分工并写进模块头注释**：
- 企业库（无 pages 正文/无出链）→ cards 路线；
- Wiki 库（有 definition/有 links）→ navigator 路线；
- 路由判据：建库时往索引表写一行 `topology`（pages 表有正文比例 + 出链总数），查询时读它选路线，不靠模型猜。
- 第一轮审查的 cards bug（`_score_chunk` 双倍权重只给 needles[0]）照 T26-EXECUTION §2.5 修。

### 2.3 terms.py 的 STOPWORDS 依赖违规

`terms.py:103` `from kb_query import STOPWORDS` 是 Wiki 线 import RAG 线模块的现成违规（§0 红线 1）。虽然只是常量，但这条 import 会把 576 行的 kb_query.py 整个拉进 Wiki 线的依赖图。

**整改：** STOPWORDS 挪到 kb_core/config.py（或 kb_ingest/），两边各自 import kb_core。挪的时候 diff 一下两线用法有没有分叉（如果 RAG 线的 parse_query 对它有增删，分成两个常量）。

### 2.4 题量口径矛盾：16 vs 32

terms.py:46 `MAX_QUESTIONS_PER_CALL=16`（注释引阿里云限制）与 T1B 文档的"32 题/255 选项"矛盾。navigator 的 DAG 三问一次只发 3 题，不受影响；terms 全库精筛 223 页=12 批也不受影响。**整改：** 查 LingDT 官方文档定死一个数，写进 kb_core/decision/provider.py 的常量区，两处引用同一个常量。

### 2.5 遗留五 bug（T26-EXECUTION §2 已列全）

answerer insufficient 误判、merge 丢 confidence、citations 口径、router 注册表损坏、cards 权重——修法都在文档里，此处不重复。**其中 answerer 和 retriever 的三处属于 Wiki 线**，router 和 cards 各自归属自己路线，分开提交。

---

## 3. 测试与验收：两线分账

### 3.1 现状

全仓 290 条测试绿。但测试是按模块组织的，不按路线组织——看不出"Wiki 线覆盖率 vs RAG 线覆盖率"的分账。

**整改：** conftest.py 或 pytest.ini 加两个 marker（`wiki_line` / `rag_line`），存量测试文件头部打标（kb_ingest/kb_retrieval 的测试打 wiki，kb_answer/kb_query/kb_indexer 的打 rag，kb_core 的两边都算）。验收命令变成：
```
pytest -m wiki_line -q      # Wiki 线自己的账
pytest -m rag_line -q       # RAG 线自己的账
pytest -q                   # 全仓（含共用）
```

### 3.2 Wiki 线验收门（融合前的"健壮"定义，量化）

| 项 | 门槛 | 怎么测 |
|---|---|---|
| 契约测试 | kb_ingest + kb_retrieval 全模块覆盖，≥120 条 | pytest -m wiki_line |
| 修 bug 后无回归 | 全仓 290+ 保持绿 | pytest -q |
| 真模型导航 | 5 问 × 小红书库：起始页选对率 ≥80%，平均跳数 ≤3，收敛率（stop=证据足够）≥60% | T11 eval --mode navigator |
| 路径可解释 | 每问 trace 完整：起始→每跳→停步原因 | 同上，人工抽查 trace |
| 证据红线 | evidence 无 definition 正文，引用可反查行号 | 已有测试 + eval 抽查 |

**全部达标后才开融合 ticket。**

---

## 4. 执行顺序（依赖排好后无回环）

```
W1  修 terms.py STOPWORDS 违规（§2.3，半小时级，先解依赖）
W2  修 answerer×2 + retriever merge（T26-EXECUTION §2.1-2.3，每处先红后绿）
W3  RefinedGroup 加 sources 字段 + index_table 读它（§1.3）
W4  T5b 接入：build.py 加 --with-bodies 阶段 + generate 契约测试 + WikiPage 复活为输出契约（§1.1/1.2）
W5  navigator._read_pages 的 summary 升级为 definition+正文首段（§2.1，依赖 W4）
W6  cards 分工注释 + topology 判据写入索引表（§2.2）
W7  16/32 题量定数（§2.4，查官方文档）
W8  测试分账 marker（§3.1）
W9  T11 评测脚本（docs/T26-EXECUTION §3 规格不变）
W10 5 问真模型验收（§3.2 验收门）→ 达标才谈融合
```

W1-W3 半天，W4 一天（含成本预估校准），W5-W8 半天，W9-W10 依 T11 文档。**每个 W 都是独立提交**，回滚粒度到单 W。

---

## 5. 不做清单（防跑偏，同 SPEC 非目标精神）

- 不做融合层（两线各自达标前）；
- 不删 cards.py；
- 不为"统一"把两线公共小工具抽大层（共用只走 kb_core）；
- 不动 RAG 线任何行为（它的整改文档另写）；
- 不在本轮拆 kb_wiki.py 3037 行巨石（它是旧 Wiki 智能体，navigator 稳定后的退役议题，单独 ticket）。
