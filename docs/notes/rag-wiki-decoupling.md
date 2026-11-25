# RAG 线与 Wiki 线的边界（kb_search 重写说明）

日期：2026-11-25　分支：refactor/generic-kb

用户口径（原话）：「耦合的地方宁愿重新写，也不混在一起」。据此 RAG 线不再从
`kb_query.py` / `kb_wiki.py` / `kb_agent.py` 里抽共享方法，而是新建独立包
`kb_search`，旧模块原样留给 Wiki 线。

## 1. 两条线各管什么

| | RAG 线 | Wiki 线 |
|---|---|---|
| 入口 | `kb_answer.KBAnswer.ask()`、`KBAnswer.search_direct()` | `kb_wiki`（目录页选页 → 顺双链扩展 → 作答） |
| 召回 | 四路**直接**匹配：FTS5 bm25 / 原文 LIKE / 标题+文件名 / 别名 | 目录与索引表、实体页导航、双链扩展（自身循环负责） |
| 双链扩展 | **不做**（`hops = 0`） | 做，且由 Wiki 决定跳数与预算 |
| 概念页/实体页 | 只当普通笔记，不进「实体线索」这类图谱概念 | 是一等公民（`is_empty=1 AND note_type IN ('概念','实体')`） |
| 依赖 | `kb_config` + `sqlite3` + 可选 Qdrant | `kb_query` / `kb_indexer` / Qdrant / LLM 决策模型 |

## 2. 新包 `kb_search/` 的契约

- `parse(query) -> ParsedQuery(raw, keywords, exact_terms, question_type)`
- `direct_hits(conn, parsed, limit=10, note_type=None, tag=None, dir_prefix=None) -> list[dict]`
  每条命中带 `rel_path/abs_path/title/note_type/is_evidence/heading_path/seq/start_line/end_line/text/match_type`
- `Channel(label, hits, match_type=None, source="直接命中", decay=None, vector=False)`
- `fuse(parsed, channels, tuning=None) -> list[dict]`（按 `(rel_path, start_line)` 合并，各通道取最大分不叠加）
- `compose_answer(parsed, evidence) -> dict`（`EVIDENCE_TOP_N = 5` 条证据，越界引用在生成时就编号）
- `resolve_tuning(question_type, tuning=None)`：白名单覆盖权重与 `vector_floor`

**硬约束（写进包头的 docstring）**：`kb_search` 不 import `kb_query` / `kb_wiki` /
`kb_agent`，不调 LLM，只依赖 `kb_config` 与 `sqlite3`。要加新通道，就新增 `Channel`，
由调用方声明它的 `source` 与 `decay`——融合算法本身不认识任何业务概念。

## 3. 兼容垫片已删除（2026-11-25 17:20 迁移完成）

Wiki 线改成调用自己的新模块后，`kb_answer.KBAnswer` 里的两样垫片（`self.searcher`、`_fuse`）
**已删除**，`kb_answer.py` 不再 import `kb_query`；它只负责 RAG 编排
（`parse → direct_hits(+向量) → fuse → compose_answer`）。

Wiki 线新增的三个模块（都在仓库根，与 `kb_search` 包并列，互不 import）：

| 模块 | 职责 | 替代了原来的什么 |
|---|---|---|
| `kb_graph.py` | 双链图查询：`backlinks / out_links / in_degrees` | `KBSearch._expand_by_links` 与 `kb_wiki` 里三处裸 SQL |
| `kb_wiki_search.py` | 目录页选页用的文本检索 + 向量命中（`VECTOR_FLOOR` 过滤） | `engine.searcher.search()`、`engine.vector.search()` |
| `kb_citation.py` | 引用校验与回答组装 `compose_with_citations` | `KBAgent._compose` 的校验段 |

同时：
- `kb_agent.py` 自己持有 `self.searcher = KBSearch(self.db_path)` 与 `_fuse_legacy(...)`
  （四通道翻译成 `Channel`，双链扩展仍取 `SOURCE_DECAY["双链扩展"]`），不再借 `KBAnswer` 的实例方法。
  Agentic 线（`/api/agent`）保留 `hops=2` 的多跳，与 RAG 线 `hops=0` 的口径区分。
- `EVIDENCE_TEXT_LIMIT` 从 `kb_agent.py` 移到 `kb_config.py`（值仍 500），两条线共用同一个截断口径。
- `kb_query.py` 原样保留给 Wiki（图扩展、`related_pages`、旧检索路径继续用它），RAG 不再依赖它。

## 3.1 仍待收敛（下一轮）

- 证据资格判定还有两份实现：`kb_config.is_evidence_page`（`kb_indexer` 建库时用）与
  `kb_query.py:544/:573` 的**内联**写法（`not is_empty and note_type != "目录"`），改口径会漏改。
- 引用校验还有两份：`kb_agent._compose`（Agentic 线）与 `kb_retrieval/answerer.py:127`，
  都还没切到 `kb_citation`。`kb_citation` 目前只有 `kb_wiki._compose` 在用。

## 4. 测试接缝

| 测试 | seam | 替换点 |
|---|---|---|
| `tests/test_kb_search.py` | `parse/direct_hits/Channel+fuse/compose_answer` | 无（真 KBIndexer 建 tmp 索引；fuse/compose 是纯函数） |
| `tests/test_answer_orchestration.py` | `KBAnswer.ask()` | `kb_search.direct_hits`、`engine.vector` |
| `tests/test_web_api.py` | Flask 路由 | 假 engine（记录是否转发 hops） |
| `tests/test_wiki_modules.py`（18 例） | `kb_graph.backlinks/out_links/in_degrees`、`kb_wiki_search.WikiSearch`、`kb_citation.compose_with_citations` | 无（tmp sqlite 手建 `files/links` 表；检索走真 FTS） |
| `tests/test_answer_orchestration.py::test_agent_owns_its_fuse_and_keeps_double_link_decay` | `KBAgent._fuse_legacy` | `KBAgent.__new__` + 只带 `db_path` 的假 engine |

全量：**315 passed in 14.50s**（零网络、零模型调用）。

## 5. 已知问题

- ~~企业库正文大量是表格，`compose.extract_sentences` 以「。」切句会把整行表格拼成一句~~
  **已修（2026-11-25 表格线）**：表格在切块阶段由 `kb_tables.convert_table` 整体转成 HTML 且**永不切开**
  （`kb_chunker._split_blocks` 的 `cur_table`/`_flush_table`，表格片段跳过 `target_chars` 与重叠尾切）；
  FTS 写 `kb_tables.strip_tags(chunk.text)`；`kb_search.compose._table_sentences` 把表格行还原成
  「列：值；列：值」。详见 `docs/notes/` 表格改造小节。
- ~~RAG 线没有自己的质量指标~~（2026-11-25 已补）：`tools/eval_rag.py` + `data/eval_cases_enterprise.json`（37 条，
  类型 compare/definition/disambig/multihop/proper/stat），指标 hit@K / coverage@K / MRR / ev_hit@5，零模型、零网络。
  口径仍待用户确认（SPEC 里的引用正确率/专有名词命中是 Wiki 线 + 决策模型口径，不能拿来当 RAG 的验收线）。

## 6. RAG 线基线（2026-11-25，企业库 987 块 / 332 页，keyword 通道）

| 配置 | hit@10 | coverage@10 | MRR | ev_hit@5 |
|---|---|---|---|---|
| **hybrid（当前生产口径）** | **86.5%** | 64.4% | 0.585 | 73.0% |
| keyword 单通道 | 78.4% | 55.9% | 0.571 | 73.0% |
| semantic 单通道 | 75.7% | 49.5% | 0.601 | 70.3% |
| 标题 df 门槛 0.05（上一版） | 70.3% | 46.2% | 0.514 | 70.3% |

- 向量维度 1904 点（target_chars=800 的 1904 块，全量重建 4003s ≈ 67 分钟，CPU 上跑 jina-v3）。
- hybrid 分型：compare 100%、proper 100%、stat 100%、multihop 100%、definition 70%、disambig 0%。
  semantic 单通道 compare/multihop 的 MRR 是 1.000（对照类问题几乎只靠语义就能定位），
  但 proper/stat 明显更差（71.4%/83.3%）——所以混合不是可选优化，是必需。

- 分型（当前配置）：stat 100%、proper 100%、compare 87.5%、definition 60%、multihop 75%、disambig 0%。
- 消融（同一索引、同 37 条）：`core_terms` 与 `EXACT_TERM_MAX_DF_RATIO` 对 hit@10 影响为 0（core 只让 MRR 从 0.573 掉到 0.560，
  档在噪声内，保留是为了不让提问结构词进 FTS 的 OR 分母）；**只有标题 df 门槛动指标**。
- 标题门槛扫过 0.03/0.05/0.08/0.10/0.15/0.20/关闭：0.05 会把「文档」「技术方案」这类中等泛词一起挡掉，
  对照类从 87.5% 掉到 50%；0.20（= 66/332 篇）是唯一同时保住对照类、又把定义类从 50% 提到 60% 的位置。
- 未解决：disambig 0/2（「技术架构设计」两份同名文档要按单位消歧，纯文本通道给不出区分信号）；
  definition 仍有 4 条把术语页压到后面。
