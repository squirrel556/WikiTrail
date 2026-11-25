# Wiki 线 × RAG 线 耦合检测报告

日期：2026-11-25　仓库：E:/ai_code_tool/kb_search/（当时 git 状态：仅 M docs/notes/rag-wiki-decoupling.md）
性质：**只检测，未改任何一行代码。**（检测过程临时建过 .tmp_schema_check.py 探测两个库的表结构，跑完即删。）

## 一、检测口径

按 docs/notes/rag-wiki-decoupling.md §1–§3 与各模块头注释划分：

- **RAG 线**：`kb_search/` 包（parse / direct_hits / fuse / compose）、`kb_answer.py`
- **Agentic 线（RAG 家族）**：`kb_agent.py`（/api/agent，hops=2）
- **Wiki 线**：`kb_wiki.py`、`kb_query.py`、`kb_graph.py`、`kb_wiki_search.py`、`kb_citation.py`、`kb_retrieval/`（terms / cards / confirm / navigator / retriever / router / vectors / answerer）、`kb_ingest/`（Wiki 建库）、`kb_core/`（决策层）
- **建库底座（两线共用）**：`kb_indexer` / `kb_parser` / `kb_chunker` / `kb_tables` / `kb_migrate` / `kb_vector`
- **应用壳（允许两线都接）**：`kb_web` / `kb_cli` / `kb_library`

## 二、总结论

**RAG 线对 Wiki 是干净的；耦合全部长在 Wiki 这一侧，最大的一个结是 kb_agent。**

- `kb_answer.py:18-24` 只 import kb_config / kb_vector / kb_search——文档里说的「垫片已删」属实。
- 但 Wiki 线**调 LLM、调决策模型至今全部经过 kb_agent（Agentic 线模块）**：主循环（kb_wiki）、建库（kb_ingest 的 refine/generate）、问答（kb_retrieval/answerer）三条子线都是。
- 而 kb_agent 自己又 import Wiki 的 kb_query 和 kb_core——两条线在这个模块身上互相缠绕。
- 另有一处数据层错位：cards.py 默认库指向 Wiki 索引，查询的却是 RAG 索引的表。

## 三、发现明细（按严重度排序）

### ① 最重：Wiki 主循环 → kb_agent（LLM/决策的唯一网关在 Agentic 模块里）

- `kb_wiki.py:109-115`：`from kb_agent import EVIDENCE_TEXT_LIMIT, chat_completion, lingdt_decide, load_dt_config, load_llm_config`
- 调用点：`kb_wiki.py:736`、`:1491`（load_dt_config）；`:1524`、`:2526`（lingdt_decide）；`:2970-2971`（load_llm_config + chat_completion 作答）
- `kb_agent.py:28` 自己承认是转出口：`from kb_config import EVIDENCE_TEXT_LIMIT, resolve_setting  # noqa: F401（kb_wiki 从这里取）`
- `kb_agent.py:150-155` 自己承认保留 load_dt_config / lingdt_decide 转发函数「是为了不改 kb_wiki.py 的既有调用点」
- 含义：文档里删的是 kb_answer→kb_query 方向的垫片；kb_agent→kb_wiki 方向的垫片不但还在，Wiki 主循环的 LLM 调用也走它。Wiki 线无法脱离 Agentic 模块运行。
- **连带反向缠绕**：`kb_agent.py:29` `from kb_query import KBSearch`（:236 self.searcher、:408/:519-520 使用）；`kb_agent.py:161-162` `from kb_core.config import dt_config` / `from kb_core.decision.systemone import SystemOneProvider`。kb_agent 一个模块同时握着 Wiki 检索（kb_query）、Wiki 决策（kb_core）、RAG 融合（kb_search）。其中 kb_query 一条文档 §3 声明过（Agentic 自持 searcher、hops=2）；kb_core 两条文档没提。

### ② Wiki 建库线 → kb_agent（T4 精筛 / T5 生页的 LLM 全走它）

- `kb_ingest/refine.py:239`、`:290`、`:535`、`:539`（load_llm_config / chat_completion / LAST_LLM_USAGE）
- `kb_ingest/generate.py:265`、`:308`
- `tests/test_refine.py` 4 处 import kb_agent（monkeypatch 打的就是它）——测试接缝也绑死在 Agentic 模块上
- 另：LAST_LLM_USAGE 是 kb_agent 里的全局可变计数器，kb_ingest 与 tools/eval* 都从它读 token 账目——共享可变状态住在 Agentic 模块里。

### ③ Wiki 问答线 → kb_agent

- `kb_retrieval/answerer.py:216`、`:218`（函数内 lazy import load_llm_config + chat_completion）——T11 的 Wiki 作答路径。

### ④ cards.py 读 RAG 线的索引库（数据层耦合 + 默认路径错位）

- `kb_retrieval/cards.py:13-16` 头注释自认：「cards —— 企业库那套 files/links/chunks（原生 RAG 索引，没有 pages 表）」
- 实测两个库的表结构（2026-11-25）：
  - `%LOCALAPPDATA%/kb_wiki/index.db`（Wiki 索引）= pages(223) / alias_index / blocks(84)，**没有 files 表**
  - `data/kb_index.db`（RAG 索引）= files(329) / links(4632) / chunks(790) / anchor_terms(266) / toc_nodes…，**没有 pages 表**
  - `data/eval_work/kb_index.db` 同 RAG 结构（files 332 / links 7518 / chunks 1904）
- 错位点：`kb_retrieval/cards.py:23` `from kb_ingest.index_table import DEFAULT_DB`，而 `kb_ingest/index_table.py:63` 的 DEFAULT_DB 指向 **Wiki** 索引库 → cards 的 SQL 查 files/links/chunks，不显式传 db_path 就打不开表（tools/eval_cards.py 是显式传 --db data/eval_work/kb_index.db 才跑通的）。
- 对照：`kb_retrieval/navigator.py` 是干净的——只 import kb_core / kb_ingest.index_table / kb_retrieval.retriever，读 pages 表（Wiki 索引）。

### ⑤ Wiki → 建库底座（kb_parser / kb_chunker / kb_migrate / kb_indexer / kb_vector）

- `kb_wiki.py:102`（kb_indexer.segment_text 分词）、`:103`（kb_migrate.MIN_ANCHOR_TERM_LEN）、`:104`（kb_parser 三个函数）、`:105`（kb_chunker.build_chunks）
- `kb_query.py:17`（kb_parser.clean_display_text）
- `kb_ingest/blocks.py:26`（kb_chunker 的**私有函数** _fold_inline_images / _heading_text / _split_blocks——跨模块用下划线私有名，最脆的一处）
- `kb_ingest/build.py:46`（kb_parser.parse_markdown）
- `kb_retrieval/vectors.py:85 / :139 / :171`（kb_vector.embed_texts；vectors.py:15 自己声明「复用同一个 embedding 模型」）
- 分层说明：kb_indexer 的表结构 + kb_vector 在文档 §1 与 kb_wiki_search.py:9 头注释里宣布过是「两线共享底座」；kb_parser / kb_chunker / kb_migrate 没宣布过；私有函数引用没宣布过。

### ⑥ 共享物理库 + 共享配置桶（结构性，文档声明过一半）

- `kb_query.py:16`、`kb_graph.py:10`、`kb_wiki_search.py:20` 默认 `from kb_config import DB_PATH`（= data/kb_index.db，RAG 建的库）→ Wiki 的图扩展 / 回链 / 检索默认打开 RAG 索引库；kb_indexer 哪天改表结构，Wiki 线直接被打断。
- `kb_wiki.py:53-101` 从 kb_config import **46 个 WIKI_* 调参常量** + is_evidence_page；`kb_citation.py:9`（EVIDENCE_TEXT_LIMIT）；`kb_core/config.py:19`（resolve_setting）→ kb_config 一个文件同时装 RAG 的路径 / Qdrant / embed 配置和 Wiki 的全部调参。
- 文档 §3.1 已列的两份证据资格判定（kb_config.is_evidence_page vs kb_query.py:544/:573 内联）也住在这里。

## 四、验证过是干净的

| 模块 | 结论 |
|---|---|
| kb_answer.py:18-24 | 只 import kb_config / kb_vector / kb_search ✓ 垫片删除属实 |
| kb_search/ 包 | 不 import kb_query / kb_wiki / kb_agent、不调 LLM ✓（小出入：实际 import 了 kb_tables / kb_parser，并非文档所写「只依赖 kb_config 与 sqlite3」——RAG 内部分层问题，不算两线耦合） |
| kb_graph.py / kb_citation.py | 只 import kb_config ✓ |
| kb_wiki_search.py | 只 import kb_config ✓（头注释声明不 import kb_search / kb_answer / kb_query，属实） |
| kb_retrieval/navigator.py | 只 import kb_core / kb_ingest.index_table / kb_retrieval ✓ |
| kb_retrieval/terms.py / confirm.py / router.py / retriever.py | 只碰 kb_core / kb_ingest / kb_retrieval（terms.py:103 的 kb_query.STOPWORDS 是 Wiki 线内部） |
| kb_agent.py:29-31 | import kb_query + kb_search：Agentic 线，文档 §3 声明过（hops=2、自持 searcher），算声明内 |
| kb_web / kb_cli / kb_library | 壳层，两线都接，属正常 |

（tools/eval*.py 跨两线是评测工具的本分，不计入。）

## 五、附注：kb_retrieval 决议链尚未接进主链路

- kb_wiki.py 的 import 里**没有** kb_retrieval / kb_core；kb_web.py 只 import kb_agent / kb_answer / kb_config / kb_wiki / kb_library。
- 即 terms / cards / navigator / router 目前只有评测脚本（tools/eval*.py）和测试在用——Wiki 主循环走决策模型是经 kb_agent.lingdt_decide 转发，不经过 kb_retrieval。后续整改文档要定「导航链路接在哪」，这个接缝点现在是空的。

## 六、给整改文档的抓手（只列，不动手）

1. Wiki 的 LLM + 决策调用从 kb_agent 挪到独立入口（kb_core 已有 build_provider，就差这一步），kb_wiki / kb_ingest/refine / kb_ingest/generate / kb_retrieval.answerer 四处跟着切。
2. kb_agent 里那两个「为 kb_wiki 保留」的转发函数（load_dt_config / lingdt_decide）与 EVIDENCE_TEXT_LIMIT 转出口删掉。
3. cards.py 要么默认指向 RAG 库并明说它是跨线模块，要么修掉 DEFAULT_DB 的错位。
4. 文档 §3.1 自己列的：证据资格判定两份、引用校验两份（kb_agent._compose 与 kb_retrieval/answerer.py:127）。
5. kb_ingest/blocks.py 对 kb_chunker 私有函数的引用，改为公开接口或挪函数。

## 七、执行记录（2026-11-25 深夜，用户批准后拆分）

> 本文件写成时是「只检测」；用户随后批准按检测结果的 4 项拆分（「该拆的都拆开吧」），本节记录执行结果。对应 ticket：docs/TICKETS.md **T27**。

- 发现①②③ → **已修**：`kb_llm.py`（LLM 三件套）与 `kb_core/decision/calls.py`（决策转发）落地，kb_wiki / kb_ingest(refine,generate) / answerer / kb_web / eval* / test_refine 全部直连；kb_agent 624→493 行。
- 发现④ → **已修**：cards.py DEFAULT_DB 改指 kb_config.DB_PATH（RAG 库）。
- 发现⑤ → **修了一半**：blocks.py 引用的三个 kb_chunker 私有函数已公开化（fold_inline_images / split_blocks / heading_text）；kb_parser / kb_migrate 的跨用按「共享建库底座」收编。
- 发现⑥ → **修了一半**：46 个 WIKI_* 迁 kb_wiki_config.py；DB_PATH 一库两用按「共享库层」收编不改（用户确认拆库成本大于收益）。
- 抓手 4（证据资格判定两份 / 引用校验两份）：**未动**，留给 T26 整改文档。
- 验收：pytest 329 passed（与拆分前同数）；`from kb_config import WIKI_*` 0 条；`import kb_agent` 仅剩 kb_web.py:28 与 tests/test_answer_orchestration.py:257 两个合法消费点。
