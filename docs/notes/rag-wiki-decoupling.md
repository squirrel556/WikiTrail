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

全量：**329 passed in 13.61s**（零网络、零模型调用）。

## 5. 已知问题

- ~~企业库正文大量是表格，`compose.extract_sentences` 以「。」切句会把整行表格拼成一句~~
  **已修（2026-11-25 表格线）**：表格在切块阶段由 `kb_tables.convert_table` 整体转成 HTML 且**永不切开**
  （`kb_chunker._split_blocks` 的 `cur_table`/`_flush_table`，表格片段跳过 `target_chars` 与重叠尾切）；
  FTS 写 `kb_tables.strip_tags(chunk.text)`；`kb_search.compose._table_sentences` 把表格行还原成
  「列：值；列：值」。详见 `docs/notes/` 表格改造小节。
- ~~RAG 线没有自己的质量指标~~（2026-11-25 已补）：`tools/eval_rag.py` + `data/eval_cases_enterprise.json`（37 条，
  类型 compare/definition/disambig/multihop/proper/stat），指标 hit@K / coverage@K / MRR / ev_hit@5，零模型、零网络。
  口径仍待用户确认（SPEC 里的引用正确率/专有名词命中是 Wiki 线 + 决策模型口径，不能拿来当 RAG 的验收线）。

## 5.1 证据池被「类别词」挤占（已修）

- 现象：hybrid 候选池命中 86.5%，证据池只有 73.0%。
- 原因：证据池取融合结果前 5 条（kb_answer.py:121），页面级命中给满分（标题 1.0 × 问题词覆盖率），
  语义命中加权后只有 0.12~0.25。企业库标题是文档 H1、几乎都以类别词结尾（「…技术架构设计文档」），
  于是「文档」一词命中 25 个标题（7.5%，低于 20% 的 df 门槛）就能一次塞进十几页同分条目占满 5 个
  证据位，金标页排在 fused 第 6~10 被截掉。
- 修法：kb_search/fuse.py 记录每条命中的类别词（词占标题比例 < 0.34）；kb_search/compose.py 新增
  select_evidence()，类别词最多占 1 个证据位，主题词（「项目人员清单」6/11 = 0.55）不限条数。
- 效果：hybrid ev@5 73.0% → 78.4%，hit@10 / coverage / MRR 不变；keyword 不变；321 passed。
- 坑（重要）：ops_edit_file 保留文件 mtime，Python 会复用旧 pyc，改完代码跑出来的还是旧行为
  （一度以为「改了没反应」）。改完必须清 __pycache__ 或把 PYTHONPYCACHEPREFIX 指到临时目录再测。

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

## 6.1 章节级证据回补（small-to-big，2026-11-25 夜）

- 动机：证据池只给命中片段本身，读者拿到的常是半句话（片段中位 336 字、章节中位 393 字、
  98.3% 的章节 ≤1500 字）。思路是「小块检索、大块交卷」。
- 实现：`kb_search/expand.py` —— 命中片段按 (rel_path, heading_path) 找回整节；
  整节 ≤1500 字或含表格就整节替换，否则退回「前一段+本段+后一段」的预算式拼接（命中段必留）；
  证据池 5 条批量回补。`kb_answer.ask()` 加第 6.5 步，path 里多 `evidence_chars`/`evidence_expanded`；
  引用条目带 `expand_mode`（section/neighbors/none），回补成整节的抽 3 句、片段照旧 2 句。
- 抽句随之收紧（`kb_search/compose.extract_sentences`）：表格行改到正文句之后补位（同分时正文优先），
  「文档元信息 / 修订记录 / 审批栏」这类模板行默认不参与抽句（含问题词才留）。
  改之前回补后答案会变成表格倾泻（D03 变成「序号：1；回款日期：2023-10-20；…到账账户：中国建设银行…」）。
- 实测（37 条企业库用例，同一索引，回补前 / 回补后）：

| 模式 | 答案字数 | 答案句数 | 关键词覆盖率 | 模板行占比 | 长句占比 | 单条耗时 |
|---|---|---|---|---|---|---|
| keyword | 130.7 → 167.7（1.28×） | 2.4 → 3.5 | 16.2% → 16.4% | 6.3% → 7.2% | 2.7% → 2.7% | 0.12s → 0.09s |
| hybrid | 241.4 → 380.7（1.58×） | 2.9 → 7.9 | 22.8% → 22.8% | 9.4% → 5.8% | 7.4% → 6.6% | 0.78s → 0.66s |

- 结论：**回补解决的是「上下文够不够看」，不是「找不找得到」**。关键词覆盖率一条没动——
  本库片段本来就接近章节大小（中位 336 vs 393 字），所以召回不涨，只是同一节里多给了几句上下文。
  代价是答案变长 1.3~1.6 倍；收益是引用可回溯到整节行号、模板噪声反而被抽句规则压下去。
- 因此真正的卡点仍在别处（按价值排序）：① 没有重排（融合后前 10 条靠词面分数排）；
  ② disambig 0/2（两份同名文档缺单位/年份这类结构化信号）；③ definition 类仍把术语页压在后面。
- 测试：`tests/test_evidence_expand.py` 8 例（整节回补、超长退回前后段、表格章节整节保留、
  标题路径对不上退回前后段、单段章节即自身、查不到原样返回、批量顺序、回补后多抽一句+行号覆盖整节）。
  全量 **329 passed in 13.61s**。

## 6.2 重排（cross-encoder）试过，负结果（2026-11-26 凌晨）

- 模型：`bge-reranker-v2-m3-int8`（ONNX 官方仓库的 int8 动态量化版，570.7 MB，不是 fastembed 内置名字下载的那份）。
  为什么选 int8：仓库里 6 个变体（fp32 2.27G / fp16 1.14G / int8 570M / q4f16 702M / q4 1.25G / bnb4 1.23G），
  CPU 上只有 int8 又小又快；fp16 在 CPU 反而更慢，q4 系是给 GPU / 浏览器的。
- 落地形态：`.tmp_tests/rerank_onnx.py`（onnxruntime + tokenizers 直接跑，绕开 fastembed 的模型注册表），
  权重在 `models/rerank/bge-reranker-v2-m3-int8/`（570 MB，用户决定保留，供后续实验）。**没有接进生产链路**。
- 即时验证：问「告警等级怎么划分」，相关片段 0.715、无关片段 -7.55 —— int8 量化没把模型量化坏。
- 37 条用例、同一批候选、四组对照（hybrid，pool=20）：

| 配置 | 证据命中@5 | 证据 MRR | 说明 |
|---|---|---|---|
| **A 现有证据选择（生产口径）** | **81.1%** | 0.592 | definition 60% / stat 83% |
| B 重排前 10 后直接取前 5 | 70.3% | 0.566 | definition 40% / multihop 75% |
| C 重排 10 后再走现有证据选择 | 59.5% | 0.514 | stat 直接掉到 17% |
| D 候选放宽 20 篇再重排再选 | 73.0% | 0.594 | definition 70%、proper 71% |

- 结论：**重排全面不如现有流程**，代价还是 1.47s/查询（CPU，10 篇）。
  根因不是模型不行，是失败模式不匹配：definition/stat 这类错在「金标文档根本没进候选」，重排只能给已有候选换顺序；
  而现有流程里「类别词只占 1 个证据位」这条规则，比重排更能挡住同项目其它文档的干扰。
- 顺带否掉的：把候选池从 10 抬到 20/30 也**没用**（生产口径文章固定 10 篇时：
  pool=10 → 文章命中 86.5%/证据 78.4%；pool=20 → 78.4%/73.0%；pool=30 → 83.8%/75.7%）。
  之前一次测出 pool=20「变好」，是因为那次把 final_limit 也跟着放到 20、展示的文章变多了，属于口径假象。
- 生产代码零改动（重排只存在于 `.tmp_tests/` 实验脚本），所以全量测试仍是 **329 passed**；评估产物在 `data/eval_rerank_int8.json`。
- 下一步（按价值）：① disambig 0/2 —— 需要单位/年份这类结构化信号做过滤；② definition 命中率 70% ——
  需要查询理解（问法 → 术语页优先）而不是换打分器；③ 把 `tools/eval_rag.py` 接进 CI，防止再退化。

## 7. 语料副本隔离（原始文档只读）

用户规矩：原始文档不能改；RAG 与 Wiki 两条线各自复制出语料副本、单独处理。

- 落地（`kb_library.py`）：建索引前先把来源目录镜像同步到「向量库旁的 corpus/」
  （`_corpus_dir_for` + `_sync_rag_corpus`），切块与向量化全部发生在副本上。
  `copy2` 保留原文件修改时间 → 索引按 mtime/size 的增量跳过不会被换目录误触发；
  来源删除的文件从副本镜像删除；`.obsidian`/`.git`/`.trash` 不复制；副本与来源互相嵌套直接拒绝。
- 检索解析（`resolve_search_base` / `get_searchable_bases`）：原文件夹拿不走时，只要副本还在，
  知识库照常「可检索」。
- 测试：`tests/test_corpus_copy.py` 6 例（复制保 mtime、增量与镜像删除、嵌套拒绝、
  `run_index_job` 只读写副本、来源消失仍可重建、来源与副本都缺时落 failed 记录）。全量 **375 passed**。
- 企业库迁移：注册表 1a9a5b77060c 的 index/qdrant/corpus 三路径统一指向本项目
  `data/eval_work/`。迁移时发现旧记录仍指向已搬空的旧目录
  （`E:\ai_code_tool\爬取信息浏览器\kb_search\...`，路径不在 DATA_DIR 内不被采信 → 回退到已删除的
  受管副本，Web 列表会误报「索引文件缺失」）——已修复。语料副本 332 个 md，逐文件
  size/mtime 与原库一致，原库零改动；误写进旧树的 corpus 已清理。
- 说明：现索引是迁移前建的，命中里的 abs_path 还显示原库路径；下次重建后自然变为副本路径，
  不影响检索与引用。

## 8. 证据挑选改用重排模型（用户拍板：候选 20 片段 → 打分 → 前 5 条）

用户拍板（2026-11-26）：挑 Chunk 挑 20 个，用重排模型挑 5 个；small-to-big 回补保留（「很不错」）。

- 流程（`kb_answer.ask` 第 6 步）：融合候选（已按文章合并到 10 篇）里取**证据合格**的前
  `RERANK_POOL=20` 个片段 → 交叉编码器逐对（问题, 片段）打分 → 分数前 5 条进证据池。
  同一篇笔记只占一个证据位（取该篇最高分片段），5 个位子留给 5 篇不同文章；
  片段文本先 `kb_tables.strip_tags`（表格 HTML 标签对模型只是噪声）。
- 实现：`kb_search/rerank.py`（`Reranker` 懒加载 ONNX int8 模型 + `select_by_rerank`；
  不走 fastembed 注册表，直接 onnxruntime + tokenizers，512 token 截断，batch 8）。
  回退三级：模型文件缺失 / tuning 显式 `rerank=False` / 打分抛异常——都回规则选择
  （`select_evidence`，类别词限位不变），请求不会挂。`path` 新增 `rerank_used` 可观测。
- 37 条企业库用例对比（`data/eval_rerank_select.json`，同一索引）：

| 配置 | 证据命中@5 | MRR | 文章命中@10 | 平均耗时/问 |
|---|---|---|---|---|
| 重排开（默认） | **83.8%** | 0.585 | 86.5% | 2.84s |
| 重排关（规则选择） | 78.4% | 0.585 | 86.5% | 0.68s |

  - 分型：definition 50%→70%（D04/D07 救回：重排把「中国中车 ERP 技术架构设计」「中化物联网
    项目管理计划」顶进池，规则路径前五被同分页占着）；stat 83%→100%（S02 人员清单）；
    proper 100%→86%（P03 一条丢：重排偏爱了中国石油大数据平台，压掉中信证券 OA 测试报告）；
    disambig 仍 0/2（金标是空壳页、根本没进候选——结构性问题，重排救不了，与 §6.2 判断一致）。
  - 与 §6.2 负结果不矛盾：那次的四个变体改的都是**文章池大小**（pool=10/20 指文章数，
    抬到 20 连文章命中都掉）；本次文章池不动（10 篇），**在池内片段层面**重排——
    召回零损失，只动「证据挑选」这一层，所以是净收益。
  - 代价：CPU int8 打 20 对约 2.1s/问（首问含模型冷启动几秒）。
- 测试：`tests/test_rerank_select.py` 12 例（纯函数 7 + ask 接线 5：模型排序、池 20 与空页过滤、
  表格去标签、三种回退、tuning 关闭走规则、重排结果照常进回补、同篇只占一席）。
  全量 **420 passed**。
