# 交接：RAG 线切片（另开上下文窗口用）

> 用途：这个窗口只谈 **RAG 线切片**。Wiki 线的切块（3000 / 1600 / 400 回溯 / 知识页落盘）不在这里，见 `docs/SPEC.md` 6.2。
> 生成时间：2026-11-25，数据来自 `data/kb_index.db` 与 `data/eval_work/kb_index.db` 实测。

## 1. 硬事实（实测，不是配置推断）

配置：`build_chunks(doc, options)` 的 `target_chars` 默认 800，夹在 400~1600（`kb_chunker.py:343-345`）；**段落上限已改成与上限相同**（原来是 `max(1200, min(2400, target*2))`，等于给单个自然段开了 2~3 倍后门，1,986 字块就是它放出来的）。`CHUNK_PAGE_MAX=1000`、`CHUNK_SECTION_MAX=1200`、`CHUNK_SECTION_SPLIT_LEVEL=2`、`CHUNK_OVERLAP=150` 仍在用。参数按库存在 `index.db` 的 `meta.chunking_config` + 五个 `chunk_*` 键。

| | 文件 | 有正文 | 块数 | 节数 | 单块节占比 | p10 | 中位 | p90 | 最长 | <100 字 | <150 字 | >1200 字 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ~~当前库（重建前旧索引）~~ | ~~267~~ | ~~21~~ | ~~169~~ | ~~164~~ | ~~98%~~ | ~~75~~ | ~~226~~ | ~~579~~ | ~~1,986~~ | ~~21%~~ | ~~38%~~ | ~~4~~ |
| **当前库（重建后，1,200 / 100 / split 2）** | 329 | 329 | **790** | **667** | **93%** | 221 | 470 | **1,189** | **1,338** | 0.25% | 3.5% | 0 |
| ~~评测库（重建前旧索引）~~ | ~~332~~ | ~~105~~ | ~~1,196~~ | ~~1,098~~ | ~~95%~~ | ~~30~~ | ~~354~~ | ~~684~~ | ~~1,600~~ | ~~17%~~ | ~~20%~~ | ~~11~~ |
| **企业评测库（2026-11-25 10:25 重建后，700 / 250 / split 2）** | 332 | 105 | **987** | **1,063** | **94%** | 346 | 529 | **771** | **842** | 0% | **0%** | **0** |

上表是**块长**。**节长**（`meta.chunk_section_lens` 里合并前、无重叠的原始节长）：当前库 p10/中位/p90/最长 = 24 / 289 / **1,613** / 19,108；企业评测库（`meta.chunk_section_lens` 原始口径，重建后）= 116 / 380 / **717** / 3,490。

企业语料真身：`E:/Obsidian Vault/LLMwiki/LLM Wiki/4、企业内部项目文档`（`Raw/` + `Wiki/`，332 个 md）；`data/eval_lib/` 里只有 kb_index.db 与 qdrant，没有语料。推荐上限看的是**节长 p90**，不是块长 p90。去重正文总量：40.7 万字 / 44.1 万字（旧稿写的 11.7 万字是把重叠和重复行重复计了）。

重建前那三行（546 节长 p90、5.2 万字、38% 碎片）是旧索引（21 篇有正文、`VAULT_ROOT` 指错导致长期没更新）的快照；2026-11-25 09:30 把 `vault_root` 指到 `E:\Obsidian Vault\小红书` 并按 1,200 / 100 / split 2 重建后才是现在的数。

两条结论：
1. **块大小由标题结构决定，不由 target 决定**——95~98% 的节只有 1 块，所以"target 设 500 还是 800"在现有语料上几乎不起作用。
2. **真问题是碎片太多**（p10 只有 30~75 字），不是块太大。碎片直接对着已查明的漏题机制（证据太碎 → coverage 算不出来 → 并列退化成按文件名抽签）。
3. ~~一个 bug：最长块 1,986 字超上限~~ → **已修**：段落上限改为等于单块上限，超长段落按句末切；`tests/test_chunk_cap.py` 钉住了"任何块正文 ≤ 上限"。

## 2. 可以直接复用的东西

| 需要 | 现状 |
|---|---|
| 块大小可配 | ✅ `build_chunks` 已支持 `target_chars`（夹 400~1600），`kb_indexer` 从 `meta.chunking_config` 读 |
| 行号 | ✅ `chunks` 表已有 `heading_path` / `start_line` / `end_line` |
| 父节回填 | ✅ **不用加列**：按 `heading_path` 分组取同节所有块即可 |
| 语义边界回溯切 | ❌ 现在只有 `_apply_overlap`（复制重叠），没有"回退到句号再切" |
| `prev` / `next` | ❌ 没有；有 `heading_path` 就不必加 |

## 3. 推荐算法（已写进 SPEC 4.1.1，票 T21）

```
split_level  = 2 if 碎片率(<150字) <= 25% else 1
upper_bound  = clamp(节长 p90, 500, 1200)
merge_min    = clamp(块长 p25, 100, 250)
overlap      = 150
```

| 库 | 推荐上限 | 推荐合并下限 | split_level |
|---|---|---|---|
| 当前库（重建后 790 块 / 667 节 / 40.7 万字） | 1,200（顶到夹取上限，节长 p90 1,613） | 100（节长 p25 = 63 触底） | 2（碎片率 4%） |
| 企业评测库（重建后 987 块 / 1,063 节 / 44.1 万字） | 700（精确 717，取整到 50） | 250（精确 253，顶到夹取上限） | 2（碎片率 0%） |

口径变化（2026-11-25 09:40）：合并下限从**块长 p25** 改成**节长 p25**——块长随 target 变（按 550 建完 p25 = 292，推荐就跳到 290），节长只由标题结构决定。节长本身也必须来自原文结构（`meta.chunk_section_lens`），否则体检仍然在拿上次的输出当这次的输入。

## 4. 用户可覆盖的设计

- 界面输入"单块上限"，范围 400~1600，默认 = 推荐值；用户改了记 `chunk_source=user`，下次体检提示"推荐值已变为 X"。
- `meta` 新增：`chunk_target` / `chunk_merge_min` / `chunk_split_level` / `chunk_source` / `chunk_advice`（JSON：统计 + 推荐 + 时间 + 语料指纹）。
- API：`GET /api/chunk/advice`、`POST /api/chunk/config`（返回预计块数与预计耗时）。
- 文案："经过检测与计算：本库 329 篇 / 40.7 万字，小节长度中位 289 字、90% 的节短于 1,613 字，因此推荐单块上限 1,200 字（可调整 400–1600）"；**不许写"最优"**。顶到夹取上限时要老实说"这是本库结构决定的，再大也不建议"。
- 面板要能诚实提示"你的库标题结构已经很细，调上限影响很小，真正影响检索的是碎片合并"。

## 5. 未决 / 待办（本窗口不急）

1. ~~`tools/chunk_health.py` 是否现在就写~~ → **已写**（`tools/chunk_health.py`，只读、零 token，`tests/test_chunk_health.py` 15 个用例）。
2. ~~超限块 bug 修不修~~ → **已修**（段落上限 = 单块上限）。
3. ~~碎片合并要不要做~~ → **已做**（`kb_chunker.py` 的 `_merge_short`，在编号与重叠之前执行）：只并"自身长度 < merge_min"的碎片，优先并进**后一块**（页首摘要、空标题行本来就是给下文做引子的），后一块放不下才并前一块，两边都放不下就保留碎块也不让块超上限；反复扫到稳定。因此 `### 周一` / `### 周二` 这类**长兄弟节永远不会被揉进一块**。`merge_min=0` 等于关掉，老库行为不变。
4. ~~改参数要重建 chunks + 重跑向量~~ → **索引已重建**（当前库 329 篇 → 790 块，参数 1,200 / 100 / split 2，用时约 5 秒）；向量也已全量重建：329 篇 / 790 块、用时 **1,180.6 秒（19.7 分钟）**、0 错误，集合 `kb_chunks` 维度 **1024**（`data/qdrant/meta.json`）；`vsearch` 与「文本+向量」两路融合都跑通，`shapes (N,512) and (1024,) not aligned` 消失。企业评测库已按 700 / 250 / split 2 重建索引（987 块 / 1,063 节），向量全量重建见第 8 条。
5. ~~用户自定义上限的 UI 面板~~ → **已做**（`templates/index.html` 左栏"切片参数"卡：展示体检文案、接受 400–1600、改值 debounce 只估算、"保存"写 meta，面板自身不触发重建）。
6. **重建前的两个坑（都已解决，留档说明当时的坑）**
   - `VAULT_ROOT` 现在解析到 `kb_search/vault`（不存在）：`kb_settings.json` 里没有 `vault_root`，也没有 `KB_VAULT_ROOT` 环境变量。而 `build()` 对"扫描不到但库里有"的记录一律按删除处理——**直接跑重建会把现有 267 条文件记录清空**。重建前先把 `KB_VAULT_ROOT` 指到 `E:\Obsidian Vault\小红书`（磁盘上该库已从 `WiKi/` 改名为 `_wiki/`，所以重建后 rel_path 会整体变，双链与锚点会重算）。
   - Qdrant 里是 512 维旧向量，当前 embedding 是 1024 维，hybrid / semantic 查询抛 `shapes (N,512) and (1024,) not aligned`，只有纯 keyword 能用。重建索引时必须一并重建向量库——`KBVectorStore.build(full=True)` 会先删集合再按当前维度重，正是这条路径。
   - 补记：`data/qdrant` 是单实例文件锁，**不能一边跑 build 一边查点数**（`Storage folder ... is already accessed by another instance of Qdrant client`），只能看任务输出。
7. 体检里的"预计块数"是照**当前索引的分节结构**推的：索引落后于磁盘时会低估，已加 `estimate.note` 提示，界面显示"（按当前索引推算）"。实测偏差：当前库 829 估 / 790 实（+4.9%）、企业库 1,191 估 / 987 实（+20.6%，超了 20% 验收线，原因见 `estimate_blocks` docstring：估算只在节内合并、不跨节合并）。
8. **企业评测库重建（2026-11-25 10:25）**：备份在 `.tmp_tests/bk/kb_index-eval-before.db`；索引按 700 / 250 / split 2 建了两轮（先 240 再 250，因体检推 250）→ 987 块 / 1,063 节、987 块全 updated；向量全量重建已完成：105 篇 / **987 块** / **1,330.2 秒（22.2 分钟）** / 0 错误，集合维度 1024；验证三问 text 10 / vec 10 / fused 28~46，全部命中 `Raw/` 企业文档。
9. **`build(full=True)` 原来根本没清干净（2026-11-25 修）**：Qdrant 本地模式删集合后用同名重建，旧点会复活——实测删掉 3 点集合、同名重建只 upsert 1 点，`count` 仍为 3；重开客户端也一样。所以两库都带着上几版的残片：主库 991 点 / 790 块、企业库 1,198 点 / 987 块（多出来的是块数更大那版的旧片段），检索可能召回已不存在的段落。修法：`kb_vector.build(full=True)` 在 `_ensure_collection` 之后调新增的 `_purge_points()`（`Filter(must=[])` 匹配全部 + `count` 复核，非 0 再按 scroll 出来的 ID 兜底删），回归测试 `tests/test_vector_purge.py` 2 例。两库残留已清：991→790、1,198→987，`pytest tests` = **214 passed**。

10. **索引存放：一份物理副本、两处入口（2026-11-25 13:50）**。网页版导入的企业库 `1a9a5b77060c` 原来另外在 `%LOCALAPPDATA%\LLMWiki\knowledge_bases\1a9a5b77060c`（21M）建了一份索引+向量，与评测用的 `data/eval_work`（21.5M）内容完全重复：两边 `files 332 / chunks 987 / links 7518`、`kb_chunks` 各 987 点。改法：`kb_library.py` 新增 `_record_index_paths(record, kb_id)`，默认仍是 `MANAGED_ROOT/kb_id/{index/kb_index.db,qdrant}`；只有注册表登记的 `index_path`/`qdrant_path` **解析后位于 `DATA_DIR`（仓库 `data/`）之内**才采纳为共享副本，其它位置一律不采信（保留原来"不信任任意路径"的边界）。`get_searchable_bases`、`resolve_search_base`、`run_index_job` 都走这个解析。已把记录指向 `data/eval_work/{kb_index.db,qdrant}` 并删掉 AppData 副本。回归：`tests/test_library_paths.py` 3 例（共享生效 / 库外路径回退 / 列表状态跟随），`pytest` **240 passed**。验证：`GET /api/chunk/advice?kb_id=1a9a5b77060c` → blocks 987、needs_rebuild false；`POST /api/search`（"智能客服" 10 直命）与 `POST /api/vsearch`（10 命中，top 0.467）都从共享副本读。与 `ENTERPRISE-SCALE-PLAN.md:41`「禁止跨库共享索引表」不冲突：共享的是**同一个知识库**的同一份语料，不是把不同库的索引混在一起。

## 6. 明确不属于本窗口的东西

- Wiki 线切块：3000 字门槛、1600 字块、400 字回溯窗口、0 重叠、知识页落盘 `_wiki/知识页/`、知识页 frontmatter、上一段/下一段双链（SPEC 6.2 + T16）。
- 双链对称化、枢纽页回链清单、目录带简介、`pages.sources` 修正（T17）。
- 实体导航向量与 mention 抽取（T18）——它是检索入口，不是切片。
