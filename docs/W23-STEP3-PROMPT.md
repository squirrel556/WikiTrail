# W23 第三步执行提示词（接第二步之后）

第二步已验收：闸门在 `build_index()` 函数体内、`with conn:` 之前，`_dup_norm` 别名避开本地 `_norm` 同名覆盖，`connect()` 挪到闸门后不留空 db。554 passed。你报告的那两个不确定点都成立且无需处理。

## 我替你查到的一个坑（第三步必须先处理）

`merge_by_alias()` **合并时不会合并 sources**——`model_copy(update={"aliases":…, "links":…})` 只带了这两样。实测当前数据 25 个合并组里 **11 组会丢来源**：

```
GitHub: 丢来源14条 丢链接1条
Retrieval: 丢来源5条
工具调用: 丢来源3条
Workflow: 丢来源5条
Langchain: 丢来源1条
...
```

**这不是 bug，因为 `build.py` 建库时会重算**：

```python
# build.py:558 —— 渲染之后、索引之前
fill_group_sources(groups, notes)   # 按 canonical+aliases 全量扫原文，重算 sources
```

但**你的修复脚本如果直接调 `build_index()` 而不先 `fill_group_sources()`，就会把空 sources 写进索引**——页面会失去"来源笔记"这个证据红线。

所以第三步必须遵守：**修复脚本写回 `refined_groups.json` 时，sources 一律置空并注明交给建库重算；如果脚本自己建索引，必须先 `fill_group_sources(groups, notes)`，而这就意味着脚本要接收 `--source <笔记目录>` 参数。**

---

## 第三步：存量修复脚本 tools/dedupe_index.py

### CLI

```
python -m tools.dedupe_index --groups data/refined_groups.json --wiki-out <库产物目录> --db <索引库> [--source <笔记目录>] [--prune-files] [--out data/w23_dedupe_report.json]
```

- `--db` 默认 `kb_ingest.index_table.DEFAULT_DB`
- `--source`：给了才建索引（走 fill_group_sources 重算）；没给就**只修 groups 文件 + 出报告，不碰索引**
- `--prune-files`：默认 dry-run
- `--out` 默认 `data/w23_dedupe_report.json`

### 3.1 归并重跑（核心，先做这步并单独报告）

- 备份原文件 → `<同目录>/refined_groups.pre_w23.json`（**已存在就报错退出**，不覆盖备份）
- 读 groups → `merge_by_alias()`
- 写回原文件：`{"count": len(merged), "merges": <原 merges + 本次新合并>, "groups": [...]}`
- **写回的 groups 里 sources 置空**（`g.sources = []`），文件里加注释字段 `"_note": "sources 由建库时 fill_group_sources 重算，文件里的值不可信"`
- 报告 `merge_details`：每一组 `{"from": [原词们], "into": 主词, "scores": {词: 计算分}}`——把 `_pick_main` 的打分也列出来，方便复核主词选择是否合理

### 3.2 别名污染清理

通用规则（不是特判）：

```python
canonical_norms = {_norm(k) for k in merged}
for k, g in merged.items():
    removed = [a for a in g.aliases if _norm(a) in canonical_norms and _norm(a) != _norm(k)]
    g.aliases = [a for a in g.aliases if a not in removed]
```

- 报告 `alias_removals`：逐条 `{"page": k, "removed": a, "reason": "该词是另一独立页的正名"}`
- 预期至少清掉 `LangChain4j`（从 Langchain 的 aliases）

### 3.3 索引重建（仅 --source 给了才做）

顺序必须是：

```python
fill_group_sources(groups, notes)      # 先重算来源
build_index(groups, db_path, wiki_root=..., bodies=...)
```

- `bodies`（页面综述）从哪来：`work_dir/page_contents.json` 的 `WikiPage.summary`。**不重新调模型**——修复不生成正文。文件不存在就传空字典，report 里注明"综述未回填，navigator 会退回 definition-only"。
- 报告新旧页数；若闸门拒绝（说明 3.1 没生效）必须整体失败退出。

### 3.4 页面文件清理（默认 dry-run）

- 对比「新 canonical 集合」与 `<wiki-out>/{实体,概念}/*.md` 的实际文件名（用 `DIR_BY_TYPE` + `_safe_filename` 生成期望文件名）
- 多余文件列出到 `stale_files`
- `--prune-files` 才删；删前断言该文件不被 pages/blocks/alias_index 任何一行引用（删除顺序：先删文件再建索引会不一致，**先建索引再删文件**）
- **源笔记目录绝不在操作范围**，代码里硬断言：删除路径必须在 `<wiki-out>` 之下

### 3.5 共享别名报告（只出报告）

- 归并+清理后，同一个 `_norm` 仍指向两个**不同** `_norm` 的页 → `shared_aliases`
- 预期：`encoder-decoderattention→{注意力机制,通用注意力}`、`检索→{Retrieval,检索}`、`rewardmodel→{Reward,奖励模型}`、`工具调用→{Function,工具调用}`、`多模态→{多模态,模态}`、`投影矩阵→{投影矩阵,矩阵}`、`bloomfilter/布隆过滤器→{Bloom,布隆}`
- **不处理**，只列，report 加 `"action": "manual"`

### 测试 tests/test_dedupe.py

1. 临时目录造含重复的小 groups（含 sources 有值）→ 跑修复 → 输出无重复、**写回文件的 sources 全空**
2. `--prune-files` 缺省：文件数不变
3. `--prune-files` 开启：多余文件被删，仍在用的文件不动
4. 别名清理：独立页的词从别的页 aliases 移除
5. 不给 `--source`：索引不被触碰（db 的 mtime/内容不变）
6. 备份已存在时拒绝运行

## 执行顺序（重要）

1. **先只做 3.1 + 3.2 + 报告**，跑通测试，**停下来报告**
2. 我确认 merge_details 和 alias_removals 没问题后，再做 3.3-3.5

原因：3.1 会改 `data/refined_groups.json`，是真实数据；`_pick_main` 在 4 组上选了低 confidence 的词（Codex 而非 codex、Reward 而非 reward 等），需要我人工看一眼主词选择是否可接受，再往下走。

## 红线

- 不改 `merge_by_alias` 算法
- 写回文件时 sources 置空（交给建库重算），不得把合并丢掉的空 sources 当成真相
- 备份不覆盖
- 源笔记只读
- `--prune-files` 默认关
- 不静默：每个合并、每个别名移除、每个删除都进报告

## 报告格式

每步：改了什么、新增几条测试、pytest 摘要、不确定点。**猜测要标明是猜测。**