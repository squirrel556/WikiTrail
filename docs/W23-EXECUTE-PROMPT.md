# W23 执行提示词（发给 DSH 智能体）

你是这个仓库（`E:/ai_code_tool/kb_search`，分支 `refactor/generic-kb`）的编程助手。请完整阅读 `docs/W23-DEDUPE.md` 后，按下面顺序实施。**每完成一步就停下报告，等我确认后再做下一步**——不要一口气全做完。

## 环境

- Python 解释器：`.venv/Scripts/python.exe`（**不要用系统 python，它没装 pytest**）
- 跑测试：`.venv/Scripts/python.exe -m pytest tests/ -q`
- 当前基线：545 passed
- Windows + Git Bash，注意中文输出用 `PYTHONIOENCODING=utf-8`

## 背景（必须理解，不要跳过）

现有索引库有 **21 组字面重复页**（`python`/`Python`、`deepseek`/`DeepSeek` 等）。用户红线原话：「一定不能有重复页，这些一定得融合到一个枢纽页。」

**根因已实测查清，不要重新调查**：
- `merge_by_alias()` 函数本身是**正确的**（332 组 → 305 组，幂等，实测通过）
- 病灶是 W21 的补偿合并**只往 `merges` 账本追加了记录，没从 `groups` 列表里删掉被合并项**
- `data/refined_groups.json` 是真实数据：`merges` 里有 `{"main":"Langchain","merged":["LangChain","langchain"]}`，但 `groups` 里两条都还在
- 附带问题：`LangChain4j`（Java 框架，独立页）被错误塞进了 `Langchain` 的 aliases

## 第一步：归并出口不变量（只改 kb_ingest/refine.py）

在 `merge_by_alias()` 的 `return` 之前加一个断言函数，并调用它。

要求：
1. 新函数 `_assert_no_duplicate_canonicals(merged: dict[str, RefinedGroup]) -> None`
2. 用 `_norm()` 对所有 canonical 分组，任何一组长度 > 1 → 抛 `ValueError`
3. 错误消息必须列出**冲突的原词**（如 `python` 和 `Python`），不是 norm 键
4. 注释写清为什么在出口断言：W21 的热修复路径绕过了归并，断言让错误暴露在第一次归并

**不要改 `merge_by_alias` 的算法**——它是对的，只加出口校验。

同时给 `tests/test_refine.py` 补测试：
- 用**真实数据** `data/refined_groups.json` 跑一遍 `merge_by_alias`，断言输出无重复
- 幂等性：`merge(merge(x)) == merge(x)`
- 构造一个会产出重复的输入（比如某组的 alias 经 `_norm` 后等于另一组的 canonical），断言抛 `ValueError` 且消息含冲突词

做完后跑 `pytest tests/test_refine.py -q`，报结果。

## 第二步：索引写入闸门（只改 kb_ingest/index_table.py）

在 `build_index()` 里，**在 `with conn:` 执行 DROP TABLE 之前**加闸门。

要求：
1. 对传入的 `groups` 的 canonical 做 `_norm` 分组，任何一组 > 1 → 抛 `ValueError` 并中止
2. 消息列出全部冲突原词
3. **不提供任何逃生参数**（不要 `allow_dup`、不要环境变量开关）
4. 闸门通过后，`stats["duplicate_pages"] = 0`，让日志能证明检查跑过
5. 注释说明：宁可建库失败，不可写出一库重复页

**关键**：闸门必须在 DROP 之前。测试要验证这一点——先建一个有表的库，传入含重复的 groups，断言抛错**且原表数据还在**。

补 `tests/test_index_table.py`（**已存在，追加用例，不要新建文件**）：
- 含 `python`/`Python` 的 groups → 抛 ValueError
- 失败后数据库里的 pages 表仍存在且数据未变

做完跑 `pytest tests/test_index_table.py -q`，报结果。

## 第三步：存量修复脚本（新文件 tools/dedupe_index.py）

CLI：
```
python -m tools.dedupe_index --groups data/refined_groups.json --wiki-out <库产物目录> --db <索引库> [--prune-files] [--out data/w23_dedupe_report.json]
```

默认库路径：`%LOCALAPPDATA%/kb_wiki/index.db`（用 `kb_ingest.index_table.DEFAULT_DB`）

做的事，按顺序：

**3.1 归并重跑**
- 读 groups 文件 → 先把原文件备份成 `refined_groups.pre_w23.json`
- 跑 `merge_by_alias()` → 写回原文件（保留 `merges` 结构，`groups` 用合并后的）
- 报告记录每一组：`{"from": ["LangChain","langchain"], "into": "Langchain", "reason": "字面归一 + confidence=_pick_main"}`

**3.2 别名污染清理**
- 通用规则（不是特判）：任何组的 aliases 里，如果某个词的 `_norm` 等于**另一个独立页**的 `_norm`，把它移除
  ```python
  canonical_norms = {_norm(k): k for k in merged}
  for k, g in merged.items():
      g.aliases = [a for a in g.aliases
                   if _norm(a) not in canonical_norms or _norm(a) == _norm(k)]
  ```
- 报告逐条列出「从 X 的 aliases 移除了 Y」

**3.3 索引重建**
- 调 `build_index()` 重建（会自动走第二步的闸门验证）
- 报告新旧页数

**3.4 页面文件清理（默认 dry-run）**
- 对比新 canonical 集合与 `<wiki-out>/实体/` + `<wiki-out>/概念/` 下实际的 `.md` 文件
- 列出多余的，**默认只列不删**
- 带 `--prune-files` 才真删；删前确认该文件不被 pages/blocks/alias_index 任何一行引用
- **源笔记目录绝不在操作范围**

**3.5 共享别名报告**
- 找出「同一个 norm 指向两个**不同**的页」（不同 = `_norm` 不同）的条目
- 全部写进报告 `shared_aliases` 段，**只出报告不处理**
- 预期会有这几条：`encoder-decoderattention→{注意力机制,通用注意力}`、`检索→{Retrieval,检索}`、`rewardmodel→{Reward,奖励模型}`、`工具调用→{Function,工具调用}`、`多模态→{多模态,模态}`、`投影矩阵→{投影矩阵,矩阵}`、`bloomfilter/布隆过滤器→{Bloom,布隆}`

**测试** `tests/test_dedupe.py`：
- 临时目录造一份含重复的小 groups，跑修复，断言输出无重复、报告有合并明细
- `--prune-files` 缺省时文件不减少
- 别名清理规则：独立页的词被移除

## 第四步：验收（做完前两步和第三步之后）

1. `.venv/Scripts/python.exe -m pytest tests/ -q` 全绿（545 + 新增）
2. 对真实库跑修复脚本，报告：
   - groups 332 → 305
   - 索引 305 页
   - 修复后再查 `_norm` 唯一性，输出 0 组重复
   - alias_index 冲突数（40 → 只剩共享别名）
3. `--prune-files` 的 dry-run 清单给我看，**先别真删**

## 红线

- 不改 `merge_by_alias` 的算法
- 不自动处理共享别名（Bloom/布隆 这类需要人看内容）
- 不动 `kb_retrieval/`、`kb_wiki_search.py`、向量产物
- 源笔记只读
- 不静默失败：任何合并、移除、删除都要进报告

## 报告格式

每步做完给我：改了什么文件、新增几条测试、pytest 输出摘要、遇到的不确定点。**如果你是猜的，标明是猜的。**