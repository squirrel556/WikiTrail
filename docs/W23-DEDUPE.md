# W23 任务书：重复页零容忍（归并不变量 + 索引闸门 + 存量修复）

> 日期：2026-12-02　仓库：`E:/ai_code_tool/kb_search`　分支：`refactor/generic-kb`
> 前置：W22 已收官（545 passed，审计报告 `data/noise_audit_report_v2.jsonl`）。
> 用户红线（原话）：「一定不能有重复页，这些一定得融合到一个枢纽页。」

## 0. 根因（已实测查清，先读再动手）

**当前索引 332 页中有 21 组字面重复页**（`_norm` 归一后相同）：

```
python/Python  github/GitHub/GItHub  deepseek/DeepSeek  codex/Codex
token/Token    tool/Tool            policy/Policy      query/Query
markdown/Markdown  latex/LaTeX  transformer/Transformer  workflow/Workflow
reward/Reward  rollout/Rollout      reach/Reach        hermes/Hermes
agentic/Agentic  agentguide/AgentGuide  openpencil/OpenPencil
nature/Nature  langchain/LangChain
```

**根因不是 `merge_by_alias` 有 bug**——实测它是正确的：

```
refined_groups.json 的 332 组 → merge_by_alias → 305 组（合并 27 组，幂等）
python/Python 合并正确，github/GitHub/GItHub 三个也能合成一个
```

**真正的根因是 W21 的补偿合并操作"只记账、不执行"**：
- `data/refined_groups.json` 的 `merges` 数组里有 `{"main":"Langchain","merged":["LangChain","langchain"]}`
- 但**同一文件的 `groups` 数组里 LangChain 和 Langchain 两条都还在**
- 说明那次合并只往账本追加了记录，没有真正从 groups 列表里删除被合并项

**附带的数据污染**：`LangChain4j`（面向 Java 的独立框架，自己有一页）被挂进了 `Langchain` 的 aliases，导致别名冲突 `langchain4j → {LangChain, LangChain4j, Langchain}`。

**别名冲突共 40 条（按 norm 组算 40 条，其中 9 条 norm 是「共享别名」），要分两类处理**（详见 §3.5）：
- **真重复**（同 norm 不同大小写）：全部自动合并，实测 21 组 canonical 重复
- **共享别名**（两个**不同**的页共用同一个别名，实测 9 条 norm 组，涉及 12 个页）：
  `encoder-decoderattention → {注意力机制, 通用注意力}`、`检索 → {Retrieval, 检索}`、
  `rewardmodel → {Reward, 奖励模型}`、`工具调用 → {Function, 工具调用}`、
  `多模态 → {多模态, 模态}`、`langchain4j → {LangChain, LangChain4j}`（LangChain4j 是真独立页，
  从 LangChain 的 aliases 移除即可解决）、`投影矩阵 → {投影矩阵, 矩阵}`、
  `bloomfilter/布隆过滤器 → {Bloom, 布隆}`。**需人工判断，本票只出报告不自动改**。

**修复可行性已实测验证**：

```
refined_groups.json 332 组 → merge_by_alias → 305 组（删掉 27 组）
归并后字面重复：0
归并后 aliases 指向另一独立页：0   ← LangChain4j 污染也被顺带解决
```

## 1. 防线一：归并输出不变量（kb_ingest/refine.py）

`merge_by_alias` 逻辑不改（它是对的），但**必须在出口处校验不变量**，违反就抛错：

```python
def _assert_no_duplicate_canonicals(merged: dict[str, RefinedGroup]) -> None:
    """归并的硬不变量：任意两个 canonical 的 _norm 不得相等。
    
    为什么在出口断言而不是信调用方：W22 的教训是热修复路径会绕过归并。
    断言把错误暴露在第一次归并，而不是等到索引里长出 21 组重复页。
    """
```

- 在 `merge_by_alias` 末尾调用。
- 错误消息必须列出冲突的全部 canonical（`python` / `Python` 这样的实词，不是 norm 键），方便定位。
- **同时校验幂等性**：测试里断言 `merge(merge(x)) == merge(x)`（对 `refined_groups.json` 真实数据跑）。

## 2. 防线二：索引写入闸门（kb_ingest/index_table.py）

`build_index` 在 DROP TABLE 之前做闸门检查：

- 对所有 `groups` 的 canonical 做 `_norm` 分组；任何一组长度 > 1 → **抛 `ValueError` 并中止**，消息列出冲突词。
- 宁可建库失败，不可写出一库重复页。**不提供 `--allow-dup` 逃生口**——零容忍就要真零容忍。
- 追加一条统计 `stats["duplicate_pages"] = 0`（闸门通过后恒为 0，写进日志证明检查跑过）。

## 3. 防线三：存量修复（新文件 tools/dedupe_index.py）

一次性修复现存库。**只操作 W23 之前建出的库/产物**，跑完之后改由防线一、二保证不再发生。

### 3.1 归并重跑

```
python -m tools.dedupe_index --groups data/refined_groups.json --wiki-out <库产物目录> --db <索引库> --out data/w23_dedupe_report.json
```

- 读 `refined_groups.json` → `merge_by_alias` → 写回（保留原文件为 `refined_groups.pre_w23.json` 备份）。
- 报告里列出**每一组被合并的页**（`[python, Python] → Python`）及主词选择依据（confidence + `_pick_main` 结果）。

### 3.2 别名污染清理

- 对每个合并后的组，**检查它的 aliases 里有没有「同名的独立页」**——有就从 aliases 里移除该词（它已经是自己的页了）。
- 已知案例：`Langchain.aliases` 里的 `LangChain4j` 必须移除（LangChain4j 是独立页）。
- 报告里逐条列出「从谁的 aliases 里移除了哪个词、理由」。**这是一条通用规则，不是一次性特判**：
  ```python
  # 别名不能指向另一张独立存在的页——那是把两个页混为一谈
  aliases = [a for a in g.aliases if _norm(a) not in canonical_norms or _norm(a) == _norm(g.canonical)]
  ```
  实测这条规则会把 `LangChain4j` 从 `Langchain` 里清掉，且归并后全库命中 0 次（无其他误伤）。

### 3.3 索引重建

- 调 `build_index` 重建（它会走防线二的闸门，自动验证修复成功）。
- 报告新旧页数（预期 332 → 305）。

### 3.4 页面文件清理

`render()` 不负责删除过期文件，归并后 `<wiki-out>/实体/` 和 `概念/` 下会残留被合并页的 `.md`：

- 修复脚本对比「新 groups 的 canonical 集合」与「磁盘上实际存在的 .md 文件名集合」，列出多余的。
- **默认只列不删**（打印清单 + 写进报告）；带 `--prune-files` 才真删。
- 删除前必须确认该文件**不在** `pages` 表、`blocks` 表、`alias_index` 表里被任何 canonical 引用。
- 源笔记（`--source` 目录）**绝不在操作范围内**——只动 `<wiki-out>`。

### 3.5 共享别名报告（只出报告）

40 条冲突减去 21 组真重复后剩下的，是「两个不同的页共用一个别名」。全部写进报告 `shared_aliases` 段：

```json
{"norm": "encoder-decoderattention", "pages": ["注意力机制", "通用注意力"], "action": "manual"}
```

**不自动处理**——哪个是真主语要人看内容。报告末尾打印计数提醒。

## 4. 测试

新文件 `tests/test_dedupe.py`；`tests/test_refine.py` 补断言：

1. `merge_by_alias` 输出中任意两 canonical 的 `_norm` 不相等（用真实 `refined_groups.json` 数据 + 合成数据各跑一次）。
2. 幂等：`merge(merge(x)) == merge(x)`。
3. 不变量断言生效：构造一个会产出重复的输入（如别名指向自己），断言抛 `ValueError` 且消息里含冲突词。
4. `build_index` 闸门：传入含 `python`/`Python` 的 groups，断言抛错**且数据库未被 DROP**（先建一个已有表的库，验证失败后原表还在）。
5. 别名清理规则：独立页的词从别的页 aliases 里被移除；`LangChain4j` 案例作为固定用例。
6. `--prune-files` 缺省是 dry-run：不加参数时文件不减少。
7. 修复脚本的 end-to-end（临时目录 + FakeProvider 不涉及）：给一个含重复的小 groups 文件，跑修复，断言输出无重复且报告里有合并明细。

## 5. 验收

- `pytest tests/ -q` 全绿（545 + 新增）。
- 真实库修复：`data/refined_groups.json` 332 组 → 305 组；索引 305 页；**21 组重复页全消失**。
- 修复后跑一次 `_norm` 唯一性检查，输出 **0 组重复**。
- `alias_index` 冲突从 40 降到「只剩共享别名」的条数，且每条都在报告的 `shared_aliases` 里有人工待办。
- **回归**：修复后跑 36 题评测，v9 的库内精确率 98.21% 不得下降（重复页消失后别名召回应更干净，若下降说明合并把不该合的合了——回滚备份再查）。
- 修复报告 `data/w23_dedupe_report.json` 交回复核。

## 6. 不做清单

- 不改 `merge_by_alias` 的合并算法（它是对的），只加出口校验。
- 不自动处理「共享别名」冲突（如 `Bloom`/`布隆`）——需人看内容判断。
- 不在 `build_index` 里自动合并重复（闸门只拒绝，不修正）——修正属于上游归并的职责。
- 不动 `kb_retrieval/`、`kb_wiki_search.py`、向量产物——本票只修建库段与索引。