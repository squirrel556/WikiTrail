# W25 执行提示词：噪音页退役（发给 DSH 智能体）

前置：W24 已收尾（589 passed）。本票处理 W22 审计报告的噪音页。

## 用户的原则（必须理解，这是本票的灵魂）

**「不是不删，是不全删。」**

分三类处理：
1. **规则能确定的**（占位符、纯编号、乱码、骨架词）→ 直接删，不用问模型
2. **模型能判的**（用建库时登记的领域描述判断）→ 判 noise 就删
3. **模型拿不准的**（unsure）→ **保留，一个都不动**

用户原话：「有的知识它就和噪音页一样，比较小众，双链比较少，但是一旦有人要问它的时候，它的作用才会体现出来。所以我会有一点兼容性，这样可以增加一点鲁棒性。」

**删的前提是「确定是噪音」。拿不准的一律留。**

---

## 第一步：规则层清理（kb_ingest/refine.py）

在精筛的 `_validate_groups` 之后加一层**确定性规则**，命中即 reject，不送模型：

```python
# 规则层：这些是确定性垃圾，不需要模型判断
RULE_REJECT_PATTERNS = [
    r"^[\d\W_]+$",          # 纯数字/符号/下划线
    r"^.{1}$",              # 单字符（单字词由模型判断，不在这里拦）
    r"^(xxx|xxx+|某某|示例|张三|李四|王五)$",  # 占位符
]
```

**注意**：规则层只拦「确定是垃圾」的，不拦「可能是噪音」的。宁可漏，不可错杀。

## 第二步：模型层判定（已有，不动）

`kb_ingest/noise_audit.py` 已经能按领域描述判 keep/noise/unsure。**这一步不重写**，直接用现有报告 `data/noise_audit_report_v2.jsonl`。

## 第三步：退役执行（新文件 tools/retire_pages.py）

### 输入

读 `data/noise_audit_report_v2.jsonl`，**只处理 `verdict == "noise"` 的条目**。

### 排除清单（硬编码在脚本里，不可绕过）

以下几类**即使被判 noise 也不删**：

1. **`Langchain`**——它是重复页，应走 `dedupe_index.py` 的合并流程，不是退役
2. **`HTML`**——21 条出链，删了会断一堆链接。如果确实是噪音，先断链再删，本票不处理
3. **任何 `n_links >= 10` 的页**——链接这么多说明它在知识网络里有结构位置，可能是误判，需要人工复核

这三类写进报告的 `skipped` 段，注明原因。

### 退役流程（对每个要删的页）

1. **备份**：把页面的完整数据（canonical/aliases/definition/summary/sources/links）追加写进 `data/retired_pages.jsonl`——**可恢复**
2. **从索引删除**：`DELETE FROM pages WHERE canonical = ?`；同时删 `alias_index` 里指向它的行
3. **处理链接**：所有其他页的 `links` 和 `backlinks` 里指向被删页的，**移除该链接**（不留死链）
4. **删除页面文件**：`<wiki-out>/{实体,概念}/<canonical>.md`——**默认 dry-run**，`--prune-files` 才真删
5. **报告**：每页一行 `{"canonical": ..., "action": "retired", "backup": "data/retired_pages.jsonl", "links_removed": N}`

### 不删的东西（再强调一遍）

- `unsure` 的 25 页：**一个都不动**
- `keep` 的页：当然不动
- 排除清单里的：`Langchain`、`HTML`、`n_links >= 10` 的页

### CLI

```
python -m tools.retire_pages --db <索引库> --wiki-out <产物目录> --report data/noise_audit_report_v2.jsonl [--prune-files] [--out data/retire_report.json]
```

- `--prune-files` 默认关（dry-run）
- 退役操作**只读审计报告，不重新调模型**

## 第四步：验收

1. `pytest tests/ -q` 全绿（589 + 新增）
2. dry-run 报告：预期退役 43 页（45 noise − Langchain − HTML），`skipped` 段列出被排除的 2 页
3. **真实执行前必须给用户看 dry-run 清单**
4. 真实执行后：
   - 索引 303 − 43 = **260 页**（如果 W24 收尾已对齐 303）
   - `retired_pages.jsonl` 里有 43 条完整备份
   - 其他页的 links/backlinks 里无死链
   - 36 题回归：引用精确率 ≥ 98.2%

## 测试 `tests/test_retire_pages.py`

1. dry-run 不写库、不删文件
2. `unsure` 页被动过滤（不进退役清单）
3. 排除清单生效（`Langchain`/`HTML`/高链接页被跳过）
4. 备份写入：退役的页在 `retired_pages.jsonl` 里有完整记录
5. 死链清理：其他页的 links 里被删页的引用被移除
6. `--prune-files` 缺省时文件不减少

## 红线

- **只删 `verdict == "noise"` 的页**，`unsure` 一律保留
- **备份先行**：任何删除之前先写 `retired_pages.jsonl`
- **dry-run 默认**：`--prune-files` 不传时不删任何文件
- **排除清单不可绕过**：`Langchain`、`HTML`、`n_links >= 10` 的页不删
- **不重新调模型**：用现有审计报告，不重新跑 noise_audit
- 源笔记只读

## 报告格式

改了什么、新增测试、dry-run 清单（43 页逐一列出）、排除明细、不确定点。**猜测标明是猜测。**