# W23 第三步·阶段二执行提示词（接阶段一之后）

阶段一已验收：332 → 310，先清别名再归并的顺序判断**正确**（我用备份复算过，先归并确实会吞掉 LangChain4j、Function 等 5 页）。560 passed。

## 310 vs 305：都不是。正确答案是 307。

我逐页查了内容，按语义判完了。你的「选择性合并」方向对，但具体选法要改：

### 要合并的 3 组（310 → 307）

| 合并组 | 主词 | 并入的写法 | 依据 |
|---|---|---|---|
| `工具调用` + `Function` | **工具调用** | Function, Function Calling, function, call, Calling | 同义：Function Calling 即工具调用。Function 30 链内容并入后链接不丢 |
| `检索` + `Retrieval` | **检索** | Retrieval, retrieval | 同义，中英文两写法 |
| `布隆过滤器` + `Bloom` + `布隆` | **布隆过滤器** | Bloom, Bloom Filter, 布隆, 过滤器 | 两页定义几乎逐字相同，合并成一个；`布隆过滤器`是最完整规范名，提升为主词 |

**主词为什么这样定**：中文知识库，标题用中文更利于双链；`布隆过滤器`是最完整规范名（`布隆` 太短，`Bloom` 是英文）。注意这三个主词是我显式指定的，**不走 `_pick_main` 自动选**——自动规则在「工具调用 vs Function」这种中英文对上是平票，需要人定。

### 不合并的（保持原样）

- `模态` / `多模态`：名词 vs 能力，不同概念
- `矩阵` / `投影矩阵`：通名 vs 具体类，合了丢精度
- `Reward` / `奖励模型`：奖励信号 vs RLHF 的奖励模型，不同粒度。**但 Reward 的定义有重叠**（"奖励模型或奖励信号"），在报告里记一条 `editorial_note`，留给以后的编辑票收窄，本次不动
- `注意力机制` / `通用注意力`：通名 vs 具体类型（encoder-decoder attention）

### 别名归属修正（不是合并，消除冲突）

- `encoder-decoder attention`：**从 注意力机制 的 aliases 移除**，只留 通用注意力（它自己的定义就是"即论文中的 encoder-decoder attention"）
- `reward model`：**从 Reward 的 aliases 移除**，只留 奖励模型
- `bloom filter` / `布隆过滤器` 的共享冲突由第三组合并自然消解

修完目标：`shared_aliases` 归零。

---

## 阶段二要做的事

### A. 三组手工合并（新函数，复用 merge_by_alias 的合并逻辑）

在 `tools/dedupe_index.py` 加一个显式合并步骤，在阶段一的归并之后执行：

```python
MANUAL_MERGES = [
    # (主词, [被并入的词])，主词不在 groups 时必须报错，不静默跳过
    ("工具调用", ["Function"]),
    ("检索", ["Retrieval"]),
    ("布隆过滤器", ["Bloom", "布隆"]),
]
```

- 每个被并入的词：它的 aliases、links 全部并入主词（去重）；它的 **definition 如果主词为空或过短，用它补**；它从 groups 删除
- 主词不存在时抛错列出缺失词（防止前序归并把主词改成了别的写法）
- 每次合并写进 `merges` 账本：`{"main":..., "merged":[...], "reason": "W23 阶段二人工语义合并"}`
- 报告 `manual_merges`：每组合并前后的 aliases/links 数量对比，**任何链接丢失都要列出来**（主词 links ∪ 被并词 links，只多不少）

### B. 两条别名归属修正

在合并之后执行，报告写进 `alias_removals`（phase 用 `"manual-ownership"`）：

- 从 `注意力机制` 的 aliases 移除 `encoder-decoder attention`
- 从 `Reward` 的 aliases 移除 `reward model`

### C. 账本整理（你提的两个观察）

- `merges` 里重复 main 的（10 条）：**按 main 去重，保留最后一条**——账本只做审计，同一个 main 的多次合并记录合并成一条（`"merged"` 数组取并集）
- 旧 W20 人工归并的 `{"canonical","merged","reason"}` 形状：**归一化成 `{"main","merged","reason"}`**，账本同构

### D. 重跑阶段一已有的校验

- 写回文件后按 `_norm` 复查 0 组重复
- 复查 `shared_aliases` 为 0
- 预期：310 → 307

### 测试（追加 tests/test_dedupe.py）

1. 三组手工合并：主词吸收被并词的 aliases/links，被并词消失，**links 个数只增不减**
2. 主词不存在时抛错
3. 别名归属修正：`encoder-decoder attention` 只在 通用注意力 上、`reward model` 只在 奖励模型 上
4. 账本去重：同一 main 两条记录合成一条，merged 取并集
5. `{"canonical",...}` 旧形状归一化成 `{"main",...}`

## 执行与报告

1. 只做 A、B、C、D，跑通测试，**停下报告**
2. 报告必须包含：307 核实、`manual_merges` 的链接增减、`shared_aliases` 是否归零、`editorial_note`（Reward 定义重叠）

**不要做 3.3（索引重建）和 3.4（文件清理）**——等这批数据我过目后再单独发。

## 红线（不变）

- 备份不覆盖（阶段一已用掉 `refined_groups.pre_w23.json`，你可以在改文件前再存一份 `refined_groups.pre_w23_phase2.json`，但**先确认它不存在**）
- 源笔记只读
- 不静默：每个合并、每个别名移除、每条链接丢失都要进报告
- 被合并词的 definition 不许丢——主词定义是空的就用被并词的
- `_pick_main` 的自动规则不动（本次主词是人指定的，改的是调用方式不是规则）