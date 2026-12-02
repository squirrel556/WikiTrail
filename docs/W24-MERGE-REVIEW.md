# W24 任务书：合并候选人工复核（向量推荐 + 人决定 + 文件执行）

> 日期：2026-12-02　仓库：`E:/ai_code_tool/kb_search`　分支：`refactor/generic-kb`
> 前置：W23 阶段一已完成（332 → 310，`tools/dedupe_index.py` 入库存量修复）。
> 用户红线（原话）：「千万不能直接 agent 改完所有东西，因为我的这是个要开源的项目，肯定都是项目里面的能力」。
> 本票目标：把「找出可能该合并的页」做成**项目通用能力**，决定权永远在用户手里。

## 0. 为什么不是自动合并（实测数据，先读）

已对当前 332 页算完全部两两余弦相似度。**字面不同、相似度 ≥0.80 的只有 9 对**：

| 分数 | A | B | 该合并？ |
|---|---|---|---|
| 0.9111 | 子空间 | 表示子空间 | 是 |
| 0.9030 | Bloom | 布隆 | 是 |
| 0.8992 | LangChain4j | LangChain | **否**（Java / Python 两个框架） |
| 0.8916 | Langchain | LangChain4j | **否** |
| 0.8881 | labeler | 标注者 | 是 |
| 0.8464 | Reward | 奖励模型 | 待定（信号 / 模型） |
| 0.8156 | 单头 | head | 是 |
| 0.8121 | 编码器 | 解码器 | **绝对否**（对立概念） |
| 0.8114 | DSH | Harness | 待定（缩写 / 通用词） |

**结论：相似度与「该不该合」不相关。**「编码器↔解码器」0.8121 高于「检索↔Retrieval」0.7565（后者该合）。
任何自动阈值都会造成内容事故。因此本票**只做推荐，不自动合并**。

同时注意：**「模态↔多模态」(0.7595)、「检索↔Retrieval」(0.7565) 分数不够 0.80，进不了清单**——
这是已知取舍：阈值高则安全但漏，阈值低则多候选但噪音多。默认阈值 0.80，可调。

## 1. 模块一：候选生成（新文件 kb_ingest/merge_suggest.py）

**入库（项目能力），零本库特有词。**

### 1.1 核心函数

```python
def suggest_merges(
    groups: dict[str, RefinedGroup],
    *,
    threshold: float = 0.80,
    embed=embed_texts,          # 可注入，测试用 FakeEmbed
) -> list[MergeCandidate]:
```

- 排除 `_norm` 相等的对（那是字面重复，W23 闸门已管，不在本清单）
- 排除别名已互相指向的对（模型已经认为同义，已在同一组）
- 编码文本与 `kb_retrieval/vectors.py` 口径一致：`正名 + 别名 + (summary or definition)`
- **复用 `kb_vector.embed_texts`**，不引入新模型（模型不同余弦无意义，见 vectors.py 注释）
- 返回按分数降序

```python
@dataclass
class MergeCandidate:
    score: float
    a: str            # canonical
    b: str
    a_degree: int     # 出链数，帮助人判断"哪个是主"
    b_degree: int
    a_sources: int
    b_sources: int
    a_definition: str # 给人看的判据，不用去翻 Obsidian
    b_definition: str
    a_aliases: list[str]
    b_aliases: list[str]
    risk_flags: list[str]   # 见 §1.2
```

### 1.2 自动风险标记（只提示，不判定）

```python
def _risk_flags(cand) -> list[str]:
    # 1. 跨语言：一边纯中文一边纯 ASCII —— 同义可能性高，但也可能是不同概念
    # 2. 度差大：两者出链数差 >= 15 —— 合并后主词选择要格外小心
    # 3. 包含关系：一方名字是另一方子串 —— 可能是同一物体的全称/简称
    # 4. 定义高度重叠：两个 definition 的字符集 Jaccard >= 0.7 —— 同义可能性高
```

**标记只是提示文字，不参与任何自动决定。**

## 2. 模块二：决策文件（数据不进代码）

候选生成后写 `data/merge_candidates.json`；用户编辑**另一个文件** `data/merge_decisions.json` 表达决定：

```jsonc
{
  "version": 1,
  "decisions": [
    {"action": "merge", "main": "子空间", "into": ["表示子空间"], "reason": "同一概念的完整说法"},
    {"action": "merge", "main": "布隆过滤器", "into": ["Bloom", "布隆"], "reason": "中英文同义"},
    {"action": "keep_apart", "a": "编码器", "b": "解码器", "reason": "对立概念，永远不合"},
    {"action": "keep_apart", "a": "LangChain4j", "b": "LangChain", "reason": "不同语言的框架"}
  ]
}
```

- `merge`：主词 + 并入词列表（主词必须是候选里的某一方，或其他存在的 canonical）
- `keep_apart`：明确记下"这两个不是一回事"，**下次生成候选时自动过滤掉**（避免反复骚扰）
- 文件不存在 = 没有决定，只出候选

**这个文件在 `data/` 下，`.gitignore` 已忽略，不会进开源仓库。**

## 3. 模块三：执行（扩展 tools/dedupe_index.py）

新增参数，**不新增独立脚本**（避免工具膨胀）：

```
python -m tools.dedupe_index --groups data/refined_groups.json \
    --decisions data/merge_decisions.json \
    --out data/w24_apply_report.json
```

- 读 decisions → 只执行 `merge` 动作
- 合并逻辑复用 W23 阶段二的设计：被并词的 aliases/links 并入主词（去重）、definition 主词为空时补、写进 merges 账本（reason 取 decisions 里的 reason）
- **主词不存在 → 报错退出**（通常是词已在上一步被并走了，提示用户更新 decisions 文件）
- `keep_apart` 不执行，只用来过滤候选
- 报告逐条列出：合并了什么、links 增减、aliases 增减

**与 W23 阶段二的关系**：W23 阶段二本来要写死 `MANUAL_MERGES` 常量——**取消，改由本票的 decisions 文件驱动**。W23 阶段二只保留「别名归属修正」（同样是数据驱动）+ 账本整理。

## 4. 交互形态（两种都给，满足个人与开源两种场景）

### 4.1 非交互（CI / 批量 / 开源用户）

```
python -m kb_ingest.merge_suggest --db <索引库> --out data/merge_candidates.json
```

输出 JSON + 终端打印摘要表（分数、两侧定义前 40 字、风险标记）。

### 4.2 交互（本地用）

`--interactive` 时逐条提问：

```
[1/9] 0.9111  子空间 ↔ 表示子空间        （包含关系）
      子空间  : 按行列... 度5 源5
      表示子空间: 注意力机制中... 度5 源5
      合并？(m) / 分开？(k) / 跳过？(回车) / 退出保存？(q)
```

- 每个回答立即追加写进 `merge_decisions.json`（**中断不丢**）
- `k` 写 `keep_apart`，下次不再问
- 回车跳过（本次不决定，下次还会问）

**关键：交互模式也只写 decisions 文件，不直接改库。**执行是单独一步。

## 5. 测试（FakeEmbed，不加载真模型）

新文件 `tests/test_merge_suggest.py`：

1. `_norm` 相等的对被排除（不出现在候选里）
2. 别名已互指的对被排除
3. `keep_apart` 记录的对在下次生成时被过滤
4. 分数排序正确；阈值过滤正确
5. 风险标记：跨语言/包含关系/度差大 各命中一次
6. 候选 JSON 结构完整（含两侧定义，人能直接判）
7. 交互模式：模拟 input 序列 `m / k / 回车`，断言 decisions 文件正确追加，且**中断后已写的决定还在**

`tests/test_dedupe.py` 追加：

8. `--decisions` 执行 merge：主词吸收 aliases/links，被并词消失，links 只增不减
9. 主词不存在 → 抛错并列出缺失词
10. `keep_apart` 不产生任何合并

## 6. 验收

1. `pytest tests/ -q` 全绿
2. 对当前库生成候选：阈值 0.80 应产出 **9 对**（见 §0 表格，不含 `_norm` 相等的 21 组）
3. 候选 JSON 里每对都带两侧定义，能离线判断
4. 拿 §0 表格里 4 对「是」的写进 decisions，执行后库从 310 → 306（子空间、Bloom→布隆过滤器、labeler→标注者、单头→head 四组合并）
   - 注：`Bloom`/`布隆`→`布隆过滤器` 已在 W23 阶段二计划内，本票不重复执行，实际以 decisions 文件为准
5. `keep_apart` 的 3 对（编码器/解码器、LangChain4j/LangChain、Retrieval 类）下次生成候选时不出现

## 7. 开源约束（本票重点，违反即返工）

- `kb_ingest/merge_suggest.py`、`tools/dedupe_index.py` 里**不得出现任何本库特有的中文词或英文专名**（工具调用、Function、Bloom、LangChain…）
- 所有「哪个并进哪个」的决定只存在于 `data/merge_decisions.json`（`.gitignore` 已忽略）
- 测试夹具里的词必须是**合成词**或在注释里标明「仅测试数据」
- README / 文档里若要举例，用占位符（`术语A`/`TermB`）而不是真实词条

## 8. 不做清单

- 不做自动合并（任何阈值都不自动执行）
- 不引入新的 embedding 模型
- 不改 `merge_by_alias` 算法
- W23 阶段二的 `MANUAL_MERGES` 常量取消，改为 decisions 文件驱动