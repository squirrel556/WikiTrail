# W23 补充任务单：向量复核清单（第三层）

> 日期：2026-12-02　接 W23 阶段一之后
> 本单取代原「阶段二手工合并」的设计。原因见 §0。

## 0. 为什么改设计（实测数据，不要推翻重来）

用户问「能不能用向量相似度高的自动合并」。实测当前 332 页两两相似度后，**结论是：向量能找线索，不能做判定。**

`_norm` 不同（即闸门管不到的）但余弦 ≥0.85 的只有 5 对：

| 相似度 | A ↔ B | 该合吗 |
|---|---|---|
| 0.9111 | 子空间 ↔ 表示子空间 | ✅ 该合 |
| 0.9030 | Bloom ↔ 布隆 | ✅ 该合 |
| 0.8992 | **LangChain4j ↔ LangChain** | ❌ **绝不能合**（Java vs Python 框架） |
| 0.8916 | Langchain ↔ LangChain4j | ❌ 绝不能合 |
| 0.8881 | labeler ↔ 标注者 | ✅ 该合 |

阈值定 0.89 会误合 LangChain4j，定 0.90 会漏 labeler/标注者。再往下：

| 相似度 | A ↔ B | 该合吗 |
|---|---|---|
| 0.8464 | Reward ↔ 奖励模型 | ❌ 我们判定分开 |
| 0.8121 | **编码器 ↔ 解码器** | ❌ **对立概念** |
| 0.8114 | DSH ↔ Harness | ❌ 不该合 |

**编码器和解码器 0.8121，它们是两个对立的组件。** 根因：`vectors.py:112` 编码的是「正名+别名+定义/综述」整句，两个结构对称的定义向量就近似。

因此：**向量只出复核清单，绝不自动合并。**

## 1. 三层职责（这是本单的骨架，写进代码注释）

| 层 | 判据 | 自动？ | 谁负责 |
|---|---|---|---|
| 一：字面重复 | `_norm` 相等 | ✅ 自动合并 | `merge_by_alias` + `build_index` 闸门（已完成） |
| 二：人工语义合并 | 人的判断 | ❌ 配置驱动 | `data/manual_merges.json`（本单 §2） |
| 三：向量复核清单 | `_norm` 不同且余弦 ≥ 阈值 | ❌ **只出清单** | `tools/review_candidates.py`（本单 §3） |

## 2. 改动一：人工合并走配置文件，代码零本库词汇

### 2.1 新增数据文件 `data/manual_merges.json`（不入库，.gitignore 已覆盖 data/*）

```json
{
  "_comment": "本知识库的人工语义合并决定。开源用户可删掉空数组——项目能力不依赖它。",
  "merges": [
    {"main": "工具调用", "into": ["Function"], "reason": "Function Calling 即工具调用"},
    {"main": "检索", "into": ["Retrieval"], "reason": "中英文同义，同一概念"},
    {"main": "布隆过滤器", "into": ["Bloom", "布隆"], "reason": "定义基本相同，取最完整的规范名为主词"}
  ],
  "alias_owners": [
    {"alias": "encoder-decoder attention", "owner": "通用注意力", "reason": "该页定义即 encoder-decoder attention"},
    {"alias": "reward model", "owner": "奖励模型", "reason": "Reward 是信号粒度，该 alias 属模型粒度"}
  ]
}
```

### 2.2 `tools/dedupe_index.py` 增加通用参数 `--manual-merges <json>`

- 不给该参数时，**行为与阶段一完全一致**（不读文件、不合并任何东西）——开源用户 clone 下来跑，看到的是干净通用的流程。
- 给了就执行：merges → 每个 `main` 必须存在于 groups（不存在报错列缺失词，不静默）；被并词的 aliases/links 并入 main 去重；main 的 definition 为空则用被并词的；被并词从 groups 删除。
- alias_owners：把该 alias 从除 owner 外的所有页 aliases 移除；owner 页不存在则报错。
- 报告 `manual_merges`：每组的链接数前后对比，**任何链接减少都列出来**。
- 账本追加 `{"main":..., "merged":[...], "reason": "manual: <json 里的 reason>"}`。

**代码里不得出现「工具调用」「Function」「Bloom」「编码器」等任何本库词汇**——测试夹具里可以有（那是通用测试数据的常用词），实现代码里不行。

### 2.3 预期结果

332 → 310（阶段一）→ **307**（本单三组合并）。

## 3. 改动二：向量复核清单工具（新文件 tools/review_candidates.py）

**通用工具，开源后任何库都能跑。代码零本库词汇。**

### CLI

```
python -m tools.review_candidates --db <索引库> [--threshold 0.88] [--out data/review_candidates.jsonl]
```

### 行为

1. 读 pages 表（canonical / aliases / definition / summary）
2. 编码文本与 `kb_retrieval/vectors.py:112` **完全一致**：`" ".join([canonical, *aliases, summary or definition])`——不另写一套，避免两边编码口径漂移
3. 用 `kb_vector.embed_texts`（复用同一个 embedding 模型；模型不同余弦没有意义）
4. 两两算余弦，**排除 `_norm` 相同的对**（那些归第一层管，且闸门已保证为 0）
5. 输出 `≥ threshold` 的对，每行：
   ```json
   {"score": 0.9111, "a": "子空间", "b": "表示子空间",
    "a_sources": 2, "b_sources": 1, "a_definition": "...", "b_definition": "...",
    "suggestion": "review"}
   ```
   带各自定义和来源数，人一眼能判断。
6. 末尾打印汇总：总对数、按 0.05 分档计数、token/耗时
7. **只读库、只写清单文件**，不碰 pages、不碰 refined_groups.json

### 明确不做

- 不自动合并任何东西
- 不写 `suggestion: "merge"`——建议字段固定 `"review"`，避免工具暗示结论

### 测试 `tests/test_review_candidates.py`

1. 假数据两页 `_norm` 相同 → 不出现在清单（归第一层）
2. 余弦 ≥ 阈值 → 出现；< 阈值 → 不出现
3. 清单每行含 a/b 的 definition 与 sources
4. 编码文本与 `vectors.py` 口径一致（可直接 import 那个拼装逻辑测）
5. 只读：跑完后 db 的 mtime/内容不变

## 4. 不要做的事（重要）

- **不要改 `merge_by_alias` 让它用向量**——它现在是正确的，字面归一是确定性事实
- **不要把任何本库词汇写进 `kb_ingest/` 或 `tools/` 的实现代码**
- **不要自动执行复核清单里的任何一对**

## 5. 验收

- `pytest tests/ -q` 全绿（560 + 新增）
- `--manual-merges` 缺省时行为不变（回归测试证明）
- 真实跑：`python -m tools.dedupe_index --groups data/refined_groups.json --manual-merges data/manual_merges.json` → 307 页，shared_aliases 为 0
- 真实跑：`python -m tools.review_candidates --db <索引库> --threshold 0.88` → 清单含上述 5 对，LangChain4j 那两对在清单里（供人判断，不被自动合并）
- 报告交评

## 6. 后续（不在本单）

开 W24 票：**精筛阶段同义词召回率**——「子空间/表示子空间」「labeler/标注者」这种显然的同义词，本该在精筛 aliases 里就归好，现在漏了。治本改提示词，不靠后处理打补丁。