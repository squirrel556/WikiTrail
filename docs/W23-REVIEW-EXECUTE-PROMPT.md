# W23 补充执行提示词（接阶段一之后，发给 DSH 智能体）

阶段一已验收（332 → 310，560 passed，先清别名再归并的顺序正确）。

**我改了设计，请按下面的新单执行，不要再做原「阶段二提示词」里的 `MANUAL_MERGES` 硬编码方案。**

先完整读 `docs/W23-REVIEW-CANDIDATES.md`，那是本单的正式规格。

## 为什么改（一句话）

原方案要把「工具调用并进 Function」这种**本库语义判断写进 Python 代码**。这个项目要开源，仓库里会出现一串跟别人库无关的硬编码词。而且 `data/` 整个不进版本库——开源用户拿到代码却拿不到数据，只剩死代码。

**规矩：项目能力进代码，本库决定进 `data/` 配置。**

## 顺带一个实测结论（我跑过了，别重跑）

向量相似度**不能判定合并**。`_norm` 不同但余弦 ≥0.85 的全库只有 5 对：

```
0.9111  子空间 <-> 表示子空间       该合
0.9030  Bloom <-> 布隆             该合
0.8992  LangChain4j <-> LangChain  绝不能合（Java vs Python 框架）
0.8916  Langchain <-> LangChain4j  绝不能合
0.8881  labeler <-> 标注者          该合
```

阈值 0.89 会误合 LangChain4j，0.90 会漏 labeler。再往下 0.8121 是「编码器 ↔ 解码器」——**对立概念**。

根因：`vectors.py:112` 编码的是「正名+别名+定义/综述」整句，两个结构对称的定义向量就近似。**所以向量只出清单，判定交给人。**

## 要做的事

### 第一步：`tools/dedupe_index.py` 加 `--manual-merges <json>`

配置文件我已经生成好了：`data/manual_merges.json`（已确认被 .gitignore 覆盖，不进版本库）。格式：

```json
{
  "merges": [{"main": "工具调用", "into": ["Function"], "reason": "..."}],
  "alias_owners": [{"alias": "encoder-decoder attention", "owner": "通用注意力", "reason": "..."}]
}
```

要求：
- **不给 `--manual-merges` 时行为与阶段一完全一致**——开源用户跑的是干净通用流程
- `main` 不存在 → 报错列出缺失词，不静默跳过
- 被并词的 aliases/links 并入 main 去重；main 的 definition 为空则用被并词的；被并词从 groups 删除
- `alias_owners`：把 alias 从**除 owner 外**所有页的 aliases 移除；owner 不存在 → 报错
- 报告 `manual_merges` 段：每组链接数前后对比，**任何链接减少都列出来**
- 账本追加 `{"main","merged","reason": "manual: <json 里的 reason>"}`
- **实现代码里不得出现「工具调用」「Function」「Bloom」「编码器」等任何本库词汇。** 测试夹具里可以（那是通用测试数据）。

**预期：310 → 307。**

### 第二步：新文件 `tools/review_candidates.py`

通用工具，代码零本库词汇，开源后别人也能跑。

```
python -m tools.review_candidates --db <索引库> [--threshold 0.88] [--out data/review_candidates.jsonl]
```

- 编码文本必须与 `kb_retrieval/vectors.py:112` **完全一致**：`" ".join([canonical, *aliases, summary or definition])`。**直接 import 或复用那个拼装逻辑，不要另写一份**——两边口径漂移会让清单和线上检索对不上。
- 用 `kb_vector.embed_texts`（同一个模型）
- 两两余弦，**排除 `_norm` 相同的对**（归第一层，闸门已保证为 0）
- 输出每行：`{"score", "a", "b", "a_sources", "b_sources", "a_definition", "b_definition", "suggestion": "review"}`
- 带定义和来源数，人一眼能判
- 末尾打印：总对数、按 0.05 分档计数
- **只读库、只写清单**，不碰 pages、不碰 refined_groups.json
- **不写 `suggestion: "merge"`**——固定 `"review"`，工具不暗示结论

### 测试

`tests/test_dedupe.py` 追加：
- 给 `--manual-merges` 能合并、主词缺失报错、链接只增不减
- 不给该参数时行为不变（回归）
- `alias_owners` 生效

`tests/test_review_candidates.py`（新）：
- `_norm` 相同的对不出现
- 阈值边界：≥ 出现、< 不出现
- 每行含 a/b 的 definition 与 sources
- 只读（跑完 db 不变）

## 验收

1. `.venv/Scripts/python.exe -m pytest tests/ -q` 全绿（560 + 新增）
2. `python -m tools.dedupe_index --groups data/refined_groups.json --manual-merges data/manual_merges.json` → **307 页**，`shared_aliases` 为 0
3. `python -m tools.review_candidates --db <索引库> --threshold 0.88` → 清单含上面那 5 对
4. 报告：改了什么、新增测试、pytest 摘要、不确定点

**做完这两步就停，不要做索引重建和文件清理**——那是第三批，等这批数据我过目。

## 红线

- 向量不自动合并任何东西
- 实现代码零本库词汇（数据进 `data/`，不进代码）
- 不改 `merge_by_alias` 算法
- 不给 `--manual-merges` 时行为与阶段一一致
- 不静默：每个合并、每个别名移除、每条链接丢失都进报告
- 源笔记只读