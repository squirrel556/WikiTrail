# W23 第三批执行提示词：索引重建（发给 DSH 智能体）

前两批已验收：`refined_groups.json` 307 组、0 重复、0 共享别名、链接零丢失、571 passed。

## 现状（三个数字不一致，这是本批要解决的问题）

```
data/refined_groups.json   307 组     ← 已修好
data/page_contents.json    332 条     ← 还是合并前的旧键
索引库 pages 表             332 页     ← 还是合并前的旧页
```

**必须先解决正文对齐，再重建索引。** 否则 307 页里有 1 页（新建的「布隆过滤器」）没正文，26 页残留正文成为孤儿。

---

## 第一步：正文迁移（不重新生成，一分钱不花）

**绝对不要调 `generate_pages()` 重新生成正文**——307 次模型调用会花几十块，而且会改掉 v9 的评测基线（98.21% 是在现有正文上测的）。

写一个通用函数加到 `tools/dedupe_index.py`：

```python
def migrate_page_contents(contents: dict[str, WikiPage], groups: dict[str, RefinedGroup],
                          manual_merges: list[dict]) -> tuple[dict, list[dict]]:
    """把被合并页的正文迁到主词名下。

    为什么不重新生成：正文是花钱买的资产，合并只是换页名，正文本身不该变。
    只保留主词应有的正文：主词已有就用它，没有就取被并词里综述最长的。
    """
```

规则：
- 每个 `manual_merge` 组（`{main, into, create_if_missing}`）：
  - 主词已有正文 → 保留主词的（不覆盖）
  - 主词无正文 → 从 `into` 里挑**综述最长**的那条迁过来（`Bloom` 的综述比 `布隆` 完整，实测）
  - `into` 里的旧条目从 contents 里删除
- 归并（`_norm` 相等）产生的 27 组同理：主词是哪个就从哪个取
- 报告 `content_migrations`：每组 `{"from": [...], "to": 主词, "source": 取自哪条, "reason": "主词已有正文" / "取综述最长"}`

**注意**：`page_contents.json` 里还有 25 个被 `_norm` 归并掉的旧键（如 `python`、`deepseek`），它们的正文对应现在的主词（`Python`、`DeepSeek`）。主词本来就有正文，所以这些直接丢弃即可——但要在报告里列出丢弃了哪些，不静默。

## 第二步：正文与 groups 对齐校验

迁移后必须满足：

```
len(contents) == len(groups) == 307
set(contents.keys()) == set(groups.keys())
```

不满足就报错退出，列出差异。**先校验再写盘**，别把错的写进去。

## 第三步：索引重建

```
--source "E:/Obsidian Vault/小红书/Agent，抓20篇笔记"     ← 源笔记目录（只读，21 篇，已核实）
```

顺序（不能颠倒）：

```python
fill_group_sources(groups, notes)          # 按 canonical+aliases 重扫原文，来源必须重算
build_index(groups, db_path, wiki_root=wiki_out, bodies={c: p.summary for c,p in contents.items()})
```

`build_index` 会走 W23 第二层的闸门，如果 307 组里还有重复会直接拒绝——**这是自动验收**。

报告：旧 332 → 新 307，`alias_conflicts` 数量（预期从 40 降到只剩 `encoder-decoder attention` 这类共享别名，实测为 0）。

## 第四步：`_wiki` 页面文件清理（默认 dry-run）

- 期望文件名 = `DIR_BY_TYPE[type] + _safe_filename(canonical)`（复用现有渲染逻辑，不要另写命名规则）
- 列出 `<wiki-out>/{实体,概念}/*.md` 里不在期望集合中的文件
- **默认只列不删**
- `--prune-files` 才删；删前断言该文件不被 pages/blocks/alias_index 引用
- 顺序：**先建索引，再删文件**（反过来会索引指向不存在的文件）
- 硬断言：删除路径必须在 `<wiki-out>` 之下，源笔记目录绝不在范围内

## 第五步：验收

1. `.venv/Scripts/python.exe -m pytest tests/ -q` 全绿（571 + 新增）
2. 索引 307 页、`_norm` 重复 0、`alias_conflicts` 0
3. `python -m tools.review_candidates --db <索引库> --threshold 0.88` —— **预期从 5 对降到 3 对**：
   ```
   0.9111  子空间 ↔ 表示子空间      仍应出现
   0.8881  labeler ↔ 标注者          仍应出现
   0.8992  LangChain4j ↔ LangChain  仍应出现（不能合，但要被看见）
   0.8916  Langchain ↔ LangChain4j  应消失（Langchain 已并入 LangChain）
   0.9030  Bloom ↔ 布隆             应消失（已合并）
   ```
   这条是本批最有价值的验收——**如果清单没按预期变化，说明重建没真的生效**。
4. 36 题回归：`python -m tools.eval_wiki --...`（按项目现有评测脚本跑），**citation 库内精确率不得低于 98.21%**

## 第六步：`create_if_missing` 显式化（小改动）

现在「主词缺失但被并词存在 → 新建页」是隐式行为（`tools/dedupe_index.py:299` 的 `main_created`）。改成配置显式声明：

```json
{"main": "布隆过滤器", "into": ["Bloom", "布隆"], "create_if_missing": true, "reason": "..."}
```

- 不带 `create_if_missing` 且主词缺失 → **报错**（不再隐式新建）
- 带 `== true` → 允许新建，报告仍标 `main_created: true`
- 更新 `data/manual_merges.json` 加上这个字段
- 测试：不带该字段时主词缺失报错；带 `false` 时也报错；带 `true` 时新建

**这一步在重建之后做**，因为重建依赖当前已生效的 307 组状态；改完只是让它下次可复现。

---

## 执行顺序

1. 第一、二步（正文迁移 + 对齐校验），跑通，**停下报告**
2. 我确认迁移明细后，再做第三、四步（重建 + 清理 dry-run）
3. 第五步验收
4. 第六步（显式化）单独提交

## 红线

- **绝不重新生成正文**（不调 generate）
- 源笔记只读
- `--prune-files` 默认关，删前先给清单
- 不静默：每个迁移、每个丢弃、每个待删文件都进报告
- 合并算法与 `merge_by_alias` 都不改
- 报告 `data/w23_rebuild_report.json`

## 报告格式

每步：改了什么、新增几条测试、pytest 摘要、迁移明细、不确定点。**猜测标明是猜测。**

## 一个已知的 flaky 测试（顺手查）

`tests/test_refine.py::test_merge_by_alias_real_data_has_no_duplicate_canonicals` 偶发失败（单独跑通过，全仓跑偶尔红）。它读真实文件 `data/refined_groups.json`，猜测是测试间互相污染——真实数据不该被单元测试依赖。**如果你确认是这个原因，把它改成读 fixture 副本，不要读 data/ 下的真实文件。** 这是猜测，请验证。开源项目在别人的 CI 上偶发红很致命。