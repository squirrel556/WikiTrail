# W24 收尾提示词：索引重建对齐（发给 DSH 智能体）

W24 的同义词预扫已落地（589 passed），但有一个对齐问题要修。

## 现状（三个数字不一致）

```
data/refined_groups.json   303 组     ← 最新（训练/training、DSH/Harness 已合并）
data/page_contents.json    305 条     ← 差 2 条
索引库 pages 表             305 页     ← 差 2 页
```

## 要做的三件事

### 1. 正文迁移（对齐到 303）

用已有的 `migrate_page_contents()`（`tools/dedupe_index.py`），把 `training` 和 `Harness` 两条正文迁到主词名下：
- `training` → `训练`
- `Harness` → `DSH`

规则不变：主词已有正文就保留主词的，不覆盖；没有就取被并词的。

迁移后校验：`len(contents) == len(groups) == 303`，键集一致，先校验再写盘。

### 2. 索引重建

```
--source "E:/Obsidian Vault/小红书"     ← 笔记库根目录（不是子目录 Agent，抓20篇笔记）
```

**注意**：上次把 `--source` 传成子目录导致 sources 全裸文件名、引用精确率崩到 0% 的事故，这次不要重蹈覆辙。传的是**库根**，sources 里会带 `Agent，抓20篇笔记\` 前缀。

顺序：
```python
fill_group_sources(groups, notes)
build_index(groups, db_path, wiki_root=wiki_out, bodies=...)
```

`build_index` 会走重复页闸门，有重复直接拒绝——自动验收。

### 3. 回归验证

跑 36 题评测，**引用精确率不得低于 98.2%**。

重建后顺手确认：
- 索引 303 页
- `alias_conflicts` 0
- 断链 0（`_unresolvable_sources` 防呆会拦）

## 验收清单

- [ ] `pytest tests/ -q` 全绿（589 + 如有新增）
- [ ] `data/refined_groups.json` = 303 组
- [ ] `data/page_contents.json` = 303 条
- [ ] 索引 pages = 303 页
- [ ] 三个数字一致
- [ ] 36 题引用精确率 ≥ 98.2%
- [ ] 工作区干净，提交

## 红线

- 不重新生成正文（不调 generate）
- `--source` 传库根，不传子目录
- 不静默：迁移明细进报告

做完这三步 W24 就正式关票了。