# W23 第二步执行提示词（接第一步之后）

第一步已验收通过：`_assert_no_duplicate_canonicals` 实现正确，551 passed，diff 干净。

你对第一个不确定点的判断是**正确的**，按下面执行，不要再纠结。

## 先回答你提的问题（已定，不用再问）

**`merge_by_alias` 的算法不改。** 你说得对：并查集（`by_norm` + `union`）天然把 `_norm` 相同的词合成一个，喂进去永远构造不出重复 canonical。断言在归并内部永远不会触发——这是正常的，它的角色是**兜底**（防止将来有人改坏并查集），不是主防线。

所以你的测试拆法是对的（一条证明合并、一条直接测断言函数），保持原样。

**但是**——有一个你没发现的漏洞，它决定了第二步该怎么做：

```
kb_ingest/build.py:165
def _load_groups(path):
    return {g["canonical"]: ...}          # 直接读文件，不归并

kb_ingest/build.py:397-403（增量复用路径）
if can_reuse:
    groups = _load_groups(groups_file)    # ← 绕过 merge_by_alias，直接进建库
```

现有库的 332 组就是这么进去的：`refined_groups.json` 里 332 条没归并，`build.py` 直接读了去建索引，断言根本没跑到。

**而且不止 `build.py`**——这三个 CLI 也能直接吃 `refined_groups.json`，都不经过归并：

```
kb_ingest/render.py:532       json.loads(args.groups)["groups"]
kb_ingest/index_table.py:517  json.loads(args.groups)["groups"]
kb_ingest/generate.py:380     json.loads(args.groups)["groups"]
```

所以**闸门必须放在 `build_index()` 函数体内，不是 CLI 入口层**。函数体是所有路径的汇合点，放这儿才管得住全部四个入口。

---

## 第二步：索引写入闸门（只改 kb_ingest/index_table.py）

在 `build_index()` 里加闸门，位置：**函数体开头，`with conn:` 之前**（比 DROP TABLE 还早）。

要求：

1. 对传入 `groups` 的所有 canonical 做 `_norm` 分组（复用 `kb_ingest.refine._norm`，不要重写一份）
2. 任何一组长度 > 1 → 抛 `ValueError` 并中止
3. 错误消息列**全部冲突的原词**，格式与第一步的断言保持一致：
   ```
   建库前发现 N 组字面重复页：python / Python；deepseek / DeepSeek
   （_norm 归一后相同，必须合成一个枢纽页。检查 refined_groups.json 是否绕过归并）
   ```
4. **不提供任何逃生参数**——不要 `allow_dup`、不要环境变量开关、不要 `--force`
5. 闸门通过后 `stats["duplicate_pages"] = 0`，让日志能证明检查跑过
6. 注释写清两件事：
   - 为什么在 `build_index` 而不是 CLI 层（四个入口都汇合到这儿）
   - 为什么必须在 `with conn:` 之前（DROP 之后检查就没有意义了，原数据已经没了）

**不要复制 `_assert_no_duplicate_canonicals` 的逻辑**——直接 `from kb_ingest.refine import _norm` 复用归一函数，检查逻辑本身很短，就地写即可（不要为了复用把断言函数也搬过来，两者错误消息的语境不同：一个说"归并输出"，一个说"建库前"）。

---

## 测试（追加进 tests/test_index_table.py，已存在，不要新建）

**关键测试 1：闸门拒绝重复**
- 构造含 `python` / `Python` 的 groups → `build_index` 抛 `ValueError`
- 断言消息里含 `python` 和 `Python` 两个原词

**关键测试 2：拒绝之后原库还在（证明闸门在 DROP 之前）**
- 先正常建一个库（无重复的 groups），确认 pages 表有数据
- 再传入含重复的 groups 调用 `build_index` 指向同一个 db
- 断言抛错，**且 pages 表仍然存在、行数不变**
- 这条是全票最容易写错的地方，必须验证

**关键测试 3：模拟增量复用路径**
- 写一个含重复的 `refined_groups.json` 到临时目录
- 用 `build._load_groups()` 读它
- 把读出的 groups 传给 `build_index`
- 断言拒绝——证明"缓存复用绕过归并"这个漏洞被闸门堵住

---

## 做完之后

1. 跑 `.venv/Scripts/python.exe -m pytest tests/test_index_table.py -q`
2. 跑 `.venv/Scripts/python.exe -m pytest tests/ -q`（基线 551）
3. 报告：改了什么、新增几条测试、两次 pytest 摘要、有没有不确定点

**第三步（tools/dedupe_index.py 存量修复）等你确认后再动，不要提前开始。**

## 红线（重申）

- 不改 `merge_by_alias` 算法
- 闸门在 `build_index()` 函数体内，不在 CLI 层
- 闸门在 `with conn:` 之前
- 不提供任何绕过闸门的参数
- `tests/test_index_table.py` 是 CRLF 风格就保持 CRLF（不确定的话先 `git diff` 看一眼，别整文件重写）