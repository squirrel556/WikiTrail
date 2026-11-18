# LLM Wiki

面向 Obsidian / Markdown 笔记库的本地检索与问答系统。只读原始笔记，不改写笔记。

## 快速开始

环境要求：Python 3.12。

```bash
pip install -r kb_search/requirements.txt
```

建立索引（读取主知识库）：

```bash
python kb_search/kb_cli.py
```

启动 Web 界面：

```bash
python kb_search/kb_web.py
```

启动后浏览器打开终端显示的本地地址即可使用。Web 界面可登记多个本机知识库文件夹。

## 能力

- SQLite 全文索引 + Qdrant 本地向量检索
- RAG 问答
- LLM Wiki 模式：从目录页选页，沿 `[[双链]]` 按需扩展阅读，证据充分后作答并附引用

## 配置

配置优先级：环境变量 > `kb_search/kb_settings.json` > 默认值。

复制示例配置后按需修改（`kb_settings.json` 已被 git 忽略）：

```bash
cp kb_search/kb_settings.example.json kb_search/kb_settings.json
```

| 设置项 | 环境变量 | 说明 |
| --- | --- | --- |
| vault_root | KB_VAULT_ROOT | 主知识库根目录，默认 `kb_search/vault` |
| excluded_dir_paths | 无 | 相对 vault 根目录、用 `/` 分隔的排除目录列表 |
| note_type_rules | 无 | `[[路径前缀, 类型]]` 列表，类型为 知识页/概念/实体/目录；不配置时按目录名（概念、concepts、实体、entities、知识页）和文件名（目录、index、home、moc）自动推断 |
| llm_api_key / llm_base_url / llm_model | KB_LLM_API_KEY / KB_LLM_BASE_URL / KB_LLM_MODEL | 回答模型，OpenAI 兼容接口，默认 DeepSeek |
| dt_api_key / dt_base_url / dt_model | KB_DT_API_KEY / KB_DT_BASE_URL / KB_DT_MODEL | LLM Wiki 选页用的 LingDT 决策模型（蚂蚁数科 DTMaaS） |

另可用环境变量 `KB_SETTINGS` 指定设置文件路径。

## 笔记类型

笔记类型分为：知识页、概念、实体、目录。

- 目录页只用于导航，不作答案证据。
- 空的概念/实体页只作关联线索，不作答案证据。

## 项目结构

- `kb_config`：加载与合并配置（环境变量、设置文件、默认值）。
- `kb_parser`：解析 Markdown 笔记内容与元信息。
- `kb_chunker`：将笔记切分为检索与问答用的片段。
- `kb_indexer`：构建 SQLite 全文索引。
- `kb_vector`：基于 Qdrant 的本地向量检索。
- `kb_query`：检索查询的编排与结果汇总。
- `kb_answer`：调用回答模型生成带引用的答案。
- `kb_agent`：问答流程的调度与执行。
- `kb_wiki`：LLM Wiki 模式，从目录页选页并沿双链按需扩展阅读。
- `kb_library`：管理多个本机知识库文件夹的登记。
- `kb_web`：Web 界面服务。
- `kb_cli`：命令行入口，用于建立索引。

## 许可证

待定