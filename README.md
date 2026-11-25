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
| dt_api_key / dt_base_url / dt_model | KB_DT_API_KEY / KB_DT_BASE_URL / KB_DT_MODEL | 决策模型（走 `/v1/systemone` 协议，地址与模型名**没有内置默认值，必须自己填**） |
| user_dict_paths | 无 | 自备的分词词典（文件或目录），见下节「分词与词典」 |

另可用环境变量 `KB_SETTINGS` 指定设置文件路径。

### 分词与词典

建库第一步是把笔记切成"候选名称"。这一步用 **jieba**，理由只有一条要紧的：

> 检索侧（`kb_indexer` / `kb_query`）本来就用 jieba 分词。建库和检索必须用同一套切法，
> 否则同一个概念在两边切得不一样，检索会直接失效。换分词器等于两边一起换。

其余是顺带的好处：纯 Python、无模型权重、启动 <1 秒、CPU 即可。

代价是**领域词必须靠词典**。jieba 默认词典不认识「微服务」（切成「微 + 服务」），
也会把「告警」标成动词。所以仓库带了一份种子词典 `kb_ingest/dict/domain_terms.txt`
（约 100 条通用技术/企业术语）。

你自己的笔记如果不是技术领域，内置词典基本用不上，这时要么改这份文件，要么在
`kb_settings.json` 里指自己的词典（**推荐后者**，别人的行业词不该进这个仓库）：

```json
{ "user_dict_paths": ["D:/MyDict/medical_terms.txt", "D:/MyDict/law_terms.txt"] }
```

词典格式就是 jieba 用户词典：每行「词语 词频 词性」，例如 `靶向治疗 20000 n`。
词频给 20000 是为了压过默认词典的竞争切法；词性写 `n`（名词）——**枢纽页只收名称**，
动词（改造、接入、采用）不进候选。

### 关于两个 key（clone 下来必读）

项目用到两类模型，**两类 key 不是一回事**：

| | 用什么 | 不配会怎样 |
| --- | --- | --- |
| 回答模型 | 任意 OpenAI 兼容接口（默认 DeepSeek `deepseek-flash`） | 不能作答，核心功能不可用 |
| 决策模型 | 任意实现了 `/v1/systemone` 的服务（云端或本地自托管） | **不会报错**：自动降级成「让回答模型勉强做决策」，慢、贵、指标明显变差 |

决策模型这块的约定是「key 与协议分开」：

- `dt_base_url` 和 `dt_model` **代码里没有默认值**。写死过一次，结果是别人 clone 后跑不起来、平台悄悄下线模型时静默降级。
- 换服务只改配置，不改代码。同一个客户端，`base_url` 指向云端还是 `http://127.0.0.1:8000` 都行。
- 判断有没有真的用上决策模型：看返回里的 `decision_tokens`，为 0 就是降级了。

只想先跑起来的话，只配 `llm_api_key` 也能启动，但别拿那个状态去对比效果。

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