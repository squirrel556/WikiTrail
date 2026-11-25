# -*- coding: utf-8 -*-
# ============== 模块名称：kb_config（知识库检索系统全局配置）==============
# 模块名由来：kb 取自 knowledge base（知识库）的缩写，config 取自 configuration（配置）。
# 本模块集中管理检索系统的所有全局配置：知识库路径、数据目录、排除规则、笔记类型分类规则等。
# 其他模块统一从这里 import 配置，避免硬编码路径散落各处。

import json
import os
from pathlib import Path

# ============== 用户设置 ==============

PROJECT_ROOT: Path = Path(__file__).resolve().parent

# 优先级：环境变量 > kb_settings.json > 默认值。kb_settings.json 不入库，模板见 kb_settings.example.json。
SETTINGS_FILE: Path = Path(os.environ.get("KB_SETTINGS") or PROJECT_ROOT / "kb_settings.json")


def _load_user_settings() -> dict:
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"设置文件不是合法 JSON：{SETTINGS_FILE}（{exc}）") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"设置文件顶层必须是 JSON 对象：{SETTINGS_FILE}")
    return data


USER_SETTINGS: dict = _load_user_settings()


def _legacy_electron_settings() -> dict:
    """兼容旧部署：同仓库 Electron 浏览器把模型密钥存在 %APPDATA%/xiaohongshu-browser/settings.json。"""
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return {}
    try:
        return json.loads((Path(appdata) / "xiaohongshu-browser" / "settings.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_setting(env_name: str, key: str, legacy_key: str = "", default: str = "") -> str:
    """按 环境变量 > kb_settings.json > 旧 Electron 设置 > 默认值 的顺序取一个字符串设置。"""
    value = os.environ.get(env_name) or USER_SETTINGS.get(key)
    if not value and legacy_key:
        value = _legacy_electron_settings().get(legacy_key)
    return str(value or default).strip()


# ============== 路径配置 ==============

# VAULT_ROOT：主知识库（Obsidian vault 或任意 Markdown 文件夹）的根目录。
VAULT_ROOT: Path = Path(resolve_setting("KB_VAULT_ROOT", "vault_root", default=str(PROJECT_ROOT / "vault"))).expanduser()

# DATA_DIR：系统生成物（索引库、报告、后续向量库数据）的存放目录。
# 该目录不属于知识库，且在扫描时会被排除，避免索引递归索引自己。
DATA_DIR: Path = PROJECT_ROOT / "data"

# DB_PATH：SQLite 索引数据库文件路径。SQLite 是 Python 标准库自带的嵌入式数据库，免安装。
DB_PATH: Path = DATA_DIR / "kb_index.db"

# REPORT_PATH：阶段 1 输出的索引报告（Markdown 格式，机器生成的运行报告，不是项目文档）。
REPORT_PATH: Path = DATA_DIR / "索引报告.md"


# ============== 扫描排除规则 ==============

# EXCLUDED_DIR_NAMES：扫描时按目录名（任意层级）排除的目录集合。
#   .obsidian —— Obsidian 的插件/界面配置目录，不是笔记内容；
#   data      —— 向量数据库（Qdrant 本地模式）与本系统索引数据目录，避免索引自身数据；
#   .git / .trash —— 版本控制与回收站目录，均非笔记内容。
EXCLUDED_DIR_NAMES = {".obsidian", "data", ".git", ".trash"}
# 直接索引用户自选的 Obsidian Vault 时，索引数据存放在 Vault 之外，
# 因此不应把用户可能真实使用的 data/Markdown 文件夹一并排除。
CUSTOM_VAULT_EXCLUDED_DIR_NAMES = {".obsidian", ".git", ".trash"}

# EXCLUDED_DIR_PATHS：按「相对 vault 根目录的完整目录路径」排除的目录，用 / 分隔。
# 被排除目录里的笔记若被双链引用，链接会解析为 self_link（自引用），不参与关联扩展。
EXCLUDED_DIR_PATHS = set(USER_SETTINGS.get("excluded_dir_paths", []))

# MARKDOWN_SUFFIXES：只索引 Markdown 笔记文件（后缀名不区分大小写）。
MARKDOWN_SUFFIXES = {".md", ".markdown"}


# ============== 笔记类型分类规则 ==============

# 笔记类型（note_type）决定页面能否作为答案证据：
#   知识页 —— 有正文的整理页，可作证据；
#   概念 / 实体 —— 通常是空节点页，只作检索词和关联线索，有正文时才作证据；
#   目录 —— 导航页，只用于选页，不作证据；
#   原始笔记 —— 其余页面。
# NOTE_TYPE_RULES：可选的路径前缀规则，[[前缀, 类型], ...]，第一个命中生效；
# 都没命中时 classify_note_type 再按目录名和文件名做通用推断。
NOTE_TYPE_RULES = [tuple(rule) for rule in USER_SETTINGS.get("note_type_rules", [])]

# NOTE_TYPE_FALLBACK：前缀规则都没命中时的默认笔记类型。
NOTE_TYPE_FALLBACK = "原始笔记"

# 非证据笔记类型：目录页只做导航。概念/实体页是否为证据还要看是否为空文件，
# 不能只看类型（若将来概念页被人工补了正文，就应允许它作证据）。
NON_EVIDENCE_NOTE_TYPES = {"目录"}

# EVIDENCE_TEXT_LIMIT：每条证据送进回答提示词时截取的原文上限（完整原文在索引库里可回链）。
# 放在这里是因为两条线（RAG 的 kb_search.compose / Wiki 的 kb_citation）都按同一个口径截断。
EVIDENCE_TEXT_LIMIT = 500


def classify_note_type(rel_path: str) -> str:
    """根据相对路径判断笔记类型。

    参数 rel_path：文件相对 vault 根目录的相对路径（使用 / 分隔，如 WiKi/概念/Agent.md）。
    返回：笔记类型字符串（知识页/概念/实体/目录/原始笔记）。
    """
    # 统一使用 / 分隔符比较，避免 Windows 反斜杠导致前缀匹配失败
    normalized = rel_path.replace("\\", "/")
    for prefix, note_type in NOTE_TYPE_RULES:
        if normalized.startswith(prefix):
            return note_type
    parts = [part.casefold() for part in normalized.strip("/").split("/") if part]
    stem = Path(normalized).stem.strip().casefold()
    directory_names = {"目录", "知识目录", "导航", "索引", "首页", "主页", "知识库目录",
                       "index", "home", "moc", "map of content", "knowledge index"}
    if stem in directory_names:
        return "目录"
    if any(part in {"概念", "概念节点", "concept", "concepts"} for part in parts[:-1]):
        return "概念"
    if any(part in {"实体", "实体节点", "entity", "entities"} for part in parts[:-1]):
        return "实体"
    if any(part in {"知识页", "knowledge pages", "knowledge-pages"} for part in parts[:-1]):
        return "知识页"
    return NOTE_TYPE_FALLBACK


def is_evidence_page(note_type: str, is_empty: bool) -> bool:
    """判断某页面是否有资格作为答案证据来源。

    规则（对应红线）：
      1. 空文件（空概念页/空实体页）一律不是证据；
      2. 目录页只做导航，不是证据。
    其余有正文的页面均可作为证据来源。

    参数 note_type：笔记类型；is_empty：是否为空文件（无实质正文）。
    返回：True 表示可作为证据来源。
    """
    if is_empty:
        return False
    return note_type not in NON_EVIDENCE_NOTE_TYPES


# ============== 向量检索配置（阶段 3）==============

# QDRANT_PATH：Qdrant 向量数据库本地嵌入模式的数据落盘目录。
# Qdrant 是一个向量数据库（存储、检索高维向量）；「本地嵌入模式」指用 qdrant-client
# 库直接以内嵌方式运行（数据存本地文件），不需要安装 Docker 或启动独立服务进程，
# 与服务端模式的 API 完全一致，将来可平滑迁到 Qdrant Server。
QDRANT_PATH: Path = DATA_DIR / "qdrant"

# QDRANT_COLLECTION：Qdrant 集合（collection，即向量数据库中存放一组向量的容器，类似关系库的表）名称。
# kb_chunks 表示「知识库的片段向量」，与 SQLite 中的 chunks 表一一对应。
QDRANT_COLLECTION = "kb_chunks"

# EMBED_MODEL_NAME：embedding（向量嵌入）模型名称，传给 fastembed 使用。
# 2026-11-21 更换：BAAI/bge-small-zh-v1.5 → jinaai/jina-embeddings-v3。
# 为什么换（实测撞出来的）：
#   原模型是**纯中文词表**，`NovaForge`、`Redis`、`Git`、`LLM` 这些英文词被切成相同的
#   未知 token，编码出来是完全一样的向量（两两点积 1.000），向量召回直接失效——
#   查「LLM」会和所有英文实体拿到 1.0 的相似度。本库有 80 多个英文实体，必须中英都能编码。
#
# 为什么是 v3：1024 维、多语言、8k 上下文，词库放大后区分度更好；
#   权重 2.29 GB，走代理下载 2 分钟（不走代理时 hf-mirror 只有 0.22 MB/s，要 3 小时）。
#   中途试过 paraphrase-multilingual-MiniLM（384 维，0.22 GB）——能用，但维度低一档，
#   既然代理已通就还用 1024 维的。
EMBED_MODEL_NAME = "jinaai/jina-embeddings-v3"

# MODEL_CACHE_DIR：embedding 模型权重的本地缓存目录。
# 为什么必须显式指定：fastembed 默认把模型放在系统临时目录（<TEMP>/fastembed_cache），
# 而 Windows 清理临时文件时会整目录删除，后果是下次启动重新下载约 90MB 模型，
# 离线环境下直接报「Could not load model ... from any source」。
# 放在项目内可保证「一次下载、长期可用」，也便于把 models/ 加进 .gitignore 而不误提交。
# 可用环境变量 KB_MODEL_CACHE 覆盖（企业部署时可指向共享盘，多实例复用一份权重）。
MODEL_CACHE_DIR: Path = Path(os.environ.get("KB_MODEL_CACHE") or PROJECT_ROOT / "models" / "fastembed")

# EMBED_QUERY_PREFIX：查询侧指令前缀。
# 原值「为这个句子生成表示以用于检索相关文章：」是 BGE 中文模型的官方用法，**换模型后必须清空**：
#   jina-v3 的指令是英文 task 参数（retrieval.query / retrieval.passage），
#   硬套中文前缀只会把查询句污染成「为这个句子生成表示……LLM 是什么」，反而降低命中。
EMBED_QUERY_PREFIX = ""


# ============== LLM Wiki 流程配置（目录驱动检索问答）==============
# 以下常量是「LLM Wiki」入口的可配置上限（程序硬规则，模型判断不能越过它们）。
# 每项均可在 kb_web.py 的 /api/wiki 请求参数中按次覆盖，改这里则是全局默认值。

# WIKI_MAX_ROUNDS：目录驱动循环的最大决策轮数上限（不含最后作答轮），默认 5 轮。
WIKI_MAX_ROUNDS = 5

# WIKI_PAGES_PER_ROUND：每轮最多读取的候选页面数，默认 3。
# 读页 = 实际解析该页 Markdown 正文（不把整库正文塞给决策模型）。
WIKI_PAGES_PER_ROUND = 3

# WIKI_MAX_PAGES：单次问答累计读取页面数的硬上限，默认 10。
# 达到即强制停止扩展，答案标记「证据可能不完整」（达到上限不等于证据充分）。
WIKI_MAX_PAGES = 10

# WIKI_MAX_HOPS：双链扩展最大跳数，默认 2。
# 目录选中的初始页为第 0 跳；沿已读页面的双链扩展一次 +1 跳。
WIKI_MAX_HOPS = 2

# WIKI_CANDIDATE_LIMIT：单次交给决策模型的候选页面数上限，默认 24。
# 官方约束单请求最多 255 个选项；候选过多会稀释决策准确率，超限时先用文本预筛缩小。
WIKI_CANDIDATE_LIMIT = 24

# WIKI_ANCHOR_MAX：概念/实体锚点直达的起点页数量上限，默认 5。
# 锚点（anchor，航海「锚」，引申为固定起点）= 问题里直接命中名字的概念/实体空页，
# 命中时以它为 Wiki 查找起点沿双链扩展。命中过多说明问题覆盖面广，全部起步会让
# 候选爆炸稀释决策准确率，故按「idf(df_files) + 0.5 x log(1 + in_degree)」排序
# （见 kb_wiki._match_anchor_pages）只取前 N 个：df 越小（词越稀有）越具体，
# 入度越大（被引用越多）越核心。
WIKI_ANCHOR_MAX = 5

# WIKI_ANCHOR_MAX_TERM_LEN：锚点名词的最大长度，默认 12 字。
# 名称由来：anchor = 锚点，max term len = 词条最大长度。
# 作用：问题文本只枚举 2~12 字的子串去查 anchor_terms，避免把整句长句当词条反复查表
# （长度每增加 1 字，子串数量线性增长，12 字已覆盖全部概念/实体名）。
WIKI_ANCHOR_MAX_TERM_LEN = 12

# WIKI_ANCHOR_BACKLINK_LIMIT：单个锚点最多取回多少条「回链页」候选，默认 12。
# 名称由来：backlink = 回链（谁在正文里用 [[锚点名]] 指向锚点页），limit = 上限。
# 作用：枢纽概念（实测 Agent 锚点回链 46 条）若全量入池，会一次性吃掉候选池；
# 每锚点只取最相关的 12 条（排序依据：正文关键词命中数 -> 页面入度 -> 行号）。
WIKI_ANCHOR_BACKLINK_LIMIT = 12

# WIKI_ANCHOR_DEDUPE_RATIO：同名实体消歧的「第一名领先倍数」阈值，默认 1.5。
# 名称由来：dedupe = 去重/消歧，ratio = 倍数。作用：同一词条对应多个实体页时，
# 用各实体回链页标题/路径与问题其余关键词的匹配度打分，第一名 ≥ 第二名 1.5 倍才单选，
# 否则视为「无法确定指哪一个」，全部保留（最多 WIKI_ANCHOR_SAME_NAME_MAX 个）。
WIKI_ANCHOR_DEDUPE_RATIO = 1.5

# WIKI_ANCHOR_SAME_NAME_MAX：同名实体在「无法消歧」时最多保留的实体数，默认 3。
# 名称由来：same name = 同名，max = 上限。作用：同名实体过多时全部检索会让候选爆炸，
# 取打分最高的 3 个并在轨迹里提示用户补充限定条件（如所属项目名）。
WIKI_ANCHOR_SAME_NAME_MAX = 3

# WIKI_HYBRID_SUPPLEMENT_LIMIT：混合检索旁路补充候选数量上限，默认 6。
# 名称由来：hybrid = 混合（全文检索 + 向量语义两路融合），supplement = 补充，
# limit = 上限。作用：非覆盖性问题在「目录候选」之外，额外做一次混合检索
# （复用「RAG 检索」同一套融合打分口径），把命中的页面作为补充候选并入候选池。
# 为什么需要它：目录候选靠标题/摘要/路径字面命中排序，存在「词汇鸿沟」——
# 问题问法（如「怎么把检索做得更准」）与目录标题（「混合检索优化」）用词不同时，
# 字面打分召回不到正确页面；人名/工号等只在正文出现的词也可能被排序挡在候选外。
# 设为 0 表示关闭该旁路（只走目录 + 锚点直达，行为与改造前一致）。
WIKI_HYBRID_SUPPLEMENT_LIMIT = 6

# WIKI_EXPAND_PER_PAGE_LIMIT：单个已读页面最多贡献的双链出链候选数，默认 400。
# 名称由来：expand = 扩展（沿已读页面的双链向外扩展），per page = 每个页面，
# limit = 上限。作用：限制「单页扇出」——枢纽页（如索引页、汇总报告页）可能有
# 成千上万条出链，若全量取回，下一轮候选池规模与内存都会被单页拖垮。
# 取值依据：真实库实测非目录页最大出链 156 条、目录页最大 337 条，400 保证
# 现有知识库行为完全不变；百万级枢纽页则被压到 400 条。
# 截断按 links.line_no 升序保留（即页面里靠前的链接优先），不改变候选的
# 「来源页 -> 链接行号」溯源语义。
WIKI_EXPAND_PER_PAGE_LIMIT = 400

# WIKI_EXPAND_POOL_LIMIT：单轮下一轮候选池的页面总数硬上限，默认 2000。
# 名称由来：expand pool = 扩展候选池，limit = 上限。
# 作用：限制「全局扇出」——目录全量条目（all_dir_entries）在百万级知识库里
# 可能有几十万条，每轮全量并入候选池会让排序、去重与轨迹渲染都被拖垮。
# 取值依据：真实库目录条目实测主库 266 条、企业库 293 条，叠加双链候选后
# 总量远低于 2000，故现有知识库行为完全不变；百万级目录则被压到 2000 条。
# 注意：决策模型每轮实际只看 WIKI_CANDIDATE_LIMIT（24）个候选，
# 2000 是它的 80 倍余量，截断不会影响决策可见范围。
WIKI_EXPAND_POOL_LIMIT = 2000

# WIKI_EVIDENCE_TOTAL_LIMIT：单次问答证据池的片段总数硬上限，默认 80。
# 名称由来：evidence total = 证据总量，limit = 上限。
# 作用：限制「证据预算」——每页最多吸收 8 条片段（模块 5 改造后页内实际只取
# WIKI_PAGE_MAX_CHUNKS（3）条）、最多读 WIKI_MAX_PAGES（10）页，
# 规划上限正好是 8 x 10 = 80 条。若不设总量上限，
# 一旦把「每页条数」或「总页数」调大，回答模型提示词就会按
# EVIDENCE_TEXT_LIMIT（500 字）无限膨胀，token 成本与引用错配风险同步上升。
# 取值依据：真实库实测「读满 10 页共吸收 60 条（每页约 6 条）」，80 是现有参数
# 组合的理论天花板，因此现有知识库行为完全不变；上限只在参数被调大时兜底生效。
# 超出后按读取顺序先到先得（决策模型优先选的页面先占额度），页面仍登记进 visited。
WIKI_EVIDENCE_TOTAL_LIMIT = 80

# WIKI_NARROW_FULL_SCAN_LIMIT：候选预筛时允许「全量精排」的条目数上限，默认 2000。
# 名称由来：narrow = 收窄（把大候选集缩到决策模型可见规模），full scan = 全量扫描精排。
# 作用：候选召回分两阶段的阈值——条目数在此以内时沿用旧逻辑直接全量打分排序
# （真实库目录 266/293 条，行为完全不变）；超过时先做廉价粗筛（正文层 FTS 命中
# 与标题层关键词命中），只对粗筛结果做精排，避免百万级目录下 O(条目数 x 关键词数)
# 的逐条打分拖慢首轮。
WIKI_NARROW_FULL_SCAN_LIMIT = 2000

# WIKI_COVERAGE_LIST_LIMIT：覆盖性问题（统计/清单类）答案里逐条列出的条目数上限，默认 200。
# 名称由来：coverage = 覆盖性（问「有多少篇 / 全部有哪些」），list = 清单，
# limit = 上限。作用：统计数字与核验证据始终基于全量聚合（COUNT 聚合与 FTS 命中），
# 只有「逐条清单」的文本展示受此上限约束，超出时如实标注「共 M 条，仅列前 N 条」，
# 避免百万级库把几十万行文件路径塞进回答正文与引用列表。
WIKI_COVERAGE_LIST_LIMIT = 200

# ============== 两阶段召回与重排参数（模块 4：决策模型之前的候选组装）==============
# 流程：三路召回（FTS5 正文 / Qdrant 向量 / 结构路）-> RRF 融合 -> 信号归一分权重重排
#      -> 按配额组装 24 个决策选项（锚点 ≤ 8、融合 ≥ 12、目录 ≥ 4）-> 分批送决策模型。

# WIKI_RECALL_FTS_LIMIT：FTS5 正文路召回的候选文件数，默认 150（规范「top 150」）。
WIKI_RECALL_FTS_LIMIT = 150

# WIKI_RECALL_VECTOR_LIMIT：向量路召回的片段数，默认 150（规范「Qdrant 检索 top 150 个 chunk」）。
# 片段按 rel_path 聚合到文件，取该文件最高余弦分作为文件分。
WIKI_RECALL_VECTOR_LIMIT = 150

# WIKI_RRF_K：RRF（Reciprocal Rank Fusion，倒数排名融合）的平滑常数 k，默认 60（规范指定）。
# 名称由来：reciprocal = 倒数，rank = 名次，fusion = 融合。
# 作用：每路按名次贡献 1/(k + rank) 分，避免 BM25（负分、越小越相关）与余弦分（0~1）
# 两种量纲直接相加时被某一方主导。
WIKI_RRF_K = 60

# WIKI_RERANK_WEIGHTS：重排信号的默认权重（规范第二阶段的加权值）。
# 六项信号都先归一到 0~1 再加权：rrf 融合分 / keyword 关键词覆盖度与密度 /
# anchor 锚点距离（直接回链 1、二跳 0.5）/ title 标题与路径字面命中 /
# level 命中块标题层级 / toc 目录子树命中聚合 / indeg 双链入度。
WIKI_RERANK_WEIGHTS = {
    "rrf": 0.35,
    "keyword": 0.20,
    "anchor": 0.20,
    "title": 0.10,
    "level": 0.05,
    "toc": 0.05,
    "indeg": 0.05,
}

# WIKI_RERANK_WEIGHTS_PROPER：专有名词型问题的权重（锚点与覆盖度合计提到 0.5）。
# 名称由来：proper = proper noun（专有名词，如人名、系统名、项目名）。
# 判定口径见 _query_type：问题里出现「不认识的长词 + 命中锚点/正文命中文件」时按专有名词型处理。
WIKI_RERANK_WEIGHTS_PROPER = {
    "rrf": 0.15,
    "keyword": 0.25,
    "anchor": 0.25,
    "title": 0.10,
    "level": 0.05,
    "toc": 0.10,
    "indeg": 0.10,
}

# WIKI_RERANK_WEIGHTS_DEFINITION：定义型问题（「什么是 X / X 的定义」）的权重，提高向量与 RRF 权重。
WIKI_RERANK_WEIGHTS_DEFINITION = {
    "rrf": 0.40,
    "keyword": 0.10,
    "anchor": 0.10,
    "title": 0.15,
    "level": 0.10,
    "toc": 0.05,
    "indeg": 0.10,
}

# WIKI_OPTION_ANCHOR_MAX：24 个决策选项里锚点直达候选的名额上限，默认 8（规范「锚点 ≤ 8」）。
WIKI_OPTION_ANCHOR_MAX = 8

# WIKI_OPTION_FUSION_MIN：24 个选项里融合排序候选的最少名额，默认 12（规范「融合排序 ≥ 12」）。
WIKI_OPTION_FUSION_MIN = 12

# WIKI_OPTION_DIR_MIN：24 个选项里目录通道候选的最少名额，默认 4（规范「目录通道 ≥ 4」）。
WIKI_OPTION_DIR_MIN = 4

# WIKI_AGG_MIN_PAGES：同一叶目录下命中页面数达到该值时合并为一个选项，默认 3（规范「≥ 3 页」）。
WIKI_AGG_MIN_PAGES = 3

# WIKI_AGG_EXPAND_PAGES：聚合选项被选中后展开的页面数，默认 4（规范「展开得分最高的 3~5 页」）。
WIKI_AGG_EXPAND_PAGES = 4

# WIKI_BATCH_SIZE：每批送决策模型的选项数，默认 24（与 WIKI_CANDIDATE_LIMIT 一致）。
WIKI_BATCH_SIZE = 24

# WIKI_BATCH_MAX：空选换批的最大批次数，默认 3（规范「最多 3 批」）。
WIKI_BATCH_MAX = 3

# WIKI_OPTION_ORDER_LIMIT：保留「按分数排序的全序候选」条数上限，默认 300（规范「≤ 300」）。
WIKI_OPTION_ORDER_LIMIT = 300

# ============== 分层目录下钻参数（模块 3：_parse_directory）==============
# 以下常量控制「目录页 -> 分组 -> 分区 -> 分段叶节点 -> 页面」这棵树怎么被检索侧下钻读取：
# 小库整树展开（行为与改造前完全一致），大库只走命中最集中的少数分支。

# WIKI_TOC_FULL_EXPAND_MAX_FILES：允许「整树全量展开」的页面数上限，默认 1000。
# 名称由来：toc = table of contents（目录树），full expand = 全量展开，max files = 页面数上限。
# 作用：root 节点的 leaf_count（子树页面总数）在此值以内时，_parse_directory 递归走完整棵树
# 取回全部条目——真实库 267 / 332 篇都落在这个区间，索引报告与问答行为与改造前逐条一致；
# 超过时进入下钻模式，只读命中分支，避免百万级库一次性构造几十万个候选 dict。
WIKI_TOC_FULL_EXPAND_MAX_FILES = 1000

# WIKI_TOC_DRILL_CHOICES：每层最多下钻的子目录数，默认 2（规范「每层取命中最集中的 1~2 个」）。
# 名称由来：drill = 下钻（从上层目录钻进下层分支），choices = 选择个数。
# 作用：词面信号下钻时每层取命中数最多的前 2 个分支；弱信号交给 LingDT 多选时也最多选 2 个，
# 保证下钻分支数不随目录宽度放大（每层 ≤ 2，三层 ≤ 8 条路径）。
WIKI_TOC_DRILL_CHOICES = 2

# WIKI_TOC_DRILL_MAX_DEPTH：弱信号下钻的最大层数，默认 3（规范「最多下钻 3 次」）。
# 名称由来：drill = 下钻，max depth = 最大深度。作用：从根节点起最多再做 3 次选择，
# 控制 LingDT 调用次数上界，避免概念类问题把目录树一层层问到底。
WIKI_TOC_DRILL_MAX_DEPTH = 3

# WIKI_TOC_LEAF_EXPAND_MAX：子树页面数在该值以内时直接展开为页面候选，默认 60。
# 名称由来：leaf = 叶（没有子目录的节点），expand = 展开，max = 页面数上限。
# 作用：规范第 4 点 c 的停止条件——到达叶目录，或节点 leaf_count ≤ 60 时直接取回其下页面，
# 不再继续分层。
WIKI_TOC_LEAF_EXPAND_MAX = 60

# WIKI_TOC_PAGE_LIMIT：单次取页面候选的行数上限，默认 100（规范第 5 点 SQL 的 LIMIT 100）。
# 名称由来：page = 页面（目录节点下的成员页），limit = 行数上限。
# 作用：与建树时「叶目录挂页面 ≤ 100」的宽度上限对齐，单次查询最多带回 100 行。
WIKI_TOC_PAGE_LIMIT = 100

# ============== FTS5 正文预筛参数（模块 2：_content_hits）==============

# WIKI_NOISE_ABS_MAX：噪声词的「命中文件数」绝对上限，默认 20000。
# 名称由来：noise = 噪声（没有区分度的泛词，如「项目」「文档」），abs = absolute（绝对），
# max = 上限。作用：噪声阈值 T = min(max(10, 全库文件数 x 15%), WIKI_NOISE_ABS_MAX)，
# 取两者较小者——小库时用 15% 相对阈值（与旧版语义一致），百万级库时 15% 会变成 15 万，
# 那样「项目」这种泛词永远不会被判为噪声，必须用这个绝对上限把阈值压回 2 万。
WIKI_NOISE_ABS_MAX = 20000

# WIKI_FTS_PER_TERM_LIMIT：单关键词在 FTS5 召回时最多返回的文件数，默认 2000。
# 名称由来：fts = 全文检索（FTS5），per term = 每个词，limit = 上限。
# 作用：每个关键词内层按 bm25(chunks_fts, 1.0, 3.0) 升序（SQLite 的 bm25 越小越相关）
# 只取最好的 2000 个片段分组结果，避免高词频关键词把几万个文件全捞回来做聚合。
WIKI_FTS_PER_TERM_LIMIT = 2000

# WIKI_FTS_FILE_LIMIT：多关键词召回合并后参与候选排序的文件总数上限，默认 300。
# 名称由来：fts = 全文检索，file = 文件（页面），limit = 上限。
# 作用：合并各词结果后按「命中词种数降序、最佳 bm25 升序」取前 300 个文件返回给
# _rank_candidates 使用（决策模型每轮只看 24 个候选，300 已是 12 倍余量）。
WIKI_FTS_FILE_LIMIT = 300

# ============== 证据预算参数（模块 5：答案内容规模上限）==============
# 以下四个常量共同决定「单次回答最多引用多少字正文」，是知识库内容容量的直接控制点。

# WIKI_CHUNK_MAX_CHARS：单条证据片段的字数上限，默认 800。
# 名称由来：chunk = 切片/片段，max chars = 最大字符数。
# 作用：超长片段不从头硬截（会切掉命中词后面的关键内容），而是围绕命中词开窗口截取，
# 截取后按行边界重算 start_line / end_line，保证引用仍能定位到原文位置。
WIKI_CHUNK_MAX_CHARS = 800

# WIKI_PAGE_MAX_CHUNKS：单页最多吸收的片段数，默认 3。
# 名称由来：page = 页面，max chunks = 最大片段数。
# 作用：一页可能有十几段，全吸收会挤占其他页的预算；页内按相关度打分取前三。
WIKI_PAGE_MAX_CHUNKS = 3

# WIKI_PAGE_MAX_CHARS：单页吸收片段的总字数上限，默认 2000。
# 名称由来：page = 页面，max chars = 最大字符数。
# 作用：防止某页「每段都短但段数多」时用满全部额度（3 段 x 800 字 = 2400 已超 2000）。
WIKI_PAGE_MAX_CHARS = 2000

# WIKI_EVIDENCE_MAX_CHARS：单次回答全部证据的总字数上限，默认 12000（约 8k token）。
# 名称由来：evidence = 证据，max chars = 最大字符数。
# 作用：作答提示词的实际内容规模天花板——无论前面读了多少页、吸收了多少片段，
# 送进回答模型的原文总量不超过该值，token 成本与引用错配风险因此有确定上界。
# 裁剪分两遍：第一遍保证每个已读页至少保留 1 条最高分片段（避免某页完全失声），
# 第二遍按全局分数贪心补满剩余额度。
WIKI_EVIDENCE_MAX_CHARS = 12000

# WIKI_CHUNK_WEIGHTS：页内片段打分权重（模块 5 第 4 点）。
# 名称由来：chunk weights = 片段打分权重。各信号先归一到 0~1 再加权求和。
# 说明：向量相似度一项只有在本地向量库可用时才有信号，不可用时该项按 0 计入
# （不是兜底分支，而是「该信号缺失」的明确处理）。
WIKI_CHUNK_WEIGHTS = {
    "keyword": 0.45,     # 关键词密度与覆盖度：最直接的相关性证据
    "vector": 0.25,      # 问题向量与片段向量的余弦相似度
    "heading": 0.15,     # 标题路径命中问题关键词
    "level": 0.10,       # 章节层级：高层章节（一级/二级）比深层小节更有概括价值
    "position": 0.05,    # 页内位置：前部（尤其含「是/指/定义」句式）对定义型问题更相关
}

# WIKI_CHUNK_VECTOR_RECALL：页内片段打分的「向量相似度」信号召回条数，默认 200。
# 名称由来：chunk vector recall = 片段向量召回（Qdrant 里每个片段就是一个点）。
# 作用：一次问答只做一次向量检索，把问题向量与全库最佳匹配的 200 个片段的余弦相似度
# 取回来做成 (rel_path, seq) -> 分数 的查找表；页内打分时直接查表复用，不重复做嵌入。
# 200 条足以覆盖「最多 10 页 x 每页十几段」的被读片段范围，未命中的片段该信号记 0。
WIKI_CHUNK_VECTOR_RECALL = 200

# WIKI_COVERAGE_EXCERPT_CHARS：统计/穷尽型问题证据摘录的单条字数上限，默认 120。
# 名称由来：coverage = 覆盖性（统计/清单类问题），excerpt = 摘录，chars = 字符数。
# 作用：这类问题的证据是「命中行原文摘录」而不是整段正文——一个文件取 1 行、截断到 120 字，
# 50 个文件合计 6000 字，远低于正文证据的 12000 字预算，同时保证每条都能回链核验。
WIKI_COVERAGE_EXCERPT_CHARS = 120

# WIKI_COVERAGE_EXCERPT_FILES：统计/穷尽型问题证据摘录的文件数上限，默认 50。
# 名称由来：excerpt files = 摘录覆盖的文件数。作用：命中文件可能成千上万，
# 摘录只取前 50 个文件（按 rel_path 升序，稳定可复现），统计数字仍来自全量聚合。
WIKI_COVERAGE_EXCERPT_FILES = 50


