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


# ============== 重排模型配置（证据挑选阶段）==============

# RERANK_MODEL_DIR：本地交叉编码器（重排模型）目录——bge-reranker-v2-m3 的 int8 量化 ONNX 版
# （onnx-community 仓库，570MB，CPU 可跑）。用途（用户拍板 2026-11-26）：融合候选里先挑
# RERANK_POOL 个片段，重排模型逐对（问题, 片段）打分，分数前 EVIDENCE_TOP_N 条进证据池。
# fp32/fp16/int8 的选型对比见 docs/notes/rag-wiki-decoupling.md §6.2。
# 模型文件不入版本库（models/ 在 .gitignore）；两个文件缺任一时重排自动关闭，
# 证据挑选回退规则选择（kb_search.compose.select_evidence）。
RERANK_MODEL_DIR: Path = PROJECT_ROOT / "models" / "rerank" / "bge-reranker-v2-m3-int8"

# RERANK_POOL：进重排的候选片段数（融合顺序取前 N 条）。20 是用户拍板的值；
# 重排耗时与候选数线性相关（int8 约 0.3~0.5 秒/8 条）。
RERANK_POOL = 20



