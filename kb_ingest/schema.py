# -*- coding: utf-8 -*-
# ============== 模块名称：schema（coreSchema，建库线的数据契约）==============
# 模块名由来：schema = 数据模式 / 结构定义。coreSchema 指「核心契约」——
#   建库线上每个模块之间传的东西长什么样，全部在这里定一次，别处不许另立一套。
#
# 为什么要有这个文件（这是全项目的宪法，改它等于改全局）：
#   LLM 的输出是自然语言，不是代码。以前靠提示词写「请返回 JSON，字段有 term、keep……」，
#   模型心情好就照做，心情不好就少一个字段、类型写成 "概念" 而不是 "concept"、
#   confidence 给个 0.9 之外再给你 90。这类错误不会抛异常，只会悄悄污染后面的建库结果。
#   解法是把「字段名 / 类型 / 枚举 / 取值范围」写成 Pydantic 模型：
#     - 提示词里的示例从这些模型生成（软约束，让模型倾向照抄）
#     - 模型返回后用这些模型校验（硬约束，不合规就带着错误信息重试）
#     - 前端渲染、JSON 落盘也用这些模型（同一份定义，不会再出现「后端叫 type、前端叫 kind」）
#
# 三层约束的分工（对应 SPEC 7.5）：
#   软  —— 系统提示词给完整示例              → 靠模型自觉
#   语法 —— response_format={"type":"json_object"} → 保证是合法 JSON，不保证字段对
#   硬  —— 本文件的模型 + 带错重试（≤3 次）   → 保证字段/类型/枚举真的合规
#   DeepSeek 不支持 grammar 级 schema 约束（那是 OpenAI/Anthropic 的能力），
#   所以第三层必须由程序自己兜，没有别的办法。
#
# 数据流（谁产出、谁消费）：
#   candidates.py  ── 产出 TermCandidate ──▶ aggregate.py
#   aggregate.py   ── 补 contexts 后仍是 TermCandidate ──▶ refine.py
#   refine.py      ── 产出 RefinedTerm ──▶ render.py
#   render.py      ── 产出 WikiPage ──▶ 写 Markdown 文件
#   build.py 负责把它们串起来，并在每一步做过期/重复检查。

"""建库线的数据契约（coreSchema）。

PageType 用 Literal 不用 Enum：Literal 生成的 JSON Schema 里就是
{"enum": ["concept", "entity"]}，可以直接塞进提示词给模型看；Enum 会多一层 $ref，
模型反而更容易抄错。字符串比较也更省事：page.page_type == "concept" 直接成立。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# 页面类型只有两种，且必须成对出现（同名实体与同名概念可以各有 1 页，见 SPEC 第 6 节消歧）：
#   concept —— 概念页：微服务、分布式事务、灰度发布这类「做法/术语」
#   entity  —— 实体页：国家电网、阿里云、Kubernetes 这类「具体的公司/产品/系统」
# 之所以只分两类：消歧场景里「同一个词既是概念又是实体」（如 Docker 是容器技术也是产品）
# 需要靠类型区分两份页面；再细分（人物/地点/组织）对当前知识库没有收益，只会让模型选错。
PageType = Literal["concept", "entity"]


def _clean_list(items: list[str]) -> list[str]:
    """列表字段的统一清洗：去首尾空白、丢空串、保序去重。

    为什么要统一：LLM 返回的 aliases 里经常混进 "  "（空格）、空字符串、同一个词写两遍，
    下游拿去做双链时会生成 [[ ]] 这种空链接，或者在页面上出现重复的双链。
    在这里一次性处理掉，比在每个消费方各写一遍可靠。
    """
    seen = set()
    out = []
    for raw in items:
        s = (raw or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


class TermCandidate(BaseModel):
    """本地分词阶段的候选词（T2 产出，T3/T4 消费）。

    这一阶段刻意「只记录、不判断」：本地模型认为某个词重要就留下，绝不在这里判断
    「它是不是一个概念」——本地判断一旦漏掉，LLM 永远看不到它（SPEC 7.3 的红线）。
    所以这个模型没有 keep 字段，也没有 confidence：判断是下一阶段的事。
    """

    term: str = Field(min_length=1)
    frequency: int = Field(ge=1, description="在全库正文中出现的次数")
    contexts: list[str] = Field(
        default_factory=list,
        description="该词出现的上下文片段（抽样，不是全部），给 LLM 判断词义用",
    )

    @field_validator("term")
    @classmethod
    def _term_not_blank(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("term 不能是空白字符串")
        return s

    @field_validator("contexts")
    @classmethod
    def _contexts_clean(cls, v: list[str]) -> list[str]:
        return _clean_list(v)


class RefinedGroup(BaseModel):
    """一组同义写法 = 一个页面（T4 产出，T5 渲染消费）。

    为什么用「组」而不是「单条词」（这是 T4 返工的直接原因）：
      第一版是每个词一条记录，于是 `模型` / `大模型` / `LLM` / `大语言模型` 各建一页，
      `Prompt` / `提示词` 各建一页。同一个对象在 Obsidian 图谱里变成三四个孤立节点，
      双链指向哪一个都不确定。改成「一组一条」，由模型在判断时就说明"这些写法是同一个对象"，
      下游就没有归并的余地了——**判断该由看得懂语义的模型做，不该由字符串规则猜**。

    字段含义：
      canonical  —— 页面标题，组里最常用的那种写法
      aliases    —— 同一对象的其他写法（中英文、简称、大小写变体），会被写进 frontmatter
      type       —— concept（概念/方法）或 entity（产品/公司/系统）
      definition —— 一句话定义，页面开头
      links      —— 建议关联的其他页标题
      confidence —— 模型自评把握

    注意 canonical 会直接变成文件名，所以校验里拦了路径分隔符。
    """

    canonical: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    type: PageType
    definition: str = Field(min_length=1)
    links: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("canonical")
    @classmethod
    def _canonical_is_filename_safe(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("canonical 不能是空白字符串")
        if "/" in s or "\\" in s:
            raise ValueError(f"canonical 不能含路径分隔符（会变成文件名）：{s!r}")
        return s

    @field_validator("aliases", "links")
    @classmethod
    def _lists_clean(cls, v: list[str]) -> list[str]:
        return _clean_list(v)

    @field_validator("definition")
    @classmethod
    def _definition_strip(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("definition 不能为空")
        return s

    @model_validator(mode="after")
    def _aliases_must_not_shadow_canonical(self) -> "RefinedGroup":
        """别名里不能出现自己的标题。

        与 WikiPage 同理：标题和别名都会被当作双链匹配目标，别名等于标题会在索引里
        留下两条指向同一页的记录，检索时同一页被召回两次、候选数虚高。
        这里直接剔除而不是报错——模型顺手把标题写进 aliases 是常见的无害冗余。
        """
        self.aliases = [a for a in self.aliases if a != self.canonical]
        return self


class RefinedTerm(BaseModel):
    """LLM 精筛结果（T4 产出，T5 渲染消费）。

    对应 SPEC 7.4 的 coreSchema。一个候选词经过 LLM 判断后，只有两种命运：
      keep=True  → 建页，此时 type / definition 必须有值
      keep=False → 丢弃（"系统""进行""相关"这类无意义高频词），其余字段不要求

    为什么 type 是可选：如果强制必填，模型遇到 keep=false 时也得硬编一个 type 出来，
    等于逼它编数据；而 keep=false 的判断结果本身已经足够。所以这里用「条件必填」——
    在 model_validator 里按 keep 的值决定要不要校验，比把字段设成必填更贴近真实语义。
    """

    term: str = Field(min_length=1)
    keep: bool
    type: PageType | None = Field(default=None, description="keep=True 时必填")
    aliases: list[str] = Field(default_factory=list, description="别名，用于建双链与检索命中")
    definition: str = Field(default="", description="一句话定义，写进页面开头")
    links: list[str] = Field(default_factory=list, description="建议关联的其他页标题")
    confidence: float = Field(ge=0.0, le=1.0, description="模型自评置信度，0~1")

    @field_validator("term")
    @classmethod
    def _term_not_blank(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("term 不能是空白字符串")
        return s

    @field_validator("aliases", "links")
    @classmethod
    def _lists_clean(cls, v: list[str]) -> list[str]:
        return _clean_list(v)

    @field_validator("definition")
    @classmethod
    def _definition_strip(cls, v: str) -> str:
        return (v or "").strip()

    @model_validator(mode="after")
    def _kept_term_must_be_complete(self) -> "RefinedTerm":
        """keep=True 的词必须能直接拿去建页：缺 type 或缺定义就没法建。

        这里报的错会被 refine.py 原样拼进重试提示词（"你上一轮的输出里 term=微服务
        缺 type 字段，请补齐"），所以错误信息要写成人能看懂的话，不要只说 validation failed。
        """
        if not self.keep:
            return self
        if self.type is None:
            raise ValueError(f"keep=True 时必须给出 type（concept 或 entity），term={self.term}")
        if not self.definition:
            raise ValueError(f"keep=True 时必须给出 definition，term={self.term}")
        return self


class WikiPage(BaseModel):
    """渲染阶段的一页 Wiki（T5 产出，索引/双链/前端消费）。

    注意与检索侧的页面对象区分：`kb_wiki.py` 里的候选字典是从「已有 Markdown 文件」
    读出来的运行时快照（带 rel_path、hop、via 等检索路径信息）；这里的 WikiPage 是
    「还没落盘的新页面草稿」，描述的是要写什么内容，不含任何文件路径——路径由
    render.py 根据 title 和 page_type 决定（Wiki/concept/<title>.md）。

    字段来历：
      title    —— 页面文件名与双链目标，同名不同类靠 page_type 区分（Docker 概念页/实体页）
      aliases  —— 别名要一起写进索引表，否则问"LLM"永远匹配不到"大语言模型"那一页
      links    —— 出链（双链），由 refine 的 links 过滤后得到：只保留库里真实存在的页，
                  防止生成指向空气的 [[不存在的页]]
      sources  —— 来源笔记的相对路径，页面上要能点回原文（证据红线）
      confidence —— 建这一页时的模型置信度，落在 front matter 里，低置信页可人工复核
    """

    title: str = Field(min_length=1)
    page_type: PageType
    aliases: list[str] = Field(default_factory=list)
    definition: str = Field(min_length=1)
    links: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list, description="来源笔记的 rel_path 列表")
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("title")
    @classmethod
    def _title_not_blank(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("title 不能是空白字符串")
        # 文件名安全性：title 会直接变成 <title>.md，含路径分隔符会写到目录外面去。
        # 这里只拦最危险的两种（路径分隔符），其余字符（中文、空格、点）都允许。
        if "/" in s or "\\" in s:
            raise ValueError(f"title 不能含路径分隔符：{s!r}")
        return s

    @field_validator("aliases", "links", "sources")
    @classmethod
    def _lists_clean(cls, v: list[str]) -> list[str]:
        return _clean_list(v)

    @field_validator("definition")
    @classmethod
    def _definition_strip(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("definition 不能为空")
        return s

    @model_validator(mode="after")
    def _aliases_must_not_shadow_title(self) -> "WikiPage":
        """别名里不能出现自己的标题。

        原因：建双链时「标题」与「别名」都会被当作匹配目标，别名等于标题会在
        索引表里留下两条指向同一页的记录，检索时同一页被召回两次、去重后候选数虚高。
        这里直接剔掉，而不是报错——模型把 title 顺手写进 aliases 是很常见的无害冗余。
        """
        self.aliases = [a for a in self.aliases if a != self.title]
        return self
