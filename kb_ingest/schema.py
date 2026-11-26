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
#   refine.py      ── 产出 RefinedGroup ──▶ generate.py / render.py / index_table.py
#   generate.py    ── 产出 WikiPage（页面正文）──▶ render.py
#   render.py      ── 消费 RefinedGroup + WikiPage ──▶ 写 Markdown 文件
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
      sources    —— 来源笔记的相对路径，建库阶段由聚合数据回填（render.fill_group_sources），
                    不是 LLM 产出——精筛时模型看不到笔记文件名

    注意 canonical 会直接变成文件名，所以校验里拦了路径分隔符。
    """

    canonical: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    type: PageType
    definition: str = Field(min_length=1)
    links: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)

    @field_validator("canonical")
    @classmethod
    def _canonical_is_filename_safe(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("canonical 不能是空白字符串")
        if "/" in s or "\\" in s:
            raise ValueError(f"canonical 不能含路径分隔符（会变成文件名）：{s!r}")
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
    def _aliases_must_not_shadow_canonical(self) -> "RefinedGroup":
        """别名里不能出现自己的标题。

        与 WikiPage 同理：标题和别名都会被当作双链匹配目标，别名等于标题会在索引里
        留下两条指向同一页的记录，检索时同一页被召回两次、候选数虚高。
        这里直接剔除而不是报错——模型顺手把标题写进 aliases 是常见的无害冗余。
        """
        self.aliases = [a for a in self.aliases if a != self.canonical]
        return self


# generate 阶段的输出上限（W4：契约随模型定义搬进 schema，generate/render 只消费）。
# 综述 3-5 句、150 字内（用户定的）；链接说明用户定 40 字，留 10 字余量防标点被判超。
MAX_SUMMARY = 150
MAX_LINK_NOTE = 50


class LinkNote(BaseModel):
    """一条链接的说明：为什么这两页相关（generate 产出，render 消费）。

    note 限 50 字：链接说明只是路标，不是正文——写长了会喧宾夺主。
    """

    target: str
    note: str

    @field_validator("note")
    @classmethod
    def _trim(cls, v: str) -> str:
        return (v or "").strip()[:MAX_LINK_NOTE]


class EvidenceRef(BaseModel):
    """一条原文片段的出处（W4：让页面上的 [n] 有处可查）。

    要点里的 [n] 指向「送模型时排第 n 位的那条片段」，不是去重后的笔记
    序号——per_note=2 时一篇笔记贡献 2 条片段，两套编号对不上（Agent.md
    实测：要点引 [5][6][7]，按笔记去重的列表只有 4 条）。所以 generate
    把片段清单原样带出来，render 按同一顺序编号，n 永远能对上。
    """

    source: str
    line: int = 0

    @field_validator("source")
    @classmethod
    def _source_clean(cls, v: str) -> str:
        v = (v or "").strip()
        if not v:
            raise ValueError("source 不能为空白字符串")
        return v


class WikiPage(BaseModel):
    """一个枢纽页的正文内容（T5b / W4：generate 的输出契约）。

    数据流位置：generate.generate_pages() 产出 {canonical: WikiPage}，
    render.render(contents=...) 消费。没有它的页面只有一句话定义
    （refine 给的那句），有它才有综述、要点和链接说明。

    注意与检索侧的页面对象区分：kb_wiki.py 里的候选字典是从「已有 Markdown
    文件」读出来的运行时快照（带 rel_path、hop、via 等检索路径信息）；
    这里的 WikiPage 是「generate 刚产出、还没落盘的正文内容」，不含任何
    文件路径——路径由 render.py 根据 canonical 和 type 决定。

    字段来历：
      canonical  —— 词条正名，也是 RefinedGroup 的键，两边靠它对上
      summary    —— 综述（3-5 句、150 字内）；来源不足 2 篇时为空（不硬凑）
      points     —— 关键要点，每条形如「结论（来源 [n]）」；n 由 generate._validate
                    对照片段编号校验，引用不到出处的句子进不了这里
      link_notes —— 每条相关链接的一句话说明；target 只能是给定的相关词条
                    （防死链：模型自创的目标在 _validate 里被丢弃）
      evidence   —— 送模型的片段清单（每条的笔记名 + 行号），要点 [n] 的
                    对照表；渲染按同一顺序编号，n 永远有处可查
      sources    —— 片段来源按送模型的顺序去重（evidence 的笔记去重版，
                    给目录页等只要「涉及哪些笔记」的场合用）
    """

    canonical: str = Field(min_length=1)
    summary: str = ""
    points: list[str] = Field(default_factory=list)
    link_notes: list[LinkNote] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)

    @field_validator("canonical")
    @classmethod
    def _canonical_is_filename_safe(cls, v: str) -> str:
        """与 RefinedGroup 同一条安全线：canonical 会变成 <canonical>.md。

        正常流程里 canonical 来自已校验的 RefinedGroup，但这份契约也会
        从缓存 JSON 里 model_validate 回来——缓存被手改或串库时，
        这道校验是最后一道拦「写到目录外面」的墙。
        """
        s = v.strip()
        if not s:
            raise ValueError("canonical 不能为空白字符串")
        if "/" in s or "\\" in s:
            raise ValueError(f"canonical 不能含路径分隔符（会变成文件名）：{s!r}")
        return s

    @field_validator("summary")
    @classmethod
    def _cap_summary(cls, v: str) -> str:
        """超长时按句截断，绝不留半句。

        为什么要这样（实测打回来的）：直接 `[:150]` 会把综述切成
        「它也是入门 Agent 开发必须顺利」这种断头句，读起来像页面坏了。
        宁可少一句，也不能给半句。
        """
        s = (v or "").strip()
        if len(s) <= MAX_SUMMARY:
            return s
        cut = s[:MAX_SUMMARY]
        for i in range(len(cut) - 1, 0, -1):
            if cut[i] in "。！？；":
                return cut[: i + 1]
        return cut.rstrip("，、,;； ") + "…"

    @field_validator("points")
    @classmethod
    def _points_clean(cls, v: list[str]) -> list[str]:
        return [p.strip() for p in v if p and p.strip()]

    @field_validator("sources")
    @classmethod
    def _sources_clean(cls, v: list[str]) -> list[str]:
        return _clean_list(v)
