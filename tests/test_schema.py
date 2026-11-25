# -*- coding: utf-8 -*-
# ============== 测试：coreSchema 的行为契约 ==============
# 这个文件测的不是「代码能跑」，而是「契约真的会拦住错误数据」。
# 每一条 test 对应一个真实发生过的坏输出（或极易发生的坏输出），
# 谁把 schema 改松了，这里会立刻红。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_schema.py -q

import pytest
from pydantic import ValidationError

from kb_ingest.schema import RefinedTerm, TermCandidate, WikiPage


# ---------------- RefinedTerm：LLM 输出的硬校验 ----------------

def test_kept_term_requires_valid_type():
    """TICKETS T1 的验收项：type 写成人话（"概念"）必须被拦住。

    LLM 最常见的漂移就是把 concept 写成 "概念"/"Concept"/"概念页"。
    枚举校验必须在程序侧做——DeepSeek 的 json_object 只保证是合法 JSON。
    """
    with pytest.raises(ValidationError):
        RefinedTerm(term="微服务", keep=True, type="bad", confidence=0.9)


def test_kept_term_without_type_is_rejected():
    """keep=True 但不给 type：建页时不知道该写 concept 还是 entity，必须报错。"""
    with pytest.raises(ValidationError):
        RefinedTerm(term="微服务", keep=True, confidence=0.9)


def test_kept_term_without_definition_is_rejected():
    with pytest.raises(ValidationError):
        RefinedTerm(term="微服务", keep=True, type="concept", confidence=0.9)


def test_dropped_term_needs_nothing_but_keep_false():
    """keep=False 的词只需要 keep 一个字段。

    为什么专门测这条：如果强制 keep=False 也填 type/definition，等于逼模型为
    「系统」「进行」这种词编造定义，既浪费 token 又污染数据。
    """
    t = RefinedTerm(term="系统", keep=False, confidence=0.1)
    assert t.type is None and t.definition == ""


def test_confidence_out_of_range_is_rejected():
    """模型偶尔会把置信度写成 90 而不是 0.9。"""
    with pytest.raises(ValidationError):
        RefinedTerm(term="微服务", keep=True, type="concept",
                    definition="一句话定义", confidence=90)


def test_aliases_and_links_are_cleaned():
    """别名去空白、丢空串、保序去重——否则会生成 [[ ]] 这种空双链。"""
    t = RefinedTerm(term="大语言模型", keep=True, type="concept",
                    definition="基于大规模语料的语言模型",
                    aliases=[" LLM ", "LLM", "", "  ", "大语言模型 LLM"],
                    links=["Transformer", " Transformer "],
                    confidence=0.88)
    assert t.aliases == ["LLM", "大语言模型 LLM"]
    assert t.links == ["Transformer"]


# ---------------- TermCandidate：本地候选词 ----------------

def test_candidate_rejects_zero_frequency():
    """频次至少为 1。0 频次说明聚合阶段出了 bug，不该静默流到 LLM 那里。"""
    with pytest.raises(ValidationError):
        TermCandidate(term="微服务", frequency=0)


def test_candidate_keeps_blank_contexts_out():
    c = TermCandidate(term="告警", frequency=122, contexts=["  ", "……触发告警……", "……告警收敛……"])
    assert c.contexts == ["……触发告警……", "……告警收敛……"]


# ---------------- WikiPage：落盘前的最后一关 ----------------

def test_page_title_cannot_escape_directory():
    """title 会直接变成 <title>.md，含路径分隔符就能写到目录外面。

    这是唯一一个「安全」而不是「格式」的校验，必须硬拦。
    """
    with pytest.raises(ValidationError):
        WikiPage(title="../etc/passwd", page_type="concept",
                 definition="x", confidence=0.9)


def test_page_alias_equal_to_title_is_removed():
    """别名等于标题是无害冗余，剔掉而不是报错（模型经常顺手写一遍）。"""
    p = WikiPage(title="Docker", page_type="entity", aliases=["Docker", "docker"],
                 definition="容器运行时与镜像分发平台",
                 sources=["Raw/某公司_技术架构设计_20250315.md"], confidence=0.9)
    assert "Docker" not in p.aliases
    assert "docker" in p.aliases


def test_page_supports_same_title_different_type():
    """同名不同类必须能共存：Docker 既是容器技术（concept）也是产品（entity）。

    消歧能力的地基——如果 schema 层就禁止同名，后面再怎么写提示词也没用。
    """
    concept = WikiPage(title="Docker", page_type="concept",
                       definition="容器化打包与运行的技术方案", confidence=0.8)
    entity = WikiPage(title="Docker", page_type="entity",
                      definition="Docker 公司提供的容器平台产品", confidence=0.8)
    assert concept.title == entity.title and concept.page_type != entity.page_type


# ---------------- JSON Schema：提示词与校验共用的同一份定义 ----------------

def test_json_schema_exposes_enum_for_prompt():
    """提示词里的字段说明由模型生成，不再手写一份——两份定义必然会漂。"""
    schema = RefinedTerm.model_json_schema()
    type_schema = schema["properties"]["type"]
    # Optional 字段在 JSON Schema 里是 anyOf，枚举落在其中一支
    enum_values = type_schema.get("enum")
    if enum_values is None:
        enum_values = next(b["enum"] for b in type_schema["anyOf"] if "enum" in b)
    assert enum_values == ["concept", "entity"]
