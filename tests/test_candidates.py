# -*- coding: utf-8 -*-
# ============== 测试：本地候选词抽取的行为契约 ==============
# 这组测试对应 TICKETS T2 的验收项，外加四条"实装时撞出来的真实问题"：
#   - 分词器不认识领域词 → 靠用户词典修（不是靠放宽词性）
#   - 枢纽页要的是**名称**，所以动词一律不进候选
#   - jieba 把「告警」标成动词 → 词典里显式标 n
#   - 图片 base64 / URL 会切出 webp、li 这类假词，且频次极高
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_candidates.py -q

import pytest

from kb_ingest.candidates import extract_terms, load_dictionaries, strip_non_prose

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line

ENTERPRISE_DOC = """# 微服务架构改造

本项目在 2025 年对核心系统进行微服务架构改造，主要工作包括：容器化部署、
统一告警系统接入、服务注册中心迁移。改造完成后，我们要进行灰度发布。

相关文档见附件。系统可用性从 99.5% 提升到 99.95%。
"""


# ---------------- T2 验收项 ----------------

def test_enterprise_terms_are_extracted():
    """验收：企业文档里必须能抽出「微服务」「告警」「容器化」。

    这三个词分别踩中三个坑：微服务要被合并、告警被标成动词、容器化要被合并。
    """
    terms = extract_terms(ENTERPRISE_DOC)
    assert "微服务" in terms
    assert "容器化" in terms
    assert "告警" in terms


def test_generic_words_are_removed():
    """验收：泛词不进候选表，否则会建出「系统：系统是一个系统」这种页面。"""
    terms = extract_terms(ENTERPRISE_DOC)
    for noise in ("进行", "相关", "系统", "我们", "主要", "包括"):
        assert noise not in terms, f"{noise} 不该出现在候选词里"


def test_verbs_never_become_candidates():
    """枢纽页是**名称**，动词不能建页。

    这条守的是设计定位，不是分词精度：「改造」「接入」「统一」写不出一个词条，
    它们只该作为上下文出现在别的页里。
    """
    terms = extract_terms("我们要进行改造，接入统一告警，并完成迁移")
    for verb in ("进行", "改造", "接入", "统一", "完成"):
        assert verb not in terms, f"动词 {verb} 不该成为候选"


def test_duplicates_are_preserved():
    """候选词必须保留重复次数——T3 要按词频过滤，这里去重就等于把信号删了。"""
    terms = extract_terms("微服务是架构风格。微服务强调独立部署。微服务。")
    assert terms.count("微服务") == 3


# ---------------- 用户词典（替代"放宽词性"的那个方案） ----------------

def test_builtin_dict_keeps_domain_word_whole():
    """内置词典让「微服务」切成一个词，而不是「微 + 服务」。"""
    assert extract_terms("微服务") == ["微服务"]


def test_builtin_dict_fixes_wrong_pos_tag():
    """「告警」在 jieba 默认词典里是动词，词典里显式标成 n 后才能作为名称留下。

    这是"用词典修词性"和"放开动词白名单"的关键区别：
    前者只救这一个词，后者会放进所有动作词。
    """
    assert "告警" in extract_terms("统一告警系统接入")


def test_extra_dictionary_is_loaded(tmp_path):
    """使用者可以自带词典：别人的笔记里是医疗/法律词，内置词典帮不上忙。"""
    custom = tmp_path / "my_terms.txt"
    custom.write_text("靶向治疗 20000 n\n免疫检查点抑制剂 20000 n\n", encoding="utf-8")
    loaded = load_dictionaries([str(custom)])
    assert str(custom) in loaded

    terms = extract_terms("靶向治疗与免疫检查点抑制剂")
    assert "靶向治疗" in terms
    assert "免疫检查点抑制剂" in terms


def test_missing_dictionary_raises(tmp_path):
    """词典路径写错要立刻报错——静默跳过会让人以为配了却没生效。"""
    with pytest.raises(FileNotFoundError):
        load_dictionaries([str(tmp_path / "不存在.txt")])


# ---------------- 词典优先：不猜着拼接 ----------------

def test_known_terms_are_not_glued_together():
    """「微服务架构」必须切成「微服务」+「架构」两个候选。

    曾经有过"相邻名词自动合并"的版本，实测把它粘成「微服务架构」——
    把两个概念并成一个页面标题，比切碎更难挽回。所以合并逻辑已删。
    """
    terms = extract_terms("微服务架构改造")
    assert "微服务" in terms
    assert "架构" in terms
    assert "微服务架构" not in terms


def test_unknown_compound_is_left_split():
    """词典没收录的自研系统名会被切开——这是**已知**取舍，不是 bug。

    切开的信息没丢（两段都在候选表里，上下文里也还是连着的），
    T3 按词聚合时能用共现频次把「虎符 + 平台」判成一个词。
    T2 不做这个判断，因为它没有证据可依。
    """
    terms = extract_terms("虎符平台负责订单路由")
    assert "虎符" in terms and "平台" in terms
    assert "虎符平台" not in terms


def test_english_is_not_merged():
    """英文不参与任何自动拼接：Spring Cloud 不该变成 SpringCloud（标题会认不出来）。"""
    terms = extract_terms("Spring Cloud 是一套微服务框架")
    assert "Spring" in terms and "Cloud" in terms
    assert "SpringCloud" not in terms


# ---------------- 非正文剥离 ----------------

def test_base64_image_yields_nothing():
    """整段 base64 图片不该产出任何候选词。

    实装时实测：不剥离的话 webp/image/base64 会占据频次榜首，把真概念挤下去。
    """
    md = ("![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
          "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==)")
    assert extract_terms(md) == []


def test_url_and_filename_are_stripped():
    """URL 与图片文件名不该变成词：`截图.webp` 会切出「webp」（实测 144 次）。"""
    md = "见 https://example.com/a/b?x=1 与 截图.webp 的说明。"
    terms = extract_terms(md)
    assert "webp" not in terms
    assert "example" not in terms


def test_long_hash_like_token_is_dropped():
    """长度 24 的混合大小写串是图片名的 base64 片段，不是术语。"""
    terms = extract_terms("图片 S6cfJdOPkunHyXTj5Lpx8l04 已保存")
    assert "S6cfJdOPkunHyXTj5Lpx8l04" not in terms


def test_strip_non_prose_is_idempotent_on_plain_text():
    """纯文本不该被改动——剥非正文只能删非文字内容，不能碰正文。"""
    text = "微服务强调独立部署。"
    assert strip_non_prose(text).strip() == text


# ---------------- 英文与专名 ----------------

def test_english_terms_are_kept():
    """英文技术词是实体页的主要来源，必须留下。"""
    terms = extract_terms("Docker 与 Kubernetes 的关系，以及 RAG 和 Agent 的差别。")
    for word in ("Docker", "Kubernetes", "RAG", "Agent"):
        assert word in terms


def test_short_english_acronyms_are_kept():
    """API / UI 这类两三个字母的缩写是术语，不能被"最短 2 字"规则误杀。"""
    terms = extract_terms("调用 API 时注意 UI 线程")
    assert "API" in terms and "UI" in terms


def test_org_name_fragment_is_kept():
    """机构名 jieba 会切碎（华润置地 → 华润 + 置 + 地），但首段必须留下。

    这里记录的是已知局限而不是理想行为：完整机构名要靠 T3 的上下文与
    T4 的 LLM 精筛补回来，本地分词不解决。
    """
    terms = extract_terms("华润置地采用了该方案")
    assert "华润" in terms
