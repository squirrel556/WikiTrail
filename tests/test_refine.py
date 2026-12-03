# -*- coding: utf-8 -*-
# ============== 测试：精筛的组校验、字面归并、全局归并降级 ==============
# 对应这轮返工的三条契约：
#   1. 模型输出的是「组」，不是「一条一个词」；漏词/重复词要能被说人话地拒绝
#   2. 字面归一（大小写/复数）必须在模型归并之后再补一刀
#   3. 全局归并失败要降级成字面归并，不能让建库停住
#
# 全部离线：LLM 调用被 monkeypatch 掉，不花钱。
#
# 运行：.venv\Scripts\python.exe -m pytest tests/test_refine.py -q

import json

import pytest

from kb_ingest import refine as R
from kb_ingest.refine import (
    SYSTEM_PROMPT,
    _coerce_group,
    _fix_links,
    _literal_union,
    _validate_groups,
    merge_by_alias,
    merge_groups,
    refine_terms,
)
from kb_ingest.schema import RefinedGroup, TermCandidate

# W10 测试分账：本文件属于 Wiki 线（kb_ingest/kb_retrieval 生态）。
pytestmark = pytest.mark.wiki_line


def _g(canonical: str, aliases=None, *, type="concept", conf: float = 0.8,
       definition="一句话定义", links=None) -> RefinedGroup:
    return RefinedGroup(
        canonical=canonical, aliases=aliases or [], type=type,
        definition=definition, links=links or [], confidence=conf,
    )


def _c(term: str, freq: int) -> TermCandidate:
    return TermCandidate(term=term, frequency=freq, contexts=["上下文"])


# ---------------- 组校验 ----------------


def test_validate_accepts_grouped_output():
    payload = json.dumps({"groups": [
        {"canonical": "大模型", "aliases": ["大语言模型", "LLM"],
         "type": "concept", "confidence": 0.8, "definition": "参数规模巨大的语言模型", "confidence": 0.9},
    ]}, ensure_ascii=False)
    out = _validate_groups(payload, ["大模型", "大语言模型", "LLM"])
    assert len(out) == 1
    assert out[0].aliases == ["大语言模型", "LLM"]


def test_validate_rejects_empty_content():
    """DeepSeek 会偶发返回空 content——必须显式判，不能当成"没有词"混过去。"""
    with pytest.raises(ValueError, match="为空"):
        _validate_groups("   ", ["微服务"])


def test_validate_rejects_bad_json():
    with pytest.raises(ValueError, match="不是合法 JSON"):
        _validate_groups('{"groups": [', ["微服务"])


def test_validate_rejects_missing_groups_key():
    with pytest.raises(ValueError, match="groups"):
        _validate_groups('{"items": []}', ["微服务"])


def test_validate_reports_missing_terms():
    """漏词必须报出来——否则这个词悄悄没有结果，建库时凭空消失。"""
    payload = json.dumps({"groups": [
        {"canonical": "微服务", "aliases": [], "type": "concept", "confidence": 0.8,
         "definition": "x", "confidence": 0.9},
    ]}, ensure_ascii=False)
    with pytest.raises(ValueError, match="漏了这些词"):
        _validate_groups(payload, ["微服务", "容器化"])


def test_validate_accepts_rejected_terms():
    """不建页的词进 rejected 数组即算交代过——223 页的库不能因为拒建词静默缩水。"""
    payload = json.dumps({"groups": [
        {"canonical": "微服务", "aliases": [], "type": "concept", "confidence": 0.8,
         "definition": "x", "confidence": 0.9},
    ], "rejected": ["容器化", " 系统 "]}, ensure_ascii=False)
    out = _validate_groups(payload, ["微服务", "容器化", "系统"])
    assert len(out) == 1 and out[0].canonical == "微服务"


def test_validate_rejects_bad_rejected_shape():
    """rejected 写成字符串会让覆盖检查静默通过，必须当场拦下。"""
    payload = json.dumps({"groups": [], "rejected": "容器化"}, ensure_ascii=False)
    with pytest.raises(ValueError, match="rejected"):
        _validate_groups(payload, ["容器化"])


def test_validate_rejects_duplicate_membership():
    """同一个词出现在两个组里，会导致两页争夺同一个别名。"""
    payload = json.dumps({"groups": [
        {"canonical": "RAG", "aliases": ["检索增强"], "type": "concept", "confidence": 0.8,
         "definition": "x", "confidence": 0.9},
        {"canonical": "检索增强", "aliases": [], "type": "concept", "confidence": 0.8,
         "definition": "y", "confidence": 0.8},
    ]}, ensure_ascii=False)
    with pytest.raises(ValueError, match="重复"):
        _validate_groups(payload, ["RAG", "检索增强"])


def test_validate_reports_bad_enum():
    """模型把 concept 写成"概念"是常见错法，错误信息要指到具体字段。"""
    payload = json.dumps({"groups": [
        {"canonical": "微服务", "aliases": [], "type": "概念",
         "definition": "x", "confidence": 0.9},
    ]}, ensure_ascii=False)
    with pytest.raises(ValueError, match="字段不合规"):
        _validate_groups(payload, ["微服务"])


def test_canonical_cannot_contain_path_separator():
    """canonical 会直接变成文件名，含斜杠会写到目录外面去。"""
    with pytest.raises(Exception):
        _g("a/b")


# ---------------- 字面归并 ----------------


def test_literal_union_merges_case_and_plural():
    """Skill / skills / SKILLS 字面上就是同一个词，模型漏判时这里要补上。"""
    groups = {"Skill": _g("Skill", conf=0.9), "skills": _g("skills", conf=0.8)}
    merged, records = _literal_union(groups)
    assert list(merged) == ["Skill"]          # 置信度高者当主词
    assert "skills" in merged["Skill"].aliases
    assert len(records) == 1


def test_literal_union_keeps_short_words_intact():
    """is / as 这类两字词不能被削掉尾字母。"""
    groups = {"is": _g("is"), "as": _g("as")}
    merged, _ = _literal_union(groups)
    assert set(merged) == {"is", "as"}


# ---------------- 链接 ----------------


def test_fix_links_drops_unknown_and_self():
    existing = {"Agent": _g("Agent"), "RAG": _g("RAG")}
    assert _fix_links(["RAG", "根本不存在的词", "Agent"], "Agent", existing) == ["RAG"]


# ---------------- 别名图归并（默认路径）----------------


def test_merge_by_alias_merges_across_groups():
    """模型在阶段一写下的 aliases 就是归并依据：模型/大模型/LLM 要并成一页。"""
    groups = {
        "模型": _g("模型", ["大模型", "LLM"], conf=0.8),
        "大模型": _g("大模型", conf=0.9),
        "LLM": _g("LLM", conf=0.7),
        "RAG": _g("RAG"),
    }
    merged, records = merge_by_alias(groups)
    assert set(merged) == {"大模型", "RAG"}      # 主词取 confidence 最高
    assert set(merged["大模型"].aliases) == {"模型", "LLM"}
    assert records


def test_merge_by_alias_keeps_unrelated_apart():
    """没有别名关系、字面也不相近的词不能合。"""
    groups = {"编码器": _g("编码器"), "解码器": _g("解码器")}
    merged, records = merge_by_alias(groups)
    assert set(merged) == {"编码器", "解码器"}
    assert records == []


def test_merge_by_alias_rewrites_links():
    """链接指向被合并的词时，要改指主词，否则页面上是死链。"""
    groups = {
        "模型": _g("模型", ["大模型"], conf=0.8),
        "大模型": _g("大模型", conf=0.9),
        "RAG": _g("RAG", links=["模型"]),
    }
    merged, _ = merge_by_alias(groups)
    assert merged["RAG"].links == ["大模型"]


# ---------------- 全局归并（非默认路径）----------------


def test_merge_groups_merges_by_model_output(monkeypatch):
    """模型给出分组后，页数要按组收敛，别名要并进去。

    模型输出的是**编号**（第 1 条是「大模型」、第 4 条是「RAG」），不是词名——
    输出词名会让 301 个词撑爆输出上限，改成编号后只要一千多 token。
    """
    import kb_llm

    monkeypatch.setattr(kb_llm, "chat_completion",
                        lambda *a, **kw: {"groups": [[1, 2, 3], [4]]})
    monkeypatch.setattr(kb_llm, "LAST_LLM_USAGE", {"input_tokens": 10, "output_tokens": 5})

    groups = {
        "大模型": _g("大模型", conf=0.9),
        "大语言模型": _g("大语言模型", conf=0.7),
        "LLM": _g("LLM", conf=0.8),
        "RAG": _g("RAG"),
    }
    merged, records, usage = merge_groups(groups, cfg={})
    assert set(merged) == {"大模型", "RAG"}
    assert set(merged["大模型"].aliases) == {"大语言模型", "LLM"}
    assert usage["fallback"] is False
    assert records


def test_merge_groups_falls_back_on_failure(monkeypatch):
    """模型归并失败要降级，不能把建库卡死。"""
    import kb_llm

    monkeypatch.setattr(kb_llm, "chat_completion",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("接口炸了")))
    monkeypatch.setattr(kb_llm, "LAST_LLM_USAGE", {"input_tokens": 0, "output_tokens": 0})
    monkeypatch.setattr("kb_ingest.refine.time.sleep", lambda _s: None)

    groups = {"Skill": _g("Skill"), "skills": _g("skills"), "RAG": _g("RAG")}
    merged, _records, usage = merge_groups(groups, cfg={}, progress=False)
    assert usage["fallback"] is True
    assert set(merged) == {"Skill", "RAG"}       # 字面归并仍然生效


def test_merge_groups_skips_llm_for_single_group(monkeypatch):
    """只有一个词时不该白花一次调用。"""
    import kb_llm

    def _boom(*a, **kw):
        raise AssertionError("不该被调用")

    monkeypatch.setattr(kb_llm, "chat_completion", _boom)
    merged, records, usage = merge_groups({"RAG": _g("RAG")}, cfg={})
    assert set(merged) == {"RAG"} and records == [] and usage["input_tokens"] == 0


# ---------------- 兼容旧格式 ----------------


def test_coerce_group_accepts_legacy_term_field():
    """旧结果里字段叫 term，要能直接读进来做离线归并（省一次 50 万 token）。"""
    raw = {"term": "Agent", "aliases": ["智能体"], "type": "concept", "confidence": 0.8,
           "definition": "能自主执行任务的智能体", "links": [], "confidence": 0.9}
    g = _coerce_group(raw)
    assert g.canonical == "Agent" and g.aliases == ["智能体"]


# ---------------- 失败隔离 ----------------


def test_failed_batch_is_logged_and_others_continue(monkeypatch, tmp_path):
    """一批判不出来，不能让整轮白跑：记录失败、继续下一批。"""
    import kb_llm

    monkeypatch.setattr(kb_llm, "chat_completion",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("接口炸了")))
    monkeypatch.setattr(kb_llm, "LAST_LLM_USAGE", {"input_tokens": 0, "output_tokens": 0})
    monkeypatch.setattr("kb_ingest.refine.time.sleep", lambda _s: None)

    terms = {"甲": _c("甲", 2), "乙": _c("乙", 3), "丙": _c("丙", 4)}
    log = tmp_path / "failed.jsonl"
    kept, stats = refine_terms(terms, batch_size=2, cfg={}, failed_log=log, progress=False)

    assert kept == {}
    assert stats.batches == 2 and stats.failed_batches == 2
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2 and "接口炸了" in lines[0]["error"]


def test_empty_terms_returns_empty():
    kept, stats = refine_terms({}, cfg={})
    assert kept == {} and stats.batches == 0

# ---------------- W16 修复 3：canonical 防漂移 ----------------


def test_validate_rejects_canonical_outside_batch_terms():
    """canonical 必须是本批输入词的原词，不能改写成更通用的同义词。"""
    payload = json.dumps({"groups": [
        {"canonical": "模型", "aliases": ["大语言模型"], "type": "concept", "confidence": 0.8,
         "definition": "x", "confidence": 0.9},
    ]}, ensure_ascii=False)
    with pytest.raises(ValueError, match="canonical 必须是本批输入词"):
        _validate_groups(payload, ["大语言模型"])


def test_validate_allows_in_batch_low_frequency_canonical():
    """规则只拦「不在输入词里」，拦不住频次判断（那是模型的活）。"""
    payload = json.dumps({"groups": [
        {"canonical": "大语言模型", "aliases": ["LLM"], "type": "concept", "confidence": 0.8,
         "definition": "x", "confidence": 0.9},
    ]}, ensure_ascii=False)
    out = _validate_groups(payload, ["大语言模型", "LLM"])
    assert out[0].canonical == "大语言模型"

def test_system_prompt_prefers_specific_canonical():
    """W17：canonical 的判据是「指称最具体」，不是「出现次数最多」。

    实测（2026-11-29 定向重跑）：模型 出现 146 次 / 大语言模型 3 次，按次数选页名会把
    页名改成通名，v3 起 36 题评测里 A01/A02/B01 的 gold 全线对不上。规则里必须写死
    正例反例，否则以后任何一次顺手改写提示词都可能悄悄退回按次数选。
    """
    assert "指称最具体" in SYSTEM_PROMPT
    assert "「大语言模型」不要写成「模型」" in SYSTEM_PROMPT

def test_validate_drops_misread_alias_outside_batch_terms():
    """别名错拼（CrewAl）：纠正后查不到本批词表 -> 丢掉该别名，其余保留。"""
    content = json.dumps({"groups": [{
        "canonical": "crew", "aliases": ["CrewAl", "多智能体"],
        "definition": "多智能体协作框架。", "type": "entity", "confidence": 0.8,
    }], "rejected": []}, ensure_ascii=False)
    groups = _validate_groups(content, ["crew", "多智能体"])
    assert groups[0].aliases == ["多智能体"], groups[0].aliases
    assert R.LAST_DROPPED_ALIASES == ["crew:CrewAl"]


def test_validate_keeps_misread_alias_when_corrected_in_batch():
    """别名错拼但纠正后能在本批词表查到（CrewAl->CrewAI）-> 保留。"""
    content = json.dumps({"groups": [{
        "canonical": "crew", "aliases": ["CrewAl"],
        "definition": "多智能体框架。", "type": "entity", "confidence": 0.8,
    }], "rejected": []}, ensure_ascii=False)
    groups = _validate_groups(content, ["crew", "CrewAI"])
    # 纠错后落库的是纠正写法（错拼 CrewAl 不写进 alias_index）
    assert groups[0].aliases == ["CrewAI"]
    assert R.LAST_DROPPED_ALIASES == []


def test_validate_normal_alias_untouched():
    """不含易混字形的别名原样保留（同义词不受这条规则影响）。"""
    content = json.dumps({"groups": [{
        "canonical": "RAG", "aliases": ["检索增强生成"],
        "definition": "先检索再生成。", "type": "concept", "confidence": 0.8,
    }], "rejected": []}, ensure_ascii=False)
    groups = _validate_groups(content, ["RAG"])
    assert groups[0].aliases == ["检索增强生成"]


# ---------- W21：失败批补偿 ----------

def test_stats_counts_failed_terms(monkeypatch):
    """失败批必须记账：批数 + 丢了多少词（W15 的 1007 词就是这么消失的）。"""
    def _boom(batch, cfg, **kw):
        raise RuntimeError('重试 3 次仍失败：JSONDecodeError')

    monkeypatch.setattr(R, 'refine_batch', _boom)
    kept, stats = R.refine_terms({'甲': _c('甲', 3), '乙': _c('乙', 2)}, batch_size=5, cfg={}, failed_log=None, progress=False)
    assert kept == {}
    assert stats.failed_batches == 1
    assert stats.failed_terms == 2
    assert stats.failures[0]['terms'] == ['甲', '乙']


def test_load_failed_terms_reads_dedupes_and_keeps_order(tmp_path):
    log = tmp_path / 'failed.jsonl'
    log.write_text(
        '{"batch": 1, "terms": ["序列", "优势"], "error": "x"}\n'
        'not json\n'
        '{"batch": 2, "terms": ["优势", "指令"], "error": "y"}\n',
        encoding='utf-8')
    assert R.load_failed_terms(log) == ['序列', '优势', '指令']
    assert R.load_failed_terms(tmp_path / 'nope.jsonl') == []


def test_compensate_merges_successes_and_reports_still(tmp_path, monkeypatch):
    calls = []

    def _fake_batch(batch, cfg, **kw):
        names = [name for name, _ in batch]
        calls.append(names)
        if '乙' in names:
            raise RuntimeError('还是不行')
        return [RefinedGroup(canonical=names[0], type='concept', definition='定义',
                             aliases=[], links=[], confidence=0.9)], 7, 3

    monkeypatch.setattr(R, 'refine_batch', _fake_batch)
    terms = {'甲': _c('甲', 3), '乙': _c('乙', 2), '丙': _c('丙', 1)}
    kept, stats, still = R.compensate_failed(
        terms, ['甲', '丙', '乙'], kept={}, batch_size=2, cfg={}, progress=False,
        still_log=tmp_path / 'still.jsonl')
    assert calls == [['甲', '丙'], ['乙']]          # 小批重判，顺序保持
    assert sorted(kept) == ['甲']                   # 第一批成功（假批只回 canonical=首个词），乙单独一批失败
    assert still == ['乙']
    assert stats.failed_terms == 1
    assert '乙' in (tmp_path / 'still.jsonl').read_text(encoding='utf-8')


def test_compensate_skips_terms_without_context(tmp_path, monkeypatch):
    monkeypatch.setattr(R, 'refine_batch',
                        lambda batch, cfg, **kw: ([RefinedGroup(
                            canonical=batch[0][0], type='concept', definition='定义',
                            aliases=[], links=[], confidence=0.9)], 1, 1))
    kept, stats, still = R.compensate_failed(
        {'甲': _c('甲', 3)}, ['甲', '幽灵词'], kept={}, cfg={}, progress=False, still_log=None)
    assert still == ['幽灵词']       # 词表里没有上下文，判不了，如实列出
    assert stats.failed_terms == 1
    assert stats.batches == 1        # 只有甲进批，幽灵词直接进清单

# ---------------- W23：归并出口不变量（重复页零容忍）----------------


def _load_real_groups() -> dict[str, RefinedGroup]:
    """读真实数据的 fixture 快照（W23：不再直接读 data/ 下的活文件）。

    为什么改：data/refined_groups.json 是会被建库流程写入的活文件，而 build
    的写盘不是原子替换——后台重建与全仓 pytest 并发时，测试会读到半份 JSON
    （JSONDecodeError）或写到一半的中间状态，表现为偶发红、单独跑必绿。
    fixture 快照是冻结副本：内容与真实数据一致（拷贝时逐字节相等），但测试
    不再依赖任何人碰它。真实数据变了，重拷一次即可。
    """
    from pathlib import Path

    path = Path(__file__).parent / "fixtures" / "refined_groups_snapshot.json"
    if not path.exists():
        pytest.skip("fixture refined_groups_snapshot.json 不存在（从 data/refined_groups.json 拷贝一份）")
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, RefinedGroup] = {}
    for raw in payload["groups"]:
        group = RefinedGroup(**raw)
        out[group.canonical] = group
    return out


def test_merge_by_alias_real_data_has_no_duplicate_canonicals():
    """真实 332 组跑一遍：输出的 canonical 归一后必须互不相同。"""
    groups = _load_real_groups()
    merged, records = merge_by_alias(groups)
    norms = [R._norm(name) for name in merged]
    assert len(norms) == len(set(norms)), "归并后仍有字面重复页"
    assert len(merged) <= len(groups)         # 归并只减不增；W23 阶段一之后真实数据已无重复对，允许相等
    # 记录里每一组的 merged 词不得再作为 canonical 出现
    aliases_of_removed = {w for rec in records for w in rec["merged"]}
    assert not (aliases_of_removed & set(merged))


def test_merge_by_alias_real_data_is_idempotent():
    """merge(merge(x)) == merge(x)：第二次不该再动任何页。"""
    groups = _load_real_groups()
    once, _ = merge_by_alias(groups)
    twice, records = merge_by_alias(once)
    assert records == []
    assert {k: v.model_dump() for k, v in twice.items()} == {k: v.model_dump() for k, v in once.items()}


def test_merge_by_alias_merges_case_variants_into_one_page():
    groups = {"python": _g("python", conf=0.6), "Python": _g("Python", conf=0.9)}
    merged, records = merge_by_alias(groups)
    assert len(merged) == 1
    assert records == [{"main": "Python", "merged": ["python"]}]


def test_assert_no_duplicate_canonicals_reports_both_spellings():
    """断言函数本身：报原词，不报 norm 键（norm 键照着搜库是搜不到的）。"""
    with pytest.raises(ValueError) as exc:
        R._assert_no_duplicate_canonicals({"python": _g("python"), "Python": _g("Python")})
    message = str(exc.value)
    assert "python" in message and "Python" in message
    assert "1 组字面重复页" in message


def test_assert_no_duplicate_canonicals_passes_on_clean_input():
    R._assert_no_duplicate_canonicals({"python": _g("python"), "github": _g("github")})


def test_alias_pointing_at_another_canonical_is_merged_not_raised():
    """别名命中另一组时，merge_by_alias 会**合并**（union），不会产出重复页。

    所以"构造会产出重复的输入"在 merge_by_alias 里是构造不出来的——它按 _norm
    做并查集。真正的风险路径是绕过归并的写法（W21 的补偿合并），那才是断言要守的门。
    """
    groups = {"python": _g("python", aliases=["Python"]), "Python": _g("Python", conf=0.9)}
    merged, _ = merge_by_alias(groups)
    assert len(merged) == 1
