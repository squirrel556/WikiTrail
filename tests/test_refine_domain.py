# -*- coding: utf-8 -*-
"""W22：领域注入精筛提示词 + 领域登记三条读取顺序。

全部离线：模型调用被 monkeypatch 掉，build 的三分支只碰临时目录。
"""

from __future__ import annotations

import json

import pytest

import kb_llm
from kb_ingest import build as B
from kb_ingest import domains as D
from kb_ingest import refine as R
from kb_ingest.schema import TermCandidate

pytestmark = pytest.mark.wiki_line


def _c(term: str, freq: int = 3) -> TermCandidate:
    return TermCandidate(term=term, frequency=freq, contexts=["这里出现了一次"])


def _groups_payload(terms: list[str]) -> dict:
    return {"groups": [{"canonical": t, "aliases": [], "type": "concept",
                        "definition": f"{t}的定义", "links": [], "confidence": 0.9}
                       for t in terms], "rejected": []}


# ---------------- 提示词 ----------------


def test_build_system_prompt_none_matches_legacy():
    """防回归硬要求：没登记领域时必须与旧常量逐字节一致。

    两份文本会悄悄漂移（改了一处忘另一处），评测对比时又说不清是谁的影响。
    """
    assert R._build_system_prompt(None) == R.SYSTEM_PROMPT
    assert R._build_system_prompt("   ") == R.SYSTEM_PROMPT


def test_build_system_prompt_injects_domain_and_guardrails():
    prompt = R._build_system_prompt("导游/文旅库：讲景点、路线与民俗")
    assert "导游/文旅库：讲景点、路线与民俗" in prompt
    assert "被笔记专门讲" in prompt
    assert "顺带提了一嘴" in prompt
    assert "工具名、网站名、平台名" in prompt
    assert "出现次数少不代表不重要" in prompt
    assert prompt.index("【什么永远不建页】") < prompt.index("【怎么判断】")


def test_old_conflicting_scope_is_removed_when_domain_given():
    """W22 补修：旧的【要建页的】【不要建页的】必须整段消失，不是被往前插。

    旧段里写着「泛词：系统、工具…」，与新框架「工具名/平台名是干货」直接打架。
    实测后果：Windows/macOS/Office/Word/YouTube 被判 noise。
    """
    prompt = R._build_system_prompt("技术研发库")
    assert "【要建页的】" not in prompt
    assert "【不要建页的】" not in prompt
    # 旧的泛词清单不能再出现；但新框架里的「工具名」护栏要在
    assert "泛词：系统、工具" not in prompt
    assert "工具名、网站名、平台名" in prompt
    # 结构完整性：从开头到【怎么判断】之后必须还在
    assert prompt.startswith("你是知识库编辑")
    assert "【怎么归组】" in prompt and "【输出】" in prompt


def test_replace_old_scope_refuses_silent_half_swap():
    """定位失败必须报错，不静默留一半——留一半等于新旧规则同时生效。"""
    import pytest
    with pytest.raises(ValueError):
        R._replace_old_scope("没有这两个标记的文本", "x")
    with pytest.raises(ValueError):
        R._replace_old_scope("【怎么判断】在前面 【要建页的】在后面", "x")


def test_domain_section_does_not_repeat_not_hard_list():
    """「不是硬名单」只在 domains.COMMON_TAIL 说一次，领域段不重复。

    走真实拼装路径（effective_domain 会带公共尾注），不走裸字符串。
    """
    from kb_ingest.domains import effective_domain
    prompt = R._build_system_prompt(effective_domain(["tech"], None))
    assert prompt.count("不是硬名单") == 1


def test_noise_prompt_reuses_domain_section():
    prompt = R.build_noise_prompt("技术库：LLM/Agent 工程笔记")
    assert "技术库：LLM/Agent 工程笔记" in prompt
    assert "unsure" in prompt and "顺带提及" in prompt


# ---------------- 透传 ----------------


def test_refine_terms_passes_domain_to_model(monkeypatch):
    seen: list[str] = []

    def fake_chat(messages, cfg, **kw):
        seen.append(messages[0]["content"])
        return _groups_payload(["甲", "乙"])

    monkeypatch.setattr(kb_llm, "chat_completion", fake_chat)
    terms = {"甲": _c("甲"), "乙": _c("乙")}
    domain = "技术研发库：讲框架、工具与工程实践"
    R.refine_terms(terms, cfg={}, progress=False, domain=domain)
    assert seen and domain in seen[0]
    assert "【本库领域】" in seen[0]


def test_compensate_failed_passes_domain_to_model(monkeypatch):
    seen: list[str] = []

    def fake_chat(messages, cfg, **kw):
        seen.append(messages[0]["content"])
        return _groups_payload(["甲"])

    monkeypatch.setattr(kb_llm, "chat_completion", fake_chat)
    terms = {"甲": _c("甲")}
    domain = "学术/教育库：讲课程与学习平台"
    kept, stats, still = R.compensate_failed(
        terms, ["甲"], cfg={}, progress=False, still_log=None, domain=domain)
    assert still == [] and "甲" in kept
    assert seen and domain in seen[0]


# ---------------- domains 类目表 ----------------


def test_domains_catalog_rules_and_reverse_assertions():
    for cid in D.domain_ids():
        text = D.effective_domain([cid], None)
        if cid == "custom":
            assert text is None                     # custom 只有用户描述才有内容
            continue
        assert text and D.COMMON_TAIL in text
    # 反向断言 1：教育库必须明写学习平台与教学工具（旧设计把它们当背景噪音）
    academic = D.effective_domain(["academic"], None)
    assert "学习平台" in academic and "教学工具" in academic
    # 反向断言 2：任何类目都不许写反例清单（"是噪音/通常是背景"这类排斥句）
    for cid in D.domain_ids():
        text = D.effective_domain([cid], "补充") or ""
        assert "是噪音" not in text
        assert "通常是背景" not in text


def test_effective_domain_none_cases_and_note_and_unknown():
    assert D.effective_domain([], None) is None
    assert D.effective_domain(["custom"], None) is None
    text = D.effective_domain(["tech"], "偏 Agent 工程")
    assert "偏 Agent 工程" in text and D.NOTE_PREFIX in text
    with pytest.raises(ValueError) as exc:
        D.effective_domain(["tch"], None)
    assert "tch" in str(exc.value) and "tech" in str(exc.value)


def test_multi_domain_keeps_core_and_conflict_rule():
    text = D.effective_domain(["tech", "ops"], None)
    assert "框架" in text and "活动玩法" in text
    assert "一律保留" in text


# ---------------- build 的读取顺序三分支 ----------------


def test_resolve_domain_three_branches(tmp_path):
    wiki = tmp_path / "_wiki"
    quiet = lambda *_a, **_kw: None

    # 分支 3：都没有 → 无领域（None），不写文件
    assert B.resolve_domain(wiki, progress=quiet) is None
    assert not (wiki / "domain.json").exists()

    # 分支 1：命令行给了 → 用它并落盘
    text = B.resolve_domain(wiki, categories=["tech"], note="LLM 工程", progress=quiet)
    assert "LLM 工程" in text and "框架" in text
    saved = json.loads((wiki / "domain.json").read_text(encoding="utf-8"))
    assert saved["categories"] == ["tech"] and saved["note"] == "LLM 工程" and saved["set_at"]

    # 分支 2：没给 → 复用落盘的那份（同一份 (categories, note)，红线 3）
    reused = B.resolve_domain(wiki, progress=quiet)
    assert reused == text
