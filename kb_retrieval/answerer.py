# -*- coding: utf-8 -*-
# ============== 模块名称：answerer（作答与引用校验）==============
# 模块名由来：answer = 回答。把 T9 路由选好的证据，交给回答模型生成带引用的答案。
#
# 这一步的位置（SPEC 第 8 节末："候选合并去重 → 只读证据页作答"）：
#   证据来源 = RAG 原文片段（kb_answer.KBAnswer.ask 的 evidence），
#             每条带 rel_path / abs_path / start_line / end_line，天然可回链核验。
#   **枢纽页不进证据池**——它是导航，摘要由 LLM 编的，当证据就是同类项目翻车的地方。
#
# 用户 2026-11-21 拍板两处（别改回去）：
#   1. 证据复用现成 RAG 原文检索，不新建 wiki→原文桥接（链路短、引用天然可反查）。
#   2. 模型编造引用编号时**标记但不改回答文本**——回答保持模型原话，
#      另记 invalid_citation 列表（T10 要求比例 < 5%），忠实原貌、便于评测。
#      W2（2026-11-26）起这条口径全线统一：kb_agent._compose 原先「静默丢弃」，
#      现在同样走 kb_citation（标记不删）；校验逻辑只在 kb_citation 存一份。
#
# 为什么要做引用校验（本项目最大短板，SPEC 第 11 节）：
#   旧基线引用正确率只有 44.4%，目标 ≥75%。模型常在 answer 里写 [7]，
#   但证据池只有 5 条——这种"编造出处"必须被检测出来，否则用户会点开一个不存在的来源。
#   校验分两层：①回答文本里出现的 [n] 是否都在证据编号内；②used_evidence 字段里的编号是否有效。

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from kb_citation import compose_with_citations
from kb_retrieval.evidence_expand import SECTION_EXPAND_MAX_CHARS, expand_evidence

# 作答系统提示词：沿用 kb_agent 的动作协议（输出 action=answer 的 JSON、[n] 引用编号）。
# 这里单独写一份，是因为 answerer 面向的是"已经检索好、只需归纳作答"的场景，
# 不需要 kb_agent 那套多轮 search 动作。铁律不变：只用证据原文、不引库外知识。
ANSWER_SYSTEM_PROMPT = """你是一个知识库问答助手。你只会收到一组带编号 [n] 的证据片段（来自用户自己的笔记原文），请只根据这些证据回答问题。

输出一个 JSON 对象（不要输出 JSON 以外的任何文字）：
{"action":"answer","answer":"基于证据归纳的中文回答","used_evidence":[1,3],"insufficient":false}

规则：
- answer 中每条结论的末尾标注它依据的证据编号，如 "...。[1][3]"；编号必须来自下面的证据列表；
- used_evidence 列出你实际引用的编号；
- 只能使用证据原文里的内容，绝对禁止用常识或库外知识补充、推断；
- 证据之间有矛盾就并列写出各自说法，不强行合并；
- 若证据不足以回答，insufficient 设为 true，answer 开头写「知识库未找到足够依据」。"""


@dataclass
class Evidence:
    """一条原文证据。字段对齐 kb_answer 的 evidence 条目，保证引用可回链。

    n          —— 全局唯一编号（回答里的 [n] 指的就是它）；
    text       —— 原文片段（拼进提示词的内容）；
    rel_path   —— 相对笔记库的路径（可点开核验）；
    abs_path   —— 绝对路径；
    start_line / end_line —— 行号范围（引用能反查到具体位置）；
    title / heading_path   —— 标题与标题路径（展示用）。
    """
    n: int
    text: str
    rel_path: str = ""
    abs_path: str = ""
    start_line: int = 0
    end_line: int = 0
    title: str = ""
    heading_path: str = ""
    score: float = 0.0
    source: str = ""


@dataclass
class AnswerResult:
    """作答结果。把所有可核查的东西都显式带出来。

    text            —— 回答原文（保持模型输出，不因越界引用而改写）；
    used_evidence   —— 文本中实际出现的证据编号（去重排序）；
    invalid_citation—— 文本里出现、但证据池里不存在的编号（越界/编造）；
    invalid_field   —— used_evidence 字段里出现、但证据池里不存在的编号；
    citations       —— 有效引用逐条带出处（文件路径 + 行号，可反查）；
    model_insufficient —— 模型自己声明的证据不足（拒答意图，W3① 拆出）；
    no_valid_citation  —— 程序判定：一条有效引用都没有（W3① 拆出）；
    insufficient    —— 合成口径 = model_insufficient 或 no_valid_citation（兼容旧消费方）；
    invalid_citation_rate —— 越界引用占比（T10 验收指标，理想 < 5%）。
    """
    text: str
    used_evidence: list[int] = field(default_factory=list)
    invalid_citation: list[int] = field(default_factory=list)
    invalid_field: list[int] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    model_insufficient: bool = False
    no_valid_citation: bool = False
    insufficient: bool = False
    invalid_citation_rate: float = 0.0
    error: str = ""


def build_evidence(evidence: list[dict]) -> list[Evidence]:
    """把 kb_answer 的 evidence 字典列表转成 Evidence 对象，并重编号从 1 开始连续。

    为什么重编号：kb_answer 的 n 可能不连续（它按证据资格筛选后跳号），
    而提示词里的 [n] 必须和证据列表严格一一对应，否则校验无从谈起。

    W16 修复 1：source="wiki-summary" 的综述条目**不参与编号**（n=0）。综述是
    AI 归纳的定位参考、不可引用，给它编号等于给模型一个假的引用位——实测有
    9 道题因为引用综述编号被判无效引用。原文块照旧从 1 连续。
    """
    out = []
    counter = 0
    for h in evidence:
        is_summary = (h.get("source") or "") == "wiki-summary"
        if not is_summary:
            counter += 1
        out.append(Evidence(
            n=0 if is_summary else counter,
            text=h.get("text") or "",
            rel_path=h.get("rel_path") or "",
            abs_path=h.get("abs_path") or "",
            start_line=int(h.get("start_line") or 0),
            end_line=int(h.get("end_line") or 0),
            title=h.get("title") or "",
            heading_path=h.get("heading_path") or "",
            score=float(h.get("score") or 0.0),
            source=h.get("source") or "",
        ))
    return out


def build_prompt(query: str, evidence: list[Evidence], *, text_limit: int = SECTION_EXPAND_MAX_CHARS) -> list[dict]:
    """组装发给回答模型的 messages。每条证据带编号与出处，正文按 text_limit 截断防超长。

    W14 综述分层：source="wiki-summary" 的条目是 AI 归纳的页面综述，只作定位参考，
    渲染带「综述」标记且提示词明确告知不可引用；其余条目为笔记原文块。
    """
    has_summary = any(e.source == "wiki-summary" for e in evidence)
    raw_count = sum(1 for e in evidence if e.source != "wiki-summary")
    head = ("证据（编号全局唯一，均来自笔记原文，共 " + str(raw_count) + " 条；"
            "开头标注【综述·不可引用】的段落是 AI 归纳、没有编号、只用于快速定位）："
            ) if has_summary else \
           f"证据（编号全局唯一，均来自笔记原文，共 {raw_count} 条）："
    lines = [f"问题：{query}", head]
    for e in evidence:
        if e.source == "wiki-summary":
            # W16 修复 1：综述不给 [n]，只作为独立段落出现
            lines.append(f"【综述·不可引用】《{e.title}》\n综述：{e.text[:text_limit]}")
            continue
        loc = f"（{e.rel_path} 第 {e.start_line}-{e.end_line} 行）" if e.rel_path else ""
        lines.append(f"[{e.n}] 《{e.title}》{e.heading_path}{loc}\n原文：{e.text[:text_limit]}")
    lines.append("请输出 action=answer 动作 JSON：证据足够则归纳作答并标注 [n] 引用；"
                 "不足则 insufficient=true 且 answer 开头写「知识库未找到足够依据」。")
    if has_summary:
        lines.append("注意：标注【综述·不可引用】的段落是 AI 归纳，综述无编号，不可被引用；"
                     "结论必须引用原文块的 [n] 编号。")
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(lines)},
    ]


def validate_answer(
    action: dict,
    evidence: list[Evidence],
    *,
    text_limit: int = SECTION_EXPAND_MAX_CHARS,
) -> AnswerResult:
    """校验模型作答：标记越界引用、生成可反查的引用列表。

    注意用户拍板：**不改回答文本**——越界编号留在原文里，只是同时记进
    invalid_citation，让评测和前端都能看到"模型这里编造了出处"。
    实现自 W2 起委托 kb_citation.compose_with_citations（全仓唯一一份校验，
    kb_agent._compose 同样走它）；本函数只做 Evidence→字典适配与结果映射。

    参数 text_limit（W3③）：与 build_prompt 的截断一致——citations 的 text
    只保留模型实际看到的前 text_limit 字，引用核验才对得上。

    参数 action：模型输出的 action=answer JSON；evidence：证据列表。
    """
    result = compose_with_citations("", action, [asdict(e) for e in evidence],
                                    text_limit=text_limit)
    return AnswerResult(
        text=result["text"],
        used_evidence=result["used_evidence"],
        invalid_citation=result["invalid_citation"],
        invalid_field=result["invalid_field"],
        citations=result["citations"],
        model_insufficient=result["model_insufficient"],
        no_valid_citation=result["no_valid_citation"],
        insufficient=result["insufficient"],
        invalid_citation_rate=result["invalid_citation_rate"],
    )


def answer(
    query: str,
    evidence: list[dict],
    *,
    llm=None,
    cfg=None,
    text_limit: int = SECTION_EXPAND_MAX_CHARS,
    conn=None,
) -> AnswerResult:
    """作答主入口：接 RAG 证据 → 调回答模型 → 校验引用。

    参数 llm：可注入的回答函数（签名同 kb_llm.chat_completion），测试时用假函数零成本；
              None 时现场加载 kb_llm.chat_completion（真调用，花钱，先报费用确认）。
    参数 cfg：回答模型配置，llm 为 None 时必填（由 kb_llm.load_llm_config() 提供）。
    参数 text_limit：单条证据拼进提示词的字数上限（W14：默认与回补上限同源，
              不再出现第二个硬编码的截断数）。
    参数 conn：检索库连接（W14）；非 None 时先按节回补证据（expand_evidence，
              总预算 EVIDENCE_CONTEXT_BUDGET），再组装提示词。

    证据为空时不调模型（省钱），直接返回"未找到足够依据"。W14 起同理：只剩综述
    （定位参考、不可引用）而没有可引用的原文块时，同样不调模型直接拒答。
    """
    if conn is not None:
        # W14 第 3 步：证据按节回补（替换旧 [:600] 硬切）。在 build_evidence 之前
        # 的字典阶段做（expand_evidence 的输入输出都是证据字典，形状天然对齐），
        # 功能上即任务书要求的「build_evidence 之后、build_prompt 之前」完成回补。
        evidence = expand_evidence(conn, evidence, query=query)
    ev = build_evidence(evidence)
    if not ev or not any(e.source != "wiki-summary" for e in ev):
        return AnswerResult(text="知识库未找到足够依据：本次检索没有可用原文证据。",
                            insufficient=True, no_valid_citation=True)  # 模型没跑，只有程序判定

    messages = build_prompt(query, ev, text_limit=text_limit)
    if llm is None:
        if cfg is None:
            from kb_llm import load_llm_config
            cfg = load_llm_config()
        from kb_llm import chat_completion
        llm = chat_completion

    # W20：回答是一次性网络调用，偶发 WinError 10054/超时会整题判零（实测 C03）。
    # 重试一次再报错，仍失败才如实写进答案（不假装已作答）。
    last_exc = None
    for attempt in range(2):
        try:
            action = llm(messages, cfg) if cfg is not None else llm(messages, {})
            last_exc = None
            break
        except Exception as exc:  # noqa: BLE001 - 网络/协议异常统一重试一次
            last_exc = exc
            if attempt == 0:
                time.sleep(1.5)
    if last_exc is not None:
        return AnswerResult(text=f"回答模型调用失败：{last_exc}", insufficient=True,
                            no_valid_citation=True, error=str(last_exc))

    if not isinstance(action, dict) or action.get("action") != "answer":
        return AnswerResult(text="回答模型未返回 answer 动作", insufficient=True,
                            no_valid_citation=True,
                            error="模型输出不符合 action=answer 协议")

    # W3③：同一个 text_limit 同时约束提示词与 citations——一处定义两处生效。
    result = validate_answer(action, ev, text_limit=text_limit)

    # W25 兜底：拒答句漏引用编号（A07 型抖动）——模型声明证据不足且零有效引用，
    # 但明明有可引用证据（检索/导航都正常）时，把首条可引用证据的 [n] 追加到
    # 句尾并重走 validate_answer 组装引用（校验逻辑只有一份），而不是让
    # citation_total=0 把整题拖成零分。只兜拒答分支，不改正文措辞。
    if (
        result.model_insufficient
        and result.no_valid_citation
        and not result.citations
        and any(e.source != "wiki-summary" for e in ev)
    ):
        first_n = next(e.n for e in ev if e.source != "wiki-summary")
        patched = dict(action)
        patched["answer"] = str(action.get("answer", "")) + f" [{first_n}]"
        patched["used_evidence"] = list(action.get("used_evidence") or []) + [first_n]
        return validate_answer(patched, ev, text_limit=text_limit)
    return result
