# -*- coding: utf-8 -*-
# ============== 模块名称：confirm（匹配不了时，交决策模型确认）==============
# 模块名由来：confirm = 确认。三路召回拿不准时，让决策模型在候选里挑一次。
#
# 它解决的具体问题（2026-11-21 实测暴露）：
#   换说法的整句话（「把文字变成数字，好算相似度」）去撞几个字的页面名，
#   余弦相似度只有 0.4 左右，被门槛拦掉 → 返回空。再降门槛只会放进一堆错页。
#   用户定的规则：实在匹配不了，就使用决策模型。这一层就是那个"决策模型"。
#
# 触发条件（关键，决定成本与正确性）：
#   1. 索引路有精确命中（score=1.0，字面就是对）→ 不调模型，直接用。省钱且最可靠。
#   2. 其余情况（只有弱命中 / 只有向量分 / 完全空）→ 调决策模型确认。
#      这几种正是"词法和向量都拿不准"的场景，值得花一次模型调用。
#
# 严守的红线（来自 SPEC 第 6 节与 E6）：
#   - 只把枢纽页的名字 + 别名 + 定义给模型，用于**导航判断**，不进证据池；
#   - 决策输出走 DecisionProvider 接口 + validate_answers 校验，不写死厂商/模型名；
#   - 决策不可用 / 输出不合规 → 退回三路召回的词法结果，并在结果里标注 degraded，
#     绝不静默当成"模型说没有"（那会把故障伪装成"知识库里没有"）。
#
# 返回结构 ConfirmResult 的设计意图：
#   调用方要能一眼看出"这次有没有用到决策、是正常还是降级"，所以 provider / degraded /
#   reason / usage 都是显式字段，直接可写进日志与前端响应。
#
# 2026-11-21 实测：默认关闭（enabled=False）。
#   27B 真模型在 dev 18 题上是负收益——无决策 16/18(89%)，加决策 13/18(72%)。
#   根因：has_match 判否失效，把 3 道有答案的换说法题判成"没找到"，
#   又把 2 道库外题判成"有匹配"。召回本身没问题（正确答案都在候选池前 15 名）。
#   按用户决定暂时关掉，但保留代码与开关；将来调好提示词/换模型后显式 enabled=True 即可重开。
#   关着时 confirm() 原样返回候选、used=False、零 token，主流程行为与没有这一层时完全一致。

from __future__ import annotations

from dataclasses import dataclass, field

from kb_retrieval.retriever import PageRef


# 精确命中的分数阈值：索引路满分命中就是这个值。
EXACT_SCORE = 1.0

# 交给决策模型的最多候选数。E6 要求"最多选 10 个"，这里给的候选池稍大，
# 让模型有得挑；它选出来的再截到 max_select。
# 2026-11-25 查官方文档更正：choice 选项上限是 **1~255 个**（不是 2~20，此前注释写错了）；
# 2026-11-26 W9 实测收口：单次请求最多 **32 个问题**（17/32 过、33 拒 questions_too_many，
# 旧注释的 16 系误记，唯一定义在 kb_core.decision.provider.MAX_QUESTIONS_PER_REQUEST）、
# state 序列化后 ≤65536 token；choice 与 multi-choice 都会回
# probabilities（每个选项一个概率）和 confidence。所以 20 不是接口上限，是**判断质量**的选择：
# 实测候选一多模型就开始按字面相似度抽签，20 个左右最稳（正确答案 B02/B04 都在前 2 名）。
DEFAULT_CANDIDATES = 20
DEFAULT_MAX_SELECT = 10


@dataclass
class ConfirmResult:
    """一次决策确认的结果。

    pages      —— 决策后保留的候选（已按模型选中项过滤，仍是 PageRef）
    used       —— 是否真的调用了决策模型（精确命中直接返回时为 False）
    degraded   —— 是否降级（模型不可用 / 输出不合规，退回词法结果）
    provider   —— 实际用的 provider 名（systemone / openai-compat），降级时为空串
    reason     —— 降级原因或跳过原因，供日志/前端显示
    usage      —— token 用量 {"input_tokens": n, "output_tokens": n}
    """
    pages: list[PageRef] = field(default_factory=list)
    used: bool = False
    degraded: bool = False
    provider: str = ""
    reason: str = ""
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


def has_exact_match(refs: list[PageRef]) -> bool:
    """索引路是否已有精确命中。有就不该浪费一次模型调用。"""
    return any(r.via.startswith("index") and r.score >= EXACT_SCORE for r in refs)


def _criteria(refs: list[PageRef], definitions: dict[str, str],
              aliases: dict[str, str] | None = None) -> dict[str, str]:
    """把候选渲染成决策模型的选项描述。

    每个选项：页面名 + 定义 + 别名（都来自枢纽页，纯导航用，不进证据池）。
    2026-11-21 补别名：实测 B02「把文字变成数字好算相似度」时，Embedding 的定义里
    明明有"可计算相似度"，但模型只看标题认不出；老链路注释也指出选项要带足线索，
    缺信息时模型会集体跳过。别名（向量化/嵌入/vector）正是"说法→页"的桥。
    仍然不放正文片段——枢纽页摘要不是证据，不能让它影响"选哪个页"之外的判断。
    """
    aliases = aliases or {}
    out: dict[str, str] = {}
    for i, r in enumerate(refs):
        key = f"p{i}"
        desc = f"《{r.canonical}》"
        definition = (definitions.get(r.canonical) or "").strip()
        if definition:
            desc += f"：{definition[:80]}"
        alias_str = (aliases.get(r.canonical) or "").strip()
        if alias_str:
            desc += f"；也叫：{alias_str[:60]}"
        out[key] = desc
    # 曾试过加"都不匹配"选项（none），实测净收益为零：test 库外题 D08 修好，
    # 但 dev 的 B03（正确答案排第 15）因模型整体变保守而漏选。已回退。
    return out


def confirm(
    query: str,
    refs: list[PageRef],
    *,
    provider=None,
    definitions: dict[str, str] | None = None,
    aliases: dict[str, str] | None = None,
    max_candidates: int = DEFAULT_CANDIDATES,
    max_select: int = DEFAULT_MAX_SELECT,
    enabled: bool = False,
    missed_terms: list[str] | None = None,
) -> ConfirmResult:
    """匹配不了时，用决策模型在候选里确认该读哪一页。

    参数 query：用户原始问题（放进 state 的 situation）。
    参数 refs：三路召回合并后的候选（可能含低分、可能为空）。
    参数 provider：DecisionProvider；不传则自己按配置构造（构造失败算降级）。
    参数 definitions：{页面名: 定义}，只用于渲染候选描述，导航用不进证据。
    参数 aliases：{页面名: 别名列表文本}，同样只用于候选描述，帮模型把"说法"对上页。
    参数 max_candidates / max_select：候选池上限 / 最多选几页。
    参数 enabled：决策层总开关，默认 False（2026-11-21 实测负收益后关闭）。
                 关着时原样返回候选、不调模型、零成本；要重开需显式传 True。
    参数 missed_terms：问题里抽出来、但本地两路都没对上页面的词项
                  （kb_retrieval.terms.TermCandidates.missed）。只作为 state 里的线索
                  交给模型——很多换说法题的正确页排在候选第 10 名以后，靠这几个词
                  提示"用户确实在问它"，比让它从 20 个《页名》里硬猜更省 token。

    返回 ConfirmResult。任何失败路径都返回 degraded=True + 原 refs，不抛异常——
    决策不可用时系统必须照常工作，只是如实标注"这是降级结果"。
    """
    from kb_core.decision.fallback import switch_note as _switch_note
    from kb_core.decision.provider import MULTI_CHOICE, NOUL, validate_answers

    # 总开关关闭：这一层等于不存在。原样返回候选，不产生任何决策调用与费用。
    if not enabled:
        return ConfirmResult(pages=refs, used=False, reason="决策层已关闭（默认），保留三路召回结果")

    # 精确命中：整条跳过，零成本、零风险
    if has_exact_match(refs):
        return ConfirmResult(pages=refs, used=False, reason="索引精确命中，跳过决策")

    # 候选池为空：没有可判断的对象，也不调模型（否则是拿空集去问，白花钱）
    if not refs:
        return ConfirmResult(pages=[], used=False, reason="三路召回无候选，无需决策")

    candidates = refs[:max_candidates]
    criteria = _criteria(candidates, definitions or {}, aliases)

    # 2026-11-21 按官方协议重做：
    #   1. 去掉 has_match 当硬闸门（自创用法，实测把 3 道有答案的题判成"没找到"）。
    #      保留 noul 题但只作打分信号，不再一票否决。
    #   2. 去掉跨题 DAG 依赖——官方 NoulXP 的 questions 是每题独立评估同一 state。
    #   3. 候选描述补别名，帮模型把"说法"对上页。
    questions = {
        "relevant": {
            "type": NOUL,
            "instructions": "用户这句话问的东西，是否就是下面某个页面？"
                            "只看「是不是同一个东西」：他可能不写页面原名，而是用别名、"
                            "说用途、或按定义描述（例如「把文字变成数字」指的就是向量化）。"
                            "只是同属一个话题、字面沾边，都不算。",
            "criteria": {
                "true": "候选中确有用户要找的概念（含换说法/别名/定义描述）",
                "false": "候选都只是字面沾边，用户问的东西确实不在其中",
            },
        },
        "pick": {
            "type": MULTI_CHOICE,
            "instructions": "从候选里选出用户这句话真正指向的页面（可多选）。"
                            "用户通常不写页面原名：他可能只描述用途（「把文字变成数字」→向量化）、"
                            "只说起别名（「一本正经编造事实」→幻觉）、或只说组成部分。"
                            "每页后面的类型、连接数、定义、别名都是判断依据；"
                            "只选真正指同一个东西的，仅仅沾边不要选；确实都不对就选空集。",
            "criteria": criteria,
        },
    }
    edges = None  # 官方标准：每题独立评估同一 state，不用跨题依赖
    state = {"situation": query, "candidate_count": len(candidates)}
    # 拆词后没对上任何页的名词：给模型一个"用户原话里确实有这些词"的锚点。
    # 不传时**不写这个字段**，旧调用的 state 逐字节不变（A/B 对照才可信）。
    if missed_terms:
        state["missed_terms"] = list(missed_terms)[:8]

    # 构造 provider 也可能失败（没配任何 key）——这同样是一次降级，不往外抛
    if provider is None:
        from kb_core.config import try_build_provider
        provider, err = try_build_provider()
        if provider is None:
            return ConfirmResult(pages=refs, degraded=True, reason=f"决策模型不可用，已降级：{err}")

    try:
        resp = provider.decide(state, questions, edges)
    except Exception as exc:  # DecisionError 及网络异常统一降级
        return ConfirmResult(pages=refs, degraded=True,
                             reason=f"决策调用失败，已降级：{type(exc).__name__}: {exc}")

    usage = resp.get("usage") or {}
    valid, problems = validate_answers(questions, resp.get("answers") or {})

    # 2026-11-21 二次修正（官方方式重跑后发现）：
    #   模型选空集 = "没找到"的正常结论，必须采信（上次把空集判成降级退回词法，
    #   导致 4 道库外题全错）。只有 pick 这道题的答案本身缺失/无效才算数据异常要降级。
    pick_ans = valid.get("pick") or {}
    if "pick" not in valid:
        return ConfirmResult(pages=refs, used=True, degraded=True,
                             provider=getattr(provider, "name", ""),
                             reason="决策答案缺少 pick，已降级退回词法结果；"
                                    + "；".join(problems[:2]), usage=usage)
    pick = pick_ans.get("choices") or []

    rel = valid.get("relevant") or {}
    prob = rel.get("noul")

    if not pick:
        # 模型明确选空集：无论 relevant 概率多少，都判"未找到"（这是它的正常结论）
        note = _switch_note(provider)
        return ConfirmResult(pages=[], used=True,
                             provider=getattr(provider, "name", ""),
                             reason="决策未选中任何页面，判定未找到（relevant="
                                    + (f"{float(prob):.2f}" if prob is not None else "无") + "）"
                                    + (f"（{note}）" if note else ""),
                             usage=usage)

    chosen = []
    for key in pick[:max_select]:
        try:
            idx = int(key[1:])
        except (ValueError, IndexError):
            continue
        if 0 <= idx < len(candidates):
            chosen.append(candidates[idx])

    note = _switch_note(provider)
    reason = ("部分选项不合规已剔除：" + "；".join(problems[:2])) if problems else ""
    if note:
        reason = (reason + "；" if reason else "") + note
    return ConfirmResult(pages=chosen, used=True,
                         provider=getattr(provider, "name", ""),
                         reason=reason,
                         usage=usage)
