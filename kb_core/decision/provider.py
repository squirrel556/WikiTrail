# -*- coding: utf-8 -*-
# ============== 模块名称：provider（决策层接口）==============
# 模块名由来：provider = 提供者。本文件只回答一个问题：「一次结构化决策长什么样」。
#
# 设计约束（来自 SPEC 第 11 节）：
#   1. 这里不许出现任何厂商名、域名、模型名。厂商信息只存在于 adapter 的构造参数里。
#   2. 调用方只认 `DecisionProvider.decide(state, questions, edges)` 这一个方法。
#   3. 返回结构固定为 {"answers": {...}, "usage": {...}, "layers": [...]}——
#      三个 adapter 都必须产出这个形状，调用方才不用写 if 判断用的是谁。
#
# 为什么不直接把 HTTP 调用写在这里：
#   云端（LingDT 协议）和本地（Kev 自托管）走的是同一个 /v1/systemone 协议，
#   但纯 LLM 降级路径走的是 chat/completions。协议不同，接口必须相同，
#   否则「有没有决策模型」这件事会渗透到业务代码的每一行。

from __future__ import annotations

import json
from typing import Protocol, runtime_checkable

# ============== 题型常量 ==============
# 这四个字符串是决策请求与应答之间的「词表」，调用方与 adapter 都只能引用常量，
# 不许在代码里直接写 "choice" 这种字面量——写错了 validate_dt_answers 才发现就太晚。
#
# CHOICE：从 criteria 的 key 里选一个（如「下一轮检索方向」）
# MULTI_CHOICE：从 criteria 里选多个（如「这 24 篇候选里读哪几页」）——
#               TICKETS 原稿只写了三种题型，但选页天然是多选，少这一个就做不了核心功能，
#               所以这里是按实际协议补上的第四个常量，不是拍脑袋扩表。
# NOUL：输出 0~1 概率的判断题（noul 是接口里的题型名，如「证据够不够」）
# SCORE：在 criteria 给出的量表上打分
CHOICE = "choice"
MULTI_CHOICE = "multi-choice"
NOUL = "noul"
SCORE = "score"

# 支持的题型集合：adapter 用它做入参自检，避免调用方传了拼错的题型后静默失败
SUPPORTED_TYPES = frozenset({CHOICE, MULTI_CHOICE, NOUL, SCORE})

# 单次决策请求最多能带几个问题（W9 定数）。
# 出处：蚂蚁 DTMaaS 官方文档（lingdt-decision-api-guide）写 32；旧代码里另有
# 16 的说法（terms/confirm/TICKETS 曾多处引用），2026-11-26 直连 /v1/systemone
# 实测收口：17 题通过、32 题通过（返回 32 个答案）、33 题被拒
# （HTTP 400 invalid_request:questions_too_many）——16 被证伪，32 与官方文档一致，
# 定为唯一权威值。所有打包多问题的调用方（terms 全库精筛、cards 卡片选择）
# 必须引用本常量，不许再写本地数字。
MAX_QUESTIONS_PER_REQUEST = 32


class DecisionError(RuntimeError):
    """决策调用失败（网络、鉴权、业务错误码、答案不合规都算）。

    单独一个异常类型的原因：调用方需要区分「决策不可用」和「程序有 bug」。
    前者要降级（走 openai-compat 或混合检索兜底），后者要直接暴露出来。
    """


@runtime_checkable
class DecisionProvider(Protocol):
    """一个决策提供者需要满足的形状。

    为什么用 Protocol 而不是抽象基类：
      抽象基类要求 adapter 显式继承，本地自托管那份代码（Kev）是从别的仓库
      copy 过来的，不该被强制改继承关系；Protocol 是结构化类型——只要方法签名对得上
      就是合格实现，duck typing 在类型检查层面也说得通。

    name 的取值约定（验收要用）：
      "systemone"     —— 走 /v1/systemone 协议（云端 LingDT 或本地 Kev 都算，协议相同）
      "openai-compat" —— 走 chat/completions + JSON mode 的降级路径
    """

    name: str

    def decide(self, state: dict, questions: dict, edges: dict | None = None) -> dict:
        """提交一组带依赖关系的决策问题，返回答案。

        参数 state：场景事实（键值对，如 situation=用户问题、round=轮次、evidence=证据摘要）。
                    决策模型以它为判断依据，所以这里放什么直接决定决策质量。
        参数 questions：{问题id: {"type": 题型, "instructions": 题面, "criteria": 选项}}。
                        criteria 的形状随题型变：choice/multi-choice 用 {候选id: 中文说明}，
                        noul 用 {"true": 判定为是的标准, "false": 判定为否的标准}，
                        score 用 [等级0, 等级1, ...]。
        参数 edges：DAG 依赖 {下游问题id: {"depends": [上游id, ...]}}。
                    上游答案会被注入下游题面（如「先判断够不够，再决定要不要继续找」）。
                    传 None 等同空依赖（所有问题一层并行）。
        返回：{"answers": {...}, "usage": {"input_tokens": n, "output_tokens": n}, "layers": [...]}。
              answers 的结构见 kb_wiki.validate_dt_answers 的校验口径——那里是唯一的验收标准。
        异常：失败抛 DecisionError，不抛裸异常，方便调用方统一降级。
        """
        ...


def describe_request(state: dict, questions: dict, edges: dict | None = None) -> str:
    """把一次决策请求渲染成可读文本（降级 adapter 拼提示词、日志排查都用它）。

    放在 provider 层的原因：两个 adapter 都要把同样的请求变成「人能看懂的一段话」，
    各写一份必然漂移。这里保证「云端调的什么」和「降级时问模型的什么」是同一份内容，
    否则降级前后行为差异会大到无法归因。
    """
    lines = ["【场景事实】", json.dumps(state, ensure_ascii=False, indent=2), "", "【需要你判断的问题】"]
    for qid, q in questions.items():
        lines.append(f"- 问题 id：{qid}")
        lines.append(f"  题型：{q.get('type')}")
        lines.append(f"  题面：{q.get('instructions', '')}")
        crit = q.get("criteria")
        if isinstance(crit, dict):
            for k, v in crit.items():
                lines.append(f"    候选 {k}：{v}")
        elif isinstance(crit, list):
            lines.append("  量表：" + "、".join(str(x) for x in crit))
        deps = ((edges or {}).get(qid) or {}).get("depends")
        if deps:
            lines.append(f"  依赖：请先看 {'、'.join(deps)} 的结论再回答本题")
        lines.append("")
    return "\n".join(lines)


def check_request(state: dict, questions: dict) -> None:
    """入参自检：题型拼错、criteria 为空这类问题在这里就报，不要等到模型返回才失败。"""
    if not isinstance(questions, dict) or not questions:
        raise DecisionError("决策请求里没有问题（questions 为空）")
    if len(questions) > MAX_QUESTIONS_PER_REQUEST:
        raise DecisionError(
            f"一次决策请求最多 {MAX_QUESTIONS_PER_REQUEST} 个问题，"
            f"本次 {len(questions)} 个（服务端会拒：questions_too_many），必须先分批")
    for qid, q in questions.items():
        if not isinstance(q, dict):
            raise DecisionError(f"问题 {qid} 不是字典")
        qtype = q.get("type")
        if qtype not in SUPPORTED_TYPES:
            raise DecisionError(f"问题 {qid} 的题型 {qtype!r} 不受支持，"
                                f"只接受 {sorted(SUPPORTED_TYPES)}")
        if not q.get("instructions"):
            raise DecisionError(f"问题 {qid} 缺少 instructions（题面）")
        crit = q.get("criteria")
        if qtype in (CHOICE, MULTI_CHOICE) and not isinstance(crit, dict):
            raise DecisionError(f"问题 {qid} 是 {qtype}，criteria 必须是非空字典（候选 id -> 说明）")
        if qtype == NOUL and not isinstance(crit, dict):
            raise DecisionError(f"问题 {qid} 是 noul，criteria 必须给出 true/false 两侧标准")


def validate_answers(questions: dict, answers: dict) -> tuple[dict, list[str]]:
    """校验答案的完整性与合法性，剔除无效项。

    这是「决策层契约」的一部分，所以放在 provider 层而不是某个调用方里：
    云端 adapter、降级 adapter、以及将来任何新 adapter 都必须过这一关，
    否则「模型返回了一个不存在的候选 id」这种事会漏进执行环节，变成静默的错误检索。

    校验规则：
      1. 每个问题都要有答案，且 type 与请求一致；
      2. choice：值必须在 criteria 的 key 里；
      3. multi-choice：逐项过滤，无效项剔除并记录；
      4. noul：概率必须落在 [0,1]；score：分数落在 [0, 等级数-1]。
    返回：(valid, problems)——valid 是清洗后的答案，problems 是问题清单（可直接进轨迹给用户看）。
    """
    valid: dict = {}
    problems: list[str] = []
    for qid, q in questions.items():
        ans = answers.get(qid)
        if not isinstance(ans, dict):
            problems.append(f"问题 {qid} 缺少答案")
            continue
        if ans.get("type") != q.get("type"):
            problems.append(f"问题 {qid} 答案类型 {ans.get('type')} 与请求 {q.get('type')} 不一致")
            continue
        qtype = q.get("type")
        if qtype == CHOICE:
            choice = ans.get("choice")
            if isinstance(choice, str) and choice in (q.get("criteria") or {}):
                valid[qid] = ans
            else:
                problems.append(f"问题 {qid} 的 choice 值 {choice!r} 不在候选集内（无效候选 ID，已丢弃）")
        elif qtype == MULTI_CHOICE:
            allowed = set((q.get("criteria") or {}).keys())
            choices = [c for c in (ans.get("choices") or []) if c in allowed]
            dropped = [c for c in (ans.get("choices") or []) if c not in allowed]
            if dropped:
                problems.append(f"问题 {qid} 含无效候选 ID {dropped}（已丢弃）")
            valid[qid] = {**ans, "choices": choices}
        elif qtype == NOUL:
            prob = ans.get("noul")
            if isinstance(prob, (int, float)) and not isinstance(prob, bool) and 0 <= prob <= 1:
                valid[qid] = ans
            else:
                problems.append(f"问题 {qid} 的 noul 概率 {prob!r} 越界")
        elif qtype == SCORE:
            score = ans.get("score")
            levels = len(q.get("criteria") or [])
            if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score <= max(levels - 1, 0):
                valid[qid] = ans
            else:
                problems.append(f"问题 {qid} 的 score 分数 {score!r} 越界")
        else:
            problems.append(f"问题 {qid} 类型 {qtype!r} 不受支持")
    return valid, problems
