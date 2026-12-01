# -*- coding: utf-8 -*-
# ============== 模块名称：domains（知识库领域：喂给精筛模型的先验）==============
# 为什么需要它：
#   同一个词在不同库里的分量完全不同——「杭州」在导游库是核心实体，在技术库是
#   顺带提到的出差地点。精筛只读上下文，看不到"这个库是干什么的"，于是把地名、
#   排版词、笔记元词一起建成了枢纽页（W21 之后库里就有 宋体/导言/调剂/ppt/杭州）。
#
# 三条设计约束（W22 任务书定的，改之前先读）：
#   1. **类目只写正面清单**：本领域读者会专门查的东西有哪些。绝不写"什么算噪音"——
#      反例清单永远列不全，而且必然误伤（教育库最常介绍学习平台和工具，
#      写成「工具名通常是背景」就会把干货判死）。
#   2. **不写跨领域的排斥句**（「技术词是背景」这类），那是技术中心主义，
#      会让医疗/法律/文旅的规则都退化成技术库视角。
#   3. **判断权在模型**。这里只提供一个"大概率在讲什么"的先验，不做词表、
#      不做度数阈值、不自动删页。
#
# 领域文本是**一段给模型看的话**，由 effective_domain 拼出来：
#   各选中类目的 rule 行 + 公共尾注 + （多选时）冲突句 + （有补充时）用户补充行。

from __future__ import annotations

# 每个类目：id -> {label, core}
# core 只写名词性清单（读者会专门查的核心实体），不写反例、不写排斥句。
# 新增类目前先回答：与已有类目比，它多包含哪一类**独立的核心实体**？
# 举不出独立实体就是重复类目，合并掉（目前 11 个是够用的起点，custom 永远兜底）。
DOMAINS: dict[str, dict[str, str]] = {
    "tech": {
        "label": "技术研发",
        "core": "技术概念、框架、语言、产品、系统、工具、协议、算法、架构模式、开源项目",
    },
    "product": {
        "label": "产品手册/售后支持",
        "core": "型号、参数、功能、接口、故障码、配件、售后流程、使用场景",
    },
    "ecommerce": {
        "label": "电商零售",
        "core": "品类、商品属性、店铺、平台规则、物流、售后场景、营销活动、客服话术",
    },
    "ops": {
        "label": "运营/营销",
        "core": "活动玩法、渠道、平台规则、指标、话术、人群标签、投放策略、内容选题",
    },
    "corporate": {
        "label": "企业制度/员工培训",
        "core": "制度条款、岗位职责、流程节点、审批节点、考核项、培训课程、公司内部工具",
    },
    "travel": {
        "label": "导游/文旅",
        "core": "地名、景点、路线、交通、门票、民俗、特产、美食、住宿、历史典故",
    },
    "medical": {
        "label": "医疗健康",
        "core": "疾病、症状、药物、检查指标、科室、术式、医保政策、医疗器械",
    },
    "legal": {
        "label": "法律合规",
        "core": "法条、案由、主体、程序术语、证据类型、合同条款、司法机构",
    },
    "finance": {
        "label": "金融财经",
        "core": "金融产品、指标、机构、政策、监管术语、投资策略、财税工具",
    },
    "academic": {
        "label": "学术/教育",
        # 明确含「学习平台、教学工具、教育网站」：教育库最常介绍的就是它们，
        # 少了这三项，模型会按「工具名是背景」把 Coursera / 学习通 判成噪音。
        "core": "理论、定理、方法、学者、论文、期刊、课程、学习平台、教学工具、教育网站",
    },
    "custom": {
        "label": "其他/自定义",
        # 无预置清单：这个类目的全部信息来自用户自己的描述。
        "core": "",
    },
}

# 公共尾注：所有类目共用，各条 rule 里不要重复写。
COMMON_TAIL = ("清单是参考不是硬名单——判断以笔记里的实际用法为准。"
               "出现次数少不代表不重要，关键数据、专有名词可能只出现一次；拿不准就保留。")

# 多选时的冲突句：两条规则打架时按「宁多勿杀」处理（与红线 1 同源）。
MULTI_RULE = "以上均为本库相关领域，命中任一领域的核心实体即可建页；某词在一个领域是核心、在另一个领域是背景时，一律保留。"

# 用户补充描述的引导语
NOTE_PREFIX = "用户补充："


def domain_ids() -> list[str]:
    """全部合法类目 id（保持声明顺序，给报错与交互表用）。"""
    return list(DOMAINS)


def label_of(category: str) -> str:
    """类目 id → 中文标签；未知 id 原样返回（展示用，不做校验）。"""
    return DOMAINS.get(category, {}).get("label", category)


def list_domains() -> list[tuple[str, str]]:
    """[(id, label)]，给 build 的交互式选择表用。"""
    return [(cid, DOMAINS[cid]["label"]) for cid in DOMAINS]


def _normalize(categories: list[str] | None) -> list[str]:
    """去空白、去重、保序；未知 id 直接报错（拼错不能静默退化成 custom）。"""
    out: list[str] = []
    for raw in categories or []:
        cid = str(raw).strip().lower()
        if not cid:
            continue
        if cid not in DOMAINS:
            raise ValueError(
                f"未知的领域类目「{raw}」，合法 id：{'、'.join(domain_ids())}")
        if cid not in out:
            out.append(cid)
    return out


def effective_domain(categories: list[str] | None, note: str | None = None) -> str | None:
    """把 (类目列表, 用户补充) 拼成给模型看的领域文本。

    返回 None 表示「没有登记领域」：不传类目、或只传 custom 且没有补充描述。
    custom 的 core 是空的——它的全部信息来自 note，所以 (custom, "") 等于没登记。

    参数 categories：类目 id 列表（可多选，建议 ≤3：规则会互相稀释）；
    参数 note：用户自由描述（如「LLM/Agent 应用开发笔记，偏工程实践」）。
    抛 ValueError：类目 id 不认识（错误信息里列合法 id）。
    """
    cats = _normalize(categories)
    note = (note or "").strip()

    rules = [f"- {DOMAINS[cid]['label']}（{cid}）：本领域读者会专门查的核心实体有——"
             f"{DOMAINS[cid]['core']}。" for cid in cats if DOMAINS[cid]["core"]]

    if not rules and not note:
        return None

    lines: list[str] = []
    if rules:
        lines.append("【领域参考】这个知识库大概率在讲：")
        lines.extend(rules)
        lines.append("")
        lines.append(COMMON_TAIL)
        if len(rules) >= 2:
            lines.append(MULTI_RULE)
    if note:
        lines.append(f"{NOTE_PREFIX}{note}" if rules else note)
    return "\n".join(line for line in lines if line is not None).strip()
