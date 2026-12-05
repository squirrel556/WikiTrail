# -*- coding: utf-8 -*-
# ============== 模块名称：refine（LLM 精筛，把"候选词"变成"一页一页的实体"）==============
# 模块名由来：refine = 精炼。上游给的是 1,600 多个候选词，这里判"值不值得建页"，
# 并把**指向同一个对象的多种写法归成一组**——一组就是一页。
#
# 为什么必须交给 LLM（而不是规则）：
#   T2/T3 只看得到统计信号（出现多少次、上下文长什么样），看不到语义。
#   「工具」出现 90 次，是"AI 工具"这个真概念，还是"用工具做某事"的泛词？只有读上下文能判。
#   规则判不了，本地小模型也判不了（GLiNER 实测抽出来的是半句话）。
#
# 为什么输出是「组」而不是「一条一个词」（T4 返工的直接原因）：
#   第一版每词一条，结果 模型 / 大模型 / LLM / 大语言模型 各建一页，
#   Prompt / 提示词 各建一页。同一个对象在图谱里成了三四个孤立节点，双链指哪一个都不确定。
#   归并这件事该由看得懂语义的模型做，不该由字符串规则猜——
#   用规则试过：`注意力/注意力机制`（简称）该合并、`模型/大模型`（本库同指）也该合并，
#   但字符串层面分不出来，硬编码只会两头不讨好。
#
# 两阶段判断（因为模型一次只看得到 20 个词）：
#   阶段一 分批精筛：判该不该建页、类型、定义、**批内**同义归组；
#   阶段二 全局归并：把留下的词名一次送进去，专门判"谁和谁是一组"。
#   只做阶段一会漏掉跨批同义（大模型在第 1 批、大语言模型在第 6 批，永远碰不到面）。
#   阶段二很便宜：只送词名不送上下文，几千 token。
#
# 省钱的三条设计（阶段一是成本大头）：
#   1. 一次判 20 个词——共享同一份系统提示词，摊薄固定开销；
#   2. 每词只送前 2 条上下文——判断词义用不了那么多，T3 留的 20 条是归档用的；
#   3. temperature=0——这一步要判断稳定，不是发挥。
#
# 失败不当灾难处理：
#   LLM 会偶发空 content、少字段、把 "concept" 写成 "概念"。
#   做法：带错误信息重试 3 次，仍失败记 data/refine_failed.jsonl 并跳过这一批；
#   全局归并失败则降级为字面归并（大小写 + 英文复数），不阻断建库。

"""LLM 精筛：判定候选词是否建页，并归成同义组。

用法：
    from kb_ingest.aggregate import collect
    from kb_ingest.refine import refine_terms, merge_groups

    terms = collect(notes)
    groups, stats = refine_terms(terms)      # 分批精筛，需要配置好 llm key
    groups, merges, _ = merge_groups(groups) # 全局归并（跨批同义）
    groups["大模型"].aliases                 # ["大语言模型", "LLM"]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from kb_ingest.aggregate import collect
from kb_ingest.schema import RefinedGroup, TermCandidate

# ============== 参数 ==============

# 一批送几个词。20 是"摊薄固定开销"与"输出别超长"的折中：
#   太小（1-5）→ 系统提示词被重复发送几十次，白花钱；
#   太大（50+）→ 模型容易漏项、输出被 max_tokens 截断。
DEFAULT_BATCH_SIZE = 20

# 每词送几条上下文。2 条足够看出词义（是不是同义、有没有歧义），再多是浪费。
DEFAULT_CONTEXT_SEND = 2

# 重试次数：空 content / JSON 坏 / 字段不合规 / 漏词，都带错误信息重试。
MAX_RETRIES = 3

# 单批输出上限。
# 3000 不够：一批 20 个词如果大部分都要建页，每条带定义+别名+链接，
# 输出会超过 3000 被截断，JSON 缺逗号直接解析失败（实测撞到过）。
# 不过"上限太高"不会多花 token——模型该输出多少还是多少，所以往上加是免费保险。
# W15 实测（qtstiai HZTELE/Deepseek-v4.1-flash 推理模型）：推理 token 也算在输出里，
# 上下文密的批（20 词 × 2 条长上下文）用 6000 会被推理吃光 → content="" → JSONDecodeError。
MAX_OUTPUT_TOKENS = 16000

# 全局归并的输出上限。给到 8000 是因为实测发现：即使只输出编号，
# 模型生成到一半就用掉 4000 token（内容只有两百来字），随后被截断、content 返回空串。
# 提高上限再失败，就说明必须退回分批归并（见 merge_groups 的日志）。
MERGE_MAX_TOKENS = 8000

# 失败记录落盘位置（一行一批，便于人工翻看）
FAILED_LOG = Path("data/refine_failed.jsonl")

# W21：失败批补偿。失败批整批丢弃是「静默损失」——W15 重建 61/353 批失败，
# 「序列」恰在第 1 个失败批里，从未拿到 keep/reject 判定，于是整页消失。
# 补偿用更小的批（10 词/批）重判：批越大，一次 JSON 截断丢的词越多。
COMPENSATION_BATCH_SIZE = 10
COMPENSATION_LOG = Path("data/refine_failed_still.jsonl")

# ============== W25：规则层（确定性垃圾词，命中即 reject，不送模型）==============
# 用户原则「不是不删，是不全删」：规则层只拦「确定是垃圾」的（纯数字/符号、
# 单字符、占位符），不拦「可能是噪音」的——宁可漏，不可错杀。噪音页的
# 语义判定仍归模型（noise_audit / 精筛），这一层只是把显然无语义的词
# 提前挡掉，省 token 也省一次误判。
import re as _re

RULE_REJECT_PATTERNS = [
    _re.compile(r"^[\d\W_]+$"),            # 纯数字/符号/下划线（无任何字母或汉字）
    _re.compile(r"^[a-zA-Z0-9]$"),      # ASCII 单字符（中文单字是合法词，留给模型判断）
    _re.compile(r"^(xxx|xxx+|某某|示例|张三|李四|王五|某某某|示例词|占位)$"),  # 占位符
]


def rule_reject(term: str) -> bool:
    """确定性垃圾词判定：命中返回 True（不建页），词不属于本层则返回 False。"""
    word = (term or "").strip()
    if not word:
        return True
    return any(p.match(word) for p in RULE_REJECT_PATTERNS)


# ============== 提示词（阶段一：精筛）==============
# 写死在代码里而不是外部文件：提示词和 RefinedGroup 的字段是一体的，
# 改字段不同步改提示词就会出问题，放在一起才不会漏。
#
# 设计要点：
#   1. 正例反例都给——模型对例子的敏感度远高于对规则描述；
#   2. 强调"按上下文判断"——上下文来自用户自己的笔记，比模型的先验知识更可信；
#   3. 输出示例直接给两条完整 JSON——json_object 模式只保证语法合法，
#      保证不了字段名对不对，示例就是字段名的唯一来源；
#   4. 归组规则明确到"本库语境"，因为「模型/大模型」该不该合，取决于这个库怎么用词。
SYSTEM_PROMPT = """你是知识库编辑。用户会给你一批从笔记里抽出的候选词（含出现次数和上下文），
你要判断哪些词值得单独建一个 Wiki 页面，并把指向同一对象的写法归成一组。

【要建页的】
- 具体的技术概念、方法、理论：注意力机制、微服务、灰度发布
- 具体的产品、模型、公司、系统：Kubernetes、DeepSeek、阿里云
- 读者看到会想"这是什么"的名词

【不要建页的】
- 泛词：系统、工具、数据、信息、问题、内容、方法、情况、部分
- 页面骨架词：正文、图片、标签、标题、作者、笔记
- 动作与修饰：进行、相关、采用、主要、通过
- 切碎的片段、无意义字符串、纯编号

【怎么判断】
看给你的上下文。那是这个词在这个知识库里的真实用法，按它判断，不要按常识猜。

【怎么归组】
把**在本库语境里指同一件事**的写法放进同一组，例如：
- 中英文/缩写：Prompt 与 提示词、RL 与 强化学习、向量 与 embedding
- 简称与全称：注意力 与 注意力机制
- 大小写变体：Skill 与 skills
- 本库里已经同义的近义词：模型 与 大模型 与 大语言模型（如果上下文显示它们都在说 LLM）
判断依据是上下文，不是词形。同一组里只能有一个对象，不要把"相关但不同"的放一起。

【输出】
只输出一个 JSON 对象，不要任何解释：
{"groups":[
 {"canonical":"大模型","aliases":["大语言模型","LLM"],"type":"concept","definition":"参数规模巨大、经海量语料训练的语言模型。","links":["RAG"],"confidence":0.9},
 {"canonical":"RAG","aliases":[],"type":"concept","definition":"先检索资料再生成回答的技术。","links":[],"confidence":0.85}
],"rejected":["进行","部分"]}

字段规则：
- canonical：这一组的主写法，会成为页面标题。选**本组里指称最具体、最能一眼认出是哪个东西**的原词，而不是出现次数最多的词——通名次数多是因为它被当成更大的范畴在用：「大语言模型」不要写成「模型」，「智能体」不要写成「Agent」，「幂指函数」不要写成「幂指」，反过来才对。同义写法全部放进 aliases
- aliases：同一组的其他写法（输入里出现过的词，或公认的同义写法）
- type：只能是 "concept"（概念/方法）或 "entity"（产品/公司/系统）
- definition：一句话说清是什么，不超过 60 字
- links：从**本次输入的词**里挑真正相关的，没有就给空数组
- confidence：0~1

输入里的每个词都必须出现一次，一个都不能漏：要建页的进 groups（canonical 或 aliases），
不建页的词原样抄进 rejected 数组。rejected 里只放本次输入的原词，不要解释、不要改写。"""

# ============== 领域注入（W22：噪音判定要有"这个库是干什么的"做先验）==============
# 为什么把领域塞进精筛提示词而不是另做一个过滤器：
#   「杭州」该不该建页，取决于这个库是导游库还是技术库——这是语义判断，
#   程序侧的词表/度数阈值都判不了（红线：不做硬规则）。领域只是让模型
#   多知道一件事：这个库大概率在讲什么。取舍仍然由模型按上下文做。
#
# 拆成三段常量而不是一整段模板：
#   1) 通用噪音框架与领域无关，任何库都适用（A 类永远不建页 / B 类看角色）；
#   2) 领域清单是"先验"，由 domains.effective_domain 拼好传进来；
#   3) 登记了领域时，旧的【要建页的】【不要建页的】两段要被**整段替换掉**，
#      不能只是往前插——那两段里写着「泛词：系统、工具…」，与新框架的
#      「工具名/平台名是干货」直接打架，模型会两边都看到，判定摇摆
#      （W22 审计实测：Windows/macOS/Office/Word/YouTube 全被判 noise）。
_NEVER_PAGE = """【什么永远不建页】
- 口水话、语气词、连接词、指代词（这个、那些、然后、其实）
- 占位式的人名地名（张三、李四、某某、示例、XXX）
- 页面骨架词（正文、图片、标签、标题、作者）
- 纯编号、乱码、被切碎的片段

【什么算建页】先问一个问题：这个词在这条笔记里，是被专门讲的东西，还是顺带提了一嘴？
- 被笔记专门讲的 → 建页。哪怕它不在下面的领域清单里（技术笔记专讲「杭州数据中心选址」，杭州也要建页）。
- 顺带提了一嘴的 → 不建页。哪怕它在领域清单里。
- 工具名、网站名、平台名、软件名，笔记在介绍它、对比它、评价它的（「Coursera 和 Udemy 怎么选」「用 Obsidian 做双链笔记」），就是干货——读者就会想查它是什么，不能当噪音。但顺带提到「用 ppt 做了个汇报」，ppt 不是论述对象，不算。
- 只出现一次的型号、指标、人名、机构名、文件名，出现次数少不代表不重要。

"""

# 【本库领域】段：精筛与审计共用同一段措辞（不另写一套，避免两边跑偏）。
# 注意不在这里重复「不是硬名单」——domains.COMMON_TAIL 已经说过一遍。
_DOMAIN_SCOPE = """【本库领域】
这个知识库的用途：{domain}"""


def _build_system_prompt(domain: str | None = None) -> str:
    """拼精筛的系统提示词：domain 为空时**必须**与 SYSTEM_PROMPT 逐字节一致。

    为什么把"空领域"做成同一份常量而不是另写一份：
      提示词的每个字都影响 1,600 个词的判定结果，两份文本会悄悄漂移
      （改了一处忘另一处），比对评测时又说不清是谁的影响。
      测试 test_build_system_prompt_none_matches_legacy 钉住这一点。

    参数 domain：domains.effective_domain 拼好的领域文本；None/空串表示没登记领域。
    """
    if not (domain or "").strip():
        return SYSTEM_PROMPT
    # 替换而不是插入：旧的两段里「泛词：系统、工具…」与新框架的「工具是干货」冲突。
    block = _NEVER_PAGE + _DOMAIN_SCOPE.format(domain=domain.strip()) + chr(10) * 2
    return _replace_old_scope(SYSTEM_PROMPT, block)


_OLD_SCOPE_HEAD = "【要建页的】"
_OLD_SCOPE_TAIL = "【怎么判断】"


def _replace_old_scope(prompt: str, block: str) -> str:
    """把旧提示词里【要建页的】…【不要建页的】整段换成 block。

    用头尾两处定位而不是整段字面匹配：中文引号与全角标点在编辑链路上
    容易被改写，逐字匹配脆。找不到头或尾就报错，不静默留一半——
    留一半等于新旧规则同时生效，正是这次要修的病。
    """
    head = prompt.find(_OLD_SCOPE_HEAD)
    tail = prompt.find(_OLD_SCOPE_TAIL)
    if head < 0 or tail < 0 or tail <= head:
        raise ValueError("SYSTEM_PROMPT 结构变了：找不到【要建页的】到【怎么判断】的区段")
    return prompt[:head] + block + prompt[tail:]


# ============== 提示词（噪音审计：给已建成的库重判一遍）==============
# 与精筛同源：领域段落用同一份 _DOMAIN_SCOPE，判断框架同源（A 类/B 类）。
# 区别只在输出：审计不改库，只产出 keep/noise/unsure + 一句理由。
NOISE_AUDIT_PROMPT = """你是知识库审校。用户会给你一批已经建成的枢纽页（词条名 + 一句话定义 +
来源篇数 + 链接数），请判断每个词条是不是这个知识库该有的页面。

判断分两类：
- 通用噪音（与领域无关）：口水话、语气词、指代词、占位式人名地名（张三/示例/XXX）、
  页面骨架词（正文/图片/标签/标题/作者）、纯编号或切碎片段 → noise。
- 顺带提及：有信息量，但不是笔记的论述对象 → noise。判断依据是它在笔记里的角色，
  不是它属于哪一类词：被笔记专门讲过的就 keep（哪怕平时是背景词）；
  只是顺带提了一嘴的就 noise（哪怕是常见名词）。
- 工具名、网站名、平台名、软件名：笔记在介绍、对比、评价它 → keep（读者就想查它）；
  只是用它做了别的事 → noise。
- 出现次数少、来源篇数少，**不能**作为判 noise 的理由。

{{DOMAIN}}

输出要求：
- 每个词条一行 JSON，字段固定：canonical、verdict（keep|noise|unsure）、reason。
- reason 一句话，必须点出是哪条规则让你这么判（例如「顺带提到出差地点，不是论述对象」）。
  不许只写「出现次数少」「是地名」这类结论。
- 拿不准就写 unsure（按 keep 处理，宁多勿杀）。

只输出一个 JSON 对象，形如：
{"items":[
 {"canonical":"杭州","verdict":"noise","reason":"技术笔记里只是顺带提到出差地点，不是论述对象"},
 {"canonical":"序列","verdict":"keep","reason":"被笔记专门讲过数学定义与常见类型"}
]}"""


def build_noise_prompt(domain: str) -> str:
    """把领域段落填进审计提示词（审计没有领域就没有意义，调用方负责拦住空领域）。"""
    return NOISE_AUDIT_PROMPT.replace("{{DOMAIN}}", _DOMAIN_SCOPE.format(domain=domain.strip()))

# ============== 提示词（阶段二：全局归并）==============
# 只送词名，不送上下文——这一步只判"谁和谁是一组"，不需要重读上下文。
#
# 为什么让模型**输出序号**而不是输出词（实测打回来的）：
#   第一版要求输出词，50 个词就花掉 2,826 输出 token（中文每字 1-2 token，加引号逗号）。
#   301 个词要 1.7 万 token，超过输出上限，模型被打断后返回空串，
#   finish_reason=length、content=""。改成输出序号后，同样的判断只要一千多 token。
MERGE_PROMPT = """下面是一个知识库已经判定要建页的词，带编号。
请把**指同一件事**的词归成一组，输出它们的**编号**。

规则：
- 中英文、缩写、简称、全称、大小写变体，都算同一组（Prompt/提示词、RL/强化学习）
- 按这个知识库的语境判断：如果库里所有"模型"都在说大模型，那它们就是一组
- 同一组里只能有一个对象；相关但不同的（如 编码器 与 解码器）不要合
- 每个编号必须出现在且只出现在一组里，不能漏、不能重复

输出只给 JSON，不要解释：
{"groups":[[1,2,3],[4],[5,6]]}"""


@dataclass
class RefineStats:
    """一次精筛的运行账。给 CLI 汇报和成本核算用。"""

    batches: int = 0
    ok_batches: int = 0
    failed_batches: int = 0
    kept: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    failed_terms: int = 0
    rule_rejected: int = 0   # W25：规则层拦下的确定性垃圾词数
    failures: list = field(default_factory=list)


def _format_batch(batch: list[tuple[str, TermCandidate]], max_contexts: int) -> str:
    """把一批词拼成 user 消息正文。

    格式刻意用「序号. 词 | 次数」+ 缩进的上下文，而不是 JSON：
    JSON 里中文上下文会被大量引号和转义包围，同样的信息要多花两三成 token。
    """
    lines = [f"候选词（共 {len(batch)} 个）："]
    for idx, (term, cand) in enumerate(batch, 1):
        lines.append(f"{idx}. {term} | 出现 {cand.frequency} 次")
        for ctx in cand.contexts[:max_contexts]:
            lines.append(f"   上下文：{ctx}")
    return "\n".join(lines)


# W20 批 2a（T22 首刀）：别名里的易混错拼。
# 实测 refine 把 CrewAI 的错拼写法「CrewAl」（小写 l 冒充大写 I）收进别名——
# 这种别名在 alias_index 里永远检索不到（用户不会这么打），只会稀释归一化。
# 规则：别名含易混字形时，纠正拼写后必须能在本批词表里查到；查不到就丢该别名。
_CONFUSABLE_PAIRS = (("Al", "AI"), ("1l", "Il"), ("l1", "Il"), ("I1", "Il"))

# 最近一次校验里被丢掉的别名（供 refine_batch 打印，避免"静默"少字段）
LAST_DROPPED_ALIASES: list[str] = []


def _correct_misread(word: str) -> str:
    """把易混字形纠正成常见写法（Al→AI、1l/I1→Il）。没有可纠正点时返回空串。"""
    out = word
    for bad, good in _CONFUSABLE_PAIRS:
        out = out.replace(bad, good)
    return out if out != word else ""


def _validate_groups(content: str, expected: list[str]) -> list[RefinedGroup]:
    """把模型输出校验成 RefinedGroup 列表，并把问题说成人话。

    参数 content：模型返回的 JSON 字符串；
    参数 expected：本批送进去的词，用于检查漏项与重复；
    返回：校验通过的组。
    抛 ValueError：内容为空 / 不是 JSON / 缺 groups / rejected 形状不对 / 字段不合规 / 漏词 / 重复词。
    错误信息会被原样拼进重试提示词，所以必须写成模型看得懂的话。
    """
    if not content.strip():
        raise ValueError("返回内容为空")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"返回的不是合法 JSON：{exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("groups"), list):
        raise ValueError('缺少顶层字段 groups（应为 {"groups": [...]}）')

    groups: list[RefinedGroup] = []
    for raw in payload["groups"]:
        try:
            groups.append(RefinedGroup.model_validate(raw))
        except ValidationError as exc:
            # 只报第一条错误：一个字段错往往连带报一堆，全贴进去反而干扰模型
            first = exc.errors()[0]
            got = raw.get("canonical") if isinstance(raw, dict) else raw
            raise ValueError(f"组 {got!r} 的字段不合规：{first['msg']}（字段 {first['loc']}）") from exc

    # W16 修复 3（canonical 防漂移）：canonical 会变成页面标题与检索键。
    # 实测模型爱把它改写成更通用的通名（大语言模型→模型、MCP→协议），页名一旦
    # 偏离笔记用词，起始页粗筛与 gold 对照就全线错位。这里硬拦：必须是本批输入词。
    expected_set = {str(w).strip() for w in expected}
    for group in groups:
        if group.canonical not in expected_set:
            raise ValueError(
                f"canonical 必须是本批输入词里的原词，「{group.canonical}」不在输入词中"
                "（不要改写成更通用/更短的同义词，同义写法放进 aliases）")

    # W20 批 2a：别名错拼守卫（见 _CONFUSABLE_PAIRS 注释）。
    LAST_DROPPED_ALIASES.clear()
    for group in groups:
        kept_aliases: list[str] = []
        for alias in group.aliases:
            fixed = _correct_misread(alias)
            if fixed and fixed not in expected_set:
                LAST_DROPPED_ALIASES.append(f"{group.canonical}:{alias}")
                continue
            # 纠正得到的写法才落库：错拼本身（CrewAl）不进 alias_index
            kept_aliases.append(fixed or alias)
        group.aliases = kept_aliases

    # rejected：模型判定不建页的词，必须原样抄回来。
    # 为什么要求它抄回来而不是允许直接省略：省略和「模型截断/偷懒」在输出上无法区分，
    # 223 页的库少 10 页没人看得出来；抄回来之后漏词才是可检出的异常。
    rejected_raw = payload.get("rejected", [])
    if not isinstance(rejected_raw, list):
        raise ValueError('rejected 必须是字符串数组（不建页的词原样抄进去）')
    rejected = {str(w).strip() for w in rejected_raw if str(w).strip()}

    covered = [w for g in groups for w in [g.canonical, *g.aliases]]
    missing = set(expected) - set(covered) - rejected
    if missing:
        raise ValueError(f"漏了这些词（既没进 groups 也没进 rejected）：{'、'.join(sorted(missing))}")
    duplicated = {w for w in covered if covered.count(w) > 1}
    if duplicated:
        raise ValueError(f"这些词被放进了多个组或重复出现：{'、'.join(sorted(duplicated))}")
    return groups


def refine_batch(
    batch: list[tuple[str, TermCandidate]],
    cfg: dict,
    *,
    max_contexts: int = DEFAULT_CONTEXT_SEND,
    max_retries: int = MAX_RETRIES,
    domain: str | None = None,
) -> tuple[list[RefinedGroup], int, int]:
    """精筛一批词，返回 (组列表, 输入 token, 输出 token)。

    重试策略：把上一次的错误原样拼进消息再问一次。
    为什么要贴错误而不是简单重发：模型看到"漏了这些词"会补齐，
    看到"type 必须是 concept 或 entity"会改字段——盲目重发通常复现同一个错误。
    """
    from kb_llm import LAST_LLM_USAGE, chat_completion

    user_text = _format_batch(batch, max_contexts)
    expected = [term for term, _ in batch]
    last_error = ""
    in_tok = out_tok = 0

    for attempt in range(1, max_retries + 1):
        # W22：domain 为空时与旧提示词逐字节一致（_build_system_prompt 的硬保证）
        messages = [{"role": "system", "content": _build_system_prompt(domain)},
                    {"role": "user", "content": user_text}]
        if last_error:
            messages.append({
                "role": "user",
                "content": f"你上一次的输出有问题：{last_error}\n请修正后重新输出完整 JSON。",
            })
        try:
            payload = chat_completion(messages, cfg, temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS)
            in_tok += LAST_LLM_USAGE.get("input_tokens", 0)
            out_tok += LAST_LLM_USAGE.get("output_tokens", 0)
            groups = _validate_groups(json.dumps(payload, ensure_ascii=False), expected)
            if LAST_DROPPED_ALIASES:
                # 不静默：丢别名是设计行为，但必须能看见（W20 红线：零静默失败）
                print(f"  ⚠ 丢弃 {len(LAST_DROPPED_ALIASES)} 个错拼别名："
                      f"{'、'.join(LAST_DROPPED_ALIASES[:5])}")
            return groups, in_tok, out_tok
        except Exception as exc:                     # noqa: BLE001
            # 网络错误、空 content、字段不合规都在这里：都当成"这一轮没成功"
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 8))     # 退避重试，避免网络抖动时连撞

    raise RuntimeError(f"重试 {max_retries} 次仍失败：{last_error}")


def refine_terms(
    terms: dict[str, TermCandidate],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_contexts: int = DEFAULT_CONTEXT_SEND,
    cfg: dict | None = None,
    failed_log: Path | None = FAILED_LOG,
    progress: bool = True,
    domain: str | None = None,
) -> tuple[dict[str, RefinedGroup], RefineStats]:
    """逐批精筛，返回 ({canonical: 组}, 运行账)。

    参数 terms：aggregate.collect 的产出；
    参数 batch_size：每批几个词；
    参数 max_contexts：每词送几条上下文；
    参数 cfg：LLM 配置，不传就用 kb_llm.load_llm_config()；
    参数 failed_log：失败批次落盘位置，None 表示不落盘；
    参数 progress：是否打印进度（测试里关掉）。
    """
    if not terms:
        return {}, RefineStats()

    if cfg is None:
        from kb_llm import load_llm_config

        cfg = load_llm_config()

    items = list(terms.items())
    # W25 规则层：确定性垃圾词（纯数字/符号、单字符、占位符）不送模型——
    # 省一次误判与 token；宁可漏不可错杀，噪音的语义判定仍归模型。
    rule_dropped = [(t, c) for t, c in items if rule_reject(t)]
    items = [(t, c) for t, c in items if not rule_reject(t)]
    batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]

    kept: dict[str, RefinedGroup] = {}
    stats = RefineStats()
    stats.rule_rejected = len(rule_dropped)
    if rule_dropped and progress:
        print(f"  规则层拦下 {len(rule_dropped)} 个确定性垃圾词："
              f"{'、'.join(t for t, _ in rule_dropped[:10])}"
              f"{' …' if len(rule_dropped) > 10 else ''}")
    t0 = time.time()

    for idx, batch in enumerate(batches, 1):
        stats.batches += 1
        try:
            groups, in_tok, out_tok = refine_batch(
                batch, cfg, max_contexts=max_contexts, domain=domain)
            stats.ok_batches += 1
            stats.input_tokens += in_tok
            stats.output_tokens += out_tok
            for g in groups:
                kept[g.canonical] = g
            stats.kept = len(kept)
        except Exception as exc:                     # noqa: BLE001
            # 一批失败不影响后面的批次：几批判不了不该让整轮白跑
            stats.failed_batches += 1
            stats.failed_terms += len(batch)          # W21：失败批丢了多少词，账上必须有
            record = {"batch": idx, "terms": [t for t, _ in batch], "error": str(exc)}
            stats.failures.append(record)
            if failed_log:
                failed_log.parent.mkdir(parents=True, exist_ok=True)
                with failed_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        if progress:
            print(f"  批次 {idx}/{len(batches)}  组 {stats.kept}  "
                  f"失败 {stats.failed_batches}  token {stats.input_tokens + stats.output_tokens:,}")

    stats.elapsed_s = time.time() - t0
    return kept, stats


def load_failed_terms(path: Path | None = FAILED_LOG) -> list[str]:
    """从失败日志读出去重词表（保持首次出现顺序）。

    W21 第 3 步用它把历史失败批（W15 的 61 批 1007 词）一次性捞出来重判；
    build 的自动补偿则直接用本轮 stats.failures，不读这个文件——避免把
    历史残留词混进一次新构建。
    """
    if path is None or not Path(path).exists():
        return []
    seen: set[str] = set()
    out: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        for term in record.get("terms") or []:
            term = str(term).strip()
            if term and term not in seen:
                seen.add(term)
                out.append(term)
    return out


def compensate_failed(
    terms: dict[str, TermCandidate],
    failed_terms: list[str],
    *,
    kept: dict[str, RefinedGroup] | None = None,
    batch_size: int = COMPENSATION_BATCH_SIZE,
    max_contexts: int = DEFAULT_CONTEXT_SEND,
    cfg: dict | None = None,
    progress: bool = True,
    still_log: Path | None = COMPENSATION_LOG,
    domain: str | None = None,
) -> tuple[dict[str, RefinedGroup], RefineStats, list[str]]:
    """把失败批的词用小批（默认 10 词）重判一轮。

    参数 terms：候选词表（补偿需要上下文，词表里没有的词判不了）；
    参数 failed_terms：要重判的词；
    参数 kept：已成功判定的组（补偿成功的组会并进来）；
    返回 (合并后的 kept, 补偿轮运行账, 仍失败的词)。

    为什么必须留这个函数：失败批是「词直接消失」——没有 keep、没有 reject、
    没有计数，页面上只看得到「85/85 批全成」，数据少了 1007 个词也无人察觉。
    """
    kept = dict(kept or {})
    stats = RefineStats()
    still: list[str] = []
    if not failed_terms:
        return kept, stats, still

    if cfg is None:
        from kb_llm import load_llm_config

        cfg = load_llm_config()

    usable = [t for t in failed_terms if t in terms]
    missing = [t for t in failed_terms if t not in terms]
    stats.failed_terms += len(missing)
    still.extend(missing)

    batches = [usable[i:i + batch_size] for i in range(0, len(usable), batch_size)]
    t0 = time.time()
    for idx, names in enumerate(batches, 1):
        stats.batches += 1
        batch = [(name, terms[name]) for name in names]
        try:
            # 补偿轮必须用同一份领域：否则小批重判会换一套标准（W22 红线 3）
            groups, in_tok, out_tok = refine_batch(
                batch, cfg, max_contexts=max_contexts, domain=domain)
            stats.ok_batches += 1
            stats.input_tokens += in_tok
            stats.output_tokens += out_tok
            for g in groups:
                kept[g.canonical] = g
            stats.kept = len(kept)
        except Exception as exc:                     # noqa: BLE001
            stats.failed_batches += 1
            stats.failed_terms += len(batch)
            stats.failures.append({"batch": idx, "terms": names, "error": str(exc)})
            still.extend(names)
        if progress:
            print(f"  补偿 {idx}/{len(batches)}  组 {stats.kept}  仍失败 {len(still)}  "
                  f"token {stats.input_tokens + stats.output_tokens:,}")

    stats.elapsed_s = time.time() - t0
    if still_log and still:
        still_log.parent.mkdir(parents=True, exist_ok=True)
        still_log.write_text(json.dumps({"count": len(still), "terms": still},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
    return kept, stats, still


def _norm(term: str) -> str:
    """字面归一：转小写 + 去英文复数尾 s（长度 ≥4 且非 ss 结尾）。

    只做这两件事，因为它们是**确定**的：Skill 和 skills 一定是同一个词。
    语义级的归并（提示词 / 大模型）交给模型，见 MERGE_PROMPT。
    """
    key = term.strip().lower()
    if len(key) >= 4 and key.endswith("s") and not key.endswith("ss"):
        key = key[:-1]
    return key


def _literal_union(groups: dict[str, RefinedGroup]) -> tuple[dict[str, RefinedGroup], list[dict]]:
    """按字面归一兜底合并（不调模型），返回 (合并后, 记录)。

    为什么模型归并之后还要这一步：
      模型可能把 "Skill" 和 "skills" 判成两组（它不一定注意到大小写），
      而这两个在字面上就是同一个词，没有任何理由分开。这一步是确定性补丁。
    """
    parent = {t: t for t in groups}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]       # 路径压缩：链长了也不会退化
            x = parent[x]
        return x

    buckets: dict[str, str] = {}
    for term in groups:
        key = _norm(term)
        if key in buckets:
            ra, rb = find(buckets[key]), find(term)
            if ra != rb:
                parent[rb] = ra
        else:
            buckets[key] = term

    by_root: dict[str, list[str]] = {}
    for term in groups:
        by_root.setdefault(find(term), []).append(term)

    out: dict[str, RefinedGroup] = {}
    records: list[dict] = []
    for members in by_root.values():
        main = _pick_main(members, groups)
        if len(members) == 1:
            out[main] = groups[main]
            continue
        others = [m for m in members if m != main]
        base = groups[main]
        aliases = list(base.aliases)
        for other in others:
            for word in [other, *groups[other].aliases]:
                if word != main and word not in aliases:
                    aliases.append(word)
        out[main] = base.model_copy(update={"aliases": aliases})
        records.append({"main": main, "merged": others})
    return out, records


def _fix_links(links: list[str], term: str, existing: dict[str, RefinedGroup]) -> list[str]:
    """只保留指向真实页面的链接，去掉自链与库外词。

    模型经常顺手写库外词（如「序列」），这类链接到 T5 会变成点不开的 [[空气]]。
    """
    out: list[str] = []
    for link in links:
        if link != term and link in existing and link not in out:
            out.append(link)
    return out


def _main_score(term: str, groups: dict[str, RefinedGroup]) -> float:
    """页面标题的打分：模型置信度 + 写法偏好。

    抽成独立函数是为了让 W23 修复脚本把「主词是怎么选出来的」列进报告
    （tools/dedupe_index.py 的 merge_details.scores）；打分规则一字未改，
    _pick_main 仍按它取最大值，所以归并行为与之前完全一致。
    """
    s = groups[term].confidence
    if any("\u4e00" <= ch <= "\u9fff" for ch in term):
        s += 0.10
    elif term[:1].isupper():
        s += 0.05
    return s


def _pick_main(members: list[str], groups: dict[str, RefinedGroup]) -> str:
    """从一组同义词里挑页面标题。

    打分 = 模型置信度 + 写法偏好：
      - 中文写法 +0.10：这个库的笔记是中文写的，标题用中文更容易被双链命中
      - 首字母大写 +0.05：Agent 比 agent 像标题（但别盖过中文偏好）
    实测教训：只按 confidence 挑，`llm` 因为模型自信度 0.95 压过了「大模型」0.90，
    页面标题就成了全小写的 llm——技术上没错，但放进 Obsidian 图谱很难看。
    """
    def score(term: str) -> float:
        return _main_score(term, groups)

    return max(members, key=score)


def _assert_no_duplicate_canonicals(merged: dict[str, RefinedGroup]) -> None:
    """归并的硬不变量：任意两个 canonical 的 _norm 不得相等。

    为什么在出口断言，而不是信调用方：W21 的补偿合并走的是**另一条路径**
    （自己拼组、自己写 refined_groups.json），完全绕过了 merge_by_alias，
    于是 merges 账本里记着 [LangChain, langchain]、groups 里两条却都还在，
    最后索引里长出 21 组字面重复页（python/Python、deepseek/DeepSeek …）。
    断言把错误暴露在第一次归并，而不是等到索引建完才发现。

    错误消息列**原词**（python / Python），不是 norm 键——norm 键是 python，
    照着它去库里搜是搜不到的，报原词才能直接定位。
    """
    buckets: dict[str, list[str]] = {}
    for canonical in merged:
        buckets.setdefault(_norm(canonical), []).append(canonical)
    clashes = [names for names in buckets.values() if len(names) > 1]
    if clashes:
        detail = "；".join(" / ".join(names) for names in clashes)
        raise ValueError(
            f"归并输出里有 {len(clashes)} 组字面重复页：{detail}"
            "（_norm 归一后相同，必须合成一个枢纽页）"
        )


def merge_by_alias(
    groups: dict[str, RefinedGroup],
) -> tuple[dict[str, RefinedGroup], list[dict]]:
    """按「别名互指 + 字面归一」把组连起来，返回 (合并后, 记录)。

    这是**默认**的归并方式，不是再调一次模型。原因是被实测打回来的：

      让模型一次输出 301 个词的分组，输出必然被截断、content 返回空串
      （`finish_reason=length`）。50 个词时内容只有 229 个字符，
      却消耗了近 5,000 个输出 token——模型在生成前先做内部推理，规模一大就打满上限。
      分批调用每次都要重复付这份推理开销，而且**跨批的同义仍然合不了**，
      分批反而把「大模型在第 1 批、大语言模型在第 6 批」这个原始问题又带回来了。

      而模型在**阶段一**已经把它认为同义的写法写进了 aliases
      （`模型` 的 aliases 里就有 `大模型`、`LLM`、`大语言模型`）。
      这份判断已经在手上，再问一遍是重复劳动。这里只负责把它当图去连：
      **判断权在模型，执行权在代码**。

    代价与前提：模型如果给了错的别名，这里会跟着错。所以阶段一的提示词
    明确要求 aliases 只放"在本库语境里指同一件事"的写法，这条是硬要求。

    两种边（都连）：
      1. 字面归一：Skill / skills / SKILLS 一定是同一个词，这是确定性事实；
      2. 别名命中：A 的 aliases 里出现 B，且 B 也是要建页的词。
    主词选组内 confidence 最高的（模型对它"能当标题"最有把握的那个）。
    """
    if not groups:
        return {}, []

    parent = {t: t for t in groups}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]       # 路径压缩：链长了也不会退化
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_norm: dict[str, str] = {}
    for term in groups:
        key = _norm(term)
        if key in by_norm:
            union(by_norm[key], term)
        else:
            by_norm[key] = term

    # 别名命中：只连"也是要建页的词"的那些（别名指向库外词时，它只作为别名存在，不单独成页）
    for term, g in groups.items():
        for alias in g.aliases:
            hit = by_norm.get(_norm(alias))
            if hit:
                union(term, hit)

    by_root: dict[str, list[str]] = {}
    for term in groups:
        by_root.setdefault(find(term), []).append(term)

    merged: dict[str, RefinedGroup] = {}
    records: list[dict] = []
    for members in by_root.values():
        main = _pick_main(members, groups)
        others = [m for m in members if m != main]
        base = groups[main]
        aliases = list(base.aliases)
        links: list[str] = []
        # 汇总组内所有成员的出链：被合并掉的词原本指向的页面也不能丢
        for member in members:
            for link in groups[member].links:
                if link not in links:
                    links.append(link)
        for other in others:
            for word in [other, *groups[other].aliases]:
                if word != main and word not in aliases:
                    aliases.append(word)
        merged[main] = base.model_copy(update={"aliases": aliases, "links": links})
        if others:
            records.append({"main": main, "merged": others})

    # 链接重定向：指向被合并词的链接改指主词，否则页面上是死链
    redirect = {old: rec["main"] for rec in records for old in rec["merged"]}
    for term, g in list(merged.items()):
        redirected = [redirect.get(link, link) for link in g.links]
        merged[term] = g.model_copy(update={"links": _fix_links(redirected, term, merged)})
    # 出口不变量（W23）：归并结果不允许出现字面重复页。宁可这里抛错，
    # 也不要把 python/Python 这类同页异写带进索引。
    _assert_no_duplicate_canonicals(merged)
    return merged, records


def merge_groups(
    groups: dict[str, RefinedGroup],
    *,
    cfg: dict | None = None,
    max_retries: int = MAX_RETRIES,
    progress: bool = True,
) -> tuple[dict[str, RefinedGroup], list[dict], dict]:
    """用大模型做全局归并，返回 (合并后, 记录, 用量统计)。

    **非默认路径**（默认走 merge_by_alias）。保留它是因为换一个输出能力更强的模型后，
    这条路会更准；当前模型（deepseek-flash）跑不动：
      实测 301 个词一次归并，输出被截断、content 返回空串。

    参数 groups：refine_terms 的产出（键是 canonical）；
    参数 cfg：LLM 配置，不传就自己读；
    返回：({canonical: 组}, 合并记录, {"input_tokens","output_tokens","fallback"})。

    失败降级：模型归并失败（网络/JSON 坏/漏词/输出被打断）就退回字面归并，
    结果会少合并一些同义词，但绝不让建库停在这里。
    """
    if len(groups) < 2:
        return groups, [], {"input_tokens": 0, "output_tokens": 0, "fallback": False}

    if cfg is None:
        from kb_llm import load_llm_config

        cfg = load_llm_config()

    from kb_llm import LAST_LLM_USAGE, chat_completion

    names = list(groups)
    listing = "\n".join(
        f"{i}. {n}" + (f"（别名：{'、'.join(groups[n].aliases)}）" if groups[n].aliases else "")
        for i, n in enumerate(names, 1)
    )
    last_error = ""
    usage = {"input_tokens": 0, "output_tokens": 0, "fallback": False}

    for attempt in range(1, max_retries + 1):
        messages = [
            {"role": "system", "content": MERGE_PROMPT},
            {"role": "user", "content": f"共 {len(names)} 个词：\n{listing}"},
        ]
        if last_error:
            messages.append({"role": "user",
                             "content": f"上一次输出有问题：{last_error}\n请修正后重新输出。"})
        try:
            payload = chat_completion(messages, cfg, temperature=0.0, max_tokens=MERGE_MAX_TOKENS)
            usage["input_tokens"] += LAST_LLM_USAGE.get("input_tokens", 0)
            usage["output_tokens"] += LAST_LLM_USAGE.get("output_tokens", 0)

            raw = payload.get("groups")
            if not isinstance(raw, list):
                raise ValueError('缺少 groups 字段（应为 {"groups":[[1,2],[3]]}）')

            buckets: list[list[str]] = []
            seen: set[int] = set()
            for item in raw:
                if not isinstance(item, list) or not item:
                    raise ValueError(f"每个分组必须是非空列表，收到 {item!r}")
                idxs: list[int] = []
                for x in item:
                    try:
                        idx = int(x)
                    except (TypeError, ValueError):
                        raise ValueError(f"分组里必须是编号（数字），收到 {x!r}") from None
                    if not 1 <= idx <= len(names):
                        raise ValueError(f"编号 {idx} 超出范围（1~{len(names)}）")
                    idxs.append(idx)
                buckets.append([names[i - 1] for i in idxs])
                seen.update(idxs)
            missing = set(range(1, len(names) + 1)) - seen
            if missing:
                raise ValueError(f"漏了这些编号：{'、'.join(str(i) for i in sorted(missing)[:8])}")

            merged: dict[str, RefinedGroup] = {}
            records: list[dict] = []
            for bucket in buckets:
                main = _pick_main(bucket, groups)
                others = [w for w in bucket if w != main]
                base = groups[main]
                aliases = list(base.aliases)
                for other in others:
                    for word in [other, *groups[other].aliases]:
                        if word != main and word not in aliases:
                            aliases.append(word)
                merged[main] = base.model_copy(update={"aliases": aliases})
                if others:
                    records.append({"main": main, "merged": others})

            # 模型归并完再用字面归一补一刀（Skill/skills 这种它可能漏）
            merged, literal_records = _literal_union(merged)
            records.extend(literal_records)
            for term, g in list(merged.items()):
                merged[term] = g.model_copy(update={"links": _fix_links(g.links, term, merged)})
            return merged, records, usage
        except Exception as exc:                     # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 8))

    # 三次都失败：退回纯字面归并，标记 fallback 让调用方知道结果不完整
    if progress:
        print(f"  ⚠ 全局归并失败（{last_error}），降级为字面归并")
    merged, records = _literal_union(groups)
    for term, g in list(merged.items()):
        merged[term] = g.model_copy(update={"links": _fix_links(g.links, term, merged)})
    usage["fallback"] = True
    return merged, records, usage


def _coerce_group(raw: dict) -> RefinedGroup:
    """兼容旧格式：T4 第一版存的是每词一条（字段名 term），这里是 term → canonical 的转换。

    为什么要兼容：重跑一遍精筛要 50 万 token，而归并规则还会改；
    能直接吃旧结果离线重算，就不必为了改归并规则再花一次钱。
    """
    if "canonical" in raw:
        return RefinedGroup.model_validate(raw)
    return RefinedGroup(
        canonical=raw["term"],
        aliases=raw.get("aliases") or [],
        type=raw.get("type") or "concept",
        definition=raw.get("definition") or "（无定义）",
        links=raw.get("links") or [],
        confidence=raw.get("confidence") or 0.5,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM 精筛：判词是否建页，并归成同义组")
    parser.add_argument("--dir", help="笔记目录（精筛时必填）")
    parser.add_argument("--from-json", help="跳过精筛，从已有结果里读 raw_items 只做归并")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 个词（0 = 全部）")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--contexts", type=int, default=DEFAULT_CONTEXT_SEND)
    parser.add_argument("--out", default="data/refined.json")
    parser.add_argument("--llm-merge", action="store_true",
                        help="用大模型做全局归并（默认不用：模型输出会被截断，见 merge_by_alias 注释）")
    parser.add_argument("--dry-run", action="store_true", help="只打印第一批提示词，不调用模型")
    args = parser.parse_args(argv)

    raw_terms = None
    if args.from_json:
        source = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        # raw_groups 是归并前的组（新格式）；raw_items 是更早的每词一条（旧格式，靠 _coerce_group 转换）
        raw_items = source.get("raw_groups") or source.get("raw_items") or source.get("groups") or []
        groups = {g.canonical: g for g in (_coerce_group(i) for i in raw_items)}
        stats = RefineStats(kept=len(groups))
        print(f"从 {args.from_json} 读入 {len(groups)} 组（跳过精筛）")
    else:
        if not args.dir:
            print("需要 --dir 或 --from-json")
            return 2
        root = Path(args.dir)
        if not root.is_dir():
            print(f"目录不存在：{root}")
            return 2
        notes = [
            (str(p.relative_to(root)), p.read_text(encoding="utf-8", errors="ignore"))
            for p in sorted(root.rglob("*.md"))
            if not any(part in ("_wiki", ".obsidian") for part in p.relative_to(root).parts[:-1])
        ]
        raw_terms = collect(notes)
        if args.limit:
            raw_terms = dict(list(raw_terms.items())[: args.limit])

        if args.dry_run:
            batch = list(raw_terms.items())[: args.batch_size]
            print("\n=== system ===")
            print(SYSTEM_PROMPT)
            print("\n=== user ===")
            print(_format_batch(batch, args.contexts))
            return 0

        print(f"待判词数：{len(raw_terms)}")
        groups, stats = refine_terms(raw_terms, batch_size=args.batch_size,
                                     max_contexts=args.contexts, progress=True)
        print(f"分批精筛：{stats.ok_batches}/{stats.batches} 批成功，得到 {len(groups)} 组")

    # 归并前的快照：归并规则以后还会改（这次就改了两次），
    # 存下来就能用 --from-json 离线重算，不必再花一遍 token 重问模型
    raw_groups = [g.model_dump() for g in groups.values()]

    before = len(groups)
    if args.llm_merge:
        groups, merges, usage = merge_groups(groups)
    else:
        # 默认路径：模型在阶段一已经把同义写法写进 aliases，这里只按图连通去合并。
        # 零成本、确定、可复现——交给别人 clone 下来跑，结果完全一样。
        groups, merges = merge_by_alias(groups)
        usage = {"input_tokens": 0, "output_tokens": 0, "fallback": False}
    print(f"归并：{before} 组 → {len(groups)} 组"
          + ("（降级：模型归并失败）" if usage["fallback"] else ""))
    if merges:
        for rec in merges[:10]:
            print(f"  {rec['main']} ← {'、'.join(rec['merged'])}")
        if len(merges) > 10:
            print(f"  …共 {len(merges)} 组被合并")

    total_in = stats.input_tokens + usage["input_tokens"]
    total_out = stats.output_tokens + usage["output_tokens"]
    print(f"token：输入 {total_in:,} / 输出 {total_out:,}")

    payload = {
        "count": len(groups),
        "stats": {
            "total_terms": len(raw_terms) if raw_terms else None,
            "groups": len(groups),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "elapsed_s": round(stats.elapsed_s, 1),
            "fallback": usage["fallback"],
        },
        "merges": merges,
        "groups": [g.model_dump() for g in groups.values()],
        # 归并前的原样结果：改归并规则时用 --from-json 重算，不用重新调模型
        "raw_groups": raw_groups,
    }
    if raw_terms:
        covered = {w for g in groups.values() for w in [g.canonical, *g.aliases]}
        payload["dropped"] = [t for t in raw_terms if t not in covered]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
