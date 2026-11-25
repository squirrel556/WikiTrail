# -*- coding: utf-8 -*-
# ============== 模块名称：candidates（本地候选词抽取）==============
# 模块名由来：candidates = 候选（复数）。本模块产出的不是"概念"，而是"可能是概念的词"。
#
# 它在管线里的位置（见 docs/SPEC.md 第 7 节）：
#     笔记正文 -> 【本模块：抽候选词】-> 按词聚合 -> LLM 精筛分类 -> 渲染枢纽页
#
# 为什么这一步不用大模型（这是整个重构的成本核心）：
#   267 篇笔记交给大模型"找出里面所有概念"，按输入 token 计费要几块钱一轮，
#   而且每改一次提示词就要重跑一遍。本地分词 + 词性过滤是**零成本、零网络、秒级**的，
#   它唯一的任务是"把可疑的词都捞出来"，判断"这到底是不是概念"留给后面的 LLM。
#
# 一条硬纪律：**这里不做任何语义判断**。
#   不要在这里加"这个词看起来不像概念就丢掉"，也不要做词频阈值过滤。
#   本地模型一旦替 LLM 做了决定，它漏掉的东西后面永远捞不回来——
#   宁可多捞三千个噪音词，也不能漏掉一个真概念。去噪是 T3 聚合和 T4 精筛的事。
#
# 唯一允许的"人为干预"是**词表**（dict/domain_terms.txt）：
#   因为分词器不认识领域词不是"判断问题"，是"词典缺词问题"。补词表让分词器
#   正确切出一个名称，不等于替 LLM 决定它是不是概念——切对了照样交给后面去筛。
#   反过来说，靠代码规则去凑（比如放开动词、猜相邻词合并）才是错的做法：
#   那会把「改造」「接入」这种动作也变成候选页，而枢纽页要的是**名称**。

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import jieba
import jieba.posseg as pseg

# ============== 词典 ==============
# BUILTIN_DICT：随仓库一起走的领域术语种子词典（通用技术/企业词，约 100 条）。
# 只放"jieba 一定会切错"的词，不放行业专属词——后者由使用者自己提供。
BUILTIN_DICT = Path(__file__).resolve().parent / "dict" / "domain_terms.txt"

# 加载状态：jieba 的用户词典是进程级全局状态，重复加载只会让词典越堆越大
# （同一个词被加载两次不会报错，但会拖慢分词），所以用标志位保证只加载一次。
_DICTS_LOADED = False
_LOADED_EXTRA: list[str] = []


def load_dictionaries(extra_paths=()) -> list[str]:
    """加载内置种子词典 + 使用者自备词典。幂等：同一路径只加载一次。

    参数 extra_paths：额外的词典文件路径（jieba 用户词典格式：词语 词频 词性）。
                      目录也接受，会加载目录下所有 .txt。
    返回：本次真正加载成功的路径列表（已加载过的不会重复返回）。

    为什么要给使用者留这个口子：
      别人把**自己的**笔记文件夹拖进来时，里面是医疗、法律、教育词，不是技术词。
      内置词典一条也用不上，硬编码只会帮倒忙。所以他们必须能塞自己的词典，
      而不是来改这个仓库的源码。

    为什么不在这里读 kb_settings.json：
      本模块要能独立测试（不依赖用户目录、不依赖任何配置文件的存在）。
      谁负责建库，谁就把配置读出来传进来——依赖方向从配置指向分词，而不是反过来。
    """
    global _DICTS_LOADED

    pending: list[str] = []
    if not _DICTS_LOADED:
        pending.append(str(BUILTIN_DICT))
    for item in extra_paths:
        path = Path(item)
        if path.is_dir():
            pending.extend(str(p) for p in sorted(path.glob("*.txt")))
        else:
            pending.append(str(path))

    loaded: list[str] = []
    for name in pending:
        if name in _LOADED_EXTRA:
            continue
        if not Path(name).is_file():
            # 词典文件找不到时**不静默跳过**：使用者以为配了词典却没生效，
            # 排查成本远高于这里直接报错。
            raise FileNotFoundError(f"词典文件不存在：{name}")
        jieba.load_userdict(name)
        _LOADED_EXTRA.append(name)
        loaded.append(name)

    _DICTS_LOADED = True
    return loaded


def _ensure_dicts_loaded() -> None:
    """首次分词前把内置词典装上（懒加载，避免 import 时就做文件 IO）。"""
    if not _DICTS_LOADED:
        load_dictionaries()

# ============== 词性白名单 ==============
# key = jieba 的词性标注，value = 这个标注在中文里叫什么（写清楚，否则半年后没人看得懂）。
#
# 只收**名词性**词性。这是本模块的定位决定的：产出的每个词最终会变成一张枢纽页的标题，
# 而枢纽页是"某个名称的说明页"——「微服务」「Docker」「浦发银行」都成立，
# 「改造」「接入」「统一」都不成立（没有一个叫《改造》的词条）。
#
# 这里**刻意不收 v（动词）**。曾经收过，理由是"jieba 把「告警」标成 v"——
# 那个理由是错的：把动词放进白名单，等于用一条宽松规则去盖住"词性标错"这一个事实，
# 代价是所有动作词都变成候选页。正确做法是把「告警」这类词写进用户词典并标成名词，
# 让分词器一开始就切对（见 dict/domain_terms.txt）。
KEEP_FLAGS = {
    "n": "名词",
    "nz": "专有名词",
    "vn": "动名词",       # 「部署」「迁移」「治理」：动作的名词化形式，能作为名称单独成页
    "eng": "英文词",      # Docker / Kubernetes / API
    "nr": "人名",         # jieba 把人名/地名/机构名标成独立词性，不归到 n 里
    "ns": "地名",
    "nt": "机构名",
    "nrt": "音译人名",
}

# ============== 停用词 ==============
# 这些词词性上是名词，但作为"概念"毫无意义：它们几乎出现在每一篇里，
# 建出来的页面只会是「系统：系统是一个系统」这种废话。
#
# 注意这份表只放**通用词**，不放行业词。像「平台」「服务」「数据」这类词
# 在具体企业里可能是真概念（"数据中台"），所以保留，交给后续精筛判断。
STOPWORDS = frozenset("""
系统 进行 相关 情况 问题 方面 内容 方式 方法 过程 结果 影响 作用 部分 时候 时间
工作 项目 任务 需求 目标 计划 情况 状态 条件 环境 基础 能力 水平 程度 范围 规模
一些 一定 一般 一切 各种 各自 各个 整个 全部 所有 其他 其它 其中 本身 自己 大家
我们 你们 他们 它们 这个 那个 这些 那些 这样 那样 这里 那里 这时 那时 什么 怎么
为什么 如何 怎样 是否 可以 需要 应该 必须 能够 可能 已经 正在 曾经 目前 现在 之前
之后 之间 以上 以下 以来 以后 以前 由于 因为 所以 但是 而且 并且 或者 还是 如果
虽然 然后 于是 因此 从而 以及 除了 关于 对于 通过 根据 按照 依据 针对 利用 使用
采用 实现 完成 提供 支持 存在 具有 属于 位于 成为 作为 包括 包含 分为 分别 主要
重要 关键 核心 基本 具体 实际 有效 明显 比较 非常 特别 尤其 更加 更多 最好 例如
比如 等等 等 及 与 和 或 而 则 就 也 都 很 更 最 又 再 还 只 仅 已 未 不 没 无
一是 二是 三是 首先 其次 最后 总之 综上 上述 下表 下图 如图 如下 如表
统一 全面 整体 全体 综合 初步
""".split())

# 说明 1：这里不需要再单独维护"动词停用词"。
#   早期放开了 v，于是被迫再列一张表去挡「采用/通过/实现」；现在 v 已从白名单移除，
#   这类词连候选都进不来。规则少一条，出错的机会就少一处。
#
# 说明 2：为什么还要写「统一/全面/整体」这几个 vn。
#   vn（动名词）要保留，因为「部署」「迁移」「治理」确实能当名称。
#   但 vn 里也混着纯修饰词——「统一告警系统」的「统一」不是名称。
#   这类词没有规律可循，只能在停用词里逐个点名；这也是 vn 白名单要付的代价。

# ============== 关于"要不要把相邻名词拼起来" ==============
# 有过一版：相邻两个名词性词拼成一个候选（想让词典没收录的词也能成型）。
# 实测后删掉了，因为它制造的错词比救回的词多：
#   「微服务架构」  -> 「微服务架构」（把真正的两个概念粘成一个）
#   「统一告警系统」-> 「统一告警」  （把修饰词和名词粘成一个）
#   「架构，部署」  -> 「架构部署」  （跨标点的伪相邻）
#
# 根本原因：**合并是猜测，而猜测缺少证据**。T2 只看到两段文字挨在一起，
# 看不出它们是不是一个词。真正的证据是"这两个词反复一起出现"——那是 T3 的事
# （按词聚合时统计 n-gram 的共现频次与紧密度），有统计支撑再合并才对。
# 所以 T2 的立场是：**已知词靠词典切准，未知词就先切开，交给 T3 用频次判定**。

# 最短词长：单字词几乎全是噪音（"的""是""大"），而且单字概念极少。
# 例外留给英文（API、UI、IO 这类两三个字母的缩写确实算术语），所以英文单独判。
MIN_CJK_LEN = 2
MIN_ENG_LEN = 2

# 英文字符串最长：超过这个长度基本不是术语，而是哈希 / base64 片段。
# 实测踩过的坑：一篇带图片的笔记抽出来 "S6cfJdOPkunHyXTj5Lpx8l04"（24 字符）这种词，
# 出现 139 次——它是图片文件名的 base64 片段，被词频过滤完全拦不住，只能按长度卡掉。
MAX_ENG_LEN = 28
# 英文字符串里允许出现的数字个数上限：GPT4 / S3 / HTTP2 是术语，
# "xsec9f2a8b" 这种混了三个以上数字的是编码片段。
MAX_ENG_DIGITS = 3

# ============== 非正文内容的剥离规则 ==============
# 这些不是"语义判断"，而是把 Markdown 里的**非文字内容**摘掉再分词——
# 否则图片链接、base64 图片、URL 会被 jieba 切成 webp / image / base64 / li 这类假词，
# 而且频次高得离谱（实测 webp 277 次、base64 132 次），足以污染整个候选表。
#
# 顺序有讲究，不能调换：
#   0. 先剥文件头 frontmatter（元数据里也有 URL 和数字，后面几条会把它拆得七零八落）
#   1. 再剥 base64 图片（它内部含 "image" 字样，先处理才不会残留半截）
#   2. 再剥 Markdown 链接/图片的括号部分（保留链接文字，只丢 URL）
#   3. 最后剥裸 URL
_NON_PROSE_PATTERNS = (
    # 文件头的 YAML frontmatter：抓取工具写的标题/作者/点赞数/标签等元数据。
    # 必须放在第一条：里面的「🖼️ 图片数量」「🏷️ 标签」「🆔 笔记编号」会让
    # 「图片」「标签」「笔记」「作者」变成全库高频词——实测「图片」排到第 3（201 次），
    # 上下文全是 `"编辑于 05-19" ❤️ 点赞: "1708"` 这种，把真概念挤出前排。
    # 只匹配文件开头（\A），正文中间的 --- 分隔线不受影响。
    re.compile(r"\A\s*---[ \t]*\r?\n.*?\r?\n---[ \t]*\r?\n", re.DOTALL),
    # Markdown 图片整条剥掉（含 alt 与 url）：![图片3](data:image/png;base64,...)
    # 必须在剥 base64 **之前**做。反过来的话 base64 先被换成空格，
    # 留下 `![图片3`（右括号丢了），后面的「]()」规则匹配不上，
    # 于是「图片」靠 alt 文本拿到 139 次、挤进全库前 4。
    re.compile(r"!\[[^\]\n]{0,100}\]\([^)]*\)"),
    # data:image/png;base64,iVBORw0KGgo...  一直到空白或引号为止
    re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=\s]+", re.IGNORECASE),
    # ![图](url) / [文字](url) 里的括号部分；链接文字保留
    re.compile(r"\]\(\s*[^)\s]*(?:\s+\"[^\"]*\")?\s*\)"),
    # 裸链接 https://... 与 www....
    re.compile(r"https?://[^\s)>\]]+", re.IGNORECASE),
    re.compile(r"www\.[^\s)>\]]+", re.IGNORECASE),
    # HTML 标签与属性：<img src="..."> 这类
    re.compile(r"<[^>]{1,500}>"),
    # 带扩展名的文件名：截图.webp / 报告.pdf。整串丢掉，否则会切出 "webp" 这种假词
    # （实测 "webp" 出现 144 次，全部来自图片文件名）。
    re.compile(r"[^\s()\[\]]{1,200}\.(?:webp|png|jpe?g|gif|bmp|svg|mp4|mov|pdf|zip|"
               r"docx?|xlsx?|pptx?|json|csv)\b", re.IGNORECASE),
    # 采集工具加的固定分节标题（正文骨架，不是用户写的内容）。
    # 为什么要剥：20 篇笔记每篇都有「## 🖼️ 图片」「## 🔍 图片文字」，
    # 于是「图片」拿到 180 次、排到全库第 2，把真概念挤下去。
    # 只剥标题行本身，标题下面的内容（OCR 文字）照常保留。
    re.compile(r"^#{1,6}[ \t]*📝[ \t]*正文[ \t]*\r?$", re.MULTILINE),
    re.compile(r"^#{1,6}[ \t]*🔍[ \t]*图片文字[ \t]*\r?$", re.MULTILINE),
    re.compile(r"^#{1,6}[ \t]*🖼\ufe0f?[ \t]*图片[ \t]*\r?$", re.MULTILINE),
    # 装饰分隔线（===== / -----）：纯粹占位置，会挤进上下文片段里
    re.compile(r"^[ \t]*[=\-]{4,}[ \t]*\r?$", re.MULTILINE),
)


def strip_non_prose(text: str) -> str:
    """剥掉 Markdown 里的非文字内容（图片数据、URL、HTML 标签），只留可读文本。

    参数 text：原始 Markdown。
    返回：剥离后的文本（可能明显变短，这是正常的）。

    为什么值得单独一个函数而不是塞进 extract_terms：
      因为它对"文本内容"是有损的，将来如果有人想看清洗前后的差异，得能单独调它。
      同时这也让单元测试能直接断言"base64 不会漏成候选词"。
    """
    if not text:
        return ""
    for pattern in _NON_PROSE_PATTERNS:
        text = pattern.sub(" ", text)
    return text


def _is_useful(token: str, flag: str) -> bool:
    """判断一个分词结果是否值得作为候选词。

    参数 token：分词得到的词；
    参数 flag：jieba 给的词性标注。
    返回 True 表示保留。

    规则（按执行顺序，任何一条命中就丢）：
      1. 词性不在白名单里 → 丢（动词/形容词/副词/助词都不是名称）
      2. 去空白后为空 → 丢
      3. 纯数字 / 纯符号 → 丢（"2025""1.5""——"）
      4. 命中停用词 → 丢
      5. 太短 → 丢（中文 <2 字，英文 <2 字母）
    """
    if flag not in KEEP_FLAGS:
        return False
    word = token.strip()
    if not word:
        return False
    # 有没有"有意义字符"：中文或拉丁字母。纯数字、纯符号、纯标点都没有。
    if not any("\u4e00" <= ch <= "\u9fff" or ch.isalpha() for ch in word):
        return False
    if word in STOPWORDS:
        return False
    if flag == "eng":
        # 英文按字母数判长：AI / PR / API 这类缩写是术语，别用中文的 2 字标准套
        if len(word) > MAX_ENG_LEN:
            return False
        if sum(ch.isdigit() for ch in word) > MAX_ENG_DIGITS:
            return False
        return sum(ch.isalpha() for ch in word) >= MIN_ENG_LEN
    return len(word) >= MIN_CJK_LEN


def extract_terms(text: str) -> list[str]:
    """从一段正文里抽出候选词。

    参数 text：Markdown 正文（或任意中文文本）。
    返回：候选词列表，**保留重复出现**，保持原有顺序。

    为什么不去重、不做词频过滤：
      词频是 T3 聚合要用的信号（出现一次的很可能只是噪音，出现 189 次的几乎肯定是概念）。
      在抽取阶段就把重复抹掉，聚合阶段就再也算不出频次了。
      这就是"各阶段只做自己那件事"的代价与收益：抽取只管捞，聚合才管数。

    为什么要先剥非正文内容：
      jieba 会把图片链接、base64 图片、URL 切成 webp / image / li 这种假词，且频次极高
      （实测 webp 277 次），会污染整个候选表。strip_non_prose 只摘非文字部分，
      不碰任何正文语义——这是唯一一处预处理。

    为什么要先装词典：
      分词器不认识领域词，切出来的就不是名称而是碎片（「微服务」→「微 + 服务」）。
      词典一装，这些词第一次就能切对。**不在这里猜着合并**，理由见上方那段注释。

    为什么单字一律不收：
      单字几乎不能独立成为枢纽页标题，「微」「化」「置」都是碎片。
      它们的正解是进词典、让分词器把整词切出来，而不是让程序把碎片拼回去。
    """
    if not text:
        return []

    # 词典必须在分词之前装好：jieba 的分词结果依赖词典，装晚了这一次就切错了。
    _ensure_dicts_loaded()

    terms: list[str] = []
    for word, flag in pseg.cut(strip_non_prose(text)):
        word = word.strip()
        if _is_useful(word, flag):
            terms.append(word)
    return terms


def extract_file_terms(path: str | Path) -> list[str]:
    """读一个 Markdown 文件并抽候选词。

    参数 path：文件路径。
    返回：候选词列表；文件读不出来时抛 OSError（不吞异常——静默返回空列表
          会让"某篇笔记没被抽到"这种问题一直藏着）。
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return extract_terms(text)


def _main(argv: list[str]) -> int:
    """命令行入口：手工检查抽取效果用。

    用法：
        python -m kb_ingest.candidates --file "WiKi/知识/Docker.md"
        python -m kb_ingest.candidates --dir  "E:/Obsidian Vault/小红书" --top 30
    """
    import argparse
    from collections import Counter

    parser = argparse.ArgumentParser(description="本地候选词抽取（不调用任何模型）")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--file", help="单个 Markdown 文件")
    target.add_argument("--dir", help="Markdown 目录（递归）")
    parser.add_argument("--top", type=int, default=20, help="打印出现最多的前 N 个词")
    args = parser.parse_args(argv)

    started = time.time()
    if args.file:
        files = [Path(args.file)]
    else:
        files = sorted(Path(args.dir).rglob("*.md"))

    counter: Counter = Counter()
    total = 0
    for path in files:
        try:
            words = extract_file_terms(path)
        except OSError as exc:
            print(f"[跳过] {path}：{exc}", file=sys.stderr)
            continue
        total += len(words)
        counter.update(words)

    elapsed = time.time() - started
    print(f"文件数：{len(files)}")
    print(f"候选词总数（含重复）：{total}")
    print(f"不同词数：{len(counter)}")
    print(f"耗时：{elapsed:.2f} 秒")
    print("出现最多：")
    for word, count in counter.most_common(args.top):
        print(f"  {count:5d}  {word}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
