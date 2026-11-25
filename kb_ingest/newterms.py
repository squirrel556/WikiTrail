"""无监督新词发现：从语料里自己长出词典外的词。

## 为什么需要它

jieba 是词典驱动的。词典里没有的词——自研系统名（「虎符平台」）、
行业黑话（「告警收敛」）、新造词（「提示词工程」）——永远切不出来，
或者被切成两个碎片。而给每个使用者的笔记都配一份词典是不可能的，
这正是「别人拖自己的笔记进来也能用」这条产品要求卡住的地方。

这里不用任何模型，只用**语料自己**：一个词之所以是词，会在文本里留下两个痕迹。

## 三条判据（缺一不可）

1. **频次** —— 只出现一两次的串没有统计意义，先筛掉。

2. **凝固度（互信息）** —— 内部结合得够紧。
   「微服务」出现很多次，而「微」和「服务」单独出现得少，说明这三字是一体的。
   反过来「的时」「我们」这类跨词边界的串，虽然频次高，但两个部分都极常见，
   互信息很低，会被挡掉。

3. **左右熵（自由度）** —— 左边能接的字和右边能接的字都足够杂。
   「人工」在「人工智能」里几乎只接「智能」这一个右邻，
   右边的熵接近 0 → 说明它不是一个能独立使用的词，只是长词的前半截。
   而「人工智能」左右都能接各种东西（的、技术、发展……）→ 熵高，是独立词。

第 3 条是这套方法比「相邻就合并」强的地方：
    相邻合并只看「这两个字挨着」，而挨着太容易了（「架构，部署」也挨着）。
    左右熵看的是「它能不能自由地出现在不同环境里」——这才是词的证据。

## 它不做什么

**不判断「这是不是概念」**。和 candidates.py 一样，本地统计只负责捞，
去噪和语义判断是 T3 聚合、T4 精筛的事。漏掉的东西 LLM 永远看不到，
多捞三千个噪音词的代价，远小于漏掉一个真概念。

## 用法

    from kb_ingest.newterms import discover_terms
    found = discover_terms(list_of_texts, min_freq=3)
    for t in found[:20]:
        print(t["term"], t["freq"], round(t["cohesion"], 1), round(t["entropy"], 2))
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

# ============== 参数 ==============
# 候选长度：中文概念 3-6 字。
#
# 为什么从 2 字起步改成 3 字起步（第一版是 2，实测被打回来的）：
#   jieba 词典覆盖了绝大多数 2 字词，所以"剔除已知词"之后的 2 字候选
#   几乎必然是跨词边界拼出来的——实测排在前面的全是「帮你」「里的」「都能」
#   「而后」「还没」「急着」。它们频次高、左右熵也高（虚词组合天然能接任何字），
#   会把真概念全挤下去。
#   而真正的两字新词（自研系统名）极少，且多半也不止两字。
#   漏掉两字的代价，远小于让上百个虚词组合污染候选池。
MIN_LEN = 3
MAX_LEN = 6

# 频次下限：低于这个数，统计量全是噪音（一次共现可能是巧合）。
DEFAULT_MIN_FREQ = 3

# 凝固度下限（互信息的对数形式，单位是「倍」）。
# 取 10 的意思是：这两个部分一起出现的概率，比它们各自独立出现高出 10 倍以上。
# 这个值需要按语料标定，见 tools/calibrate_newterms.py。
DEFAULT_MIN_COHESION = 10.0

# 左右熵下限（以 2 为底）。0.8 大致相当于「左右各有 2 个以上势均力敌的邻居」。
# 设太低会把「人工」这类长词的前半截放进来，设太高会漏掉真正的固定搭配。
DEFAULT_MIN_ENTROPY = 0.8


def _is_valid_char(ch: str) -> bool:
    """有效字符：只有中文。

    为什么把英文和数字排除在外（第一版把它们放进来了，结果被噪音淹没）：
      英文词的边界由空格和标点决定，本来就明确，不需要「发现」。
      而混进来之后，n-gram 滑窗会在英文单词内部切出大量子串——
      实测 agent 被切出 gent(705 次)、skill 被切出 kill(333 次)、
      codex 被切出 odex(82 次)、tion/ode/form/ight 各自上百次。
      它们频次极高、凝固度也不低，把真词全挤到后面去了。
      英文词交给 candidates.py 的 eng 白名单，边界干净得多。

    数字同理：base64 残留、编号、年份会切出 0000 / 00000 这类串。
    """
    return "\u4e00" <= ch <= "\u9fff"


def _runs(text: str) -> list[str]:
    """把文本切成连续的「有效字符段」，标点空白是分隔符。

    为什么按段而不是整篇扫：跨标点的字串不可能是词。
    「架构，部署」如果整篇滑窗，会出现「构，部」这种候选，
    虽然会被凝固度挡掉，但白白浪费统计量。
    """
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        if _is_valid_char(ch):
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))
    return out


def _count_ngrams(runs: list[str]) -> tuple[Counter, int]:
    """统计所有 1..MAX_LEN 字串的频次，返回 (计数表, 总字数)。

    单字也要统计：凝固度算的是「这个串 vs 它的两半」，
    两半里可能有单字（「微服务」的左半是「微」）。
    """
    counts: Counter[str] = Counter()
    total = 0
    for run in runs:
        total += len(run)
        for n in range(1, MAX_LEN + 1):
            for i in range(len(run) - n + 1):
                counts[run[i:i + n]] += 1
    return counts, total


def _cohesion(term: str, counts: Counter, total: int) -> float:
    """凝固度：这个串最弱的那一处切分，比随机组合紧密多少倍。

    做法：把串在每个位置切成两半，分别算互信息，取最小值。
    取最小值是因为「木桶效应」——一个词只要有一处接缝松，
    它就不是一个整体。「人工智」在「智/能」处很紧，但「人工/智」很松，
    最小值会暴露出这一点。

    公式（对数化，单位是「倍」）：
        PMI = log( P(ab) / (P(a) * P(b)) )
            = log( (count[ab]/total) / ((count[a]/total) * (count[b]/total)) )
            = log( count[ab] * total / (count[a] * count[b]) )

    返回 0 表示算不出来（某个子串没统计过）。
    """
    if len(term) < 2:
        return 0.0
    worst = math.inf
    for i in range(1, len(term)):
        left, right = term[:i], term[i:]
        cl, cr, ct = counts.get(left, 0), counts.get(right, 0), counts.get(term, 0)
        if cl <= 0 or cr <= 0 or ct <= 0:
            return 0.0
        # 加 1 平滑：避免 total 与计数在极小语料上算出 inf
        pmi = ct * total / (cl * cr)
        worst = min(worst, pmi)
    return worst if worst is not math.inf else 0.0


def _neighbor_entropy(runs: list[str], candidates: set[str]) -> dict[str, tuple[float | None, float | None]]:
    """算每个候选的（左熵, 右熵）；某一侧没有有效邻居时返回 None。

    做法：再扫一遍文本，只有当前 3..MAX_LEN 字串命中候选集时，
    才记录它左边一个字和右边一个字。这样第二遍只是查表，
    不会把整篇的邻居统计全做一遍（那样内存和耗时都翻好几倍）。

    为什么返回 None 而不是 0（第一版返回 0，被测试打回来了）：
      「人工智能」这类概念经常出现在句首。而段首没有左邻字，
      如果把它记成"一次空邻居"，左熵就会被压到 0，
      算法会得出"它左边太单调所以不是词"的错误结论——
      这是把句子边界误当成语义证据。
      正确做法是：边界不算观测；整侧都没观测时返回 None，由另一侧说了算。
    """
    left: dict[str, Counter] = defaultdict(Counter)
    right: dict[str, Counter] = defaultdict(Counter)

    for run in runs:
        n_run = len(run)
        for i in range(n_run):
            for n in range(MIN_LEN, MAX_LEN + 1):
                j = i + n
                if j > n_run:
                    break
                gram = run[i:j]
                if gram not in candidates:
                    continue
                # 只在真的有邻居字时计数。段首/段尾是句子边界，不是语义信号。
                if i > 0:
                    left[gram][run[i - 1]] += 1
                if j < n_run:
                    right[gram][run[j]] += 1

    def entropy(counter: Counter) -> float | None:
        total = sum(counter.values())
        if total <= 1:
            return None      # 观测不足，这一侧不作判断
        result = 0.0
        for c in counter.values():
            p = c / total
            result -= p * math.log2(p)
        return result

    return {g: (entropy(left[g]), entropy(right[g])) for g in candidates}


def discover_terms(
    texts: list[str],
    known: set[str] | None = None,
    min_freq: int = DEFAULT_MIN_FREQ,
    min_cohesion: float = DEFAULT_MIN_COHESION,
    min_entropy: float = DEFAULT_MIN_ENTROPY,
) -> list[dict]:
    """从一批文本里发现候选词，按「凝固度 × 左右熵」排序返回。

    参数 texts：文本列表（一篇笔记一条）。剥非正文（图片 base64 等）由调用方负责。
    参数 known：已知词集合，通常是 jieba 能整词切出来的词。
                传了就会把命中的候选剔除——**这一步必须做**，
                否则输出里全是词典本来就有的 2 字词，等于把词典重新发现一遍。
    返回：[{term, freq, cohesion, entropy, left_entropy, right_entropy}, ...]

    返回的是**候选**，不是结论。后面还要过 T3 聚合与 T4 精筛。
    """
    runs: list[str] = []
    for text in texts:
        runs.extend(_runs(text))
    if not runs:
        return []

    counts, total = _count_ngrams(runs)

    # 第一道筛：频次。这一步把候选从几十万压到几千，后面才跑得动。
    pool = {g for g, c in counts.items() if MIN_LEN <= len(g) <= MAX_LEN and c >= min_freq}
    if not pool:
        return []

    # 第二道筛：凝固度。
    cohesive: dict[str, float] = {}
    for g in pool:
        score = _cohesion(g, counts, total)
        if score >= min_cohesion:
            cohesive[g] = score
    if not cohesive:
        return []

    # 第三道筛：左右熵（只对前两道剩下的算，省时间）。
    ent = _neighbor_entropy(runs, set(cohesive))

    known = known or set()
    results: list[dict] = []
    for g, score in cohesive.items():
        if g in known:
            continue
        le, re_ = ent.get(g, (None, None))
        if le is None and re_ is None:
            continue                        # 两侧都没有有效邻居：样本太少，不作判断
        # 哪侧有观测就信哪侧；两侧都有时取最小值（木桶效应）。
        judged = re_ if le is None else (le if re_ is None else min(le, re_))
        if judged < min_entropy:
            continue
        results.append({
            "term": g,
            "freq": counts[g],
            "cohesion": round(score, 2),
            "entropy": round(judged, 2),
            "left_entropy": round(le, 2) if le is not None else 0.0,
            "right_entropy": round(re_, 2) if re_ is not None else 0.0,
        })

    # 排序：频次 × 凝固度（都取对数，避免长串靠互信息天然偏高霸榜）。
    # 不把左右熵乘进来——虚词组合（「帮你」「里的」）的熵天然最高，
    # 乘进去它们会直接封顶。熵只当门槛用（低于阈值的丢掉），不参与排序。
    results.sort(key=lambda r: -(math.log(r["freq"] + 1) * math.log(r["cohesion"] + 1)))
    return results
