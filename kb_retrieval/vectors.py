# -*- coding: utf-8 -*-
# ============== 模块名称：vectors（实体向量：把页面名字变成可比较的数值）==============
# 模块名由来：vector = 向量。给每个实体（正名 + 全部别名）算一个向量，
# 用来兜住"用户说的词和库里的词不一样"这种情况。
#
# 它在整条链路里的位置（只有这一件事）：
#   精确匹配和包含匹配都落空时，才用向量找候选；向量**只找候选，不提供证据**。
#   这一点和库里那条红线一致：枢纽页只用来导航，永远不进证据池。
#
# 三个硬约束（用户定的，都有理由）：
#   1. **两字以下的词不做向量**——「序列」「权重」这类泛词跟任何问题都有 0.6 的相似度，
#      放进来只会把真正的候选挤掉；
#   2. **相对阈值**：Top1 得分高但 Top2 紧跟其后时，说明模型分不清，这时要么都交出去、
#      要么都不交，不能赌 Top1；
#   3. **复用同一个 embedding 模型**（kb_vector.embed_texts）：模型不同，余弦相似度没有意义。
#
# 为什么不建 Qdrant 集合：
#   223 个实体，一次矩阵乘法不到 1 毫秒。建集合要管生命周期、增量同步、目录锁，
#   复杂度远超收益。等实体上万再说。

from __future__ import annotations

import hashlib
import re

import numpy as np

# 英文词提取：用于判断"这段查询里有没有值得走向量的英文词"（见 _is_searchable）。
_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]+")

# 查询词的最小长度门槛：中文 2 字、英文 3 字母。
# 英文门槛更高是因为 "AI""ML" 这种两字母缩写和大批实体都沾边。
MIN_CJK_LEN = 2
MIN_ASCII_LEN = 3

# 绝对下限：余弦低于这个值，说明八竿子打不着，直接空手回去。
# 2026-11-21 由 0.55 调到 0.50：开发集实测发现「AI 自己拆任务」→智能体(0.520)、
# 「一本正经编造事实」→幻觉(0.530) 明明排第 1 却被 0.55 拦掉。0.50 能放行这类正确候选，
# 同时「量子纠缠/红烧肉」等库外问题仍是 0 候选，不会误命中（开发集 4/4 通过）。
MIN_SCORE = 0.50

# 相对阈值：只保留得分达到 Top1 这个比例的候选。
# 0.93 的含义——Top1=0.80 时，0.744 以上的都算"分不清"，一起交给决策模型；
# 低于这个比例的说明明显更差，没必要占候选名额。
RELATIVE_CUTOFF = 0.93


def _is_searchable(query: str) -> bool:
    """判断一段查询文本值不值得走向量（过短/纯符号的会污染候选）。

    2026-11-25 修订：**解除"必须含中文"的限制**。原来的门槛来自旧模型
    `bge-small-zh-v1.5`（512 维奇纯中文词表）：那时 `LLM`/`Git`/`NovaForge`
    会被切成同一个 unknown token，编码出**完全相同**的向量（两两余弦 1.000），
    一查英文就满屏假匹配。现在换成 1024 维多语言模型（fastembed，ENTITY 向量
    就是这个模型建的），实测 `LLM` vs `Git` = 0.085、`LLM` vs `NovaForge` = 0.036，
    英文之间已经能区分，那条禁令只剩副作用：库里 83 个英文实体（Git/Redis/
    LangGraph/MCP…）只能靠别名精确匹配，用户说「那个向量数据库」还能靠中文，
    但词项里出现「LLM」这种纯英文词时向量路直接弃权。

    现在的规则：中文 ≥2 字，或含 ≥3 个字母的英文词（MIN_ASCII_LEN）。
    为什么英文要 3 个字母：`AI`/`ML` 这种两字母缩写和几十个实体都沾边，
    交给别名表精确匹配比向量模糊匹配靠谱。
    """
    q = query.strip()
    if not q:
        return False
    cjk = sum(1 for ch in q if "\u4e00" <= ch <= "\u9fff")
    if cjk >= MIN_CJK_LEN:
        return True
    # 纯英文/中英混排：只要有一个像样的英文词就值得查（不是单个字母）
    return any(len(w) >= MIN_ASCII_LEN for w in _ASCII_WORD_RE.findall(q))


def _page_texts(db_path) -> tuple[list, list, str]:
    """从索引表读出每页要编码的文本，返回 (名字列表, 文本列表, 摘要指纹)。

    为什么单独抽出来（W15）：增量判断要用「同一套文本算出来的指纹」比对，
    如果判断逻辑自己再拼一遍文本，两处拼法一旦分叉，指纹就永远对不上、
    每次构建都误判成「变了」——所以编码与判定必须共用这一个函数。

    指纹只覆盖文本内容，不含库路径与时间：笔记和综述没变，指纹就不变。
    """
    import json

    from kb_ingest.index_table import connect

    conn = connect(db_path)
    try:
        # W13：W5 之前建的旧库没有 summary 列，先探测再决定取不取（与 navigator._load_page 同款手法）
        has_summary = any(r["name"] == "summary" for r in conn.execute("PRAGMA table_info(pages)"))
        sql = "SELECT canonical, aliases, definition" + (", summary" if has_summary else "") + " FROM pages"
        rows = conn.execute(sql).fetchall()
    finally:
        conn.close()
    if not rows:
        return [], [], ""

    names = [r["canonical"] for r in rows]
    texts = []
    for r in rows:
        aliases = json.loads(r["aliases"] or "[]")
        # 把定义也拼进去，而不是只编码名字（实测有效）：
        #   只编码「智能体」三个字时，查「那个能自己干活的AI」相似度不到 0.5，召回失败；
        #   拼上「能自主规划、调用工具并执行任务」之后，语义对得上了。
        #   名字负责"叫什么"，定义负责"是什么"，两者都要。
        # W20 批 4：综述改成"它是什么"的一句话定义后，编码不再拼 definition——
        #   两者说的是同一件事，拼在一起只是把同一句话稀释两遍，反而压低相似度。
        #   summary 缺失的页（单来源页按设计不写综述、W4 之前的旧库）退回 definition：
        #   只编码名字是实测失败的写法（见上），缺定义句时 definition 就是最近的替代。
        summary = r["summary"] if "summary" in r.keys() else ""
        body = (summary or "").strip() or r["definition"]
        texts.append(page_encoding_text(r["canonical"], aliases, body))
    return names, texts, _digest_of(texts)


def page_encoding_text(canonical: str, aliases: list, body: str) -> str:
    """拼装一个页面的编码文本（正名 + 别名 + 定义句）。

    W23：工具侧（tools/review_candidates.py）要按同一口径算相似度，
    必须复用这个函数而不是另写一份——两边拼法一漂移，复核清单和线上检索
    看的就不是同一个向量了。
    """
    return " ".join(filter(None, [canonical, *aliases, (body or "").strip()]))


def _digest_of(texts: list) -> str:
    """把编码文本折成一个短指纹（sha256 前 16 位）。"""
    h = hashlib.sha256("\n".join(texts).encode("utf-8"))
    return h.hexdigest()[:16]


def build(db_path, out_path) -> dict:
    """为索引表里每个页面算一个向量，存成 .npz。

    参数 db_path：索引库（pages 表提供正名与别名）；
    参数 out_path：向量文件路径（和索引库放一起，都在笔记库外）；
    返回：{"entities": N, "dim": D}。

    为什么把正名和别名拼成一句再向量化：
      只算正名的话，「LLM」这个词根本不在向量里；拼上别名后，
      查询「LLM」和这条向量的相似度才高得起来。

    W15：除了 names/matrix，还写一条 digest（编码文本指纹）。
      没有它的时候，「页数没变就不重建」的增量判断只看文件在不在，
      综述重写了、npz 却还是旧编码——路 B（综述语义匹配）拿旧向量比新问题，
      静默失准且看不出来。有了 digest，增量判断可以只认内容。
    """
    from kb_vector import embed_texts

    names, texts, digest = _page_texts(db_path)
    if not names:
        return {"entities": 0, "dim": 0}

    matrix = np.asarray(embed_texts(texts), dtype=np.float32)
    np.savez(
        out_path,
        names=np.array(names, dtype=object),
        matrix=matrix,
        digest=np.array(digest),
        allow_pickle=True,
    )
    return {"entities": len(names), "dim": int(matrix.shape[1])}


def current_digest(db_path) -> str:
    """算索引库「此刻应该对应的向量指纹」：只读库、不写盘、不调用模型。"""
    return _page_texts(db_path)[2]


def stored_digest(path) -> str:
    """读 npz 里记下的指纹；老文件（W15 之前）没有这条 → 返回空串，视为过期。"""
    try:
        data = np.load(path, allow_pickle=True)
        if "digest" not in data:
            return ""
        value = data["digest"]
        if getattr(value, "shape", None) == ():
            return str(value.item())
        return str(value)
    except (OSError, KeyError, ValueError):
        return ""


def ensure_fresh(db_path, out_path=None) -> bool:
    """保证向量文件与索引库内容一致，返回是否真的重建过。

    参数 db_path：索引库；参数 out_path：向量文件，默认与索引库同目录的 entity_vectors.npz。

    这个函数就是「页数没变就跳过重建」那个 bug 的修法（W15）：
      旧判断只看 vp.exists()——文件在就永不重建。综述重写后页数不变，
      npz 仍是老编码，路 B 拿旧向量对新问题，失准且无声。
      现在改成比对 digest（编码文本指纹）：内容没变才跳过，变了就重建。
      代价是每次调用读一遍 pages 表算指纹（223 行，毫秒级），不调用模型。
    """
    from pathlib import Path

    p = Path(out_path) if out_path else Path(db_path).with_name("entity_vectors.npz")
    want = current_digest(db_path)
    if not want:
        return False
    if p.exists() and stored_digest(p) == want:
        return False
    result = build(db_path, p)
    return bool(result.get("entities"))


def load(path):
    """读回向量文件，返回 (名字列表, 矩阵)。"""
    data = np.load(path, allow_pickle=True)
    return [str(x) for x in data["names"]], data["matrix"]


def search(
    query: str,
    names: list,
    matrix,
    *,
    top_k: int = 8,
    min_score: float = MIN_SCORE,
    relative: float = RELATIVE_CUTOFF,
) -> list:
    """按语义相似度找候选，返回 [(正名, 得分)]。

    参数 query：用户说法（不是页面名）；
    参数 names / matrix：load() 的产出；
    参数 top_k：最多几个；
    参数 min_score：绝对下限；
    参数 relative：相对 Top1 的比例下限。

    为什么两级阈值都要：绝对分挡"完全不相关"，相对分挡"模型自己也分不清"。
    只留绝对分的话，一个 0.78、一个 0.77 时会把两个都当候选，其实模型没把握；
    只留相对分的话，两个都只有 0.2 时也会挑一个出来，等于硬凑。
    """
    from kb_vector import embed_texts

    if not names or not _is_searchable(query):
        return []

    qv = np.asarray(embed_texts([query])[0], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(qv) + 1e-9)
    sims = (matrix @ qv) / (norms + 1e-9)

    order = np.argsort(-sims)[: max(top_k, 1)]
    top1 = float(sims[order[0]])
    if top1 < min_score:
        return []
    cutoff = max(min_score, top1 * relative)
    return [(names[i], float(sims[i])) for i in order if sims[i] >= cutoff]

def search_batch(
    queries,
    names: list,
    matrix,
    *,
    top_k: int = 8,
    min_score: float = MIN_SCORE,
    relative: float = RELATIVE_CUTOFF,
) -> list:
    """一次编码多条查询，再各算一次余弦。返回与 queries 等长的 [[(正名, 得分), ...], ...]。

    为什么要批量（2026-11-25 实测）：逐个调 search 时每条查询都要跑一次 embedding，
    jina-v3 单条约 430ms；12 个词项就是 5.2 秒，全耗在编码的固定开销上。
    批量编码把 12 条压成一次前向，总耗时降到几百毫秒——差的是十几倍。
    阈值语义与 search 完全一致（绝对下限 + 相对 Top1 比例），逐条判定。
    """
    from kb_vector import embed_texts

    out: list = [[] for _ in queries]
    if not names or not queries:
        return out

    idx = [i for i, q in enumerate(queries) if _is_searchable(q)]
    if not idx:
        return out

    vecs = np.asarray(embed_texts([queries[i] for i in idx]), dtype=np.float32)
    row_norm = np.linalg.norm(matrix, axis=1)
    for k, i in enumerate(idx):
        qv = vecs[k]
        sims = (matrix @ qv) / (row_norm * (np.linalg.norm(qv) + 1e-9) + 1e-9)
        order = np.argsort(-sims)[: max(top_k, 1)]
        top1 = float(sims[order[0]])
        if top1 < min_score:
            continue
        cutoff = max(min_score, top1 * relative)
        out[i] = [(names[j], float(sims[j])) for j in order if sims[j] >= cutoff]
    return out

