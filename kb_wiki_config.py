# -*- coding: utf-8 -*-
# ============== 模块名称：kb_wiki_config（Wiki 线专用调参桶）==============
# 2026-11-25 从 kb_config.py 迁出（检测报告 docs/notes/wiki-rag-coupling-audit.md 发现④）：
# 这些 WIKI_* 常量全部是 Wiki 线（kb_wiki 主循环）的行为参数，与 RAG 线无关，
# 原先混在 kb_config 里让两线共用一个配置文件；迁出后 kb_config 只留共享常量
#（路径/证据限额/决策与 LLM 配置键），Wiki 线调参收敛到这里，改参数不再牵动 RAG 线。

# ============== 查询停用词（W1 迁自 kb_query）==============
# WIKI_STOPWORDS：Wiki 线查询停用词（stopword = 无检索意义的虚词/疑问词）。
# 2026-11-26 从 kb_query.py 迁出（W1 票：kb_retrieval/terms.py 原先
# `from kb_query import STOPWORDS`，是 Wiki 线 import RAG 旧巨石的残留耦合）。
# 迁移前 diff 过两线副本：kb_search/query.py（RAG 线）的 STOPWORDS 在这 37 词之外
# 另收了 15 个「提问腔/指令动词」（意思/含义/定义/结合/说明/解释/注明/出处/依据/
# 根据/典型/做法/举例/简述/概述）——两线口径已分叉，按整改文档拆成两个常量：
# RAG 线用 kb_search/query.py 自己那份（更严），本文件只管 Wiki 线。
# 本集合保持 kb_query 原 37 词不动：terms 的宽松抽词口径是在它上面建+测的，
# W1 只解依赖不改行为。
WIKI_STOPWORDS = {
    "的", "了", "是", "什么", "哪些", "如何", "怎么", "怎样", "为什么", "吗", "呢",
    "和", "与", "在", "有", "请", "帮我", "一下", "这个", "那个", "是否", "介绍",
    "说说", "告诉", "我想", "知道", "请问", "或者", "还是", "可以", "应该", "需要",
    "关于", "对于", "以及", "及其", "其中", "相关", "没有", "能不能", "会不会",
}

# ============== Wiki 线行为参数（原 kb_config.py 同名迁出）==============
# WIKI_MAX_ROUNDS：目录驱动循环的最大决策轮数上限（不含最后作答轮），默认 5 轮。
WIKI_MAX_ROUNDS = 5

# WIKI_PAGES_PER_ROUND：每轮最多读取的候选页面数，默认 3。
# 读页 = 实际解析该页 Markdown 正文（不把整库正文塞给决策模型）。
WIKI_PAGES_PER_ROUND = 3

# WIKI_MAX_PAGES：单次问答累计读取页面数的硬上限，默认 10。
# 达到即强制停止扩展，答案标记「证据可能不完整」（达到上限不等于证据充分）。
WIKI_MAX_PAGES = 10

# WIKI_MAX_HOPS：双链扩展最大跳数，默认 2。
# 目录选中的初始页为第 0 跳；沿已读页面的双链扩展一次 +1 跳。
WIKI_MAX_HOPS = 2

# WIKI_CANDIDATE_LIMIT：单次交给决策模型的候选页面数上限，默认 24。
# 官方约束单请求最多 255 个选项；候选过多会稀释决策准确率，超限时先用文本预筛缩小。
WIKI_CANDIDATE_LIMIT = 24

# WIKI_ANCHOR_MAX：概念/实体锚点直达的起点页数量上限，默认 5。
# 锚点（anchor，航海「锚」，引申为固定起点）= 问题里直接命中名字的概念/实体空页，
# 命中时以它为 Wiki 查找起点沿双链扩展。命中过多说明问题覆盖面广，全部起步会让
# 候选爆炸稀释决策准确率，故按「idf(df_files) + 0.5 x log(1 + in_degree)」排序
# （见 kb_wiki._match_anchor_pages）只取前 N 个：df 越小（词越稀有）越具体，
# 入度越大（被引用越多）越核心。
WIKI_ANCHOR_MAX = 5

# WIKI_ANCHOR_MAX_TERM_LEN：锚点名词的最大长度，默认 12 字。
# 名称由来：anchor = 锚点，max term len = 词条最大长度。
# 作用：问题文本只枚举 2~12 字的子串去查 anchor_terms，避免把整句长句当词条反复查表
# （长度每增加 1 字，子串数量线性增长，12 字已覆盖全部概念/实体名）。
WIKI_ANCHOR_MAX_TERM_LEN = 12

# WIKI_ANCHOR_BACKLINK_LIMIT：单个锚点最多取回多少条「回链页」候选，默认 12。
# 名称由来：backlink = 回链（谁在正文里用 [[锚点名]] 指向锚点页），limit = 上限。
# 作用：枢纽概念（实测 Agent 锚点回链 46 条）若全量入池，会一次性吃掉候选池；
# 每锚点只取最相关的 12 条（排序依据：正文关键词命中数 -> 页面入度 -> 行号）。
WIKI_ANCHOR_BACKLINK_LIMIT = 12

# WIKI_ANCHOR_DEDUPE_RATIO：同名实体消歧的「第一名领先倍数」阈值，默认 1.5。
# 名称由来：dedupe = 去重/消歧，ratio = 倍数。作用：同一词条对应多个实体页时，
# 用各实体回链页标题/路径与问题其余关键词的匹配度打分，第一名 ≥ 第二名 1.5 倍才单选，
# 否则视为「无法确定指哪一个」，全部保留（最多 WIKI_ANCHOR_SAME_NAME_MAX 个）。
WIKI_ANCHOR_DEDUPE_RATIO = 1.5

# WIKI_ANCHOR_SAME_NAME_MAX：同名实体在「无法消歧」时最多保留的实体数，默认 3。
# 名称由来：same name = 同名，max = 上限。作用：同名实体过多时全部检索会让候选爆炸，
# 取打分最高的 3 个并在轨迹里提示用户补充限定条件（如所属项目名）。
WIKI_ANCHOR_SAME_NAME_MAX = 3

# WIKI_HYBRID_SUPPLEMENT_LIMIT：混合检索旁路补充候选数量上限，默认 6。
# 名称由来：hybrid = 混合（全文检索 + 向量语义两路融合），supplement = 补充，
# limit = 上限。作用：非覆盖性问题在「目录候选」之外，额外做一次混合检索
# （复用「RAG 检索」同一套融合打分口径），把命中的页面作为补充候选并入候选池。
# 为什么需要它：目录候选靠标题/摘要/路径字面命中排序，存在「词汇鸿沟」——
# 问题问法（如「怎么把检索做得更准」）与目录标题（「混合检索优化」）用词不同时，
# 字面打分召回不到正确页面；人名/工号等只在正文出现的词也可能被排序挡在候选外。
# 设为 0 表示关闭该旁路（只走目录 + 锚点直达，行为与改造前一致）。
WIKI_HYBRID_SUPPLEMENT_LIMIT = 6

# WIKI_EXPAND_PER_PAGE_LIMIT：单个已读页面最多贡献的双链出链候选数，默认 400。
# 名称由来：expand = 扩展（沿已读页面的双链向外扩展），per page = 每个页面，
# limit = 上限。作用：限制「单页扇出」——枢纽页（如索引页、汇总报告页）可能有
# 成千上万条出链，若全量取回，下一轮候选池规模与内存都会被单页拖垮。
# 取值依据：真实库实测非目录页最大出链 156 条、目录页最大 337 条，400 保证
# 现有知识库行为完全不变；百万级枢纽页则被压到 400 条。
# 截断按 links.line_no 升序保留（即页面里靠前的链接优先），不改变候选的
# 「来源页 -> 链接行号」溯源语义。
WIKI_EXPAND_PER_PAGE_LIMIT = 400

# WIKI_EXPAND_POOL_LIMIT：单轮下一轮候选池的页面总数硬上限，默认 2000。
# 名称由来：expand pool = 扩展候选池，limit = 上限。
# 作用：限制「全局扇出」——目录全量条目（all_dir_entries）在百万级知识库里
# 可能有几十万条，每轮全量并入候选池会让排序、去重与轨迹渲染都被拖垮。
# 取值依据：真实库目录条目实测主库 266 条、企业库 293 条，叠加双链候选后
# 总量远低于 2000，故现有知识库行为完全不变；百万级目录则被压到 2000 条。
# 注意：决策模型每轮实际只看 WIKI_CANDIDATE_LIMIT（24）个候选，
# 2000 是它的 80 倍余量，截断不会影响决策可见范围。
WIKI_EXPAND_POOL_LIMIT = 2000

# WIKI_EVIDENCE_TOTAL_LIMIT：单次问答证据池的片段总数硬上限，默认 80。
# 名称由来：evidence total = 证据总量，limit = 上限。
# 作用：限制「证据预算」——每页最多吸收 8 条片段（模块 5 改造后页内实际只取
# WIKI_PAGE_MAX_CHUNKS（3）条）、最多读 WIKI_MAX_PAGES（10）页，
# 规划上限正好是 8 x 10 = 80 条。若不设总量上限，
# 一旦把「每页条数」或「总页数」调大，回答模型提示词就会按
# EVIDENCE_TEXT_LIMIT（500 字）无限膨胀，token 成本与引用错配风险同步上升。
# 取值依据：真实库实测「读满 10 页共吸收 60 条（每页约 6 条）」，80 是现有参数
# 组合的理论天花板，因此现有知识库行为完全不变；上限只在参数被调大时兜底生效。
# 超出后按读取顺序先到先得（决策模型优先选的页面先占额度），页面仍登记进 visited。
WIKI_EVIDENCE_TOTAL_LIMIT = 80

# WIKI_NARROW_FULL_SCAN_LIMIT：候选预筛时允许「全量精排」的条目数上限，默认 2000。
# 名称由来：narrow = 收窄（把大候选集缩到决策模型可见规模），full scan = 全量扫描精排。
# 作用：候选召回分两阶段的阈值——条目数在此以内时沿用旧逻辑直接全量打分排序
# （真实库目录 266/293 条，行为完全不变）；超过时先做廉价粗筛（正文层 FTS 命中
# 与标题层关键词命中），只对粗筛结果做精排，避免百万级目录下 O(条目数 x 关键词数)
# 的逐条打分拖慢首轮。
WIKI_NARROW_FULL_SCAN_LIMIT = 2000

# WIKI_COVERAGE_LIST_LIMIT：覆盖性问题（统计/清单类）答案里逐条列出的条目数上限，默认 200。
# 名称由来：coverage = 覆盖性（问「有多少篇 / 全部有哪些」），list = 清单，
# limit = 上限。作用：统计数字与核验证据始终基于全量聚合（COUNT 聚合与 FTS 命中），
# 只有「逐条清单」的文本展示受此上限约束，超出时如实标注「共 M 条，仅列前 N 条」，
# 避免百万级库把几十万行文件路径塞进回答正文与引用列表。
WIKI_COVERAGE_LIST_LIMIT = 200

# ============== 两阶段召回与重排参数（模块 4：决策模型之前的候选组装）==============
# 流程：三路召回（FTS5 正文 / Qdrant 向量 / 结构路）-> RRF 融合 -> 信号归一分权重重排
#      -> 按配额组装 24 个决策选项（锚点 ≤ 8、融合 ≥ 12、目录 ≥ 4）-> 分批送决策模型。

# WIKI_RECALL_FTS_LIMIT：FTS5 正文路召回的候选文件数，默认 150（规范「top 150」）。
WIKI_RECALL_FTS_LIMIT = 150

# WIKI_RECALL_VECTOR_LIMIT：向量路召回的片段数，默认 150（规范「Qdrant 检索 top 150 个 chunk」）。
# 片段按 rel_path 聚合到文件，取该文件最高余弦分作为文件分。
WIKI_RECALL_VECTOR_LIMIT = 150

# WIKI_RRF_K：RRF（Reciprocal Rank Fusion，倒数排名融合）的平滑常数 k，默认 60（规范指定）。
# 名称由来：reciprocal = 倒数，rank = 名次，fusion = 融合。
# 作用：每路按名次贡献 1/(k + rank) 分，避免 BM25（负分、越小越相关）与余弦分（0~1）
# 两种量纲直接相加时被某一方主导。
WIKI_RRF_K = 60

# WIKI_RERANK_WEIGHTS：重排信号的默认权重（规范第二阶段的加权值）。
# 六项信号都先归一到 0~1 再加权：rrf 融合分 / keyword 关键词覆盖度与密度 /
# anchor 锚点距离（直接回链 1、二跳 0.5）/ title 标题与路径字面命中 /
# level 命中块标题层级 / toc 目录子树命中聚合 / indeg 双链入度。
WIKI_RERANK_WEIGHTS = {
    "rrf": 0.35,
    "keyword": 0.20,
    "anchor": 0.20,
    "title": 0.10,
    "level": 0.05,
    "toc": 0.05,
    "indeg": 0.05,
}

# WIKI_RERANK_WEIGHTS_PROPER：专有名词型问题的权重（锚点与覆盖度合计提到 0.5）。
# 名称由来：proper = proper noun（专有名词，如人名、系统名、项目名）。
# 判定口径见 _query_type：问题里出现「不认识的长词 + 命中锚点/正文命中文件」时按专有名词型处理。
WIKI_RERANK_WEIGHTS_PROPER = {
    "rrf": 0.15,
    "keyword": 0.25,
    "anchor": 0.25,
    "title": 0.10,
    "level": 0.05,
    "toc": 0.10,
    "indeg": 0.10,
}

# WIKI_RERANK_WEIGHTS_DEFINITION：定义型问题（「什么是 X / X 的定义」）的权重，提高向量与 RRF 权重。
WIKI_RERANK_WEIGHTS_DEFINITION = {
    "rrf": 0.40,
    "keyword": 0.10,
    "anchor": 0.10,
    "title": 0.15,
    "level": 0.10,
    "toc": 0.05,
    "indeg": 0.10,
}

# WIKI_OPTION_ANCHOR_MAX：24 个决策选项里锚点直达候选的名额上限，默认 8（规范「锚点 ≤ 8」）。
WIKI_OPTION_ANCHOR_MAX = 8

# WIKI_OPTION_FUSION_MIN：24 个选项里融合排序候选的最少名额，默认 12（规范「融合排序 ≥ 12」）。
WIKI_OPTION_FUSION_MIN = 12

# WIKI_OPTION_DIR_MIN：24 个选项里目录通道候选的最少名额，默认 4（规范「目录通道 ≥ 4」）。
WIKI_OPTION_DIR_MIN = 4

# WIKI_AGG_MIN_PAGES：同一叶目录下命中页面数达到该值时合并为一个选项，默认 3（规范「≥ 3 页」）。
WIKI_AGG_MIN_PAGES = 3

# WIKI_AGG_EXPAND_PAGES：聚合选项被选中后展开的页面数，默认 4（规范「展开得分最高的 3~5 页」）。
WIKI_AGG_EXPAND_PAGES = 4

# WIKI_BATCH_SIZE：每批送决策模型的选项数，默认 24（与 WIKI_CANDIDATE_LIMIT 一致）。
WIKI_BATCH_SIZE = 24

# WIKI_BATCH_MAX：空选换批的最大批次数，默认 3（规范「最多 3 批」）。
WIKI_BATCH_MAX = 3

# WIKI_OPTION_ORDER_LIMIT：保留「按分数排序的全序候选」条数上限，默认 300（规范「≤ 300」）。
WIKI_OPTION_ORDER_LIMIT = 300

# ============== 分层目录下钻参数（模块 3：_parse_directory）==============
# 以下常量控制「目录页 -> 分组 -> 分区 -> 分段叶节点 -> 页面」这棵树怎么被检索侧下钻读取：
# 小库整树展开（行为与改造前完全一致），大库只走命中最集中的少数分支。

# WIKI_TOC_FULL_EXPAND_MAX_FILES：允许「整树全量展开」的页面数上限，默认 1000。
# 名称由来：toc = table of contents（目录树），full expand = 全量展开，max files = 页面数上限。
# 作用：root 节点的 leaf_count（子树页面总数）在此值以内时，_parse_directory 递归走完整棵树
# 取回全部条目——真实库 267 / 332 篇都落在这个区间，索引报告与问答行为与改造前逐条一致；
# 超过时进入下钻模式，只读命中分支，避免百万级库一次性构造几十万个候选 dict。
WIKI_TOC_FULL_EXPAND_MAX_FILES = 1000

# WIKI_TOC_DRILL_CHOICES：每层最多下钻的子目录数，默认 2（规范「每层取命中最集中的 1~2 个」）。
# 名称由来：drill = 下钻（从上层目录钻进下层分支），choices = 选择个数。
# 作用：词面信号下钻时每层取命中数最多的前 2 个分支；弱信号交给 LingDT 多选时也最多选 2 个，
# 保证下钻分支数不随目录宽度放大（每层 ≤ 2，三层 ≤ 8 条路径）。
WIKI_TOC_DRILL_CHOICES = 2

# WIKI_TOC_DRILL_MAX_DEPTH：弱信号下钻的最大层数，默认 3（规范「最多下钻 3 次」）。
# 名称由来：drill = 下钻，max depth = 最大深度。作用：从根节点起最多再做 3 次选择，
# 控制 LingDT 调用次数上界，避免概念类问题把目录树一层层问到底。
WIKI_TOC_DRILL_MAX_DEPTH = 3

# WIKI_TOC_LEAF_EXPAND_MAX：子树页面数在该值以内时直接展开为页面候选，默认 60。
# 名称由来：leaf = 叶（没有子目录的节点），expand = 展开，max = 页面数上限。
# 作用：规范第 4 点 c 的停止条件——到达叶目录，或节点 leaf_count ≤ 60 时直接取回其下页面，
# 不再继续分层。
WIKI_TOC_LEAF_EXPAND_MAX = 60

# WIKI_TOC_PAGE_LIMIT：单次取页面候选的行数上限，默认 100（规范第 5 点 SQL 的 LIMIT 100）。
# 名称由来：page = 页面（目录节点下的成员页），limit = 行数上限。
# 作用：与建树时「叶目录挂页面 ≤ 100」的宽度上限对齐，单次查询最多带回 100 行。
WIKI_TOC_PAGE_LIMIT = 100

# ============== FTS5 正文预筛参数（模块 2：_content_hits）==============

# WIKI_NOISE_ABS_MAX：噪声词的「命中文件数」绝对上限，默认 20000。
# 名称由来：noise = 噪声（没有区分度的泛词，如「项目」「文档」），abs = absolute（绝对），
# max = 上限。作用：噪声阈值 T = min(max(10, 全库文件数 x 15%), WIKI_NOISE_ABS_MAX)，
# 取两者较小者——小库时用 15% 相对阈值（与旧版语义一致），百万级库时 15% 会变成 15 万，
# 那样「项目」这种泛词永远不会被判为噪声，必须用这个绝对上限把阈值压回 2 万。
WIKI_NOISE_ABS_MAX = 20000

# WIKI_FTS_PER_TERM_LIMIT：单关键词在 FTS5 召回时最多返回的文件数，默认 2000。
# 名称由来：fts = 全文检索（FTS5），per term = 每个词，limit = 上限。
# 作用：每个关键词内层按 bm25(chunks_fts, 1.0, 3.0) 升序（SQLite 的 bm25 越小越相关）
# 只取最好的 2000 个片段分组结果，避免高词频关键词把几万个文件全捞回来做聚合。
WIKI_FTS_PER_TERM_LIMIT = 2000

# WIKI_FTS_FILE_LIMIT：多关键词召回合并后参与候选排序的文件总数上限，默认 300。
# 名称由来：fts = 全文检索，file = 文件（页面），limit = 上限。
# 作用：合并各词结果后按「命中词种数降序、最佳 bm25 升序」取前 300 个文件返回给
# _rank_candidates 使用（决策模型每轮只看 24 个候选，300 已是 12 倍余量）。
WIKI_FTS_FILE_LIMIT = 300

# ============== 证据预算参数（模块 5：答案内容规模上限）==============
# 以下四个常量共同决定「单次回答最多引用多少字正文」，是知识库内容容量的直接控制点。

# WIKI_CHUNK_MAX_CHARS：单条证据片段的字数上限，默认 800。
# 名称由来：chunk = 切片/片段，max chars = 最大字符数。
# 作用：超长片段不从头硬截（会切掉命中词后面的关键内容），而是围绕命中词开窗口截取，
# 截取后按行边界重算 start_line / end_line，保证引用仍能定位到原文位置。
WIKI_CHUNK_MAX_CHARS = 800

# WIKI_PAGE_MAX_CHUNKS：单页最多吸收的片段数，默认 3。
# 名称由来：page = 页面，max chunks = 最大片段数。
# 作用：一页可能有十几段，全吸收会挤占其他页的预算；页内按相关度打分取前三。
WIKI_PAGE_MAX_CHUNKS = 3

# WIKI_PAGE_MAX_CHARS：单页吸收片段的总字数上限，默认 2000。
# 名称由来：page = 页面，max chars = 最大字符数。
# 作用：防止某页「每段都短但段数多」时用满全部额度（3 段 x 800 字 = 2400 已超 2000）。
WIKI_PAGE_MAX_CHARS = 2000

# WIKI_EVIDENCE_MAX_CHARS：单次回答全部证据的总字数上限，默认 12000（约 8k token）。
# 名称由来：evidence = 证据，max chars = 最大字符数。
# 作用：作答提示词的实际内容规模天花板——无论前面读了多少页、吸收了多少片段，
# 送进回答模型的原文总量不超过该值，token 成本与引用错配风险因此有确定上界。
# 裁剪分两遍：第一遍保证每个已读页至少保留 1 条最高分片段（避免某页完全失声），
# 第二遍按全局分数贪心补满剩余额度。
WIKI_EVIDENCE_MAX_CHARS = 12000

# WIKI_CHUNK_WEIGHTS：页内片段打分权重（模块 5 第 4 点）。
# 名称由来：chunk weights = 片段打分权重。各信号先归一到 0~1 再加权求和。
# 说明：向量相似度一项只有在本地向量库可用时才有信号，不可用时该项按 0 计入
# （不是兜底分支，而是「该信号缺失」的明确处理）。
WIKI_CHUNK_WEIGHTS = {
    "keyword": 0.45,     # 关键词密度与覆盖度：最直接的相关性证据
    "vector": 0.25,      # 问题向量与片段向量的余弦相似度
    "heading": 0.15,     # 标题路径命中问题关键词
    "level": 0.10,       # 章节层级：高层章节（一级/二级）比深层小节更有概括价值
    "position": 0.05,    # 页内位置：前部（尤其含「是/指/定义」句式）对定义型问题更相关
}

# WIKI_CHUNK_VECTOR_RECALL：页内片段打分的「向量相似度」信号召回条数，默认 200。
# 名称由来：chunk vector recall = 片段向量召回（Qdrant 里每个片段就是一个点）。
# 作用：一次问答只做一次向量检索，把问题向量与全库最佳匹配的 200 个片段的余弦相似度
# 取回来做成 (rel_path, seq) -> 分数 的查找表；页内打分时直接查表复用，不重复做嵌入。
# 200 条足以覆盖「最多 10 页 x 每页十几段」的被读片段范围，未命中的片段该信号记 0。
WIKI_CHUNK_VECTOR_RECALL = 200

# WIKI_COVERAGE_EXCERPT_CHARS：统计/穷尽型问题证据摘录的单条字数上限，默认 120。
# 名称由来：coverage = 覆盖性（统计/清单类问题），excerpt = 摘录，chars = 字符数。
# 作用：这类问题的证据是「命中行原文摘录」而不是整段正文——一个文件取 1 行、截断到 120 字，
# 50 个文件合计 6000 字，远低于正文证据的 12000 字预算，同时保证每条都能回链核验。
WIKI_COVERAGE_EXCERPT_CHARS = 120

# WIKI_COVERAGE_EXCERPT_FILES：统计/穷尽型问题证据摘录的文件数上限，默认 50。
# 名称由来：excerpt files = 摘录覆盖的文件数。作用：命中文件可能成千上万，
# 摘录只取前 50 个文件（按 rel_path 升序，稳定可复现），统计数字仍来自全量聚合。
WIKI_COVERAGE_EXCERPT_FILES = 50
