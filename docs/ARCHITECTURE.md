# 架构树

> 本文件由 `python -m tools.arch_tree --out docs/ARCHITECTURE.md` 生成，不要手改。

## 模块树

```text
WikiTrail/
│
├── kb_ingest/            # 建库：笔记 → 枢纽页 + 索引
│   ├── aggregate.py         按词聚合，把一堆词变成"每个词一份档案"
│   ├── blocks.py            Wiki 线切块：把源笔记切成「知识页」的落盘单位（整篇 / 块序号 N）。
│   ├── build.py             建库编排：一条命令跑完整条链
│   ├── candidates.py        本地候选词抽取
│   ├── domains.py           知识库领域：喂给精筛模型的先验
│   ├── generate.py          给每个枢纽页写正文
│   ├── index_table.py       索引表：给程序用的"目录卡片柜"
│   ├── newterms.py          无监督新词发现：从语料里自己长出词典外的词。
│   ├── noise_audit.py       噪音审计：给已建成的库按领域重判一遍
│   ├── refine.py            LLM 精筛，把"候选词"变成"一页一页的实体"
│   ├── render.py            把"组"写成 Obsidian 能打开的 Markdown 页面
│   ├── schema.py            coreSchema，建库线的数据契约
├── kb_retrieval/         # 检索：多跳导航 + 作答
│   ├── answerer.py          作答与引用校验
│   ├── cards.py             卡片层：Wiki 页当路由卡片，原始笔记当证据
│   ├── cards_adapter.py     卡片层管线 -> /api/wiki 响应形状的薄转换层
│   ├── confirm.py           匹配不了时，交决策模型确认
│   ├── evidence_expand.py   证据按节回补 / W14
│   ├── nav_adapter.py       navigator 状态 -> 旧引擎响应形状的薄转换层
│   ├── navigator.py         多跳导航状态机（DAG 三问：够不够 / 值不值 / 读哪页）
│   ├── retriever.py         三路召回：名字、语义、链接各找一遍
│   ├── router.py            两级路由：先选库，再选路径
│   ├── terms.py             词项初筛：本地分词 → 关键词/向量两路并行 → 全库兜底精筛
│   ├── vectors.py           实体向量：把页面名字变成可比较的数值
├── kb_search/            # RAG 线：原文召回独立成包
│   ├── compose.py           抽取式证据回答
│   ├── expand.py            证据回补 / small-to-big
│   ├── fuse.py              多通道融合打分
│   ├── query.py             问题解析
│   ├── rerank.py            重排模型选证据
│   ├── retrieve.py          直接命中召回
├── kb_core/              # 两线共用：配置与决策调用
│   └── decision/
│       ├── calls.py         决策模型一次性调用入口（kb_wiki 与 kb_agent 共用）
│       ├── fallback.py      余额不足时自动换模型
│       ├── openai_compat.py 决策降级 adapter
│       ├── provider.py      决策层接口
│       ├── systemone.py     /v1/systemone 协议客户端
├── 顶层模块
│   ├── kb_web.py            知识库检索系统可视化界面服务
│   ├── kb_wiki.py           LLM Wiki 目录驱动检索问答
│   ├── kb_wiki_search.py    Wiki 线的检索与融合
└── tests/  tools/  docs/
```

## 两条流水线

```mermaid
flowchart LR
    subgraph P0["建库 / Wiki 线"]
        direction TB
        P0_0["candidates<br/><small>抽候选词（jieba + 新词发现）</small>"]
        P0_1["aggregate<br/><small>聚合计数与上下文</small>"]
        P0_0 --> P0_1
        P0_2["refine<br/><small>LLM 精筛 keep/reject + 归并（含领域先验）</small>"]
        P0_1 --> P0_2
        P0_3["generate<br/><small>生成枢纽页正文（综述/要点/链接说明）</small>"]
        P0_2 --> P0_3
        P0_4["render<br/><small>渲染 Markdown + 双链</small>"]
        P0_3 --> P0_4
        P0_5["blocks<br/><small>长文切块 → 知识页</small>"]
        P0_4 --> P0_5
        P0_6["index_table<br/><small>写索引（pages/alias_index/blocks/topology + 重复页闸门）</small>"]
        P0_5 --> P0_6
    end
    subgraph P1["检索 / 问答"]
        direction TB
        P1_0["navigator<br/><small>多跳导航（DAG 三问：够不够/值不值/读哪页）</small>"]
        P1_1["answerer<br/><small>证据组装与作答（引用校验）</small>"]
        P1_0 --> P1_1
        P1_2["evidence_expand<br/><small>证据回补原文片段</small>"]
        P1_1 --> P1_2
        P1_3["retrieve<br/><small>RAG 线四路召回</small>"]
        P1_2 --> P1_3
        P1_4["fuse<br/><small>融合与重排</small>"]
        P1_3 --> P1_4
    end
    P0_6 --> DB[("索引库<br/>pages / alias_index / blocks")]
    DB --> P1_0
    P1_0 --> VEC[("实体向量")]
    VEC --> P1_0
```
