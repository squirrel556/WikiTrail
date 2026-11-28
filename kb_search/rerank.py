# -*- coding: utf-8 -*-
# ============== 模块名称：kb_search.rerank（重排模型选证据）==============
# 用户拍板的证据挑选流程（2026-11-26）：
#   融合结果里先挑 RERANK_POOL=20 个合格片段 -> 本地交叉编码器逐对（问题, 片段）打分
#   -> 分数前 EVIDENCE_TOP_N=5 条进证据池 -> 之后 small-to-big 回补（kb_search.expand）不变。
#
# 为什么用交叉编码器而不是拿向量模型重排：双塔（jina-v3）只能算「问题向量 vs 片段向量」
# 的余弦相似度；交叉编码器把问题和片段拼成一对喂进模型，逐 token 看交互，区分度不是一个
# 量级（bge-reranker-v2-m3-int8 实测：相关片段 0.715，无关片段 -7.55）。
#
# 模型：onnx-community/bge-reranker-v2-m3-int8（570MB，int8 量化，CPU 可跑；
# fp32/fp16/int8 的选型对比见 docs/notes/rag-wiki-decoupling.md §6.2）。
#   - 不走 fastembed 的模型注册表（它只认 BAAI 原名），直接 onnxruntime + tokenizers；
#   - 懒加载：构造不碰模型，第一次 score() 才建推理会话（570MB 冷启动约几秒）；
#   - 模型文件缺失时 available=False，调用方回退规则选择，不把请求打挂。
#
# 边界：本模块只做「给候选排序」，不决定候选从哪来（fuse 的事）、不做回补（expand 的事）。

from pathlib import Path

import kb_tables
from kb_config import RERANK_MODEL_DIR, RERANK_POOL
from kb_search.compose import EVIDENCE_TOP_N

# RERANK_BATCH：一次喂给 onnxruntime 的（问题, 片段）对数。
# 模型输入截断 512 token，int8 在 8 核 CPU 上 batch 8 约 0.3~0.5 秒。
RERANK_BATCH = 8


class Reranker:
    """本地 ONNX 交叉编码器（bge-reranker-v2-m3-int8）。懒加载：可用性检查不读模型。"""

    def __init__(self, model_dir=RERANK_MODEL_DIR, max_length=512, threads=8):
        self.model_dir = Path(model_dir)
        self.max_length = max_length
        self.threads = threads
        self._sess = None
        self._tok = None
        self._inputs = None
        self._pad_id = None

    @property
    def available(self) -> bool:
        """模型文件齐不齐（不加载）。缺文件时调用方应直接走回退路径。"""
        return ((self.model_dir / "model_int8.onnx").is_file()
                and (self.model_dir / "tokenizer.json").is_file())

    def _ensure_loaded(self):
        if self._sess is not None:
            return
        import onnxruntime as ort  # 懒加载：没装/没模型的环境 import 本模块不炸
        from tokenizers import Tokenizer
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(self.model_dir / "model_int8.onnx"), so,
                                          providers=["CPUExecutionProvider"])
        self._tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self._tok.enable_truncation(max_length=self.max_length)
        self._tok.no_padding()
        self._inputs = {i.name for i in self._sess.get_inputs()}
        self._pad_id = self._tok.token_to_id("<pad>") or 1

    def score(self, query: str, docs: list, batch_size: int = RERANK_BATCH) -> list:
        """逐对打分：返回与 docs 等长的分数列表（分数越高越相关，可以是负数）。"""
        self._ensure_loaded()
        import numpy as np
        out = []
        for i in range(0, len(docs), batch_size):
            batch = docs[i:i + batch_size]
            encs = [self._tok.encode(query, d) for d in batch]
            width = max(len(e.ids) for e in encs)
            ids = np.full((len(encs), width), self._pad_id, dtype=np.int64)
            mask = np.zeros((len(encs), width), dtype=np.int64)
            for row, e in enumerate(encs):
                n = len(e.ids)
                ids[row, :n] = e.ids
                mask[row, :n] = e.attention_mask
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feeds["token_type_ids"] = np.zeros((len(encs), width), dtype=np.int64)
            logits = self._sess.run(None, feeds)[0]
            out.extend(np.asarray(logits).reshape(-1).tolist())
        return out


def select_by_rerank(query, hits, reranker, pool: int = RERANK_POOL,
                     top: int = EVIDENCE_TOP_N) -> list:
    """融合结果 -> 重排模型挑证据（用户拍板 2026-11-26）。

    规则：
      1. 只看证据合格的条目（空概念页/空实体页与目录页依旧不作证据——红线不因换模型而松）；
      2. 按融合顺序取前 pool 条（默认 20）进候选池；
      3. 交叉编码器给（问题, 片段文本）打分，分数前 top 条（默认 5）进证据池，按分数排序；
      4. 同一篇笔记只占一个证据位（取该篇得分最高的片段）——5 个位子留给 5 篇不同文章，
         答案要的是广度，不是同一篇的两条重复引用；
      5. 候选不足 top 条有多少取多少；一条合格候选都没有或 reranker 为空时返回空列表。
    片段文本先去掉表格 HTML 标签（表格转「列：值」纯文本再喂模型，标签只是噪声）。
    模型异常不在本函数里吞——由调用方（kb_answer）兜住并回退规则选择。
    """
    candidates = [h for h in hits if h.get("is_evidence")][:pool]
    if not candidates or reranker is None:
        return []
    docs = [kb_tables.strip_tags(str(h.get("text") or "")) for h in candidates]
    scores = reranker.score(query, docs)
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    picked, seen_paths = [], set()
    for i in order:
        rel = candidates[i].get("rel_path")
        if rel in seen_paths:
            continue  # 该篇已有更高分的片段占了位
        seen_paths.add(rel)
        picked.append(dict(candidates[i], rerank_score=scores[i]))
        if len(picked) >= top:
            break
    return picked
