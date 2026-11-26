# -*- coding: utf-8 -*-
# ============== 模块名称：kb_web（知识库检索系统可视化界面服务）==============
# 模块名由来：kb = knowledge base（知识库），web = 网页服务。
# 本模块是可视化界面（阶段 6）的后端入口，用 Flask（Python 轻量 Web 框架，
# 名称来自「烧瓶」，寓意小巧）把检索能力暴露成本地网页服务：
#   1. GET  /            —— 渲染单页可视化界面（templates/index.html，两个入口：RAG 检索 / LLM Wiki）；
#   2. POST /api/ask     —— 智能问答（混合检索 + 融合排序 + 证据型回答，支持调参覆盖项）；
#   3. POST /api/search  —— 全文检索（KBSearch：关键词/标题/别名 + 空节点线索 + 双链扩展）；
#   4. POST /api/vsearch —— 语义检索（KBVectorStore：向量相似度召回）；
#   5. POST /api/agent   —— LLM 智能体问答（kb_agent.KBAgent：DeepSeek 多轮检索循环，LLM Wiki 模式）；
#   6. POST /api/rag     —— RAG 检索入口（全文+向量混合召回 -> 融合排序 -> 回答模型基于证据作答）；
#   7. POST /api/wiki    —— LLM Wiki 入口（kb_wiki.KBWikiAgent：目录选页 -> 读正文 -> LingDT 按需扩展 -> 作答）。
# 全程只读 Obsidian 原始笔记，本服务不写入知识库任何内容，只是把检索结果以 JSON
# 返回给前端界面展示（检索路径、证据卡片、证据型回答、带 file:// 链接的引用来源）。
#
# 运行方式（在 kb_search 目录下）：
#   pip install flask
#   python kb_web.py
# 然后浏览器打开 http://127.0.0.1:5000

import json
import os
import sqlite3
import sys

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from kb_agent import KBAgent
from kb_llm import load_llm_config
from kb_answer import KBAnswer
from kb_config import DB_PATH, PROJECT_ROOT, VAULT_ROOT
from kb_wiki_config import WIKI_MAX_HOPS, WIKI_MAX_PAGES, WIKI_MAX_ROUNDS, WIKI_PAGES_PER_ROUND
from kb_wiki import KBWikiAgent
from kb_core.config import build_provider, dt_config
from kb_ingest.index_table import DEFAULT_DB as WIKI_INDEX_DB, read_topology
from kb_retrieval import cards_adapter, nav_adapter
from kb_library import (create_local_vault, get_job, get_searchable_bases,
                        list_imported_bases, resolve_search_base, start_index_job)

# 切片体检工具按 SPEC 4.1.1 放在 tools/ 下（不是常规包，没有 __init__.py），
# 导入前先把该目录加进模块搜索路径；用脚本方式跑（python tools/chunk_health.py）不受影响。
_TOOLS_DIR = str(PROJECT_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import chunk_health  # noqa: E402  （必须在加完 sys.path 之后，见上）

# ============== 问答引擎单例 ==============

# _engine：全局唯一的 KBAnswer 实例（下划线开头表示模块私有）。
# 为什么用单例懒加载：
#   1. KBAnswer 内部持有 SQLite 连接（连接绑定创建它的线程）与 Qdrant 本地模式句柄
#      （本地嵌入模式对数据目录持有进程内锁），多线程并发创建会互相冲突；
#   2. embedding 模型加载较慢，常驻内存可让后续请求秒回。
# 因此第一次请求时才创建（懒加载 = lazy load），之后所有请求复用同一个实例。
_engine = None
_engine_kb_id = None


def get_engine(kb_id="primary") -> KBAnswer:
    """获取当前所选知识库的问答引擎；切库时先释放旧的 SQLite/Qdrant 句柄。"""
    global _engine, _engine_kb_id
    scope = resolve_search_base(kb_id)
    if _engine is None or _engine_kb_id != scope["id"]:
        if _engine is not None:
            try:
                _engine.close()
            except Exception:
                pass
        _engine = KBAnswer(scope["db_path"], scope["qdrant_path"], scope["source_path"])
        _engine_kb_id = scope["id"]
    return _engine


def _requested_engine(body):
    """解析请求中的库 ID，统一把无法使用的库转换成清楚的 HTTP 错误。"""
    try:
        return get_engine(body.get("kb_id") or "primary"), None
    except KeyError as exc:
        return None, (jsonify({"error": exc.args[0] if exc.args else "找不到所选知识库"}), 404)
    except ValueError as exc:
        return None, (jsonify({"error": str(exc)}), 409)


# ============== Flask 应用 ==============

# app：Flask 应用实例（Flask 惯例命名）。
# template_folder 显式指向 kb_search/templates 目录，保证无论从哪个工作目录启动
# 都能找到界面模板（kb_config.PROJECT_ROOT = kb_search 目录，用 __file__ 定位）。
app = Flask(__name__, template_folder=str(PROJECT_ROOT / "templates"))


@app.route("/")
def index():
    """渲染可视化单页界面（模板文件 templates/index.html）。"""
    return render_template("index.html", search_bases=get_searchable_bases())


@app.route("/knowledge-bases")
def knowledge_bases():
    """展示主知识库与已导入库的路径、格式识别和索引状态。"""
    note_count = chunk_count = 0
    status = "索引可用"
    try:
        conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
        try:
            note_count = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        finally:
            conn.close()
    except Exception:
        status = "索引尚未建立"
    vaults = [{"id":"primary", "name":VAULT_ROOT.name, "path":str(VAULT_ROOT),
        "source_mode":"主知识库", "status":"ready" if status == "索引可用" else "not_indexed",
        "status_label":status, "format":"Obsidian 知识库", "note_count":note_count,
        "chunk_count":chunk_count, "wikilink_count":None, "resolved_links":None,
        "broken_links":None, "error":None, "is_primary":True}]
    for record in list_imported_bases():
        stats = record.get("stats") or {}
        labels = {"queued":"等待建立索引", "indexing":record.get("progress") or "正在建立索引",
                  "ready":"索引可用", "partial":"全文索引可用，语义索引部分失败", "failed":"索引失败"}
        vaults.append({"id":record.get("id"), "name":record.get("name", "导入的知识库"),
            "path":record.get("source_path", ""),
            "source_mode":"本机原目录（只读）" if record.get("source_mode") == "local_readonly" else "旧版导入副本",
            "status":record.get("status"), "status_label":labels.get(record.get("status"), "未知"),
            "format":record.get("format", "待识别"),
            "note_count":stats.get("markdown_files", stats.get("uploaded_markdown", 0)),
            "chunk_count":stats.get("indexed_chunks", 0),
            "wikilink_count":stats.get("obsidian_wikilinks"),
            "resolved_links":stats.get("resolved_links"), "broken_links":stats.get("broken_links"),
            "error":record.get("error"), "is_primary":False})
    return render_template("knowledge_bases.html", vaults=vaults)


@app.route("/api/knowledge-bases/choose-folder", methods=["POST"])
def api_choose_knowledge_base_folder():
    """在运行 Flask 的本机弹出系统目录选择框；服务只允许本机访问。"""
    if request.remote_addr not in ("127.0.0.1", "::1"):
        return jsonify({"error": "本机目录选择仅允许在运行本服务的电脑上操作"}), 403
    try:
        import tkinter as tk
        from tkinter import filedialog
        dialog_root = tk.Tk()
        dialog_root.withdraw()
        dialog_root.attributes("-topmost", True)
        try:
            selected = filedialog.askdirectory(
                parent=dialog_root,
                title="选择要直接索引的本机知识库文件夹",
                mustexist=True,
            )
        finally:
            dialog_root.destroy()
    except Exception as exc:
        return jsonify({"error": f"无法打开本机目录选择框：{exc}。也可以展开下方路径输入，粘贴文件夹路径。"}), 500
    return jsonify({"path": selected or "", "cancelled": not bool(selected)})


@app.route("/api/knowledge-bases", methods=["GET", "POST"])
def api_knowledge_bases():
    """列出已索引库，或登记本机原始目录并异步直接建索引。"""
    if request.method == "GET":
        return jsonify({"knowledge_bases": list_imported_bases(),
                        "search_bases": get_searchable_bases()})
    if not request.is_json:
        return jsonify({"error": "只接受本机文件夹路径；此版本不会上传或复制知识库原文件"}), 415
    try:
        body = request.get_json(silent=True) or {}
        source_path = (body.get("source_path") or "").strip()
        if not source_path:
            return jsonify({"error": "缺少本机文件夹路径"}), 400
        record, is_new = create_local_vault(source_path, body.get("chunking_config"))
        if is_new:
            start_index_job(record["id"])
        return jsonify({"knowledge_base": record, "job": get_job(record["id"])}), 202
    except (ValueError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/knowledge-bases/<kb_id>/job", methods=["GET"])
def api_knowledge_base_job(kb_id):
    job = get_job(kb_id)
    if not job:
        return jsonify({"error": "找不到这个索引任务"}), 404
    return jsonify({"job": job, "knowledge_bases": list_imported_bases()})


@app.route("/api/chunk/advice", methods=["GET"])
def api_chunk_advice():
    """切片体检：块分布 + 推荐参数 + 当前生效参数（只读，不写库）。

    查询参数 kb_id（默认 primary）。返回结构见 tools/chunk_health.health_report：
    metrics（分布）/ recommend（推荐）/ current（当前生效）/ needs_rebuild / text（界面文案）。
    """
    kb_id = request.args.get("kb_id") or "primary"
    try:
        scope = resolve_search_base(kb_id)
    except KeyError as exc:
        return jsonify({"error": exc.args[0] if exc.args else "找不到所选知识库"}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    db_path = str(scope["db_path"])
    if not os.path.isfile(db_path):
        return jsonify({"error": "这个知识库还没有建索引，无法体检"}), 409
    try:
        report = chunk_health.health_report(db_path)
    except sqlite3.Error as exc:
        return jsonify({"error": f"读取索引库失败：{exc}"}), 500
    report["kb_id"] = scope["id"]
    return jsonify(report)


@app.route("/api/chunk/config", methods=["POST"])
def api_chunk_config():
    """保存用户自定义的单块上限（400~1600），返回预计块数与粗估耗时。

    请求 JSON：{kb_id, target_chars, confirm}
      target_chars —— 用户填的单块上限；confirm=false 时只估算不落盘（"应用前先看看代价"）。
    返回 JSON：{target_chars, source, estimate{blocks,seconds}, needs_rebuild, rebuild_hint}。
    注意：改参数只决定"下次重建怎么切"，本身不触发重建——重建要用户自己点。
    """
    body = request.get_json(silent=True) or {}
    kb_id = body.get("kb_id") or "primary"
    try:
        scope = resolve_search_base(kb_id)
    except KeyError as exc:
        return jsonify({"error": exc.args[0] if exc.args else "找不到所选知识库"}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    db_path = str(scope["db_path"])
    if not os.path.isfile(db_path):
        return jsonify({"error": "这个知识库还没有建索引，无法设置切片参数"}), 409

    try:
        target = int(body.get("target_chars"))
    except (TypeError, ValueError):
        return jsonify({"error": "单块上限必须是 %d 到 %d 之间的整数"
                        % (chunk_health.TARGET_MIN, chunk_health.TARGET_MAX)}), 400
    if not chunk_health.TARGET_MIN <= target <= chunk_health.TARGET_MAX:
        return jsonify({"error": "单块上限必须是 %d 到 %d 之间的整数"
                        % (chunk_health.TARGET_MIN, chunk_health.TARGET_MAX)}), 400

    try:
        report = chunk_health.health_report(db_path, target_override=target)
    except sqlite3.Error as exc:
        return jsonify({"error": f"读取索引库失败：{exc}"}), 500

    applied = body.get("confirm") is not False
    rec = report["recommend"]
    needs_rebuild = report["needs_rebuild"]
    if applied:
        source = "auto" if target == rec["target_chars"] else "user"
        chunk_health.save_advice(db_path, report, source=source, target=target)
        # 落盘后重算一次：此时"当前值"就是刚存的这个数，是否还要重建由它和推荐值的差决定
        needs_rebuild = chunk_health.health_report(db_path)["needs_rebuild"]
    else:
        source = "preview"
    est = report["estimate"]
    if applied:
        hint = "已保存，重建后生效：预计 %d 块，粗估 %d 秒" % (est["blocks"], est["seconds"])
    else:
        hint = "未保存（仅估算）：按 %d 字切预计 %d 块，粗估 %d 秒" % (target, est["blocks"], est["seconds"])
    return jsonify({
        "kb_id": scope["id"],
        "target_chars": target,
        "source": source,
        "applied": applied,
        "estimate": est,
        "recommend": rec,
        "needs_rebuild": needs_rebuild,
        "rebuild_hint": hint,
    })


@app.route("/api/ask", methods=["POST"])
def api_ask():
    """智能问答接口：混合检索 + 融合排序 + 证据型回答。

    请求 JSON：{query, limit, tuning}
      query  —— 用户问题（必填）；
      limit  —— 每路检索召回条数上限（默认 10）；
      tuning —— 调参覆盖项（可选，键见 KBAnswer.ask 的 tuning 参数说明，
                值为 null 或缺键时表示该项使用系统默认值）。
    返回 JSON：KBAnswer.ask 的完整结果（问题解析、检索路径、融合排序、证据、回答）。
    """
    body = request.get_json(force=True)
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"error": "问题不能为空"}), 400
    engine, error = _requested_engine(body)
    if error:
        return error
    result = engine.ask(
        query=query,
        limit=int(body.get("limit") or 10),
        tuning=body.get("tuning"),
    )
    return jsonify(result)


@app.route("/api/search", methods=["POST"])
def api_search():
    """全文检索接口（KBAnswer.search_direct，RAG 线只做直接检索）。

    请求 JSON：{query, note_type, tag, dir_prefix, limit}
      note_type  —— 笔记类型过滤（知识页/概念/实体/目录/原始笔记，可空）；
      tag        —— 标签过滤（可空）；dir_prefix —— 目录前缀过滤（可空）；
      limit      —— 每类结果最大条数（默认 10）。
      hops       —— 已废弃：RAG 线不做双链扩展，传入会被忽略（仅为旧前端兼容保留）。
    返回 JSON：{query, direct_hits, node_hits, link_expansions}（后两项恒为空列表）。
    """
    body = request.get_json(force=True)
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"error": "查询词不能为空"}), 400
    engine, error = _requested_engine(body)
    if error:
        return error
    result = engine.search_direct(
        query=query,
        note_type=body.get("note_type") or None,
        tag=body.get("tag") or None,
        dir_prefix=body.get("dir_prefix") or None,
        limit=int(body.get("limit") or 10),
    )
    return jsonify(result)


@app.route("/api/vsearch", methods=["POST"])
def api_vsearch():
    """语义检索接口（KBVectorStore.search）。

    请求 JSON：{query, limit, note_type}
    返回 JSON：{hits} —— 按相似度降序的片段命中列表（score/标题/路径/行号/原文）。
    """
    body = request.get_json(force=True)
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"error": "查询句不能为空"}), 400
    engine, error = _requested_engine(body)
    if error:
        return error
    hits = engine.vector.search(
        query=query,
        limit=int(body.get("limit") or 10),
        note_type=body.get("note_type") or None,
    )
    return jsonify({"hits": hits})


@app.route("/api/agent", methods=["POST"])
def api_agent():
    """LLM 智能体问答接口：大模型驱动的多轮检索循环（LLM Wiki 模式）。

    请求 JSON：{query, max_rounds, mode}
      query     —— 用户问题（必填）；
      max_rounds—— 最大检索轮数上限（默认 5，可省略）；
      mode      —— 决策引擎（可省略，默认 lingdt）：
                   "lingdt"  = LingDT 决策模型做每轮决策（便宜快速），DeepSeek 仅最后归纳作答；
                   "deepseek"= DeepSeek 全模型决策（原纯 DeepSeek 循环，保留可切换）。
    返回 JSON：KBAgent.run / run_lingdt 的完整结果（每轮检索过程、全局证据池、归纳回答与引用）。
    说明：本接口会调用外部大模型/决策模型 API（密钥读自 Electron 应用设置文件），单次请求
    耗时较长（轮数 x 单次模型调用耗时），单线程服务下请等待响应完成。
    """
    body = request.get_json(force=True)
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"error": "问题不能为空"}), 400
    max_rounds = int(body.get("max_rounds") or 5)
    mode = (body.get("mode") or "lingdt").strip()
    engine, error = _requested_engine(body)
    if error:
        return error
    agent = KBAgent(engine)
    if mode == "deepseek":
        return jsonify(agent.run(query=query, max_rounds=max_rounds))
    return jsonify(agent.run_lingdt(query=query, max_rounds=max_rounds))


# ============== 两个检索入口：RAG 检索 / LLM Wiki ==============

@app.route("/api/rag", methods=["POST"])
def api_rag():
    """RAG 检索入口接口：全文 + 向量两路召回 -> 融合去重排序 -> 回答模型基于证据作答。

    请求 JSON：{query, retrieval_mode, final_limit, candidate_limit, weights}
      query  —— 用户问题（必填）；
      retrieval_mode —— hybrid / keyword / semantic；
      final_limit —— 最终文章数（默认 10）；candidate_limit —— 每路候选上限（默认 20）；
      weights —— keyword / semantic 百分比占比（默认各 50）。
    返回 JSON：
      mode="rag"；hits 融合候选（标题/片段/标题路径/来源/得分）；evidence 证据片段；
      answer 回答模型（DeepSeek）作答结果（带 [n] 引用与引用来源）；path 检索路径摘要；
      trace 检索轨迹（问题解析/两路召回/融合排序/回答模型状态/引用证据，界面默认折叠展示）。
    流程对应产品需求「页面 A：RAG 检索」：检索结果先呈现，回答基于检索到的正文证据，
    引用与检索轨迹全程可查看。
    """
    body = request.get_json(force=True)
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"error": "问题不能为空"}), 400
    engine, error = _requested_engine(body)
    if error:
        return error
    # 第 1 步：混合检索 + 融合排序 + 抽取式证据（复用 KBAnswer.ask 现有实现，不改其逻辑）
    result = engine.ask(
        query=query,
        limit=int(body.get("candidate_limit") or 20),
        final_limit=int(body.get("final_limit") or 10),
        retrieval_mode=body.get("retrieval_mode") or "hybrid",
        tuning=body.get("tuning") or {
            "weight_text": (body.get("weights") or {}).get("keyword", 50),
            "weight_vector": (body.get("weights") or {}).get("semantic", 50),
        },
    )
    # 第 2 步：证据池编号（[n] 引用编号全局唯一，与回答中的引用对应）
    evidence = result["evidence"]
    for i, h in enumerate(evidence, 1):
        h["n"] = i

    # 第 3 步：组装检索轨迹（每条可回链核验；回答模型状态如实记录，失败不假装已调用）
    q, path = result["query"], result["path"]
    try:
        llm_model = load_llm_config()["model"]
    except Exception:
        llm_model = "（未配置）"
    trace = [
        {"stage": "入口", "items": ["RAG 检索（全文 + 向量混合召回 -> 融合去重排序 -> 回答模型作答）"]},
        {"stage": "问题解析", "items": [
            f"问题类型：{path['question_type_label']}；关键词：{'、'.join(q['keywords']) or '（无）'}；"
            f"精确词：{'、'.join(q['exact_terms']) or '（无）'}",
        ]},
        {"stage": "关键词检索", "items": [
            f"找到 {path['text_direct']} 段正文内容；本次不沿笔记链接扩展。",
        ]} if path.get("retrieval_mode") in ("hybrid", "keyword") else {"stage": "关键词检索", "items": ["本次未启用"]},
        {"stage": "语义检索", "items": [
            f"语义召回 {path['vector_hits']} 段（相似度过滤后有效 {path['vector_effective']} 段）"
            if path.get("retrieval_mode") in ("hybrid", "semantic") else "本次未启用",
        ]},
        {"stage": "融合去重排序", "items": [
            f"合并后选出 {path['article_count']} 篇文章，共 {path['fused']} 段，其中 {path['evidence_used']} 段正文用于回答"
            f"（空概念/实体页与目录页不作证据）",
        ]},
    ]

    # 第 4 步：回答模型（DeepSeek）基于检索到的正文证据作答，引用经程序校验（防编造）
    answer = KBWikiAgent(engine)._compose(query, evidence)
    if answer.get("error"):
        trace.append({"stage": "回答模型", "items": [
            f"模型 {llm_model} 调用失败：{answer['error']}（未生成模型回答，检索结果与引用仍可查看）",
        ]})
    else:
        trace.append({"stage": "回答模型", "items": [
            f"模型 {llm_model} 基于 {len(evidence)} 条正文证据作答（引用编号经程序校验）",
        ]})

    # 第 5 步：引用证据清单进轨迹（可回链原文核验）
    if evidence:
        trace.append({"stage": "引用证据", "items": [
            f"[{h['n']}] 《{h['title']}》 {h['heading_path']}（第 {h['start_line']}-{h['end_line']} 行） {h['rel_path']}"
            for h in evidence
        ]})

    return jsonify({
        "query": query,
        "mode": "rag",
        "hits": result["fused"],
        "evidence": evidence,
        "answer": answer,
        "path": path,
        "trace": trace,
    })


def _wiki_engine_name(body):
    """T28/W7 引擎选择：engine=navigator|legacy|cards；缺省按索引库拓扑自动路由。

    W7 规则（docs/WIKI-LINE-REFACTOR-V2.md §W7）：有拓扑（出链总数 > 0）→
    navigator（多跳导航）；无拓扑（企业库从没建过 Wiki 线，或卡片页之间没有
    双链）→ cards（卡片层路线）。显式传 engine 时尊重调用方（对照/评测用）；
    不认识的名字返回 None，由调用方 400。
    """
    raw = str(body.get("engine") or "").strip().lower()
    if raw:
        return raw if raw in ("navigator", "legacy", "cards") else None
    return auto_wiki_engine()


def auto_wiki_engine() -> str:
    """按 Wiki 索引库拓扑自动选引擎（W7）。

    先读建库时写的 topology 表；W7 之前的旧库没有这张表，退回按 pages.links
    现算出链总数（现有库零行为回归：有出链仍走 navigator）。从没建过 Wiki 线
    的库（如企业库，连 pages 表都没有）算无拓扑 → cards。
    """
    topo = read_topology(WIKI_INDEX_DB)
    if topo is not None:
        return "navigator" if (topo.get("out_links_total") or 0) > 0 else "cards"
    conn = sqlite3.connect(str(WIKI_INDEX_DB))
    try:
        row = conn.execute(
            "SELECT COALESCE(SUM(json_array_length(links)), 0) FROM pages"
        ).fetchone()
        out_links = int(row[0] or 0)
    except sqlite3.OperationalError:  # 无 pages 表：从没建过 Wiki 线（如企业库）
        out_links = 0
    finally:
        conn.close()
    return "navigator" if out_links > 0 else "cards"


def _navigator_result(query, engine, body):
    """navigator 引擎的共用管道（T28）：粗筛 -> 多跳导航 -> 原始笔记取证 -> 回答模型作答。

    导航降级（state.degraded）时路由到 RAG 线入口 KBAnswer.ask 补答，回答前注明
    「没有专门页面」。返回 (result, None) 或 (None, {"error": ...})，由调用方转 HTTP。
    """
    try:
        provider = build_provider()
    except Exception as exc:
        return None, {"error": f"决策模型不可用：{exc}"}
    state, result = nav_adapter.run_navigator(
        query=query,
        provider=provider,
        db_path=WIKI_INDEX_DB,
        model_name=(dt_config() or {}).get("model"),
        max_hops=int(body.get("max_hops") or WIKI_MAX_HOPS),
        max_pages=int(body.get("max_pages") or WIKI_MAX_PAGES),
        pages_per_hop=int(body.get("pages_per_round") or WIKI_PAGES_PER_ROUND),
    )
    if state.degraded:
        rag_result = engine.ask(query)
        result = nav_adapter.with_rag_fallback(query, result, rag_result)
    return result, None


def _cards_result(query, engine, body):
    """cards 引擎的共用管道（W7）：选卡 -> 双链反查原始笔记 -> 带行号取证 -> 作答。

    与 _navigator_result 对称：决策 provider 构造失败按错误信封返回；没作答
    （降级或无证据，answer 为 None）时路由到 RAG 线入口 KBAnswer.ask 补答，
    回答前注明「没有专门页面」。卡片层读的 files/links/chunks 表在所选库的
    RAG 索引里（engine.db_path），与 KBAnswer 同一份数据、同一层证据。
    """
    try:
        provider = build_provider()
    except Exception as exc:
        return None, {"error": f"决策模型不可用：{exc}"}
    _pick, result = cards_adapter.run_cards(
        query=query,
        provider=provider,
        db_path=engine.db_path,
        model_name=(dt_config() or {}).get("model"),
    )
    if result.get("answer") is None:
        rag_result = engine.ask(query)
        result = nav_adapter.with_rag_fallback(query, result, rag_result)
    return result, None


@app.route("/api/wiki", methods=["POST"])
def api_wiki():
    """LLM Wiki 入口接口：目录选页 -> 读取正文 -> LingDT 决策按需双链扩展 -> 回答模型作答。

    请求 JSON：{query, engine, max_rounds, pages_per_round, max_pages, max_hops}
      query          —— 用户问题（必填）；
      engine         —— T28/W7 引擎选择：navigator（kb_retrieval.navigator 多跳导航）、
                        legacy（旧 KBWikiAgent，对照/回退用，行为与接线前完全一致）、
                        cards（卡片层，无拓扑库的专用路线：选卡+双链反查）；
                        不传时按索引库拓扑自动路由（有出链→navigator，无→cards）；
      其余四项为流程上限覆盖项（可省略，默认取 kb_config 的 WIKI_* 常量，
      含义见《知识库检索系统-使用文档.md》「上限默认值与调整方法」；
      navigator 模式只消费 max_pages/max_hops/pages_per_round，max_rounds 忽略；
      cards 模式不消费这四项）。
    返回 JSON：两种引擎共用同一响应形状（目录解析状态、每轮选页/读页/扩展溯源、
      每轮充分性判断、停止原因、完整性标注、证据、回答、检索轨迹、决策 API 调用日志）。
    说明：本接口会调用 LingDT 决策 API 与 DeepSeek 回答模型（密钥读自 Electron 应用设置文件，
    由后端代理调用，浏览器不接触密钥），单次请求耗时 = 决策轮数 x 调用耗时 + 作答耗时。
    """
    body = request.get_json(force=True)
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"error": "问题不能为空"}), 400
    engine, error = _requested_engine(body)
    if error:
        return error
    wiki_engine = _wiki_engine_name(body)
    if wiki_engine is None:
        return jsonify({"error": "engine 只支持 navigator / legacy / cards"}), 400
    if wiki_engine == "legacy":
        agent = KBWikiAgent(engine)
        result = agent.run(
            query=query,
            max_rounds=int(body.get("max_rounds") or WIKI_MAX_ROUNDS),
            pages_per_round=int(body.get("pages_per_round") or WIKI_PAGES_PER_ROUND),
            max_pages=int(body.get("max_pages") or WIKI_MAX_PAGES),
            max_hops=int(body.get("max_hops") or WIKI_MAX_HOPS),
        )
        return jsonify(result)
    if wiki_engine == "cards":
        result, err = _cards_result(query, engine, body)
        if err:
            return jsonify(err), 502
        return jsonify(result)
    result, err = _navigator_result(query, engine, body)
    if err:
        return jsonify(err), 502
    return jsonify(result)


@app.route("/api/wiki/stream", methods=["POST"])
def api_wiki_stream():
    """以 NDJSON 逐条推送 LLM Wiki 的真实进度，最后推送完整结果（engine 选择同 /api/wiki）。"""
    body = request.get_json(force=True)
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"error": "问题不能为空"}), 400
    engine, error = _requested_engine(body)
    if error:
        return error
    wiki_engine = _wiki_engine_name(body)
    if wiki_engine is None:
        return jsonify({"error": "engine 只支持 navigator / legacy / cards"}), 400
    if wiki_engine == "cards":
        # cards 管道同 navigator 不是生成器：按「选卡 -> 反查取证/作答 -> 结果」三段推。
        def generate():
            def _emit(event):
                return json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"

            try:
                yield _emit({"type": "progress", "stage": "卡片选择",
                             "detail": "决策模型在卡片池里挑用户问的实体/概念", "status": "active"})
                yield _emit({"type": "progress", "stage": "反查取证与作答",
                             "detail": "顺双链反查原始笔记，取带行号原文作答", "status": "active"})
                result, err = _cards_result(query, engine, body)
                if err:
                    yield _emit({"type": "error", "message": err.get("error", "cards 失败")})
                    return
                yield _emit({"type": "progress", "stage": "检索完成",
                             "detail": result.get("stop_reason", ""), "status": "done"})
                yield _emit({"type": "result", "data": result})
            except Exception as exc:
                yield json.dumps({"type": "error", "message": str(exc)},
                                 ensure_ascii=False) + "\n"
    elif wiki_engine == "legacy":
        agent = KBWikiAgent(engine)

        def generate():
            try:
                for event in agent.run_events(
                    query=query,
                    max_rounds=int(body.get("max_rounds") or WIKI_MAX_ROUNDS),
                    pages_per_round=int(body.get("pages_per_round") or WIKI_PAGES_PER_ROUND),
                    max_pages=int(body.get("max_pages") or WIKI_MAX_PAGES),
                    max_hops=int(body.get("max_hops") or WIKI_MAX_HOPS),
                ):
                    yield json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
            except Exception as exc:
                yield json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False) + "\n"
    else:
        # navigator 管道不是生成器：按「粗筛 -> 导航/取证/作答 -> 结果」三段推粗粒度进度。
        def generate():
            def _emit(event):
                return json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"

            try:
                yield _emit({"type": "progress", "stage": "起始页粗筛",
                             "detail": "WikiSearch 文件级命中映射为页面候选", "status": "active"})
                yield _emit({"type": "progress", "stage": "多跳导航与取证",
                             "detail": "决策模型逐跳选页/读页，取原始笔记正文作答", "status": "active"})
                result, err = _navigator_result(query, engine, body)
                if err:
                    yield _emit({"type": "error", "message": err.get("error", "navigator 失败")})
                    return
                yield _emit({"type": "progress", "stage": "检索完成",
                             "detail": result.get("stop_reason", ""), "status": "done"})
                yield _emit({"type": "result", "data": result})
            except Exception as exc:
                yield json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False) + "\n"

    response = Response(stream_with_context(generate()), mimetype="application/x-ndjson")
    response.headers["Cache-Control"] = "no-cache, no-transform"
    response.headers["X-Accel-Buffering"] = "no"
    return response


if __name__ == "__main__":
    # app.run：启动 Flask 内置开发服务器（本地单人使用，无需部署到 Nginx 等正式服务器）。
    # threaded=False：不启用多线程处理请求。原因见 _engine 单例说明——
    # SQLite 连接与 Qdrant 本地句柄都绑定创建线程/进程，多线程并发访问会出错，
    # 本地可视化界面是串行的人机交互场景，单线程完全够用且更稳。
    # debug=False：不开启调试模式（调试器的重载器会重启进程，导致单例句柄失效）。
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)
