# -*- coding: utf-8 -*-
"""W14 第 3 步：kb_retrieval.evidence_expand（Wiki 线私有回补 + 总预算）的契约测试。

与 kb_search.expand 同规则（整节 <=1500 / 邻段 <=900 / 表格整节保留），
用例口径复用 tests/test_evidence_expand.py（用户 RAG 线用例的镜像），
另加 W14 独有部分：
  - EVIDENCE_CONTEXT_BUDGET 总预算：超预算条目退回未回补原文块并标注；
  - 综述条目（source=wiki-summary）不回补但占预算；
  - answerer.answer(conn=...) 接线：作答前完成回补；
  - 验收断言：每条回补证据以句号或表格行结尾（不拦腰截断）。

全离线：直接构造 chunks/files 表，不调任何模型（fake llm）。
"""
import sqlite3

import pytest

from kb_retrieval.answerer import answer
from kb_retrieval.evidence_expand import (
    EVIDENCE_CONTEXT_BUDGET,
    NEIGHBOR_EXPAND_MAX_CHARS,
    SECTION_EXPAND_MAX_CHARS,
    expand_evidence,
    expand_hit,
)

pytestmark = pytest.mark.wiki_line

TITLE = "中国移动_智能客服系统_需求规格说明书"


def make_db(tmp_path, docs):
    """最小索引库：docs = [(rel_path, [(seq, heading, text, start, end), ...]), ...]。"""
    db = tmp_path / "expand_private.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, rel_path TEXT, title TEXT,"
                 " note_type TEXT, is_empty INTEGER, is_evidence INTEGER)")
    conn.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, file_id INTEGER, seq INTEGER,"
                 " heading_path TEXT, start_line INTEGER, end_line INTEGER, text TEXT)")
    for file_id, (rel_path, rows) in enumerate(docs, start=1):
        conn.execute("INSERT INTO files VALUES (?,?,?,?,?,?)",
                     (file_id, rel_path, TITLE, "原始笔记", 0, 1))
        for seq, heading, text, start, end in rows:
            conn.execute("INSERT INTO chunks (file_id, seq, heading_path, start_line, end_line, text)"
                         " VALUES (?,?,?,?,?,?)", (file_id, seq, heading, start, end, text))
    conn.commit()
    return db, conn


def make_evidence(rel_path, seq, heading="", text="命中的那一段。", start=10, end=14):
    return {
        "rel_path": rel_path,
        "abs_path": "/vault/" + rel_path,
        "title": TITLE,
        "heading_path": heading,
        "seq": seq,
        "text": text,
        "start_line": start,
        "end_line": end,
        "source": "raw_note",
        "n": 1,
    }


def summary_evidence(text="综述：RAG 是检索增强生成的范式。"):
    return {
        "n": 1,
        "text": text,
        "rel_path": "概念/RAG.md",
        "abs_path": "",
        "start_line": 0,
        "end_line": 0,
        "title": "RAG",
        "heading_path": "",
        "score": 0.0,
        "source": "wiki-summary",
    }


# ---------- 规则镜像（与 kb_search.expand 同口径） ----------

def test_small_section_expanded_to_whole_section(tmp_path):
    rel = TITLE + ".md"
    heading = "三、登录模块"
    db, conn = make_db(tmp_path, [(rel, [
        (0, "", "前言。", 1, 2),
        (1, heading, "登录支持账号密码。", 11, 15),
        (2, heading, "登录支持扫码。", 16, 20),
        (3, heading, "登录失败三次锁定。", 21, 25),
        (4, "四、其他", "别节的内容。", 26, 30),
    ])])
    ev = make_evidence(rel, seq=2, heading=heading, text="登录支持扫码。", start=16, end=20)
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "section"
    assert out["text"] == "登录支持账号密码。\n登录支持扫码。\n登录失败三次锁定。"
    assert out["start_line"] == 11 and out["end_line"] == 25   # 行号覆盖整节
    assert ev["text"] == "登录支持扫码。"                      # 入参不被改动
    conn.close()


def test_long_section_falls_back_to_neighbors(tmp_path):
    rel = TITLE + ".md"
    heading = "二、接口设计"
    big = "很" * 600 + "。"
    db, conn = make_db(tmp_path, [(rel, [
        (1, heading, "前一段：" + big, 11, 20),
        (2, heading, "命中段：需要鉴权。", 21, 30),
        (3, heading, "后一段：" + big, 31, 40),
        (4, heading, "再后一段：" + big, 41, 50),
        (5, heading, "第五段：" + big, 51, 60),
        (6, heading, "第六段：" + big, 61, 70),
    ])])
    ev = make_evidence(rel, seq=2, heading=heading, text="命中段：需要鉴权。", start=21, end=30)
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "neighbors"
    assert "命中段：需要鉴权" in out["text"]
    # 预算只够再带一段（每段约 480 字），优先后一段，前一段不带
    assert "后一段" in out["text"] and "前一段" not in out["text"]
    assert len(out["text"]) <= NEIGHBOR_EXPAND_MAX_CHARS
    conn.close()


def test_table_section_is_kept_whole(tmp_path):
    rel = TITLE + ".md"
    heading = "四、项目人员清单"
    rows = "".join(f"<tr><td>角色{i}</td><td>姓名{i}</td></tr>" for i in range(50))
    table = f"<table><thead><tr><th>角色</th><th>姓名</th></tr></thead><tbody>{rows}</tbody></table>"
    db, conn = make_db(tmp_path, [(rel, [
        (0, heading, "表格说明一段。", 1, 5),
        (1, heading, table, 6, 60),
    ])])
    ev = make_evidence(rel, seq=1, heading=heading, text=table, start=6, end=60)
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "section"          # 表格整节保留，不受上限约束
    assert out["text"].endswith("</table>")         # 不拦腰截断半张表
    conn.close()


def test_no_seq_and_no_heading_stays_none(tmp_path):
    """nav 线材料化的整篇证据（无 seq/heading_path）：原样返回，不回补。"""
    rel = TITLE + ".md"
    db, conn = make_db(tmp_path, [(rel, [
        (1, "二、接口设计", "有一段。", 11, 20),
    ])])
    ev = {"rel_path": rel, "text": "整篇笔记正文，几千字……", "start_line": 1,
          "end_line": 300, "title": TITLE, "source": "raw_note", "n": 1}
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "none"
    assert out["text"] == ev["text"]                # 原样
    conn.close()


# ---------- W14 独有：总预算 ----------

def test_budget_cut_falls_back_to_raw_text(tmp_path):
    rel = TITLE + ".md"
    heading = "三、登录模块"
    db, conn = make_db(tmp_path, [(rel, [
        (1, heading, "第一句。" + "很" * 400 + "。", 11, 20),
        (2, heading, "第二句。", 21, 25),
    ])])
    ev = make_evidence(rel, seq=1, heading=heading,
                       text="第一句。" + "很" * 400 + "。", start=11, end=20)
    # 预算压到 100：回补后约 400+ 字装不下 → 退回未回补原文块并标注
    out = expand_evidence(conn, [ev], budget=100)
    assert out[0]["expand_mode"] == "budget-cut"
    assert out[0]["text"].endswith("（已截断至节内）")
    assert ev["text"][:5] in out[0]["text"]          # 原文块内容保留
    conn.close()


def test_budget_first_item_expanded_second_cut(tmp_path):
    rel = TITLE + ".md"
    h1, h2 = "三、登录模块", "四、接口设计"
    para = "段落甲乙丙丁。" * 20                       # 约 180 字
    db, conn = make_db(tmp_path, [(rel, [
        (1, h1, para, 11, 20),
        (2, h1, para, 21, 30),
        (3, h2, para, 31, 40),
        (4, h2, para, 41, 50),
    ])])
    ev1 = make_evidence(rel, seq=1, heading=h1, text=para, start=11, end=20)
    ev2 = make_evidence(rel, seq=3, heading=h2, text=para, start=31, end=40)
    # 预算 400：第一条（节回补约 360 字）收下，第二条装不下退回
    out = expand_evidence(conn, [ev1, ev2], budget=400)
    assert out[0]["expand_mode"] == "section"        # 先到的优先回补
    assert out[1]["expand_mode"] == "budget-cut"     # 按证据顺序退回
    conn.close()


def test_summary_not_expanded_but_consumes_budget(tmp_path):
    rel = TITLE + ".md"
    heading = "三、登录模块"
    para = "段落甲乙丙丁。" * 20
    db, conn = make_db(tmp_path, [(rel, [
        (1, heading, para, 11, 20),
        (2, heading, para, 21, 30),
    ])])
    ev = make_evidence(rel, seq=1, heading=heading, text=para, start=11, end=20)
    summary = summary_evidence("综述占位。" * 20)   # 约 100 字
    # 预算 150：综述占掉 100，剩 50 装不下节回补（约 360 字）→ 原文块被退回
    out = expand_evidence(conn, [summary, ev], budget=150)
    assert out[0]["source"] == "wiki-summary"
    assert out[0]["text"] == summary["text"]         # 综述不回补、原样
    assert out[1]["expand_mode"] == "budget-cut"     # 但占预算，挤掉后面的回补
    conn.close()


def test_default_budget_constant():
    assert EVIDENCE_CONTEXT_BUDGET == 6000
    assert SECTION_EXPAND_MAX_CHARS == 1500          # 与 kb_search.expand 同值同义
    assert NEIGHBOR_EXPAND_MAX_CHARS == 900


# ---------- answerer 接线与验收断言 ----------

def test_answerer_expands_before_prompt(tmp_path):
    """answer(conn=...)：作答前完成按节回补，提示词里是整节文本。"""
    rel = TITLE + ".md"
    heading = "三、登录模块"
    db, conn = make_db(tmp_path, [(rel, [
        (1, heading, "登录支持账号密码。", 11, 15),
        (2, heading, "登录支持扫码。", 16, 20),
        (3, "四、其他", "别节。", 21, 25),
    ])])
    captured = {}

    def fake_llm(messages, cfg):
        captured["messages"] = messages
        return {"action": "answer", "answer": "支持扫码与密码。[1]",
                "used_evidence": [1], "insufficient": False}

    ev = make_evidence(rel, seq=2, heading=heading, text="登录支持扫码。", start=16, end=20)
    result = answer("登录方式有哪些", [ev], llm=fake_llm, cfg={}, conn=conn)
    user = captured["messages"][1]["content"]
    assert "登录支持账号密码" in user            # 整节进提示词（回补生效）
    assert "别节" not in user                    # 别节不进来
    assert result.citations and result.citations[0]["start_line"] == 11
    conn.close()


def test_expanded_evidence_ends_with_sentence_or_table_row(tmp_path):
    """验收：回补证据不拦腰截断——以句号或表格行结尾。"""
    rel = TITLE + ".md"
    table = "<table><tr><td>a</td><td>b</td></tr></table>"
    big = "很" * 400 + "。"
    db, conn = make_db(tmp_path, [(rel, [
        (1, "一、表格节", table, 11, 20),
        (2, "二、长节", "前段：" + big, 21, 30),
        (3, "二、长节", "命中段：鉴权说明。", 31, 35),
        (4, "二、长节", "后段：" + big, 36, 45),
    ])])
    hits = [
        make_evidence(rel, seq=1, heading="一、表格节", text=table, start=11, end=20),
        make_evidence(rel, seq=3, heading="二、长节", text="命中段：鉴权说明。", start=31, end=35),
    ]
    out = expand_evidence(conn, hits)
    for item in out:
        assert item["expand_mode"] in ("section", "neighbors", "none")
        text = item["text"]
        assert text.endswith("。") or text.endswith("</table>")   # 不拦腰截断
    conn.close()


def test_whole_note_not_replaced_by_preamble_chunks(tmp_path):
    """回归守卫：整篇证据（heading_path 空、无 seq）即使库里存在空标题片段，
    也不被「前言几段」误替换——text 原样保留。"""
    rel = TITLE + ".md"
    db, conn = make_db(tmp_path, [(rel, [
        (1, "", "开头前言段。", 1, 5),
        (2, "", "元信息段。", 6, 10),
        (3, "二、接口设计", "正文段。", 11, 20),
    ])])
    ev = {"rel_path": rel, "text": "整篇笔记全部正文，不能被前言替换。", "start_line": 1,
          "end_line": 300, "title": TITLE, "source": "raw_note", "n": 1,
          "heading_path": ""}
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "none"
    assert out["text"] == ev["text"]
    conn.close()
