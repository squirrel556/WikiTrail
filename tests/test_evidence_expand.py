# -*- coding: utf-8 -*-
"""seam = kb_search.expand.expand_evidence（证据回补，small-to-big）。

抓住什么：
  - 命中片段能被补成「所属章节」（同一篇笔记 + 同一标题路径）；
  - 章节超长时退回「命中片段 + 前一段 + 后一段」，不会把整篇文档塞进上下文；
  - 表格章节例外：整节保留、不截断（半张表比不补更糟）；
  - 找不到章节时的兜底（退回前后段）与彻底放弃（保持原片段，行为与回补前一致）；
  - 回补不改动入参，证据条目只多出 expand_mode / expand_chars 两个标记；
  - 回补后的整节证据在作答层能多抽一句、引用行号覆盖整节。

抓不到什么：
  - 回补对「答案对不对」的影响——那要跑评测集与人工抽检；
  - 真实索引里章节分布的极端情况。

运行：.venv/Scripts/python.exe -m pytest tests/test_evidence_expand.py -q
"""

import sqlite3

import kb_tables
from kb_search.compose import compose_answer, extract_sentences
from kb_search.expand import (
    NEIGHBOR_EXPAND_MAX_CHARS,
    SECTION_EXPAND_MAX_CHARS,
    expand_evidence,
    expand_hit,
)

TITLE = "中国移动_智能客服系统_需求规格说明书"


def make_db(tmp_path, docs):
    """建最小索引库：docs = [(rel_path, [(seq, heading_path, text, start, end), ...]), ...]。"""
    db = tmp_path / "kb_index.db"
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
        "note_type": "原始笔记",
        "is_evidence": True,
        "heading_path": heading,
        "seq": seq,
        "start_line": start,
        "end_line": end,
        "text": text,
        "source": "直接命中",
        "match_type": "全文精确",
        "score": 0.5,
    }


def test_small_section_is_expanded_to_whole_section(tmp_path):
    """章节不长时，回补整节：两段都进来，行号覆盖整节。"""
    rel = TITLE + ".md"
    heading = "二、系统功能要求"
    db, conn = make_db(tmp_path, [(rel, [
        (0, "一、概述", "概述一段。", 1, 5),
        (1, heading, "命中段：响应时长不超过三秒。", 10, 14),
        (2, heading, "同节后段：并发要求五百。", 15, 20),
    ])])
    ev = make_evidence(rel, seq=1, heading=heading)
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "section"
    assert "响应时长不超过三秒" in out["text"] and "并发要求五百" in out["text"]
    assert "概述一段" not in out["text"]          # 别的章节不进来
    assert (out["start_line"], out["end_line"]) == (10, 20)
    assert ev["text"] == "命中的那一段。"           # 入参不变
    conn.close()


def test_long_section_falls_back_to_neighbors(tmp_path):
    """章节超过上限时退回前后段：只多带一段前、一段后，字数受控。"""
    rel = TITLE + ".md"
    heading = "三、接口清单"
    big = "接口说明" * 120                        # 每段约 480 字
    db, conn = make_db(tmp_path, [(rel, [
        (0, heading, big, 1, 10),
        (1, heading, "前一段：" + big, 11, 20),
        (2, heading, "命中段：需要鉴权。", 21, 30),
        (3, heading, "后一段：" + big, 31, 40),
        (4, heading, big, 41, 50),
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
    """章节里有表格时整节保留，哪怕超过上限（半张表比不补更糟）。"""
    rel = TITLE + ".md"
    heading = "四、项目人员清单"
    rows = "".join(f"<tr><td>角色{i}</td><td>姓名{i}</td></tr>" for i in range(50))
    table = f"<table><thead><tr><th>角色</th><th>姓名</th></tr></thead><tbody>{rows}</tbody></table>"
    db, conn = make_db(tmp_path, [(rel, [
        (0, heading, "表格说明一段。", 1, 5),
        (1, heading, table, 6, 60),
    ])])
    assert len(table) > SECTION_EXPAND_MAX_CHARS
    ev = make_evidence(rel, seq=1, heading=heading, text=table, start=6, end=60)
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "section"
    assert kb_tables.has_table(out["text"])
    assert out["text"].count("<tr>") >= 50
    conn.close()


def test_missing_section_falls_back_to_neighbors(tmp_path):
    """标题路径对不上（或空标题）时，仍能退回前后段。"""
    rel = TITLE + ".md"
    db, conn = make_db(tmp_path, [(rel, [
        (0, "一、概述", "前一段内容。", 1, 5),
        (1, "二、需求", "命中的那一段。", 6, 10),
        (2, "三、结论", "后一段内容。", 11, 15),
    ])])
    ev = make_evidence(rel, seq=1, heading="不存在的章节")
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "neighbors"
    assert "前一段内容" in out["text"] and "后一段内容" in out["text"]
    conn.close()


def test_single_chunk_section_expands_to_itself(tmp_path):
    """只有一段的章节：回补结果就是它自己，行号不变。"""
    rel = TITLE + ".md"
    db, conn = make_db(tmp_path, [(rel, [(0, "一、概述", "只有这一段。", 1, 4)])])
    ev = make_evidence(rel, seq=0, heading="一、概述", text="只有这一段。", start=1, end=4)
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "section"
    assert out["text"] == "只有这一段。"
    assert (out["start_line"], out["end_line"]) == (1, 4)
    conn.close()


def test_unknown_document_is_left_untouched(tmp_path):
    """库里查不到这篇笔记：原样返回，行为与回补前一致。"""
    db, conn = make_db(tmp_path, [("别的笔记.md", [(0, "", "无关内容。", 1, 3)])])
    ev = make_evidence("不存在.md", seq=0, heading="", text="命中的那一段。")
    out = expand_hit(conn, ev)
    assert out["expand_mode"] == "none"
    assert out["text"] == "命中的那一段。"
    conn.close()


def test_expand_evidence_keeps_order_and_flags(tmp_path):
    """批量回补：顺序不变、每条都带标记、入参列表不被改写。"""
    rel = TITLE + ".md"
    db, conn = make_db(tmp_path, [(rel, [
        (0, "一、概述", "概述一段。", 1, 5),
        (1, "一、概述", "概述二段。", 6, 9),
    ])])
    evs = [make_evidence(rel, seq=0, heading="一、概述"), make_evidence("别的.md", seq=0)]
    out = expand_evidence(conn, evs)
    assert [x["rel_path"] for x in out] == [rel, "别的.md"]
    assert out[0]["expand_mode"] == "section" and out[1]["expand_mode"] == "none"
    assert all("expand_chars" in x for x in out)
    assert evs[0]["text"] == "命中的那一段。"
    conn.close()


def test_expanded_section_yields_more_sentences_and_wide_line_span(tmp_path):
    """回补成整节后：作答层多抽一句，引用行号覆盖整节。"""
    rel = TITLE + ".md"
    heading = "二、告警定义"
    db, conn = make_db(tmp_path, [(rel, [
        (0, heading, "告警是指监控指标越过阈值后产生的通知。", 10, 12),
        (1, heading, "告警分为提示、重要、严重三级。", 13, 16),
        (2, heading, "处理告警需要先确认影响范围。", 17, 20),
    ])])
    ev = make_evidence(rel, seq=1, heading=heading, text="告警分为提示、重要、严重三级。", start=13, end=16)
    out = expand_evidence(conn, [ev])[0]
    sents_expanded = extract_sentences(out["text"], ["告警"], max_sentences=3)
    sents_plain = extract_sentences(ev["text"], ["告警"], max_sentences=2)
    assert len(sents_expanded) > len(sents_plain)

    parsed = {"keywords": ["告警"], "exact_terms": []}
    answer = compose_answer(parsed, [out])
    assert answer["citations"][0]["start_line"] == 10
    assert answer["citations"][0]["end_line"] == 20
    assert answer["citations"][0]["expand_mode"] == "section"
    conn.close()
