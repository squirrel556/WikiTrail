# -*- coding: utf-8 -*-
"""W14 第 2 步：综述分层使用的契约测试。

抓住什么：
  - materialize_evidence：命中页的 LLM 综述作为首条证据（source=wiki-summary），
    其后接原文块（source=raw_note）；同一页综述只进一次；旧库无 summary 列退化；
  - answerer：提示词明确标注综述为 AI 归纳定位参考；引用综述编号视为无效引用
    （invalid_citation / invalid_field），citations 只允许指向原文块；
  - 只剩综述、没有可引用原文块时不调模型直接拒答。

全离线：不调任何模型（fake llm），数据库与笔记文件都用临时目录构造。
"""
import sqlite3

import pytest

from kb_retrieval.answerer import answer, build_evidence, build_prompt
from kb_retrieval.nav_adapter import materialize_evidence
from kb_retrieval.navigator import NavState

pytestmark = pytest.mark.wiki_line


SUMMARY = "RAG 是一种把检索与生成拼在一起的范式：先查资料再回答。"


def make_state(evidence_placeholders, query="RAG是什么"):
    return NavState(
        query=query,
        start_pages=[],
        visited={},
        evidence=evidence_placeholders,
        hops=[],
        stop_reason="证据足够",
        degraded=False,
        usage={},
        start_candidates=[],
    )


def make_db(tmp_path, with_summary=True):
    """8 列 pages 表（含 summary）+ RAG 页带来源笔记。"""
    db = tmp_path / "summary_layer.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    cols = ("canonical TEXT PRIMARY KEY, page_path TEXT, page_type TEXT, "
            "aliases TEXT, definition TEXT, links TEXT, sources TEXT "
            + (", summary TEXT" if with_summary else ""))
    conn.execute("CREATE TABLE pages (" + cols + ")")
    row = ("RAG", "概念/RAG.md", "concept", "[]", "检索增强生成", "[]",
           '[{"rel_path": "notes/a.md", "start_line": 1, "end_line": 9}]')
    if with_summary:
        row = row + (SUMMARY,)
    conn.execute("INSERT INTO pages VALUES (" + ",".join(["?"] * len(row)) + ")", row)
    conn.commit()
    conn.close()
    return str(db)


def make_vault(tmp_path):
    vault = tmp_path / "vault"
    (vault / "notes").mkdir(parents=True)
    (vault / "notes" / "a.md").write_text("RAG 是检索增强生成。\n先查资料再回答。\n",
                                         encoding="utf-8")
    return vault


def summary_dict(n=1, text=SUMMARY):
    return {
        "n": n,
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


def raw_dict(n=1):
    return {
        "n": n,
        "text": "RAG 是检索增强生成。先查资料再回答。",
        "rel_path": "notes/a.md",
        "abs_path": "",
        "start_line": 1,
        "end_line": 9,
        "title": "a",
        "heading_path": "",
        "score": 1.0,
        "source": "raw_note",
    }


class RaisingLLM:
    """只要被调用就报错（用于断言「没调模型」）。"""

    def __call__(self, messages, cfg):
        raise AssertionError("LLM 不应被调用")


# ---------- materialize_evidence：综述首条 ----------

def test_summary_is_first_evidence(tmp_path):
    db = make_db(tmp_path)
    vault = make_vault(tmp_path)
    out = materialize_evidence(make_state([{"canonical": "RAG"}]),
                               db_path=db, vault_root=vault)
    assert out[0]["source"] == "wiki-summary"
    assert out[0]["text"] == SUMMARY
    assert out[0]["title"] == "RAG"
    assert out[0]["n"] == 0                    # W16：综述不占编号
    assert out[1]["source"] == "raw_note"
    assert out[1]["rel_path"] == "notes/a.md"
    assert out[1]["n"] == 1                    # 原文块从 1 起连续


def test_summary_dedup_by_canonical(tmp_path):
    db = make_db(tmp_path)
    vault = make_vault(tmp_path)
    out = materialize_evidence(make_state([{"canonical": "RAG"},
                                          {"canonical": "RAG"}]),
                               db_path=db, vault_root=vault)
    summaries = [e for e in out if e["source"] == "wiki-summary"]
    assert len(summaries) == 1                  # 同页综述只进一次
    assert len(out) == 2                        # 综述 + 原文块各一条


def test_legacy_db_without_summary_column(tmp_path):
    db = make_db(tmp_path, with_summary=False)
    vault = make_vault(tmp_path)
    out = materialize_evidence(make_state([{"canonical": "RAG"}]),
                               db_path=db, vault_root=vault)
    assert all(e["source"] == "raw_note" for e in out)   # 旧库退化，不带综述


# ---------- answerer：综述标记与引用红线 ----------

def test_prompt_marks_summary_as_uncitable():
    ev = build_evidence([summary_dict(), raw_dict()])
    messages = build_prompt("RAG是什么", ev)
    user = messages[1]["content"]
    assert "不可引用" in user                       # 头部动态文案
    assert "【综述·不可引用】《RAG》" in user        # W16：综述段没有 [n] 前缀
    assert "[1] 《RAG》" not in user
    assert "综述无编号" in user                      # 尾部红线句


def test_citing_zero_number_is_invalid(tmp_path):
    """W16：综述没有编号；模型硬写 [0]（综述占位）也不算有效引用。"""
    action = {
        "action": "answer",
        "answer": "RAG 是检索增强生成。[0]",
        "used_evidence": [0],
        "insufficient": False,
    }
    result = answer("RAG是什么", [summary_dict(), raw_dict()],
                    llm=lambda m, c: action, cfg={})
    assert result.invalid_citation == [0]
    assert result.invalid_field == [0]
    assert result.citations == []               # citations 只认原文块
    assert result.no_valid_citation is True


def test_citing_raw_block_is_valid():
    action = {
        "action": "answer",
        "answer": "RAG 是检索增强生成。[1]",
        "used_evidence": [1],
        "insufficient": False,
    }
    result = answer("RAG是什么", [summary_dict(), raw_dict()],
                    llm=lambda m, c: action, cfg={})
    assert result.invalid_citation == []
    assert result.used_evidence == [1]
    assert len(result.citations) == 1
    assert result.citations[0]["rel_path"] == "notes/a.md"   # 可反查原文


def test_prompt_order_summary_first_then_raw():
    ev = build_evidence([summary_dict(), raw_dict()])
    messages = build_prompt("RAG是什么", ev)
    user = messages[1]["content"]
    assert user.index("【综述·不可引用】《RAG》") < user.index("[1] 《a》")  # 综述首段在前


def test_raw_blocks_number_contiguously_after_summary():
    """综述不占编号，原文块从 1 连续，[n] 与证据列表严格一一对应。"""
    ev = build_evidence([summary_dict(), raw_dict(), raw_dict()])
    assert [e.n for e in ev] == [0, 1, 2]


def test_only_summary_skips_llm():
    """证据池只剩综述（定位参考、不可引用）时不调模型，直接拒答。"""
    result = answer("RAG是什么", [summary_dict()],
                    llm=RaisingLLM(), cfg={})
    assert result.insufficient is True
    assert result.no_valid_citation is True
    assert "未找到足够依据" in result.text

def test_answer_retries_once_on_transient_error():
    """W20：C03 实测网络 10054 把整题打成 0 分，回答调用要重试一次再报错。"""
    calls = []

    def flaky(messages, cfg):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionResetError("远程主机强迫关闭了一个现有的连接")
        return {"action": "answer", "answer": "RAG 是先检索再生成的技术。[1]"}

    res = answer("RAG 是什么", [raw_dict()], llm=flaky, cfg={})
    assert len(calls) == 2
    assert not res.error
