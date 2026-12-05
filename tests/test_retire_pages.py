# -*- coding: utf-8 -*-
"""W25：retire_pages 的六条验收测试（docs/W25-RETIRE-PROMPT.md §4）。"""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import retire_pages as RP  # noqa: E402

pytestmark = pytest.mark.wiki_line

WIKI = "wiki"


def _mk_db(path: Path):
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE pages (canonical TEXT, page_path TEXT, page_type TEXT, degree REAL,
                            definition TEXT, summary TEXT, aliases TEXT, links TEXT,
                            sources TEXT, backlinks TEXT);
        CREATE TABLE alias_index (alias TEXT, canonical TEXT);
    """)
    rows = [
        # canon, aliases, links, backlinks
        ("宋体", "[]", "[]", "[]"),
        ("调剂", "[]", '["宋体"]', "[]"),
        # HTML 真实库 21 链、高链页测试 10 链：都应被 n_links>=10 规则排除（删前先断链）
        ("HTML", "[]", "[" + ",".join(f'"l{i}"' for i in range(10)) + "]", "[]"),
        ("Langchain", "[]", '["Python"]', "[]"),
        ("高链页", "[]", "[" + ",".join(f'"页{i}"' for i in range(10)) + "]", "[]"),
        ("存活页", "[]", '["宋体"]', "[]"),
    ]
    for canon, al, lk, bl in rows:
        conn.execute(
            "INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?,?)",
            (canon, str(Path(WIKI) / f"{canon}.md"), "concept", 1, "d", "s", al, lk, "[]", bl),
        )
    conn.commit()
    conn.close()


def _mk_report(path: Path, verdicts: dict):
    with path.open("w", encoding="utf-8") as fh:
        for canon, v in verdicts.items():
            fh.write(json.dumps({"canonical": canon, "verdict": v, "reason": "r", "n_sources": 1, "n_links": 1}, ensure_ascii=False) + "\n")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    db = tmp_path / "idx.db"
    wiki = tmp_path / WIKI
    wiki.mkdir()
    report = tmp_path / "audit.jsonl"
    backup = tmp_path / "retired.jsonl"
    _mk_db(db)
    _mk_report(report, {"宋体": "noise", "调剂": "noise", "HTML": "noise",
                        "Langchain": "noise", "高链页": "noise", "unsure页": "unsure",
                        "keep页": "keep", "存活页": "keep", "不存在页": "noise"})
    monkeypatch.setattr(RP, "BACKUP_LOG", backup)
    return {"db": db, "wiki": wiki, "report": report, "backup": backup}


def test_dry_run_writes_nothing(env):
    RP.main(["--db", str(env["db"]), "--wiki-out", str(env["wiki"]), "--report", str(env["report"]),
             "--out", str(env["db"].parent / "r.json")])
    assert not env["backup"].exists()
    conn = sqlite3.connect(env["db"])
    assert conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 6
    conn.close()


def test_unsure_and_keep_passively_filtered(env):
    retire, skipped = RP.plan_retire(RP._parse_report(env["report"]), env["db"], env["wiki"])
    names = [i["canonical"] for i in retire]
    assert "unsure页" not in names and "keep页" not in names


def test_exclusion_list_skips(env):
    retire, skipped = RP.plan_retire(RP._parse_report(env["report"]), env["db"], env["wiki"])
    names = {i["canonical"] for i in retire}
    skip = {s["canonical"]: s["reason"] for s in skipped}
    assert "Langchain" not in names and "Langchain" in skip and "合并" in skip["Langchain"]
    assert "HTML" not in names and "HTML" in skip
    assert "高链页" not in names and "断链" in skip["高链页"]
    assert "不存在页" in skip


def test_apply_backs_up_every_page(tmp_path, env):
    RP.apply_retire(RP.plan_retire(RP._parse_report(env["report"]), env["db"], env["wiki"])[0],
                    env["db"], env["wiki"], prune_files=False, backup_log=env["backup"])
    lines = env["backup"].read_text(encoding="utf-8").splitlines()
    backups = [json.loads(l) for l in lines]
    assert {b["canonical"] for b in backups} == {"宋体", "调剂"}
    assert all({"canonical", "aliases", "definition", "summary", "sources", "links"} <= set(b) for b in backups)


def test_apply_cleans_dead_links(tmp_path, env):
    RP.apply_retire(RP.plan_retire(RP._parse_report(env["report"]), env["db"], env["wiki"])[0],
                    env["db"], env["wiki"], prune_files=False, backup_log=env["backup"])
    conn = sqlite3.connect(env["db"])
    remaining = {r[0]: json.loads(r[1] or "[]") for r in conn.execute("SELECT canonical, links FROM pages")}
    conn.close()
    # 宋体/调剂 都退役了；存活页（keep，链到宋体）的链接应被清成空
    assert "宋体" not in remaining and "调剂" not in remaining
    assert remaining["存活页"] == []


def test_no_prune_files_keeps_files(env, tmp_path):
    for canon in ("宋体", "调剂"):
        (env["wiki"] / f"{canon}.md").write_text("x", encoding="utf-8")
    RP.apply_retire(RP.plan_retire(RP._parse_report(env["report"]), env["db"], env["wiki"])[0],
                    env["db"], env["wiki"], prune_files=False, backup_log=env["backup"])
    assert (env["wiki"] / "宋体.md").exists() and (env["wiki"] / "调剂.md").exists()
