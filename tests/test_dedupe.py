# -*- coding: utf-8 -*-
# ============== 测试：W23 存量修复脚本（3.1 归并 / 3.2 别名清理 / 备份）==============
# 运行：.venv\Scripts\python.exe -m pytest tests/test_dedupe.py -q

import json

import pytest

from kb_ingest.schema import RefinedGroup, WikiPage
from tools import dedupe_index as D

pytestmark = pytest.mark.wiki_line


def _g(canonical, aliases=None, *, sources=None, confidence=0.9, links=None) -> RefinedGroup:
    return RefinedGroup(canonical=canonical, aliases=aliases or [], type="concept",
                        definition="定义", links=links or [], confidence=confidence,
                        sources=sources or [])


def _write_groups(path, groups, merges=None):
    payload = {"count": len(groups), "merges": merges or [],
               "groups": [g.model_dump() for g in groups]}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_repair_merges_duplicates_and_clears_sources(tmp_path):
    """3.1：字面重复页合成一页；写回的 sources 必须清空（交给建库重算）。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [
        _g("python", sources=["笔记A.md"]),
        _g("Python", sources=["笔记B.md"]),
    ])
    report = D.repair(groups_path, tmp_path / "report.json")
    data = _read(groups_path)

    assert data["count"] == 1
    assert [g["canonical"] for g in data["groups"]] == ["Python"]   # 大写 +0.05 胜出
    assert data["groups"][0]["sources"] == []
    assert data["_note"] == D.SOURCES_NOTE
    assert report["pages_before"] == 2 and report["pages_after"] == 1
    assert report["merge_details"][0]["into"] == "Python"
    assert report["merge_details"][0]["from"] == ["Python", "python"]
    assert report["merge_details"][0]["scores"]["Python"] > report["merge_details"][0]["scores"]["python"]


def test_alias_pollution_removed_before_merge_keeps_independent_page(tmp_path):
    """3.2：独立页的正名从别人的 aliases 里移除；被污染前不会把该页吞进归并。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [
        _g("Langchain", aliases=["LangChain4j", "框架"]),
        _g("LangChain4j"),
    ])
    report = D.repair(groups_path, tmp_path / "report.json")
    data = _read(groups_path)
    groups = {g["canonical"]: g for g in data["groups"]}

    assert "LangChain4j" not in groups["Langchain"]["aliases"]
    assert "框架" in groups["Langchain"]["aliases"]
    assert "LangChain4j" in groups                      # 独立页没被吞掉
    assert {"page": "Langchain", "removed": "LangChain4j",
            "reason": "该词是另一独立页的正名", "phase": "pre-merge"} in report["alias_removals"]
    assert report["merge_details"] == []                # 没有可归并的组


def test_shared_alias_reported_but_not_merged_away(tmp_path):
    """3.5：同一别名仍指向两张不同的页 -> 只报告，不自动处理。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [
        _g("Retrieval", aliases=["检索"]),
        _g("检索"),
    ])
    before = D.load_groups(groups_path)[0]
    assert D.shared_aliases(before) == {"检索": {"pages": ["Retrieval", "检索"], "action": "manual"}}

    report = D.repair(groups_path, tmp_path / "report.json")
    data = _read(groups_path)
    groups = {g["canonical"]: g for g in data["groups"]}
    assert groups["Retrieval"]["aliases"] == []          # 3.2 已按通用规则移除
    assert report["shared_aliases_before_cleanup"]["检索"]["action"] == "manual"


def test_index_is_not_touched_without_source(tmp_path):
    """不给 --source 时不碰索引：db 文件根本不会被创建。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [_g("A"), _g("a")])
    db = tmp_path / "index.db"
    code = D.main(["--groups", str(groups_path), "--db", str(db),
                   "--out", str(tmp_path / "report.json")])
    assert code == 0
    assert not db.exists()


def test_backup_exists_refuses_to_run(tmp_path):
    """备份不覆盖：第二次运行必须拒绝，且原 groups 文件不被改写。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [_g("A")])
    (tmp_path / D.BACKUP_NAME).write_text("{}", encoding="utf-8")
    before = groups_path.read_text(encoding="utf-8")

    code = D.main(["--groups", str(groups_path), "--out", str(tmp_path / "report.json")])
    assert code == 1
    assert groups_path.read_text(encoding="utf-8") == before


def test_prune_is_dry_run_without_flag(tmp_path):
    """3.4 默认只列不删：dry-run 清单给出，文件还在磁盘上。"""
    wiki = tmp_path / "_wiki"
    (wiki / "概念").mkdir(parents=True)
    (wiki / "概念" / "A.md").write_text("page", encoding="utf-8")
    (wiki / "概念" / "B.md").write_text("stale", encoding="utf-8")
    groups = {"A": _g("A")}
    stale = D.stale_page_files(groups, wiki)
    assert stale == ["概念/B.md"]
    deleted = D.prune_stale_files(groups, wiki, tmp_path / "idx.db", actually_delete=False)
    assert deleted == [] and (wiki / "概念" / "B.md").exists()


def test_prune_deletes_only_under_wiki_out(tmp_path):
    """真删：删清单内的文件、保留期望文件；期望文件不动。"""
    wiki = tmp_path / "_wiki"
    (wiki / "概念").mkdir(parents=True)
    (wiki / "概念" / "A.md").write_text("page", encoding="utf-8")
    (wiki / "概念" / "B.md").write_text("stale", encoding="utf-8")
    groups = {"A": _g("A")}
    deleted = D.prune_stale_files(groups, wiki, tmp_path / "idx.db", actually_delete=True)
    assert deleted == ["概念/B.md"]
    assert (wiki / "概念" / "A.md").exists() and not (wiki / "概念" / "B.md").exists()


def _manual_file(tmp_path, merges, owners=None):
    path = tmp_path / "manual_merges.json"
    path.write_text(json.dumps({"merges": merges, "alias_owners": owners or []},
                               ensure_ascii=False), encoding="utf-8")
    return path


def test_manual_merges_combine_pages_and_keep_links(tmp_path):
    """第二层：配置里的主词吞并被并词，别名/链接并集，账本 reason 带 manual 前缀。"""
    # 出链必须指向真实存在的页：merge_by_alias 的 _fix_links 会丢掉未知目标
    groups_path = _write_groups(tmp_path / "refined_groups.json", [
        _g("alpha", aliases=["a1"], links=["gamma"]),
        _g("Beta", aliases=["b1"], links=["gamma", "delta"]),
        _g("gamma"), _g("delta"),
    ])
    manual = _manual_file(tmp_path, [{"main": "alpha", "into": ["Beta"], "reason": "同义"}])

    report = D.repair(groups_path, tmp_path / "report.json", manual_path=manual)
    groups = {g["canonical"]: g for g in _read(groups_path)["groups"]}

    assert sorted(groups) == ["alpha", "delta", "gamma"]
    assert groups["alpha"]["aliases"] == ["a1", "Beta", "b1"]
    assert groups["alpha"]["links"] == ["gamma", "delta"]
    item = report["manual_merges"]["groups"][0]
    assert item["into"] == ["Beta"] and item["main"] == "alpha"
    assert item["links_count_before"] == 2 and item["links_count_after"] == 2
    assert item["links_lost"] == []
    assert report["manual_merges"]["link_losses"] == []
    ledger = _read(groups_path)["merges"][-1]
    assert ledger == {"main": "alpha", "merged": ["Beta"], "reason": "manual: 同义"}


def test_manual_merges_missing_page_errors(tmp_path):
    """配置引用的词一个都不存在：报错并列缺失词，不静默跳过、不写文件。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [_g("alpha")])
    manual = _manual_file(tmp_path, [{"main": "ghost", "into": ["phantom"], "reason": "x"}])
    before = groups_path.read_text(encoding="utf-8")

    with pytest.raises(ValueError) as exc:
        D.repair(groups_path, tmp_path / "report.json", manual_path=manual)
    assert "ghost" in str(exc.value) and "phantom" in str(exc.value)
    assert groups_path.read_text(encoding="utf-8") == before


def test_manual_merges_can_create_main_from_config_name(tmp_path):
    """主词是配置给的新名（更完整的规范名）：create_if_missing: true 时以被并词为骨架新建页。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [
        _g("alpha", aliases=["a1"]),
        _g("alt"),
    ])
    manual = _manual_file(tmp_path, [{"main": "Alpha Full", "into": ["alpha", "alt"],
                                     "create_if_missing": True, "reason": "取规范名"}])
    report = D.repair(groups_path, tmp_path / "report.json", manual_path=manual)
    groups = {g["canonical"]: g for g in _read(groups_path)["groups"]}

    assert sorted(groups) == ["Alpha Full"]
    assert groups["Alpha Full"]["aliases"] == ["alpha", "a1", "alt"]
    item = report["manual_merges"]["groups"][0]
    assert item["main_created"] is True and item["main"] == "Alpha Full"


def test_manual_merges_missing_main_without_create_flag_errors(tmp_path):
    """W23 第六步：主词缺失而配置没声明 create_if_missing → 报错（不再隐式新建）。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [_g("alpha")])
    manual = _manual_file(tmp_path, [{"main": "Alpha Full", "into": ["alpha"], "reason": "x"}])
    before = groups_path.read_text(encoding="utf-8")

    with pytest.raises(ValueError) as exc:
        D.repair(groups_path, tmp_path / "report.json", manual_path=manual)
    assert "Alpha Full" in str(exc.value)
    assert groups_path.read_text(encoding="utf-8") == before


def test_manual_merges_create_if_missing_false_errors(tmp_path):
    """create_if_missing 显式为 false → 同样报错：新建页必须显式授权。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [_g("alpha")])
    manual = _manual_file(tmp_path, [{"main": "Alpha Full", "into": ["alpha"],
                                     "create_if_missing": False, "reason": "x"}])

    with pytest.raises(ValueError):
        D.repair(groups_path, tmp_path / "report.json", manual_path=manual)


def test_manual_merges_never_drop_links(tmp_path):
    """链接只增不减：被并词的链接全部并入主词，减少的必须进报告。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [
        _g("alpha", links=["gamma"]),
        _g("Beta", links=["delta", "epsilon"]),
        _g("gamma"), _g("delta"), _g("epsilon"),
    ])
    manual = _manual_file(tmp_path, [{"main": "alpha", "into": ["Beta"], "reason": "同义"}])
    report = D.repair(groups_path, tmp_path / "report.json", manual_path=manual)
    groups = {g["canonical"]: g for g in _read(groups_path)["groups"]}

    assert set(groups["alpha"]["links"]) == {"gamma", "delta", "epsilon"}
    assert report["manual_merges"]["link_losses"] == []


def test_without_manual_merges_behaves_like_phase_one(tmp_path):
    """不给 --manual-merges：行为与阶段一一致（回归），报告里 manual 段为空。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [_g("python"), _g("Python")])
    report = D.repair(groups_path, tmp_path / "report.json")
    data = _read(groups_path)

    assert data["count"] == 1
    assert report["manual_merges_file"] is None
    assert report["manual_merges"]["groups"] == []
    assert report["manual_merges"]["alias_owners"] == []
    assert len(report["merge_details"]) == 1


def test_alias_owners_remove_alias_from_other_pages(tmp_path):
    """alias_owners：别名只留在属主页，其余页移除；共享别名随之清零。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [
        _g("alpha", aliases=["common"]),
        _g("Beta", aliases=["common", "b1"]),
    ])
    manual = _manual_file(tmp_path, [], [{"alias": "common", "owner": "Beta", "reason": "归模型粒度"}])
    report = D.repair(groups_path, tmp_path / "report.json", manual_path=manual)
    groups = {g["canonical"]: g for g in _read(groups_path)["groups"]}

    assert groups["alpha"]["aliases"] == []
    assert groups["Beta"]["aliases"] == ["common", "b1"]
    assert report["manual_merges"]["alias_owners"][0]["removed_from"] == ["alpha"]
    assert report["shared_aliases"] == {}
    assert {"page": "alpha", "removed": "common",
            "reason": "manual: 归模型粒度（唯一归属 Beta）",
            "phase": "manual-owner"} in report["alias_removals"]



# ============== W23 第三批 · 正文迁移测试 ==============

def _contents(path, entries):
    """entries: list[(canonical, summary)] -> page_contents.json"""
    payload = {"fingerprint": "fp-test", "count": len(entries),
               "items": [{"canonical": c, "summary": s, "points": [], "link_notes": [],
                          "sources": [], "evidence": []} for c, s in entries]}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_migrate_keeps_main_content_and_drops_donor(tmp_path):
    """主词已有正文：保留主词的（不覆盖），被并词条目删除，报告记『主词已有正文』。"""
    groups = {"工具调用": _g("工具调用", ["Function", "call"])}
    contents = {
        "工具调用": WikiPage(canonical="工具调用", summary="主词综述"),
        "Function": WikiPage(canonical="Function", summary="被并词综述"),
    }
    new, report = D.migrate_page_contents(contents, groups, [{"main": "工具调用", "into": ["Function"]}])
    assert set(new) == {"工具调用"}
    assert new["工具调用"].summary == "主词综述"
    rec = next(r for r in report if r.get("to") == "工具调用")
    assert rec["source"] == "工具调用" and rec["reason"] == "主词已有正文"


def test_migrate_picks_longest_summary_when_main_has_none(tmp_path):
    """主词无正文：从 into 挑综述最长的整条迁过来（布隆过滤器场景）。"""
    groups = {"布隆过滤器": _g("布隆过滤器", ["Bloom", "布隆"])}
    contents = {
        "Bloom": WikiPage(canonical="Bloom", summary="快速判断元素是否存在的概率型结构"),
        "布隆": WikiPage(canonical="布隆", summary=""),
    }
    new, report = D.migrate_page_contents(contents, groups,
                                          [{"main": "布隆过滤器", "into": ["Bloom", "布隆"]}])
    assert set(new) == {"布隆过滤器"}
    assert new["布隆过滤器"].summary == "快速判断元素是否存在的概率型结构"
    rec = next(r for r in report if r.get("to") == "布隆过滤器")
    assert rec["source"] == "Bloom" and rec["reason"] == "取综述最长"


def test_migrate_norm_merges_fold_old_keys(tmp_path):
    """_norm 归并（非人工）：旧键主词已有正文时冗余丢弃；主词无正文时取综述最长。"""
    groups = {"Python": _g("Python", ["python"]),
              "LaTeX": _g("LaTeX", ["latex"])}
    contents = {
        "Python": WikiPage(canonical="Python", summary="Python 主词条"),
        "python": WikiPage(canonical="python", summary="旧小写键"),
        "latex": WikiPage(canonical="latex", summary="latex 旧键，主词缺正文"),
    }
    new, report = D.migrate_page_contents(contents, groups, [])
    assert set(new) == {"Python", "LaTeX"}
    assert new["LaTeX"].summary == "latex 旧键，主词缺正文"
    dropped = [d["key"] for r in report if "dropped" in r for d in r["dropped"]]
    assert dropped == ["python"]


def test_validate_alignment_rejects_mismatch():
    """对齐校验：数量或键集不一致时报错并列出差异（先校验再写盘）。"""
    groups = {"A": _g("A"), "B": _g("B")}
    contents = {"A": WikiPage(canonical="A")}
    with pytest.raises(ValueError) as exc:
        D.validate_contents_alignment(contents, groups)
    assert "B" in str(exc.value)
    D.validate_contents_alignment({"A": WikiPage(canonical="A"), "B": WikiPage(canonical="B")}, groups)


def test_load_and_save_contents_roundtrip(tmp_path):
    """读写往返：指纹不变、items 按 canonical 索引、写盘格式与 build 缓存一致。"""
    path = _contents(tmp_path / "page_contents.json", [("智能体", "综述"), ("RAG", "")])
    contents, fp = D.load_contents(path)
    assert fp == "fp-test" and set(contents) == {"智能体", "RAG"}
    D.save_contents(path, contents, fp)
    again, fp2 = D.load_contents(path)
    assert fp2 == "fp-test" and set(again) == set(contents)
    data = _read(path)
    assert data["count"] == 2 and data["fingerprint"] == "fp-test"
    assert isinstance(data["items"], list) and len(data["items"]) == 2


def test_unresolvable_sources_flags_bare_basenames(tmp_path):
    """W23 v10 事故防呆：sources 传子目录时是裸文件名，按 vault 根解析不到 → 必须报出来。"""
    import sqlite3
    from tools.dedupe_index import _unresolvable_sources

    vault = tmp_path / "vault"
    notes_dir = vault / "Agent，抓20篇笔记"
    notes_dir.mkdir(parents=True)
    real = notes_dir / "note-abc.md"
    real.write_text("正文", encoding="utf-8")
    db = tmp_path / "idx.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE pages (canonical TEXT, sources TEXT)")
    good = json.dumps(["Agent，抓20篇笔记/note-abc.md"], ensure_ascii=False)
    bad = json.dumps(["note-abc.md"], ensure_ascii=False)
    conn.execute("INSERT INTO pages VALUES (?, ?)", ("甲", good))
    conn.execute("INSERT INTO pages VALUES (?, ?)", ("乙", bad))
    conn.commit()
    conn.close()

    broken = _unresolvable_sources(db, vault)
    assert broken == [("乙", "note-abc.md")]


def test_unresolvable_sources_empty_when_all_resolve(tmp_path):
    """全部可解析 → 空清单（守卫通过）。"""
    import sqlite3
    from tools.dedupe_index import _unresolvable_sources

    vault = tmp_path / "vault"
    (vault / "notes").mkdir(parents=True)
    (vault / "notes" / "n1.md").write_text("x", encoding="utf-8")
    db = tmp_path / "idx.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE pages (canonical TEXT, sources TEXT)")
    conn.execute("INSERT INTO pages VALUES (?, ?)",
                 ("甲", json.dumps(["notes/n1.md"], ensure_ascii=False)))
    conn.commit()
    conn.close()

    assert _unresolvable_sources(db, vault) == []


def test_manual_merges_rerun_is_idempotent(tmp_path):
    """W23 收尾轮：已应用的合并重跑 repair 不报错、不重复并、报告标 already_applied。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [
        _g("alpha", aliases=["a1"]),
        _g("Beta", aliases=["b1"]),
    ])
    manual = _manual_file(tmp_path, [{"main": "alpha", "into": ["Beta"], "reason": "同义"}])
    D.repair(groups_path, tmp_path / "r1.json", manual_path=manual)
    first = {g["canonical"] for g in _read(groups_path)["groups"]}
    assert first == {"alpha"}

    # 第二轮：Beta 已不存在（并进 alpha 了）→ 应静默跳过而非报错
    report = D.repair(groups_path, tmp_path / "r2.json", manual_path=manual, force=True)
    second = {g["canonical"] for g in _read(groups_path)["groups"]}
    assert second == {"alpha"}
    item = report["manual_merges"]["groups"][0]
    assert item["already_applied"] is True and item["into"] == []
    # 账本不追加重复记录（第二轮不新增 manual 痕迹）
    ledger = _read(groups_path)["merges"]
    assert sum(1 for m in ledger if str(m.get("reason", "")).startswith("manual:")) == 1
