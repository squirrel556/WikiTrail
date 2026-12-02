# -*- coding: utf-8 -*-
# ============== 测试：W23 存量修复脚本（3.1 归并 / 3.2 别名清理 / 备份）==============
# 运行：.venv\Scripts\python.exe -m pytest tests/test_dedupe.py -q

import json

import pytest

from kb_ingest.schema import RefinedGroup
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


def test_source_flag_is_rejected_until_phase_two(tmp_path):
    """3.3/3.4 尚未启用：带 --source 或 --prune-files 时明确报错，不静默跳过。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [_g("A")])
    assert D.main(["--groups", str(groups_path), "--source", str(tmp_path)]) == 2
    assert D.main(["--groups", str(groups_path), "--prune-files"]) == 2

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
    """主词是配置给的新名（更完整的规范名）：以被并词为骨架新建页，报告里标明。"""
    groups_path = _write_groups(tmp_path / "refined_groups.json", [
        _g("alpha", aliases=["a1"]),
        _g("alt"),
    ])
    manual = _manual_file(tmp_path, [{"main": "Alpha Full", "into": ["alpha", "alt"], "reason": "取规范名"}])
    report = D.repair(groups_path, tmp_path / "report.json", manual_path=manual)
    groups = {g["canonical"]: g for g in _read(groups_path)["groups"]}

    assert sorted(groups) == ["Alpha Full"]
    assert groups["Alpha Full"]["aliases"] == ["alpha", "a1", "alt"]
    item = report["manual_merges"]["groups"][0]
    assert item["main_created"] is True and item["main"] == "Alpha Full"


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

