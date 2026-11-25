# -*- coding: utf-8 -*-
# ============== 模块名称：kb_graph（Wiki 线的双链图结构）==============
# 只做一件事：把索引库里的 links 表读成「谁指向谁」。
# 出链 = 本页 [[某页]]；回链 = 别人 [[本页]]（空概念页只有回链、没有出链，这是 Wiki 起步的入口）。
# 这里不认识 RAG、不认识融合、不认识打分：图结构归 Wiki 线，RAG 恒 hops=0，不碰这张表。

import sqlite3
from pathlib import Path

from kb_config import DB_PATH

LINK_COLUMNS = ("f.id AS file_id, f.rel_path, f.abs_path, f.title, f.note_type, f.is_empty, "
                "l.line_no, l.target_name, l.alias")


class LinkGraph:
    """索引库双链表的最小读取接口（每次调用开一条只读连接，用完即关）。"""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        return con

    def out_links(self, rel_path: str, limit: int = 400) -> list:
        """取本页的已解析出链（按原文行号升序）。

        limit 是「扇出上限」：枢纽页（汇总/索引页）可能有上千条出链，一次全取会撑爆候选池。
        """
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT " + LINK_COLUMNS + " FROM links l JOIN files f ON f.id = l.resolved_file_id "
                "WHERE l.file_id = (SELECT id FROM files WHERE rel_path = ?) "
                "AND l.status = 'resolved' AND l.is_embed = 0 ORDER BY l.line_no LIMIT ?",
                (rel_path, limit)).fetchall()
        finally:
            con.close()
        return [dict(r) for r in rows]

    def backlinks(self, rel_path: str, limit: int = 200) -> list:
        """取指向本页的已解析回链（来源页 + 它写作 [[name|alias]] 的原名）。"""
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT " + LINK_COLUMNS + " FROM links l JOIN files f ON f.id = l.file_id "
                "WHERE l.resolved_file_id = (SELECT id FROM files WHERE rel_path = ?) "
                "AND l.status = 'resolved' AND l.is_embed = 0 ORDER BY l.line_no LIMIT ?",
                (rel_path, limit)).fetchall()
        finally:
            con.close()
        return [dict(r) for r in rows]

    def in_degrees(self, rel_paths: list) -> dict:
        """批量取入度（被多少条双链指向）：作为「页面在库里的核心程度」先验。"""
        if not rel_paths:
            return {}
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT f.rel_path AS rel_path, COUNT(1) AS c FROM links l "
                "JOIN files f ON f.id = l.resolved_file_id "
                "WHERE f.rel_path IN (" + ",".join("?" for _ in rel_paths) + ") "
                "AND l.status = 'resolved' AND l.is_embed = 0 GROUP BY f.rel_path",
                rel_paths).fetchall()
        finally:
            con.close()
        return {r["rel_path"]: r["c"] for r in rows}
