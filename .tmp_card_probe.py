# -*- coding: utf-8 -*-
import sqlite3, json
c = sqlite3.connect('data/eval_work/kb_index.db'); c.row_factory = sqlite3.Row
r = c.execute("select id, rel_path, title, note_type, is_empty, summary, size from files where title like '%微服务%' and note_type='概念'").fetchone()
print('card file:', dict(r) if r else None)
fid = r['id']
print('chunks:', c.execute('select count(*) from chunks where file_id=?', (fid,)).fetchone()[0])
print('anchors:', [dict(x) for x in c.execute('select term_norm, src, in_degree from anchor_terms where file_id=?', (fid,))])
print('toc nodes for file:', [dict(x) for x in c.execute('select id, title, summary, kind from toc_nodes where file_id=?', (fid,)).fetchall()][:3])
import glob
print('blank summary share:', c.execute("select count(*) from files where note_type in ('实体','概念') and (summary is null or summary='')").fetchone()[0], '/', c.execute("select count(*) from files where note_type in ('实体','概念')").fetchone()[0])
c.close()