# -*- coding: utf-8 -*-
from kb_retrieval import cards as C
from kb_core.config import try_build_provider
DB = 'data/eval_work/kb_index.db'
pool = C.load_cards(DB)
print('cards', len(pool), 'no-text', len([c for c in pool if not c.summary and not c.aliases]))
p, err = try_build_provider()
print('provider', getattr(p, 'name', None), err)
q = '「微服务」是什么意思？请结合知识库中的项目文档说明它的含义与典型做法，并注明出处。'
pick = C.select_cards(q, provider=p, db_path=DB, max_select=6)
print('used', pick.used, 'degraded', pick.degraded)
print('reason', pick.reason)
print('usage', pick.usage)
for c in pick.cards:
    print('  card:', c.title, c.kind, c.mentions)
evs, note = C.evidence_for_cards(pick.cards, query=q, db_path=DB)
print(note)
gold = ['Raw/华润置地_微服务架构改造_技术架构设计_20250315.md', 'Raw/浦发银行_微服务架构改造_客户项目验收_20240408.md', 'Raw/浦发银行_智慧园区平台_技术架构设计_20251024.md']
paths = [e['rel_path'] for e in evs]
print('evidence:', paths)
print('gold hit:', len(set(gold) & set(paths)), '/', len(gold))