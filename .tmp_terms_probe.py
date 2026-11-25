# -*- coding: utf-8 -*-
"""临时探针：词项初筛 + 全库精筛 在 6 道换说法题上的实测。用完即删。"""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kb_retrieval import terms

DB = Path(os.environ.get('LOCALAPPDATA', '.')) / 'kb_wiki' / 'index.db'
VEC = DB.with_name('entity_vectors.npz')
CASES = json.loads(Path('data/eval_cases_wiki.json').read_text(encoding='utf-8'))
if isinstance(CASES, dict):
    CASES = CASES.get('cases') or []
IDS = ['B02', 'B03', 'B04', 'B06', 'B07', 'B08']

provider = None
for cid in IDS:
    case = next((c for c in CASES if c.get('id') == cid), None)
    if case is None:
        continue
    q = case['query']; gold = case['gold']
    t0 = time.time()
    init = terms.initial_candidates(q, db_path=DB, vector_path=VEC)
    rows = [(r.canonical, round(r.score, 3), r.via) for r in init.refs[:6]]
    print(json.dumps({'stage': 'init', 'id': cid, 'q': q, 'gold': gold,
                      'terms': init.terms, 'refs': rows,
                      'hit': bool(set(gold) & {r.canonical for r in init.refs}),
                      'ms': int((time.time() - t0) * 1000)}, ensure_ascii=False), flush=True)
    if set(gold) & {r.canonical for r in init.refs}:
        continue
    if provider is None:
        from kb_core.config import try_build_provider
        provider, err = try_build_provider()
        if provider is None:
            print('provider unavailable: ' + str(err), flush=True)
            break
    t0 = time.time()
    ref = terms.refine_all_entities(q, provider=provider, db_path=DB, terms=init.terms)
    picked = [r.canonical for r in ref.refs]
    print(json.dumps({'stage': 'refine', 'id': cid, 'picked': picked,
                      'hit': bool(set(gold) & set(picked)), 'reason': ref.reason,
                      'usage': ref.usage, 'degraded': ref.degraded,
                      'ms': int((time.time() - t0) * 1000)}, ensure_ascii=False), flush=True)
