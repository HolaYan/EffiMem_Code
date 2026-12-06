#!/usr/bin/env python3
"""Gold-side diagnostics for an AndroTMem official-v1 run (needs the GT file, so run on the server).

usage: python scripts/androtmem_gold_diag.py runs/<run_id>/predictions_androtmem.jsonl data/AndroTMem-Bench/merged_anno_new.jsonl
Answers: is the low AMS grounding (right action type, wrong place), state tracking (wrong action type),
or scoring strictness (right intent, string mismatch)?
"""
import json, sys, collections, statistics as S

pred_f, gt_f = sys.argv[1], sys.argv[2]
sys.path.insert(0, 'third_party/AndroTMem/evaluation')
from evaluate_predictions import (calculate_step_score, normalize_action_type, is_within_expanded_bbox,
                                  build_step_indexes, get_step_links, get_step_uid, find_final_anchor_step,
                                  collect_required_step_uids)

gt = {}
for l in open(gt_f):
    l = l.strip()
    if l:
        t = json.loads(l); gt[str(t['task_id'])] = t
P = collections.defaultdict(dict)
for l in open(pred_f):
    r = json.loads(l); P[str(r['task_id'])][str(r['step_index'])] = r['prediction']['action']

rows = []
for tid, steps in P.items():
    g = gt[tid]; gs = [s for s in g['steps'] if s.get('step_index') is not None]
    n = len(gs)
    for i, s in enumerate(gs):
        a = P[tid].get(str(s['step_index']))
        if a is None: continue
        gf = s.get('actionForm', {})
        rows.append(dict(tid=tid, i=i, n=n, g=normalize_action_type(gf.get('action', '')), p=normalize_action_type(a.get('action', '')),
                         score=calculate_step_score(a, s), gf=gf, a=a, step=s, tid_steps=gs))
print('steps', len(rows), 'AMS', S.mean(r['score'] for r in rows))

print('\n== 1. gold action-type distribution vs predicted (counts) ==')
gc = collections.Counter(r['g'] for r in rows); pc = collections.Counter(r['p'] for r in rows)
for t in sorted(set(gc) | set(pc), key=lambda t: -gc[t]): print(f'{t:18s} gold {gc[t]:5d}  pred {pc[t]:5d}')

print('\n== 2. confusion: rows = gold type, cols = predicted type ==')
cm = collections.defaultdict(collections.Counter)
for r in rows: cm[r['g']][r['p']] += 1
for g in sorted(cm, key=lambda t: -gc[t]): print(f'{g:18s}', dict(cm[g].most_common(6)))

print('\n== 3. score decomposition ==')
tm = sum(1 for r in rows if r['g'] == r['p']); print(f'type match {tm}/{len(rows)} = {tm/len(rows):.3f}; score {sum(r["score"] for r in rows)/len(rows):.3f}')
for t in ['tap', 'long_press', 'text', 'swipe', 'open_app']:
    rr = [r for r in rows if r['g'] == t]
    if not rr: continue
    m = [r for r in rr if r['p'] == t]
    print(f'gold {t:10s} n={len(rr):4d} type-correct={len(m)/len(rr):.2f} score={S.mean(r["score"] for r in rr):.2f} score|type-correct={S.mean([r["score"] for r in m]) if m else 0:.2f}')

print('\n== 4. tap grounding (gold=tap, pred=tap) ==')
def cen(b): return (b[0]+b[2])/2, (b[1]+b[3])/2
tp = [r for r in rows if r['g'] == 'tap' and r['p'] == 'tap' and r['gf'].get('bbox')]
if tp:
    d = []; near = 0
    for r in tp:
        b = r['gf']['bbox']; cx, cy = cen(b); w = max(abs(b[2]-b[0]), 1); h = max(abs(b[3]-b[1]), 1)
        dist = (((r['a']['x']-cx)/w)**2 + ((r['a']['y']-cy)/h)**2) ** .5; d.append(dist)
        near += is_within_expanded_bbox(r['a']['x'], r['a']['y'], b, 1.0)
    print(f'hit={S.mean(r["score"] for r in tp):.2f}  median dist/bbox-size={S.median(d):.2f}  within 2x-expanded bbox={near/len(tp):.2f}  (near-miss => resolution/precision; far => wrong element)')
    print('median gold bbox size (px):', S.median([abs(r["gf"]["bbox"][2]-r["gf"]["bbox"][0]) for r in tp]), 'x', S.median([abs(r["gf"]["bbox"][3]-r["gf"]["bbox"][1]) for r in tp]))

print('\n== 5. swipe direction (gold swipe) ==')
sw = collections.Counter((r['gf'].get('direction'), r['a'].get('direction')) for r in rows if r['g'] in ('swipe', 'swipe_two_points'))
print('gold dir -> pred dir:', dict(sw))
print('predicted swipes on non-swipe gold steps:', sum(1 for r in rows if r['p'] == 'swipe' and r['g'] not in ('swipe', 'swipe_two_points')), 'gold types there:',
      dict(collections.Counter(r['g'] for r in rows if r['p'] == 'swipe').most_common(5)))

print('\n== 6. text (gold=text, pred=text): exact-match strictness ==')
tx = [r for r in rows if r['g'] == 'text' and r['p'] == 'text']
for r in tx[:15]: print(f'  gold={r["gf"].get("value")!r}  pred={r["a"].get("value")!r}  score={r["score"]}')

print('\n== 7. step accuracy by gold type and position (fifths) ==')
for t in ['tap', 'text', 'open_app', 'swipe', 'finish']:
    line = []
    for k in range(5):
        rr = [r for r in rows if r['g'] == t and min(int(r['i'] / r['n'] * 5), 4) == k]
        line.append(f'{S.mean(r["score"] for r in rr):.2f}({len(rr)})' if rr else '  -  ')
    print(f'{t:9s}', '  '.join(line))

print('\n== 8. memory dependence: distance to critical source steps (official v1 only sees the last 3 predicted actions) ==')
K = 3
dep = {}   # (tid, i) -> max distance to a critical source step (0 = no critical link)
req = {}   # (tid, i) -> bool, step is in the TCR required set
for tid, gs in {r['tid']: r['tid_steps'] for r in rows}.items():
    uid_to_step, _ = build_step_indexes(gs)
    pos = {id(st): j for j, st in enumerate(gs)}
    final = find_final_anchor_step(gs)
    required, _m = collect_required_step_uids(get_step_uid(final), uid_to_step) if final else (set(), set())
    for j, st in enumerate(gs):
        ds = []
        for lk in get_step_links(st):
            if lk.get('is_critical') is not True: continue
            src = uid_to_step.get(str(lk.get('source')))
            if src is not None and pos.get(id(src), j) < j: ds.append(j - pos[id(src)])
        dep[(tid, j)] = max(ds) if ds else 0
        req[(tid, j)] = get_step_uid(st) in required
for r in rows: r['dep'] = dep.get((r['tid'], r['i']), 0); r['req'] = req.get((r['tid'], r['i']), False)
def bucket(d): return 'no critical link' if d == 0 else f'link dist 1-{K}' if d <= K else f'link dist {K+1}-10' if d <= 10 else 'link dist >10'
B = collections.defaultdict(list)
for r in rows: B[bucket(r['dep'])].append(r['score'])
for b in ['no critical link', f'link dist 1-{K}', f'link dist {K+1}-10', 'link dist >10']:
    if B[b]: print(f'{b:18s} n={len(B[b]):5d} step acc={S.mean(B[b]):.3f}')
far = [r for r in rows if r['dep'] > K]
print(f'steps whose critical source is outside the last-{K} window: {len(far)}/{len(rows)}; acc={S.mean(r["score"] for r in far) if far else 0:.3f}')
wrong = [r for r in rows if r['score'] < 1]
print(f'share of WRONG steps that depend on info beyond the window: {sum(1 for r in wrong if r["dep"] > K)/max(len(wrong),1):.2f}')
rq = [r for r in rows if r['req']]
print(f'TCR-required steps: {len(rq)}, acc={S.mean(r["score"] for r in rq) if rq else 0:.3f}; required & beyond window: {sum(1 for r in rq if r["dep"] > K)}')
print('(if far-dependency steps are much worse than near/no-link steps, the failures are memory failures; if not, they are per-step grounding/decision failures)')
