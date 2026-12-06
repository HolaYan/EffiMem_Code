import json,glob,collections
def load(p):
    return {json.load(open(f))['sample_id']:json.load(open(f)) for f in glob.glob(f'runs/{p}*/episodes/*.json')}
gt={}
for l in open('data/AndroTMem-Bench/merged_anno_new.jsonl'):
    t=json.loads(l); gt[str(t['task_id'])]=t
F=load('v6_androtmem_full_v6'); S=load('v6_androtmem_method_b8k_short'); M=load('v6_androtmem_method_b8k_v6')
def acts(e): return [ (p['prediction'].get('action') or {}).get('action') if isinstance(p['prediction'].get('action'),dict) else p['prediction'].get('action') for p in e['prediction']]
def stats(R, keys=None):
    keys=keys or list(R)
    nf=trail=early=anyfin=sticky_n=sticky_y=lastfin=0; firstgap=[]
    for k in keys:
        e=R[k]; a=acts(e); n=len(gt[k]['steps'])
        nf+=a.count('FINISH'); anyfin+= 'FINISH' in a
        tr=0
        for x in reversed(a):
            if x=='FINISH': tr+=1
            else: break
        trail+=tr
        first=next((i for i,x in enumerate(a) if x=='FINISH'),None)
        if first is not None: firstgap.append(n-1-first); early+= first< n-1
        if len(a)>=n:
            lastfin+= a[n-1]=='FINISH'
            if a[n-2]=='FINISH': sticky_n+=1; sticky_y+= a[n-1]=='FINISH'
    m=len(keys)
    return dict(n=m, FINISH_per_task=round(nf/m,2), trailing=round(trail/m,2), tasks_any_FINISH=anyfin, tasks_early_FINISH=early, median_first_gap=sorted(firstgap)[len(firstgap)//2] if firstgap else None, last_is_FINISH=lastfin, prevFINISH=sticky_n, prevFINISH_and_again=sticky_y)
for name,R in [('full',F),('short',S),('8k',M)]:
    print(name, stats(R))
    lost=[k for k in F if F[k]['score']==1 and R[k]['score']==0]
    if name!='full': print('   on tasks lost to full:', stats(R,lost)); print('   full on same tasks:', stats(F,lost))
# step-type of gold last step and whether gold final FINISH preceded by what
print('gold: last step FINISH in', sum(1 for k in F if (gt[k]['steps'][-1].get('action') or {}).get('action')=='FINISH' if isinstance(gt[k]['steps'][-1].get('action'),dict)), 'tasks; mean steps', sum(len(gt[k]['steps']) for k in F)/200)
# how many gold FINISH steps are there per task (multiple FINISH in gold?)
print('gold FINISH per task', collections.Counter(sum(1 for s in gt[k]['steps'] if isinstance(s.get('action'),dict) and s['action'].get('action')=='FINISH') for k in F))
