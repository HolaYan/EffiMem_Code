import json,glob,sys,random,collections
sys.path.insert(0,'third_party/AndroTMem/evaluation')
import evaluate_predictions as sc
def load(p):
    return {json.load(open(f))['sample_id']:json.load(open(f)) for f in glob.glob(f'runs/{p}*/episodes/*.json')}
gt={}
for l in open('data/AndroTMem-Bench/merged_anno_new.jsonl'):
    t=json.loads(l); gt[str(t['task_id'])]=t
R={'full':load('v6_androtmem_full_v6'),'short':load('v6_androtmem_method_b8k_short'),'8k':load('v6_androtmem_method_b8k_v6')}
e0=next(iter(R['full'].values())); print('pred keys', sorted(e0['prediction'][0].keys()), 'n pred',len(e0['prediction']),'n steps',len(gt[e0['sample_id']]['steps']))
def act_of(p):
    a=p['prediction'].get('action'); return a.get('action') if isinstance(a,dict) else a
def scores(e, mode):
    steps=gt[e['sample_id']]['steps']; ss=dict(e['step_scores'])
    preds=e['prediction']
    sid_of=lambda j: str(preds[j].get('step_index', steps[j]['step_index'])) if j<len(steps) else None
    if mode=='firstfinish':
        first=next((j for j,p in enumerate(preds) if act_of(p)=='FINISH'),None)
        if first is not None:
            order=[str(s['step_index']) for s in steps]
            fsid=sid_of(first); 
            if fsid in order:
                for sid in order[order.index(fsid)+1:]: ss[sid]=0.0
    ok,_,_,_=sc.calculate_task_tcr_success(steps, ss); return float(ok)
res={}
for mode in ['official','firstfinish']:
    for name,E in R.items():
        res[(mode,name)]={k:scores(e,mode) for k,e in E.items()}
        print(mode,name,'TCR %.3f'%(sum(res[(mode,name)].values())/len(E)))
random.seed(0)
def paired(a,b):
    keys=sorted(a); clus=collections.defaultdict(list)
    for k in keys: clus[k.split('__')[0]].append(k)
    cl=list(clus); d=[b[k]-a[k] for k in keys]; mean=sum(d)/len(d)
    bs=[]
    for _ in range(2000):
        pick=[random.choice(cl) for _ in cl]; vals=[b[k]-a[k] for c in pick for k in clus[c]]
        bs.append(sum(vals)/len(vals))
    bs.sort(); win=sum(1 for k in keys if b[k]>a[k]); loss=sum(1 for k in keys if b[k]<a[k])
    return '%+.3f [%+.3f, %+.3f] win %d loss %d'%(mean,bs[50],bs[1949],win,loss)
for mode in ['official','firstfinish']:
    for name in ['short','8k']:
        print(mode, name,'- full:', paired(res[(mode,'full')],res[(mode,name)]))
