"""Korean reference, span width and matched two-question diagnostics.

Reuse measured endpoints at the same layer, verdict weights and total.
All scoring takes place locally with standard Python and NumPy. In --baseline
mode new references are skipped; this never replaces the full result files.
"""
from pathlib import Path
from itertools import product
import csv,argparse
import numpy as np

D=Path(__file__).resolve().parents[1]/'results'/'stage2'
MODE={'en_color':'meanq','en_book':'meanq','ko_book':'up_meanq'}
TAGS=('g2','q15','k21')
SPLITS=('quote','short')
STATES=list(product(range(2),repeat=3))
GOLD=np.asarray([x[x[2]] for x in STATES])
# Indexing made explicit for an independent check on the 4-answer metric.
PACKS=[[j for j,v in enumerate(STATES) if v[h]==bit] for h,bit in product((0,1),repeat=2)]
assert PACKS==[[0,1,2,3],[4,5,6,7],[0,1,4,5],[2,3,6,7]]

def read(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def save(name,data):
    with (D/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)

def populations():
    x=read('korean_selection')
    assert len({v['uid'] for v in x})==len(x)==128
    key={(int(v['story']),int(v['slot'])):(v['old'],v['requested']) for v in x}
    order={};bag={}
    for i in range(64):
        assignments=[key[i,j] for j in range(2)]
        order.setdefault((i%2,*assignments),[]).append(i)
        bag.setdefault(tuple(sorted(assignments)),[]).append(i)
    assert [v for v in order.values() if len(v)>1]==[[35,51]]
    assert len(bag)==60
    return dict(all=list(range(64)),distinct=[x[0] for x in order.values()],
                unordered=[x[0] for x in bag.values()])

def ident(r):return tuple(int(r[k]) for k in ('story','a','b','q'))
def seq(x,tag,sp):
    data=sorted([r for r in x if r['split']==sp],key=ident)
    assert len(data)==512 and all(ident(r)==(i//8,*STATES[i%8]) and r['tag']==tag for i,r in enumerate(data))
    return data
def col(x,k):return np.fromiter((float(r[k]) for r in x),float)
def joint(x):
    ok=col(x,'choice').reshape(-1,8)==GOLD
    return ok,ok[:,PACKS].all(2)

def reconstruct(entries,prefix,scores):
    # The branch is fixed before accessing ownership or outcome metadata.
    pred=.5+.5*np.sign(scores)
    assert np.isfinite(scores).all() and set(np.unique(pred))<={0.,.5,1.}
    chosen=[]
    for j,a in enumerate(pred):
        b=entries['base'][j]
        branch='uniform' if a==.5 else 'route' if int(b['order']==b['q'])==a else 'reverse'
        r=entries[prefix+branch][j]
        assert ident(r)==ident(b) and float(r['share'])==a
        chosen.append(r)
    return chosen
def audit(x,y):
    for a,b in zip(x,y,strict=True):
        assert ident(a)==ident(b)
        for k in ('order','choice','closed','token','ntok','value','digit','width1','width2'):
            assert a[k]==b[k],(ident(a),k,a[k],b[k])
        for k in ('mass','raw','budget','share'):
            assert abs(float(a[k])-float(b[k]))<1.e-6,(ident(a),k,a[k],b[k])

def measure(tag,sp,mode,x,prior,scores,data,subsets):
    ok,z=joint(x)
    _,baseline=joint(prior)
    for name,p in subsets.items():
        current=z[p]
        base=baseline[p]
        target=np.array([float(r['order']==r['q']) for r in x]).reshape(64,-1)
        share=col(x,'share').reshape(64,-1)
        hit=(target*2-1)*(share-.5)
        assert mode=='focus' or np.isfinite(hit).all()
        cnt=len(p)
        budget=col(x,'budget').reshape(64,-1)
        clear=scores is not None
        if clear:s=scores.reshape(64,8)[p]
        data.append(dict(tag=tag,split=sp,mode=mode,subset=name,n=cnt,total=4*cnt,
            hit='' if mode=='focus' else float(((hit[p]>0)+.5*(hit[p]==0)).mean()),
            weight='' if mode=='focus' else float(budget[p].mean()),
            acc=ok[p].mean(),success=int(current.sum()),robust=current.mean(),
            fixed=int((current&~base).sum()),lost=int((base&~current).sum()),
            gap=(int(current.sum())-int(base.sum()))/(4*cnt),
            ties=int((s==0).sum()) if clear else '',near=int((np.abs(s)<1.e-5).sum()) if clear else '',
            min_abs=float(np.abs(s).min()) if clear else ''))

def compare_runs(tag,sp,kind,method,old,new):
    assert len(old)==len(new)==512
    for a,b in zip(old,new):
        assert ident(a)==ident(b)
        for k in ('tag','old','new','other_old','other_new','order','ntok','width1','width2'):
            assert a[k]==b[k],(k,a[k],b[k])
    ca,za=joint(old);cb,zb=joint(new)
    output=dict(tag=tag,split=sp,kind=kind,method=method,n=len(old),
        **{k:sum(a[k]!=b[k] for a,b in zip(old,new)) for k in ('token','choice','closed','share')},
        **{'max_'+k:float(np.abs(col(old,k)-col(new,k)).max()) for k in ('mass','raw','budget','share')},
        original=int(ca.sum()),repeated=int(cb.sum()),ok_before=int(za.sum()),ok_after=int(zb.sum()),
        added=int((zb&~za).sum()),lost=int((za&~zb).sum()))
    assert output['ok_after']-output['ok_before']==output['added']-output['lost']
    return output

def compare_all(t):
    # Compare stored endpoints under the branch actually chosen in the separate run.
    prior=read(t+'_korean')
    addon=read(t+'_kref')
    if t=='g2':
        replay=read(t+'_kref_control')
        extra=read(t+'_kref_extra')
    rows=[]
    for sp in SPLITS:
        entries={m:seq([v for v in prior if v['mode']==m],t,sp) for m in sorted({v['mode'] for v in prior})}
        for k,m in MODE.items():
            v=seq([r for r in addon if r['reference']==k],t,sp)
            prefix='up_' if m.startswith('up_') else ''
            chosen=reconstruct(entries,prefix,col(v,'cal_logit'))
            assert all(x['share']==y['share'] for x,y in zip(v,chosen))
            rows.append(compare_runs(t,sp,'lookup',k,chosen,v))
            if t=='g2':
                y=seq([r for r in extra if r['reference']==k],t,sp)
                rows.append(compare_runs(t,sp,'extra',k,v,y))
        if t=='g2':
            for k,v in entries.items():
                y=seq([r for r in replay if r['mode']==k],t,sp)
                rows.append(compare_runs(t,sp,'control',k,v,y))
    return rows

def analyze(tag,full,data,checks):
    replay=full and tag=='g2'
    native=read(tag+('_kref_control' if replay else '_korean'))
    assert len(native)==13312
    results=read(tag+('_kref_extra' if replay else '_kref')) if full else []
    assert len(results)==(3072 if full else 0)
    if full:
        assert len({r['english_hash'] for r in results})==1
        for key in MODE:
            z=[r for r in results if r['reference']==key]
            assert len(z)==1024 and len({r['ref_hash'] for r in z})==1
            assert all(r['mode']==MODE[key] and float(r['error'])<.075 for r in z)
            for k in ['english_norm','ref_norm','cosine']:assert len({r[k] for r in z})==1
            r=z[0]
            assert -1.00001<=float(r['cosine'])<=1.00001 and min(float(r[k]) for k in ['english_norm','ref_norm'])>0
            checks.append(dict(tag=tag,reference=key,inputs=192,mode=MODE[key],verified=len(z),
                        **{k:r[k] for k in ['english_norm','english_hash','ref_norm','ref_hash','cosine']}))
    for sp in SPLITS:
        tags={r['mode'] for r in native}
        table={k:seq([r for r in native if r['mode']==k],tag,sp) for k in tags}
        source=table['base']
        if sp=='short':
            for run in table.values():
                for j in range(8):
                    a,b=[run[i*8+j] for i in (35,51)]
                    assert all(a[k]==b[k] for k in ('ntok','token','closed','old','new','other_old','other_new'))
        raw=col(source,'raw')
        logit=np.log(raw)-np.log1p(-raw)
        widths=np.log(col(source,'width1'))-np.log(col(source,'width2'))
        assert np.array_equal(widths[::2],widths[1::2])
        paired=logit-logit[np.arange(512)^1]
        reduced=logit-widths
        np.testing.assert_allclose(reduced-reduced[np.arange(512)^1],paired,atol=1.e-7,rtol=1.e-7)
        scores=dict(raw_sum=logit,raw_avg=reduced,color_sum=col(source,'cal_logit')+widths,
                    color_avg=col(source,'cal_logit'),paired=paired)
        measured={('raw_sum',''):'raw',('raw_sum','up_'):'up_raw',
                  ('color_avg',''):'meanq',('color_avg','up_'):'up_meanq'}
        for key in MODE if full else []:
            z=seq([r for r in results if r['reference']==key],tag,sp)
            table[key]=z
            scores[key+'_avg']=col(z,'cal_logit')
            scores[key+'_sum']=scores[key+'_avg']+widths
            measured[key+'_avg','up_' if MODE[key].startswith('up_') else '']=key
        subsets=populations()
        for k in ['base','uniform','route','reverse','up_base','up_uniform','up_route','up_reverse','focus']:
            measure(tag,sp,k,table[k],source,None,data,subsets)
        for k,v in scores.items():
            for prefix in ('','up_'):
                out=reconstruct(table,prefix,v)
                if (k,prefix) in measured:audit(out,table[measured[k,prefix]])
                measure(tag,sp,prefix+k,out,source,v,data,subsets)
        print(tag,sp,'sum/average, raw and raised',[(k,[r['success'] for pre in ('','up_') for r in data
            if r['tag']==tag and r['split']==sp and r['subset']=='all' and r['mode']==pre+k]) for k in scores])

def main():
    if not __debug__:raise RuntimeError('Run with assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',nargs='+',choices=TAGS)
    a=p.parse_args()
    data=[];checks=[]
    for t in (a.baseline or TAGS):analyze(t,not a.baseline,data,checks)
    if not a.baseline:
        assert len(data)==3*2*(9+22)*3 and len(checks)==9
        original=[]
        analyze('g2',False,original,[])
        k=read('korean_metrics')
        for a in k:
            if a['score']!='vocab':continue
            mode=a['mode'].replace('meanq','color_avg').replace('raw','raw_sum')
            r,=[b for b in (original if a['tag']=='g2' else data) if b['tag']==a['tag'] and b['split']==a['split'] and b['subset']=='all' and b['mode']==mode]
            assert r['success']==int(a['success']) and r['fixed']==int(a['fixed']) and r['lost']==int(a['lost'])
        replay=[r for t in TAGS for r in compare_all(t)]
        assert len(replay)==50
        for tag in TAGS:
            rows=[r for r in replay if r['tag']==tag and r['kind']=='lookup']
            print(tag,'original vs separate',sum(r['token'] for r in rows),sum(r['closed'] for r in rows),'of',sum(r['n'] for r in rows))
        save('kref_drift',replay)
        save('kref_checks',checks)
        save('kref_summary',data)
if __name__=='__main__':main()
