"""Independent CPU audit. Reconstruct decisions from raw logits with keyed joins.
No inference or statistics modules from experiments/ are imported.
"""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import argparse,csv,json,math,time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results'/'stage2'
def read(name):
    with (D/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    assert rows
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
@lru_cache(maxsize=30)
def sampling(n):
    rng=np.random.default_rng(31571)
    ar=rng.integers(n,size=(5000,n))
    return np.array([np.bincount(x,minlength=n) for x in ar],dtype=float)/n
def ci(v):
    v=np.array(v,float)
    return np.quantile(np.einsum('ij,j->i',sampling(len(v)),v),[.025,.975])
def exact_sign(v):
    """Two-sided exact paired sign randomization of a sum of integer counts."""
    a=np.asarray(v)
    assert np.isclose(a,np.rint(a)).all()
    obs=abs(int(np.rint(a.sum())))
    pmf=np.array([1.])
    for dx in np.abs(np.rint(a).astype(int)):
        if dx:
            val=np.zeros(2*dx+1);val[0]=val[-1]=.5
            pmf=np.convolve(pmf,val)
    result=float(pmf[abs(np.arange(len(pmf))-len(pmf)//2)>=obs].sum())
    assert np.isclose(pmf.sum(),1)
    return min(1.,result)
def holm(ps):
    ps=np.array(ps);ids=ps.argsort()
    adj=np.zeros(len(ps))
    adj[ids]=np.minimum(1,np.maximum.accumulate(ps[ids]*np.arange(len(ps),0,-1)))
    return adj

def keyed(path):
    result=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))
    source=None
    with (D/path).open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            key=tuple(row[k] for k in ['tag','domain','lang','split'])
            mode=row['mode']
            a,b,q,c,s=[int(row[k]) for k in ['a','b','q','choice','story']]
            assert int(row['own'])==[a,b][q] and all(k in [0,1] for k in (a,b,q))
            unit=result[key][mode][s]
            assert (a,b,q) not in unit
            if 'logit0' in row:
                logits=tuple(float(row[f'logit{j}']) for j in range(4))
                assert all(map(math.isfinite,logits)) and c==logits.index(max(logits)),(path,key,mode,s,a,b,q,c,logits)
                assert abs(logits[1]-logits[0]-float(row['margin']))<1e-4
                choices=[row[j] for j in ('old','new','other_old','other_new')]
                assert len(set(choices))==4
                tag=tuple(choices[2:]+choices[:2] if q else choices)
                detail=(c,tag,logits[1]-logits[0],row.get('free_ok') or '')
            else:
                assert c<=5
                tag=tuple(row[k] for k in ['old','new','other_old','other_new'])
                detail=(c,tag[2:]+tag[:2] if q else tag,None,'')
            unit[(a,b,q)]=detail
    return result

def records(units):
    rows=[]
    for story in sorted(units):
        u=units[story];assert len(u)==8 and len(set(v[1] for v in u.values()))==1
        def good(key):return int(u[key][0]==key[key[-1]])
        ok=sum(map(good,u))
        counters=dict(acc=ok/8,all8=int(ok==8),copy=sum(2<=v[0]<=3 for v in u.values())/8)
        f=[int(v[-1]) for v in u.values() if v[-1]!='']
        if len(f)==8:counters['free_acc']=sum(f)/8
        contrast=defaultdict(float);quad=[];chg=[]
        for holder in (0,1):
            for held in (0,1):
                def get(changed,asked):
                    return (held,changed,asked) if holder==0 else (changed,held,asked)
                before,after=get(0,holder),get(1,holder)
                old,new=get(0,1-holder),get(1,1-holder)
                both=good(old)*good(new)
                robust=both*good(before)*good(after)
                c,d=u[before][0],u[after][0]
                local=int({c,d}=={0,1})
                joint=local*both
                harm=good(before)*(1-good(after));rescue=(1-good(before))*good(after)
                agg=dict(both=both,local=local,joint=joint,robust=robust,harm=harm*joint,
                         rescue=rescue*joint,harm_all=harm,rescue_all=rescue)
                if u[before][2] is not None:
                    margin=u[after][2]-u[before][2]
                    agg.update(other_delta=margin,abs_other_delta=abs(margin),self_delta=u[new][2]-u[old][2])
                if len(f)==8:
                    agg.update(free_both=int(u[old][3])*int(u[new][3]),
                               free_robust=math.prod(int(u[k][3]) for k in (old,new,before,after)))
                for k,val in agg.items():contrast[k]+=val/4
                quad.append(robust);chg.append(both)
        rows.append(dict(story=story,**counters,**contrast,_quad=quad,_changed=chg,
                         _responses=[good(k) for k in sorted(u)]))
    return {k:np.asarray([r[k] for r in rows]) for k in rows[0]}

def compare(row,base,series,name,key,source):
    n=len(row['story'])
    assert np.array_equal(row['story'],base['story'])
    meta=dict(file=source,tag=key[0],domain=key[1],lang=key[2],split=key[3],mode=name,n=n)
    for k in ('acc','both','local','robust','joint','all8','copy','harm','rescue','harm_all','rescue_all'):
        meta[k]=row[k].mean()
    v=row['robust']-base['robust']
    meta['delta_robust']=v.mean()
    meta['lo'],meta['hi']=ci(v)
    if n%8==0 and key[1] in ('color','inventory','booking','shipping'):
        meta['block_lo'],meta['block_hi']=ci(v.reshape(-1,8).mean(1))
    else:meta['block_lo']=meta['block_hi']=''
    for label,k in [('quad','_quad'),('answer','_responses'),('change','_changed')]:
        d=row[k]-base[k]
        meta[label+'_lost']=int((d<0).sum())
        meta[label+'_fixed']=int((d>0).sum())
        meta[label+'_total']=d.size
    meta['delta_acc']=(row['acc']-base['acc']).mean()
    meta['delta_both']=(row['both']-base['both']).mean()
    meta['delta_local']=(row['local']-base['local']).mean()
    meta['meets_point_rule']=int(meta['lo']>0 and meta['delta_acc']>-.01 and meta['delta_both']>-.01 and meta['delta_local']<0)
    checks=0
    for metric,x in row.items():
        if metric.startswith('_') or metric=='story':continue
        r=series.get(metric)
        if not r:continue
        assert np.isclose(x.mean(),float(r['mean']),atol=1e-7,rtol=1e-6),(key,source,name,metric,x.mean(),r)
        checks+=1
    if 'conditional' in series and row['both'].sum()>0:
        assert np.isclose(float(series['conditional']['mean']),row['joint'].sum()/row['both'].sum())
        checks+=1
    for field in ('mean','lo','hi'):
        if 'delta_robust' in series:
            actual=float(series['delta_robust'][field])
            assert abs(meta['delta_robust' if field=='mean' else field]-actual)<1e-8,(source,field,actual)
            checks+=1
    assert checks>=8
    return meta,checks

def examine(path,holdouts):
    stem=path.name.removesuffix('_stats.csv')
    raw=stem+'.csv'
    stats=defaultdict(lambda:defaultdict(dict))
    for r in read(path):
        key=tuple(r[k] for k in ('tag','domain','lang','split'))
        stats[key][r['mode']][r['metric']]=r
    if not (D/raw).exists():return [],0,0
    result=keyed(raw)
    assert result.keys()==stats.keys()
    total=checks=0;rows=[]
    for key,modes in result.items():
        assert modes.keys()==stats[key].keys()
        base=records(modes['base'])
        for mode,units in modes.items():
            row=records(units) if mode!='base' else base
            assert units.keys()==modes['base'].keys()
            assert all(u[(0,0,0)][1]==modes['base'][s][(0,0,0)][1] for s,u in units.items())
            meta,n=compare(row,base,stats[key][mode],mode,key,stem)
            rows.append(meta);checks+=n;total+=len(units)*8
            if key[3]=='blind' and (stem.endswith('_gates') or stem.endswith('_blind_compare')):
                family='gain' if stem.endswith('_gates') else 'route'
                holdouts[key[0]][family,mode]=row
    return rows,total,checks

def blind_results(sets):
    out=[]
    for tag,methods in sorted(sets.items()):
        if not {('gain','base'),('route','base')}<=set(methods):continue
        rows=[]
        for family,a,b in [('gain','pair','ce'),('gain','pair','base'),('route','one_route','base'),
                           ('route','one_route','one_match'),('route','one_route','one_mask')]:
            x=methods[family,a];y=methods[family,b]
            v=x['robust']-y['robust']
            assert len(v)==160
            low,hi=ci(v);blo,bhi=ci(v.reshape(-1,8).mean(1))
            r=dict(tag=tag,family=family,method=a,reference=b,n=len(v),mean=v.mean(),lo=low,hi=hi,
                   block_lo=blo,block_hi=bhi,exact_p=exact_sign(v*4),holm_p='',
                   acc_delta=(x['acc']-y['acc']).mean(),both_delta=(x['both']-y['both']).mean(),
                   local_delta=(x['local']-y['local']).mean())
            rows.append(r)
        for r,p in zip(rows,holm([r['exact_p'] for r in rows])):r['holm_p']=p
        out+=rows
    return out

def main():
    assert exact_sign([1,1,1,1])==.125 and exact_sign([2,-1,-1])==1
    assert np.allclose(holm([.1,.02,.5]),[.2,.06,.5])
    allrows=[];log=[];hold=defaultdict(dict)
    for path in sorted(D.glob('*_stats.csv')):
        with path.open(encoding='utf8') as f:
            if not f.readline().startswith('tag,domain,lang,split,mode,metric,mean,lo,hi,'):continue
        rows,n,checks=examine(path,hold)
        if not rows:continue
        allrows+=rows
        log.append(dict(file=path.name,rows=n,methods=len(rows),checks=checks))
    save('audit.csv',allrows)
    save('audit_files.csv',log)
    blind=blind_results(hold)
    if blind:save('blind_tests.csv',blind)
    print(len(log),'files,',sum(x['rows'] for x in log),'raw rows,',sum(x['checks'] for x in log),'aggregate checks,',len(blind),'planned contrasts.')
if __name__=='__main__':main()
