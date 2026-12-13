"""Post-hoc arithmetic decomposition using four saved logits per response.
Both crossed cells are diagnostic scores only. See notes/stem_scores.md.
"""
from collections import Counter
from itertools import permutations,product
from math import factorial
import argparse
import numpy as np
from stage2_audit import read,save

SHAPE=(64,48,8)
ABC=list(product((0,1),repeat=3))
FACES=[[i for i,abq in enumerate(ABC) if abq[which]==value] for which,value in product((0,1),repeat=2)]
Y=np.array([r[r[2]] for r in ABC])

def counts():
    keys=Counter()
    for p in permutations(range(6)):
        key=sum(1<<i for i in p[:p.index(5)])
        keys[key]+=1
    assert len(keys)==32 and sum(keys.values())==720
    assert all(keys[k]==factorial(k.bit_count())*factorial(5-k.bit_count()) for k in keys)
    return np.array([keys[j] for j in range(32)])

def collect():
    data=read('q3_wording_early.csv')
    z=np.full((2,*SHAPE,4),np.nan)
    code=np.full(z.shape[:-1],-1)
    shared={}
    for r in data:
        u=int(r['split'][1:]);i=int(r['story'])
        case=tuple(map(int,(r['a'],r['b'],r['q'])))
        v=ABC.index(case)
        k=('base','delimiter').index(r['mode'])
        assert r['tag']=='q3' and r['lang']=='en' and int(r['own'])==Y[v]
        assert 0<=u<64 and 0<=i<48 and code[k,u,i,v]==-1
        check=tuple(r[n] for n in ('frame','order','obj','second','old','new','other_old','other_new',
                     'through_noun','weight_own','weight_other','shift_norm','source_pos'))
        assert shared.setdefault((u%32,i,v),check)==check
        z[k,u,i,v]=[float(r['logit'+str(j)]) for j in range(4)]
        code[k,u,i,v]=int(r['choice'])
    assert len(shared)==12288 and np.isfinite(z).all()
    np.testing.assert_array_equal(code,z.argmax(-1))
    return z[0].reshape(2,32,48,8,4),z[1].reshape(2,32,48,8,4)

def measures(base,edited):
    """Shares and movements in the same coordinate system. Avoid ties lost to cancellation."""
    drift=edited-base
    rows={}
    for i,j in product((0,1),repeat=2):
        a=base[i]+drift[j]
        if i==j:
            np.testing.assert_allclose(a,edited[i],rtol=1.e-12,atol=1.e-12)
            np.testing.assert_array_equal(a.argmax(-1),edited[i].argmax(-1))
            a=edited[i]
        rows['ab'[i]+'ab'[j]]=a
    rows.update(a=base[0],b=base[1])
    labels={k:v.argmax(-1)==Y for k,v in rows.items()}
    gaps={k:np.diff(np.sort(v,axis=-1)[...,-2:],axis=-1)[...,0] for k,v in rows.items()}
    stable=np.minimum.reduce(list(gaps.values()))>.05
    blocks={k:v[:,:,FACES].all(-1) for k,v in labels.items()}
    return labels,blocks,stable,gaps,drift

def split(g):
    aa,ab,ba,bb=g
    db=((ba-aa)+(bb-ab))*.5
    dd=((ab-aa)+(bb-ba))*.5
    np.testing.assert_allclose(db+dd,bb-aa,atol=1.e-11)
    return db,dd

def score(name,unit,values,safe,w):
    take=np.broadcast_to(w[:,None,None],safe.shape)*safe
    n=int(take.sum())
    assert n>0
    rate=lambda v:float(np.sum(take*v))/n
    x={k:rate(v) for k,v in values.items()}
    g={k:x[k]-x[k[0]] for k in ('aa','ab','ba','bb')}
    db,dd=split(tuple(g.values()))
    return dict(background=name,unit=unit,used=n,total=int(w.sum()*safe.shape[1]*safe.shape[2]),
                base_a=x['a'],base_b=x['b'],**g,total_change=g['bb']-g['aa'],start=db,movement=dd)

def selftest():
    assert len(counts())==32
    assert split((1,1,0,0))==(-1,0)
    assert split((0,1,0,1))==(0,1)
    assert split((0,0,0,1))==(.5,.5)
    rng=np.random.default_rng(93)
    base=rng.normal(size=(2,32,48,8,4))
    diff=rng.normal(size=(1,32,48,8,4))
    labels,blocks,safe,gaps,z=measures(base,base+diff)
    r=score('test','bundle',blocks,safe[:,:,FACES].all(-1),counts())
    assert abs(r['movement'])<1.e-10
    swap=measures(base[::-1],(base+diff)[::-1])
    r2=score('test','bundle',swap[1],swap[2][:,:,FACES].all(-1),counts())
    assert abs(r2['start']+r['start'])<1.e-10
    print('Both switching orders, reversal, 720 prompt permutations and null drift checked.')

def run():
    b,e=collect()
    labels,blocks,safe,gaps,drift=measures(b,e)
    rows=[]
    for name,w in [(str(k),v) for k,v in enumerate(np.eye(32,dtype=int))]+[
            ('equal',np.ones(32,dtype=int)),('orders',counts())]:
        for unit,c,ok in [('answer',labels,safe),('bundle',blocks,safe[:,:,FACES].all(-1))]:
            rows.append(score(name,unit,c,np.ones_like(ok),w))
            rows.append(score(name,unit+'_stable',c,ok,w))
    ef=read('q3_wording_early_effects.csv')
    sm=read('q3_wording_early_summary.csv')
    for unit,metric in [('answer','acc'),('bundle','robust')]:
        phi,=[float(r['mean']) for r in ef if r['metric']==metric and r['piece']=='prefix'
              and r['mode']=='gain' and r['method']=='shapley']
        trial,=[r for r in rows if r['unit']==unit and r['background']=='orders']
        assert abs(trial['total_change']-phi)<1.e-10
        ref={(int(r['mask']),r['mode']):float(r['mean']) for r in sm if r['metric']==metric}
        for row in rows:
            if row['unit']!=unit or not row['background'].isdigit():continue
            for piece,off in [('a',0),('b',32)]:
                k=int(row['background'])+off
                assert abs(row['base_'+piece]-ref[k,'base'])<1.e-10
                assert abs(row[piece*2]-ref[k,'gain'])<1.e-10
    stats=[]
    for name,d in gaps.items():
        stats.append(dict(condition=name,n=d.size,ties=int((d==0).sum()),close=int((d<=.05).sum()),minimum=d.min()))
    contrast=drift[...,1]-drift[...,0]
    driftrows=[]
    for code,take in [('all',Y>=0),('reject',Y==0),('accept',Y==1)]:
        a,c=(v[...,take].flatten() for v in contrast)
        driftrows.append(dict(verdict=code,n=len(a),mean_a=a.mean(),mean_b=c.mean(),
            mean_abs_a=np.abs(a).mean(),mean_abs_b=np.abs(c).mean(),correlation=np.corrcoef(a,c)[0,1],
            abs_change=np.abs(c-a).mean(),opposite=int((a*c<0).sum())))
    save('stem_scores.csv',rows);save('stem_gaps.csv',stats);save('stem_drift.csv',driftrows)
    for r in rows:
        if r['background'] in ('0','16','equal','orders') and 'bundle' in r['unit']:
            print(r['background'],r['unit'],r['used'],'/',r['total'],*[round(100*r[k],3)
                   for k in ('aa','ab','ba','bb','total_change','start','movement')])
    print('Mean |difference in logit changes|',driftrows[0]['abs_change'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    selftest()
    if not a.check:run()
