"""Reconstruct all four candidates and challenge the fixed mass effect.
Post hoc arithmetic on stored logits, no new inference or p-values.
"""
from itertools import product,permutations
from collections import defaultdict
import argparse
import numpy as np
import offset_stats as cut
from stage2_audit import read,save

FACES=np.asarray(cut.BLOCKS)
CASES=np.array(cut.GRID)
SLOT=CASES[:,2]
X=2*CASES[np.arange(8),SLOT]-1
Y=2*CASES[np.arange(8),1-SLOT]-1
GOLD=(X+1)//2
BASIS=np.stack([np.ones(8,dtype=int),X,Y,X*Y])
NAMES=('common','local','self','peer','rival')
SCENES=('plain','shop')

def collect(tag,stage,forms,modes):
    z={(s,m):np.full((128,8,4),np.nan) for s,m in product(forms,modes)}
    meta={}
    for r in read(tag+'_'+stage+'_fixed.csv'):
        k=r['split'],r['mode']
        if k not in z:continue
        i,u,v,q=(int(r[t]) for t in ('story','a','b','q'))
        j=cut.GRID.index((u,v,q))
        assert r['tag']==tag and 0<=i<128 and int(r['own'])==GOLD[j]
        assert np.isnan(z[k][i,j]).all()
        a=z[k][i,j]=[float(r['logit'+str(p)]) for p in range(4)]
        assert int(np.argmax(a))==int(r['choice'])
        labels=tuple(r[t] for t in ('old','new','other_old','other_new'))
        assert len(set(labels))==4
        desc=(r['obj'],r['second'],*labels)
        assert meta.setdefault((i,q),desc)==desc
    assert all(np.isfinite(g).all() for g in z.values())
    return z

def thresholds(z,trained=None):
    d={}
    for i in range(len(z)):
        for j,key in enumerate(cut.GRID):
            a=z[i,j]
            d[(i,*key)]=(float(a[1]-a[0]),int(np.argmax(a)),float(a[GOLD[j]]-max(np.delete(a,GOLD[j]))))
    return cut.evaluate(d,len(z),trained)

def boxes(hit):return hit[:,FACES].all(2)

def decompose(z):
    assert np.isfinite(z).all() and z.shape[1:]==(8,4)
    d=z[:,:,1]-z[:,:,0]
    e=z[:,:,2:].max(2)-z[:,:,:2].mean(2)
    parts=np.empty((4,*d.shape))
    coeff=[];stats=[]
    for q in range(2):
        m=SLOT==q
        basis=BASIS[:,m]
        assert np.array_equal(basis@basis.T,np.eye(4)*4)
        c=d[:,m]@basis.T/4
        coeff.append(c)
        parts[:,:,m]=c.T[:,:,None]*basis[:,None,:]
        _,a,b,v=c.T
        peer=np.abs(b+v)+np.abs(b-v)
        gap=d[:,m&(X==1)].min(1)-d[:,m&(X<0)].max(1)
        np.testing.assert_allclose(gap,2*a-peer,rtol=0,atol=1.e-12)
        # Directly swap the peer decision and take the two absolute changes.
        diffs=[np.abs(np.diff(d[:,m&(X==x)],axis=1)).ravel() for x in (-1,1)]
        np.testing.assert_allclose(np.mean(diffs,axis=0),peer,rtol=0,atol=1.e-12)
        stats.append(np.stack((2*a,peer,gap,gap>0),axis=-1))
    np.testing.assert_allclose(parts.sum(0),d,rtol=0,atol=1.e-12)
    own,peer,gap,possible=np.concatenate(stats).T
    mu,aa,bb,cc=np.concatenate(coeff).T
    g=np.full_like(d,d.mean())
    pieces=np.stack([g,parts[0]-g,parts[1],parts[2]+parts[3],e])
    ok=z.argmax(2)==GOLD
    assert np.array_equal(hits(pieces),ok)
    assert 2*len(z)==len(gap)
    return pieces,dict(n=len(gap),mean=mu.mean(),self_change=own.mean(),peer_abs=peer.mean(),
                       min_gap=gap.mean(),separable=int(possible.sum()),
                       other=int((z.argmax(2)>=2).sum()),answers=int(ok.sum()),bundles=int(boxes(ok).sum()))

def hits(pieces):
    d=pieces[:4].sum(0)
    own=np.where(GOLD==1,d>0,d<=0)
    return own&(np.abs(d)/2>=pieces[4])

def mix(a,b):
    r={};totals=[]
    for mask in range(32):
        s=np.array([(mask>>i)&1 for i in range(5)],dtype=bool)
        ok=hits(np.where(s[:,None,None],b,a))
        r[mask]=np.array([ok.sum(),boxes(ok).sum()])
        totals.append(dict(mask=mask,**dict(zip(NAMES,s.astype(int))),answers=int(ok.sum()),bundles=int(boxes(ok).sum())))
    steps=np.zeros((5,2),dtype=int)
    for order in permutations(range(5)):
        m=0
        for i in order:
            n=m|(1<<i)
            steps[i]+=r[n]-r[m]
            m=n
    assert np.array_equal(steps.sum(0),120*(r[31]-r[0]))
    return steps,totals

def stability(z):
    # The question here always concerns the FIXED object. Its partner's verdict changes.
    y=z.argmax(2)
    view={}
    for k,v in product(range(2),repeat=2):
        ix=np.where((SLOT==k)&(GOLD==v))[0]
        assert len(ix)==2 and tuple(Y[ix])==(-1,1)
        for i,(a,b) in enumerate(y[:,ix]):
            state=('right' if a==v else 'wrong') if a==b else ('mixed' if v in (a,b) else 'both_wrong')
            view[i,k,v]=state
    assert len(view)==4*len(z)
    n=lambda s:sum(v==s for v in view.values())
    assert 2*n('right')+n('mixed')==int((y==GOLD).sum())
    assert 2*n('wrong')+n('mixed')+2*n('both_wrong')==int((y!=GOLD).sum())
    return view

def moves(before,after):
    a,b=stability(before),stability(after)
    types=('right','wrong','mixed','both_wrong')
    assert set(a)==set(b)
    for u,v in product(types,repeat=2):
        yield dict(before=u,after=v,n=sum(a[k]==u and b[k]==v for k in a))

def analyze(tag,out):
    source=collect(tag,'rewrite',['old'],['base'])['old','base']
    train=thresholds(source)[0]
    t=train['peak_threshold']
    rows=collect(tag,'decision_mass',SCENES,('base','mass'))
    for sp in SCENES:
        entry=dict(tag=tag,split=sp)
        base,trial=[rows[sp,m] for m in ('base','mass')]
        p,a=decompose(base);q,b=decompose(trial)
        parts,points=mix(p,q)
        for r in moves(base,trial):out['transitions'].append(dict(**entry,**r))
        for r in points:out['mix'].append(dict(**entry,**r))
        c,intervals,original,_=thresholds(base,t)
        trial_hits=boxes(trial.argmax(2)==GOLD).ravel()
        assert c['original']==a['bundles'] and c['other']==a['other']
        assert np.array_equal(boxes(base.argmax(2)==GOLD).ravel(),original)
        assert b['bundles']==int(trial_hits.sum())
        hit=[pair for pair,right in zip(intervals,trial_hits) if right]
        cover=cut.sweep(hit,[v for pair in hit for v in pair])[1]
        never=sum(l>=h for l,h in hit)
        fixed=sum(1 for r,y in zip(original,trial_hits) if y and not r)
        lost=sum(1 for r,y in zip(original,trial_hits) if not y and r)
        assert 0<=never<=len(hit)-cover<=fixed and len(hit)==sum(original)+fixed-lost
        out['threshold'].append(dict(**entry,development=train['peak_count'],**c,mass=b['bundles'],
                                     fixed=fixed,lost=lost,impossible=never,not_covered=len(hit)-cover))
        for mode,row in [('base',a),('mass',b)]:
            out['effects'].append(dict(**entry,mode=mode,**row))
        for j,u in enumerate(('answers','bundles')):
            assert sum(parts[:,j])==120*(b[u]-a[u])
            out['parts'].append(dict(**entry,unit=u,original=a[u],mass=b[u],permutations=120,
                **dict(zip(NAMES,parts[:,j])),common_only=points[1][u],peer_only=points[8][u]))

def check():
    rng=np.random.default_rng(24073)
    z=rng.integers(-3,4,(10,8,4)).astype(float)
    p,x=decompose(z)
    v=z.copy()
    v[:,:,1]+=1;v[:,:,0]-=1
    q,y=decompose(v)
    s,_=mix(p,q)
    assert (s[1:]==0).all()
    v=np.zeros((15,8,4))
    v[:,:,1]=.25+2*X+3*Y+.5*X*Y
    v[:,:,2:]=-12
    a,r=decompose(v)
    assert (r['mean'],r['self_change'],r['peer_abs'],r['min_gap'],r['separable'])==(.25,4,6,-2,0)
    v[:,:,1]=.25+2*X
    b,r=decompose(v)
    s,w=mix(a,b)
    assert (np.delete(s,3,axis=0)==0).all() and w[31]['bundles']==60
    v[:,:,2]=14
    q,r=decompose(v)
    assert r['other']==120 and r['answers']==0
    f=v.copy()
    f[:,Y>0,2]=0
    f[:,Y>0,3]=16
    assert set(stability(v).values())=={'wrong'} and set(stability(f).values())=={'both_wrong'}
    assert [r['n'] for r in moves(v,f) if r['n']]==[60]
    s,_=mix(b,q)
    assert (s[:4]==0).all() and s[4,1]==-60*120
    print('Two objects, both verdict swaps, foreign candidates, ties and 120 orders passed.')

def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',choices=cut.TAGS)
    args=p.parse_args()
    check()
    if args.check:return
    out=defaultdict(list)
    for tag in [args.inspect] if args.inspect else cut.TAGS:analyze(tag,out)
    for name in ('effects','threshold','parts'):
        for r in out[name]:print(*[round(float(v),4) if isinstance(v,float) else v for v in r.values()])
    if args.inspect:return
    assert [len(out[k]) for k in ('effects','threshold','parts','mix','transitions')]==[8,4,8,128,64]
    scores=read('decision_mass_scores.csv')
    for r in out['effects']:
        s,=[v for v in scores if v['task']=='fixed' and (v['tag'],v['split'],v['method'])==(r['tag'],r['split'],r['mode'])]
        for k in ('answers','bundles'):assert r[k]==int(s[k])
    for key,values in out.items():save('mass_'+key+'.csv',values)
if __name__=='__main__':main()
