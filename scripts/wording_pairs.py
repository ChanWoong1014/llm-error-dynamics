"""Post hoc appraisal of question-by-prefix changes. See notes/wording_pairs.md.
All endpoint comparisons are exact on the stored dyadic logits. No new tests.
"""
import argparse
from collections import defaultdict
from itertools import product
import numpy as np
from stage2_audit import read,save

TAGS=('q15','g2','q3')
SEQ=list(product((0,1),repeat=3))
TARGET=np.array([u[q] for *u,q in SEQ])
BLOCKS=np.array([[i for i,x in enumerate(SEQ) if x[j]==b] for j,b in product((0,1),repeat=2)])
WAYS=('base','one_route')

def intervals(z):
    """Tensor [history, question, candidate]. The proposal loses ties only to the old color."""
    old,new,other,alt=z.transpose(2,0,1)
    foreign=np.maximum(other,alt)
    lo=np.where(TARGET==0,new-old,-2**61)[:,BLOCKS].max(-1)
    hi=np.where(TARGET==1,new-np.maximum(old,foreign),2**61)[:,BLOCKS].min(-1)
    impossible=((TARGET==0)&(old<foreign))[:,BLOCKS].any(-1)
    strict=((TARGET==1)&(old>=foreign))[:,BLOCKS]
    ends=(new-old)[:,BLOCKS]
    closed=~(strict&(ends==hi[:,:,None])).any(-1)
    return lo,hi,closed,impossible

def critical(z):
    events=z[:,:,1]-np.max(z[:,:,[0,2,3]],-1)
    return events

def candidates(events):
    pts=np.unique(events.ravel())
    assert not (pts%2).any()
    return np.unique(np.concatenate([pts,pts[1:]//2+pts[:-1]//2,[0]]))

def score_at(z,shifts,check=True):
    lo,hi,closed,impossible=intervals(z)
    t=shifts[:,None,None]
    result=(lo<=t)&((t<hi)|((t==hi)&closed))&~impossible
    if check:
        trial=np.broadcast_to(z,(len(shifts),*z.shape)).copy()
        trial[:,:,:,1]-=t
        direct=(trial.argmax(-1)==TARGET)[:,:,BLOCKS].all(-1)
        assert np.array_equal(result,direct)
    return result

def pick(n,values):
    return min(range(len(values)),key=lambda i:(-n[i],abs(values[i]),values[i]))

def summarize(z):
    d=max(float(v).as_integer_ratio()[1] for v in z.ravel())*2
    assert np.isfinite(z).all() and abs(z).max()*d<2**58
    a=(z*d).astype(np.int64)
    assert (a/d==z).all() and not (a%2).any()
    # Candidate threshold changes for every training fold, plus all 48 histories.
    events=critical(a)
    train=[np.arange(len(z))//8!=k for k in range(6)]
    sets=[candidates(e) for e in [events]+[events[x] for x in train]]
    grid=np.unique(np.concatenate(sets))
    points=score_at(a,grid)
    tally=points.sum(-1)
    base=tally[grid==0].sum()
    n=tally.sum(-1)
    best=pick(n,grid)
    npeak=int(n[best])
    assert npeak==max(n[np.searchsorted(grid,sets[0])])
    lo,hi,end,bad=intervals(a)
    assert np.array_equal(points.any(0),~bad&((lo<hi)|((lo==hi)&end)))
    out=[]
    for i,keep in enumerate(train):
        ix=np.searchsorted(grid,sets[1+i])
        assert (grid[ix]==sets[1+i]).all() and keep.sum()==40
        b=pick(tally[ix][:,keep].sum(1),grid[ix]);j=ix[b]
        out.append(dict(block=i,offset=grid[j]/d,training=int(tally[j,keep].sum()),
                        test=int(tally[j,~keep].sum()),raw=int(tally[grid==0][:,~keep].sum())))
    assert sum(v['raw'] for v in out)==base
    pair=a[:,:,1]-a[:,:,0]
    l=np.where(TARGET==0,pair,-2**61)[:,BLOCKS].max(-1)
    h=np.where(TARGET==1,pair,2**61)[:,BLOCKS].min(-1)
    u=candidates(pair)[:,None,None]
    relaxed=((l<=u)&(u<h)).sum((1,2))
    assert npeak>=base and relaxed.max()>=npeak
    # Jointly shifting old and proposed logits by two constants cannot
    # exceed the relaxed optimum. An equal boost to both realizes it.
    pgrid=candidates(pair)
    pn=pick(relaxed,pgrid)
    pick_t=int(pgrid[pn])
    extra=abs(pick_t)+int(a.max()-a.min())+1
    changed=a.copy()
    changed[:,:,0]+=extra
    changed[:,:,1]+=extra-pick_t
    assert (changed.argmax(2)<=1).all()
    assert int((changed.argmax(2)==TARGET)[:,BLOCKS].all(-1).sum())==relaxed.max()
    # Test the relaxed rule on a new block with a threshold from the other five.
    pair_cv=0
    for hold,row in zip(train,out):
        pts=candidates(pair[hold])
        hits=((l<=pts[:,None,None])&(pts[:,None,None]<h)).sum(-1)
        bestp=pick(hits[:,hold].sum(1),pts)
        row['pair_threshold']=pts[bestp]/d
        row['pair_test']=int(hits[bestp,~hold].sum())
        pair_cv+=row['pair_test']
    chosen=z.argmax(-1)
    counts={}
    for t in (0,1):
        answers=chosen[:,TARGET==t]
        good=(answers==t).sum()
        counts['correct'+str(t)]=int(good)
        counts['wrong'+str(t)]=int((answers==1-t).sum())
        counts['foreign'+str(t)]=int((answers>1).sum())
        assert answers.size==192
    return dict(**counts,original=int(base),cv=sum(r['test'] for r in out),peak=npeak,threshold=grid[best]/d,
                possible=int(points.any(0).sum()),blocked=int(bad.sum()),relaxed=int(relaxed.max()),pair_possible=int((l<h).sum()),
                pair_threshold=pick_t/d,pair_cv=pair_cv,
                gain_over_raw=int((points[best]&~points[grid==0][0]).sum()),lost_from_raw=int((~points[best]&points[grid==0][0]).sum())),out

def report(tag):
    cells=defaultdict(dict)
    for r in read(f'{tag}_wording.csv'):
        mask=int(r['split'][1:]);s,i,j,q,y=[int(r[k]) for k in ('story','a','b','q','own')]
        k=SEQ.index((i,j,q));u=cells[mask,r['mode']]
        z=[float(r['logit'+str(j)]) for j in range(4)]
        assert z.index(max(z))==int(r['choice']) and (s,k) not in u and (i,j)[q]==y
        u[s,k]=z
    assert len(cells)==64*2 and all(len(v)==384 for v in cells.values())
    reference={(int(r['mask']),r['mode']):float(r['mean']) for r in read(tag+'_wording_summary.csv') if r['metric']=='robust'}
    interaction={r['mode']:float(r['mean']) for r in read(tag+'_wording_effects.csv')
                 if r['metric']=='robust' and r['piece']=='question+prefix' and r['method']=='interaction'}
    rows=[];blocks=[];coupling=[]
    for mode in WAYS:
        scores=[]
        for mask in range(64):
            raw=cells[mask,mode]
            z=np.asarray([[raw[s,k] for k in range(8)] for s in range(48)])
            summary,held=summarize(z)
            assert abs(reference[mask,mode]*192-summary['original'])<1.e-7
            info=dict(tag=tag,mask=mask,mode=mode,background=mask%16,question=(mask//16)%2,prefix=mask//32)
            scores.append(summary)
            rows.append(dict(**info,**summary))
            blocks.extend(dict(**info,**b) for b in held)
        for field in ('original','cv','peak','possible','relaxed','pair_possible','pair_cv'):
            y=np.array([s[field] for s in scores]).reshape(4,16)
            dd=y[3]-y[1]-y[2]+y[0]
            if field=='original':assert abs(dd.mean()/192-interaction[mode])<1.e-7
            coupling.append(dict(tag=tag,mode=mode,field=field,original=y[0,0],question=y[1,0],prefix=y[2,0],both=y[3,0],
                                 effect=dd.mean()/192,smallest=dd.min()/192,largest=dd.max()/192,
                                 positive=int((dd>0).sum()),negative=int((dd<0).sum())))
    return rows,blocks,coupling

def check():
    # Includes optima attained exactly at a single equality and a blocked rejection.
    z=np.zeros((4,8,4),dtype=np.int64)
    z[:,TARGET==0,0]=4
    z[:,TARGET==0,1]=6
    z[:,TARGET==1,1]=6
    z[:,TARGET==1,2]=4
    z[1,TARGET==1,0]=4
    z[2,TARGET==0,3]=6
    z[3,TARGET==1,1]=10
    ar=score_at(z,np.arange(-4,15))
    assert ar[:,0].sum()==4 and ar[6,0].all() and not ar[:,1:3].any() and ar[:,3].sum()==20
    rng=np.random.default_rng(290148)
    for _ in range(50):
        x=rng.integers(-6,7,size=(8,8,4))*2
        fine=score_at(x,np.arange(-31,32))
        coarse=score_at(x,candidates(critical(x)))
        assert fine.sum((1,2)).max()==coarse.sum((1,2)).max()
    print('Open, closed and coincident endpoints checked by direct enumeration.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inspect',choices=TAGS)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    check()
    if not args.check:
        tables=[[],[],[]]
        for t in ([args.inspect] if args.inspect else TAGS):
            out=report(t)
            for v,w in zip(tables,out):v+=w
            print(t,[(r['field'],*[int(r[k]) for k in ('original','question','prefix','both')],round(100*float(r['effect']),1)) for r in out[2] if r['mode']=='base'])
        if not args.inspect:
            for suffix,rows in zip(('thresholds','heldout','coupling'),tables):save('wording_'+suffix+'.csv',rows)
