"""Exact sample ceilings for offsets in raw attention log odds.
Each of four ordered word pairs has one offset. The two questions can
choose different hard allocations. No new inference, training or tests.
"""
import argparse
from itertools import product
import numpy as np
from common_choice import rows,save,key,states,pairs
from ratio_stats import read_values,count,edges,N

# First, second, equal are stored at grid indexes 9,1,5.
EPS=1.e-5
def options(t,eps):
    cuts=np.unique(np.concatenate([(t-eps).ravel(),(t+eps).ravel()]))
    # Use one interior point in every open interval and the boundary
    # itself. At nonzero eps, include the boundary on both sides.
    mid=(cuts[1:]+cuts[:-1])/2
    points=np.unique(np.r_[cuts[0]-1,cuts,mid,cuts[-1]+1])
    assert np.isfinite(points).all()
    return points

def choose(t,offset):
    return np.where(t>offset,0,np.where(t<offset,1,2))

def states_ok(t,allowed,cut,eps):
    a,b,c=np.moveaxis(allowed,-1,0)
    if not eps:
        return np.where(t>cut,a,np.where(t<cut,b,c)).all(-1)
    return np.where(cut<t-eps,a,np.where(cut>t+eps,b,a|b|c)).all(-1)

def groups(t,allowed,eps):
    # Input order of last dimensions is [story, ordered pair, query].
    masks=[];levels=[]
    for p in range(4):
        v=options(t[:,p],eps)
        ok=states_ok(t[:,p],allowed[:,p],v[:,None,None],eps)
        # Thresholds giving exactly the same success set are interchangeable.
        # Keep the first one in increasing numeric order.
        _,k=np.unique(np.packbits(ok,axis=1),axis=0,return_index=True)
        k.sort()
        levels.append(v[k]);masks.append(ok[k])
    return levels,masks

def best(masks):
    a,b,c,d=masks
    assert a.ndim==2 and all(z.shape[1]==a.shape[1] for z in masks)
    # Four edge matrices. Element (i,j) is the number of completed
    # changes when using thresholds i,j on the two incident vertices.
    def mat(x,y):return x.astype('int32') @ y.astype('int32').T
    ab,ac,db,dc=mat(a,b),mat(a,c),mat(d,b),mat(d,c)
    def combine(u,v):
        return np.stack([np.max(row+v,axis=1) for row in u])
    score=combine(ab,db)+combine(ac,dc)
    i,l=map(int,np.unravel_index(np.argmax(score),score.shape))
    j=int((ab[i]+db[l]).argmax())
    k=int((ac[i]+dc[l]).argmax())
    optimum=int(score[i,l])
    # Reverse the roles of the two diagonals.
    rev=combine(ab.T,ac.T)+combine(db.T,dc.T)
    assert int(rev.max())==optimum==int(rev[j,k])
    assert optimum==count(np.column_stack((a[i],b[j],c[k],d[l])))
    return optimum,(i,j,k,l)

def ceiling(t,allowed,eps):
    x=options(t,eps)
    ok=states_ok(t,allowed,x[:,None,None,None],eps)
    totals=np.zeros(len(x),int)
    for a,b in pairs:totals+=np.sum(ok[:,:,a]&ok[:,:,b],axis=1)
    global_b=x[totals.argmax()]
    global_n=int(totals.max())
    assert count(states_ok(t,allowed,global_b,eps))==global_n
    levels,masks=groups(t,allowed,eps)
    score,idx=best(masks)
    v=np.array([levels[j][i] for j,i in enumerate(idx)])
    outcome=states_ok(t,allowed,v[None,:,None],eps)
    assert count(outcome)==score>=global_n
    return global_n,global_b,score,v,outcome,[len(x) for x in levels]

def check():
    rng=np.random.default_rng(29930)
    # Compare the diagonal solver to a four-loop enumeration, including
    # repeated scores, ties, values inside the tolerance and exact edges.
    for sample in range(14):
        n=2+sample%4
        t=rng.choice(np.array([-1.,-.000005,0.,.000005,.00001,1.]),size=(n,4,2))
        permitted=rng.random(size=(n,4,2,3))<.6
        last=0
        for eps in [0.,EPS]:
            g,_,sc,_,_,_=ceiling(t,permitted,eps)
            masks=[]
            for p in range(4):
                cuts=options(t[:,p],eps)
                def actual(v,output,threshold):
                    if eps and v-eps<=threshold<=v+eps:return any(output)
                    return output[0 if v>threshold else 1 if v<threshold else 2]
                def at(b):
                    return tuple(all(actual(t[i,p,q],permitted[i,p,q],b) for q in [0,1]) for i in range(n))
                masks.append(set(at(y) for y in cuts))
            # Every state assignment is re-evaluated without an optimization.
            upper=max(sum((int(a)+int(d))*(int(b)+int(c)) for a,b,c,d in zip(*z,strict=True))
                      for z in product(*masks))
            assert sc==upper and sc>=last
            last=sc
        t.fill(2.)
        assert options(t,0.).tolist()==[1.,2.,3.]
    print('Threshold solver checked against 28 direct enumerations and tied cut points.')

def collect(tag,study):
    free=study=='free_cal'
    name=tag+'_'+study
    raw={};lex={};mean={}
    for r in rows(name+'_trace'):
        k=key(r)
        if free:
            if r['mode']=='meanq_hard':
                assert k not in raw
                raw[k]=float(r['log_ratio']);mean[k]=float(r['shift'])
            elif r['mode']=='lexicon_hard':lex[k]=float(r['shift'])
        elif r['score']=='1':
            assert k not in raw
            if study=='preference':
                raw[k]=float(r['logodds']);lex[k]=float(r['lexicon']);mean[k]=float(r['meanq'])
            else:raw[k]=float(r['t'])
    old={}
    for r in rows(name):
        if r['mode']=='lexicon_hard':
            assert key(r) not in old
            old[key(r)]=r['choice']==r['own']
    assert len(raw)==8*sum(N[study].values())
    if study=='binding':assert not old and not mean and not lex
    else:assert set(raw)==set(mean)==set(lex)==set(old)
    return raw,lex,mean,old

def audit(tag,study,sp,x,y,o,meta,information):
    n=N[study][sp]
    assert n==len(x)
    def reorder(z):return z[np.arange(n)[:,None],np.argsort(o,axis=1)]
    def vec(data):
        a=np.array([data[sp,i,a,b,q] for i in range(n) for a,b in states for q in [0,1]])
        return reorder(a.reshape(n,4,2))
    t,lex,mean,old=information
    t=vec(t)
    actions=reorder(x)[:,:,:,[9,1,5]]
    target=reorder(np.take_along_axis(x,y[:,:,:,None]+1,axis=3)[:,:,:,0])
    assert actions.shape==(n,4,2,3)
    owner=np.array([meta[sp,i,0][6] for i in range(n)])[:,None,None]!=np.arange(2)
    def selected(assign):
        return np.take_along_axis(actions,assign[:,:,:,None],axis=3)[:,:,:,0]
    full=target.all(2)
    summary=dict(tag=tag,study=study,split=sp,n=n,total=4*n,target=count(full),
                 raw=count(selected(choose(t,0.)).all(2)),lexicon='')
    scale=[]
    if study!='binding':
        l=vec(lex);m=vec(mean)
        assert (np.ptp(l,axis=(0,2))<1e-6).all(),(tag,sp,'inconsistent pair offset')
        comparison=selected(choose(t,l))
        assert np.array_equal(comparison,vec(old)),(tag,sp,'lexical decisions')
        summary['lexicon']=count(comparison.all(2))
        for coeff in [.5,.75,1.,1.25,1.5,2.]:
            assign=choose(t,coeff*m)
            good=selected(assign)
            if coeff==1:
                assert np.array_equal(good,target)
                assert np.array_equal(np.choose(assign,[8,0,4]),reorder(y))
            scale.append(dict(tag=tag,study=study,split=sp,total=4*n,multiplier=coeff,
                        hit=float(np.mean(np.where(assign==2,.5,assign==owner))),right=int(good.sum()),
                        success=count(good.all(2)),boundary=int((np.abs(t-coeff*m)<=EPS).sum())))
    first=ceiling(t,actions,0.)
    last=ceiling(t,actions,EPS)
    assert first[0]>=summary['raw'] and first[2]>=int(summary['lexicon'] or 0)
    assert last[2]>=first[2] and last[0]>=first[0]
    for prefix,(g,b,p,thresholds,result,ns) in [('exact',first),('relaxed',last)]:
        f=edges(full);r=edges(result)
        summary.update({prefix+'_common':g,prefix+'_cut':float(b),prefix+'_pairs':p,
                        prefix+'_gain':int((f&~r).sum()),prefix+'_loss':int((r&~f).sum()),
                        prefix+'_unique':' '.join(map(str,ns))})
        for j,v in enumerate(thresholds):
            summary[prefix+'_b'+format(j,'02b')]=float(v)
        assert summary['target']-p==summary[prefix+'_gain']-summary[prefix+'_loss']
    print(tag,sp,'raw / fit / target / constant ceiling / pair ceiling / loose',
          summary['raw'],summary['lexicon'],summary['target'],first[0],first[2],last[2])
    return summary,scale

def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',choices=['g2','q15'])
    a=p.parse_args()
    check()
    if a.check:
        for tag in ('g2','q15'):
            for study in N:collect(tag,study)
        print('All score and fitted offset keys checked.')
        return
    entries=[];stages=[];n_check=[]
    for tag in ([a.inspect] if a.inspect else ['g2','q15']):
        for study in N:
            info=collect(tag,study)
            for sp,x,y,o,m in read_values(tag,study,n_check):
                entry,sc=audit(tag,study,sp,x,y,o,m,info)
                entries.append(entry);stages+=sc
    if not a.inspect:
        orig={(r['tag'],r['study'],r['split']):r for r in rows('grid_limits') if r['den']=='8'}
        assert len(entries)==len(orig)==14 and len(stages)==72
        for z in entries:
            r=orig[z['tag'],z['study'],z['split']]
            assert int(r['target'])==z['target'] and z['relaxed_pairs']<=int(r['by_query'])
        save('slot_threshold',entries)
        save('slot_strength',stages)

if __name__=='__main__':main()
