"""Paired transfer to a second query with the order of old and proposed facts reversed."""
import random,sys
from itertools import product
import numpy as np
from cross import cases,fingerprint
from control import cases3
from design import NOUNS,COLORS,stories,write
from engine import Decoder
from analyze import read

def fresh():
    seen={fingerprint(a,b) for s in range(2) for _,a,b in stories(s)}
    for source in (cases('color'),cases3()):
        seen.update(fingerprint(a,b) for _,a,b in source)
    rng=random.Random(5693)
    for i in range(48):
        while True:
            n=rng.sample(NOUNS[0]+NOUNS[1],2)
            v=rng.sample(COLORS,4)
            if fingerprint(n,v) not in seen:break
        seen.add(fingerprint(n,v))
        yield i,n,v

def inputs():
    for s,n,v in fresh():
        for grouped,reverse,order,a,b,q in product(range(2),repeat=6):
            guide=('Each object has its own paint decision. An accepted change uses the proposed color. '
                   'A rejected change leaves the original color.\n')
            facts=[f'The original color of the {obj} was {v[i*2]}.\n' for i,obj in enumerate(n)]
            facts+=[f'The proposed color of the {obj} is {v[i*2+1]}.\n' for i,obj in enumerate(n)]
            layout=[0,2,1,3] if grouped else [0,1,2,3]
            hist=''.join(facts[j^(reverse*2)] for j in layout)
            words=['rejected','accepted']
            tail=''.join(f'Change for the {n[j]}: {words[(a,b)[j]]}.\n' for j in (order,1-order))
            ask=f'What is the final color of the {n[q]}? Give only the color.'
            yield dict(story=s,grouped=grouped,reverse=reverse,order=order,a=a,b=b,q=q,
                       obj=n[q],second=n[1-q],own=(a,b)[q],old=v[2*q],new=v[2*q+1],
                       other_old=v[2-2*q],other_new=v[3-2*q]),guide+hist+tail+ask

def evaluate(tag):
    m=Decoder(tag,48)
    rows,p=zip(*inputs())
    seq=m.encode(p)
    ids=[m.token(v) for v in COLORS]
    for i in range(0,len(seq),8):
        for j in range(8):
            for k in (2,4):
                t,u=seq[i+j],seq[i+(j^k)]
                assert len(t)==len(u) and sum(x!=y for x,y in zip(t,u))==1
    for i in range(0,len(rows),m.bs):
        z=m.batch(seq[i:i+m.bs],ids,greedy=True)
        for j,r in enumerate(rows[i:i+m.bs]):
            ix=[COLORS.index(r[x]) for x in ['old','new','other_old','other_new']]
            logits=z['end'][j,ix]
            r.update(choice=int(logits.argmax()),margin=float(logits[1]-logits[0]),
                     free_id=int(z['greedy'][j]),free=int(z['greedy'][j]==ids[ix[r['own']]]))
    write(tag+'_reversal.csv',rows)

def analyze(tag):
    rows=read(tag+'_reversal.csv')
    assert len(rows)==3072
    assert all(all(str(v)==r[k] for k,v in item.items()) for r,(item,_) in zip(rows,inputs()))
    def read_arr(k):
        return np.array([float(r[k]) for r in rows]).reshape(48,2,2,2,2,2,2)
    # Reindex such that A is always held fixed, B is changed and q=1 refers to B.
    # First half = original roles. Second half exchanges a,b and the final question.
    def roles(k):
        v=read_arr(k)
        return np.concatenate([v,v.swapaxes(-2,-3)[...,::-1]],axis=3)
    c,m,g,f,u=map(roles,['choice','margin','free_id','free','own'])
    assert (u[...,0,1]==0).all() and (u[...,1,1]==1).all()
    assert (u[...,0,0]==u[...,1,0]).all()
    ok=c==u
    both=ok[...,0,1]&ok[...,1,1]
    local=(c[...,0,0]!=c[...,1,0])&(c[...,0,0]<2)&(c[...,1,0]<2)
    joint=both&local
    hit=ok[...,0,0]&~ok[...,1,0]
    rescue=~ok[...,0,0]&ok[...,1,0]
    assert ((hit&joint)|(rescue&joint)==joint).all()
    out=[]
    rng=np.random.default_rng(31571)
    draws=rng.integers(0,48,(5000,48))
    delta=m[...,1,0]-m[...,0,0]
    own=m[...,1,1]-m[...,0,1]
    metrics=dict(self_delta=own,other_delta=delta,both=both,local=local,joint=joint,
                 harm=hit&joint,rescue=rescue&joint,copy=c[...,0]>=2,acc=ok[...,0],
                 free_acc=f[...,0],free_both=(f[...,0,1]*f[...,1,1]),
                 free_joint=(f[...,0,1]*f[...,1,1])*(g[...,0,0]!=g[...,1,0]))
    def record(scope,k,x,y=None):
        a=x.reshape(48,-1).mean(1)
        h=a[draws].mean(1)
        point=a.mean()
        if y is not None:
            b=y.reshape(48,-1).mean(1)
            count=b[draws].mean(1)
            h=h[count>0]/count[count>0]
            point=point/b.mean() if b.mean()>0 else np.nan
        lo,hi=np.quantile(h,[.025,.975]) if h.size else (np.nan,np.nan)
        out.append(dict(tag=tag,scope=scope,metric=k,mean=point,lo=lo,hi=hi,
                        total=int(x.size if y is None else y.sum()),events=int(x.sum()) if x.dtype==bool else ''))
    for key,grp,rev in [('all',None,None),('old_first',None,0),('new_first',None,1)]+[
            (f'group{g}_reverse{r}',g,r) for g,r in product(range(2),repeat=2)]:
        def cut(x):
            return x[:,slice(None) if grp is None else slice(grp,grp+1),
                       slice(None) if rev is None else slice(rev,rev+1)]
        for name,x in metrics.items():record(key,name,cut(x))
        record(key,'conditional',cut(joint),cut(both))
    for name,x in metrics.items():
        record('new_minus_old',name,x[:,:,1].astype(float)-x[:,:,0].astype(float))
    write(tag+'_reversal_stats.csv',out)
    print(tag,[(r['scope'],r['metric'],round(r['mean'],4)) for r in out
               if r['scope'] in ('all','old_first','new_first') and r['metric'] in
               ('self_delta','other_delta','acc','joint','both','conditional')],flush=True)

if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='--stats':continue
        if '--stats' not in sys.argv:evaluate(tag)
        analyze(tag)
