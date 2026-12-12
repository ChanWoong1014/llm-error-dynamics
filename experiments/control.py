"""Strict wording and layout controls; independent contexts, paired estimates."""
import random,sys
from itertools import product
import numpy as np
from cross import cases, fingerprint
from design import NOUNS,COLORS,stories,write
from engine import Decoder
from analyze import read
WORDS=['rejected','denied','accepted','approved','saved','stored']
def cases3():
    seen={fingerprint(a,b) for s in range(2) for _,a,b in stories(s)}
    seen.update(fingerprint(a,b) for _,a,b in cases('color'))
    rng=random.Random(19321)
    for i in range(48):
        while True:
            a=rng.sample(NOUNS[0]+NOUNS[1],2)
            b=rng.sample(COLORS,4)
            if fingerprint(a,b) not in seen:break
        seen.add(fingerprint(a,b))
        yield i,a,b

def dataset():
    for i,n,v in cases3():
        for grouped,q,qlast,own,ix in product(range(2),range(2),range(2),range(2),range(6)):
            intro=('Each object has its own paint decision. An accepted or approved change uses the proposed color. '
                   'A rejected or denied change leaves the original color. Record storage has no effect.\n')
            lines=[f'The original color of the {n[j]} was {v[2*j]}.\n' for j in range(2)]
            lines+=[f'The proposed color of the {n[j]} is {v[2*j+1]}.\n' for j in range(2)]
            layout=[0,2,1,3] if grouped else [0,1,2,3]
            ownline=f'Change for the {n[q]}: {WORDS[own*2]}.\n'
            key='Record' if ix>=4 else 'Change'
            diffline=f'{key} for the {n[1-q]}: {WORDS[ix]}.\n'
            prompt=intro+''.join(lines[j] for j in layout)+(diffline+ownline if qlast else ownline+diffline)
            prompt+=f'What is the final color of the {n[q]}? Give only the color.'
            yield dict(story=i,grouped=grouped,q=q,qlast=qlast,own=own,ix=ix,
                       obj=n[q],second=n[1-q],old=v[2*q],new=v[2*q+1],a=v[2-2*q],b=v[3-2*q]),prompt

def infer(tag):
    model=Decoder(tag,48)
    rows,prompts=zip(*dataset())
    seq=model.encode(prompts)
    ids=[model.token(x) for x in COLORS]
    # Every manipulation of the adjective changes exactly one input token.
    for b in range(0,len(rows),6):
        positions=[]
        for x,y in [(0,1),(2,3),(4,5),(0,2)]:
            left,right=seq[b+x],seq[b+y]
            assert len(left)==len(right)
            diff=np.flatnonzero(np.asarray(left)!=right)
            assert len(diff)==1
            positions.append(diff[0])
        assert len(set(positions))==1
    for i in range(0,len(rows),model.bs):
        batch=rows[i:i+model.bs]
        z=model.batch(seq[i:i+model.bs],ids,greedy=True)
        for j,r in enumerate(batch):
            sel=[COLORS.index(r[key]) for key in ['old','new','a','b']]
            logits=z['end'][j,sel]
            r.update(choice=int(np.argmax(logits)),margin=float(logits[1]-logits[0]),
                     free_id=int(z['greedy'][j]),free=int(z['greedy'][j]==ids[sel[r['own']]]))
    write(tag+'_control.csv',rows)

def analyze(tag):
    rows=read(tag+'_control.csv')
    assert all(all(str(v)==r[k] for k,v in expected.items()) for r,(expected,_) in zip(rows,dataset()))
    def arr(k):return np.array([float(r[k]) for r in rows]).reshape(48,2,2,2,2,6)
    out=[]
    samples=np.random.default_rng(1411).integers(0,48,(5000,48))
    for scope,pick in [('both',slice(0,2)),('interleaved',slice(0,1)),('grouped',slice(1,2))]:
        def add(key,x):
            m=x.reshape(48,-1).mean(axis=1)
            a,b=np.quantile(m[samples].mean(1),[.025,.975])
            out.append(dict(tag=tag,scope=scope,metric=key,mean=m.mean(),lo=a,hi=b))
        c=arr('choice')[:,pick]
        g=arr('free_id')[:,pick]
        m=arr('margin')[:,pick]
        own=arr('own')[:,pick]
        for key,x in [('four',c),('free',g)]:
            same=(x[...,0:4:2]!=x[...,1:4:2]).astype(float)
            ctrl=(x[...,4]!=x[...,5]).astype(float)
            polar=(x[...,0:2]!=x[...,2:4]).astype(float)
            add(key+'_syn',same)
            add(key+'_null',ctrl)
            add(key+'_diff',same.mean(-1)-ctrl)
            add(key+'_polarity',polar)
            add(key+'_polarity_minus_syn',polar-same)
            add(key+'_self',x[...,0,:4]!=x[...,1,:4])
        add('local_only',(c[...,0:4:2]!=c[...,1:4:2])&(c[...,0:4:2]<2)&(c[...,1:4:2]<2))
        add('copy',c[...,:4]>=2)
        add('sens',(m[...,2:4]-m[...,0:2]))
        add('abs_syn',abs(m[...,0:4:2]-m[...,1:4:2]))
        add('abs_null',abs(m[...,4]-m[...,5]))
        add('abs_diff',abs(m[...,0:4:2]-m[...,1:4:2]).mean(-1)-abs(m[...,4]-m[...,5]))
        add('acc',c[...,:4]==own[...,:4])
        add('free_acc',arr('free')[:,pick,...,:4])
        add('acc_both',((c[...,0,:4]==0)&(c[...,1,:4]==1)))
        if scope=='both':
            ok=(c[...,:4]==own[...,:4]).astype(float)
            add('order_gain',ok[:,1]-ok[:,0])
    write(tag+'_control_stats.csv',out)
    print(tag,[(x['metric'],round(float(x['mean']),4)) for x in out if x['scope']=='both'],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        infer(tag)
        analyze(tag)
