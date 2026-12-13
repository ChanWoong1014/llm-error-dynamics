"""Separate status-dependent Q from K in the query/owner common log odds.

The first four functions make the study population. Only functions simple()
and apply() plus a fixed calibration are needed for the one-input correction.
No answer or status bit is read in simple(). All four-word crossings and
counterfactual questions are solely for diagnostics. See notes/preference_plan.md.
"""
import argparse,itertools,random,time
from collections import Counter,defaultdict
from itertools import product
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import torch
from address import WORDS
from binding import inputs as binding,positions
from early_path import held_out
from edge import fresh_inputs
from rules import stories
from wording import render,avoid,frames
from scope_data import PALETTE,fingerprint,OUT,save
from scope_run import Decoder,response,encode
from head_replay import FrozenPrefix,rotate
from head_test import load_spec
from scope_stats import analyze

N=160
SEED=803917
TESTS={'pref':160,'lexical':64,'phrasing':64}
# Row i has decision-owner order o, statuses a,b indexed by object and question q.
INDEX=list(product(range(2),repeat=4))
# Permute 16 rows into question, owner order, left word, right word.
PERM=[INDEX.index((o,*((r,l) if o else (l,r)),q)) for q,o,l,r in INDEX]
INV=[PERM.index(j) for j in range(16)]

def layouts():
    seen=avoid()
    for _,names,c,_ in frames():
        seen.update(fingerprint(pair,c) for pair in names)
    for stream in (held_out(),binding(),fresh_inputs(),stories()):
        seen.update(fingerprint([r['obj'],r['second']],v) for r,_,_,v in stream)
    rng=random.Random(SEED)
    opts=list(product([0,1],repeat=3))
    for i in range(N):
        if i%8==0:rng.shuffle(opts)
        while True:
            obj=rng.sample(WORDS,2)
            c=rng.sample(PALETTE,4)
            f=fingerprint(obj,c)
            if f not in seen:break
        seen.add(f)
        yield i,obj,c,opts[i%8]

def inputs(data,kind):
    for i,objects,c,(group,rev,selected) in data[:TESTS[kind]]:
        x=[]
        for order in [0,1]:
            for r,prompt,s,v in render((i,[objects,objects],c,(group,rev,order)),62 if kind=='phrasing' else 0):
                if kind=='lexical':prompt=prompt.replace('accepted','approved').replace('rejected','denied')
                x.append((dict(r,split=kind,score=int(order==selected)),prompt,s,v))
        yield x

def check_population(data):
    assert len(data)==N
    allseen=set()
    for sp,n in TESTS.items():
        counts=Counter()
        for x in inputs(data,sp):
            assert len(x)==16
            assert [(r['order'],r['a'],r['b'],r['q']) for r,*_ in x]==INDEX
            for r,p,s,v in x:
                assert (p,s) not in allseen and len(set(v))==4
                allseen.add((p,s))
                if r['score']:counts[r['order'],r['frame']]+=1
        assert set(counts.values())=={n} and len(counts)==8
    assert len(allseen)==sum(TESTS.values())*16

def get_tensors(m,x,j,h):
    b=FrozenPrefix(m,x)
    assert len(x)==16 and all(b.aligned.values())
    b.original()
    seq=encode(m,x)[0]
    slots=positions(m,x,seq)
    assert torch.equal(slots,slots[:1].expand_as(slots))
    tok=torch.tensor(seq,device=b.dev).gather(1,slots)
    # Same ordered words under the owner-by-query swap.
    words=tok[PERM].reshape(4,4,2)
    assert torch.equal(words,words[:1].expand_as(words)) and len(torch.unique(words))==2
    q,k,v=b.qkv(j,b.inputs[j])
    z,a=b.attend(j,q,k,v,weights=True)
    att=b.layers[j].self_attn
    query=att.q_proj(b.layers[j].input_layernorm(b.inputs[j])).view(16,1,b.h,b.d)
    torch.testing.assert_close(rotate(query,b.cos,b.sin),q)
    qraw=query[:,0,h].float()
    a=a[:,0,h].gather(1,slots)
    assert a.min()>0 and torch.all(a.sum(-1)<=1.0001)
    kp,vp=[v[:,h//b.r] for v in b.cache[j]]
    i1,i2=slots.T
    k1,k2=kp[b.pos,i1].float(),kp[b.pos,i2].float()
    dv=vp[b.pos,i1].float()-vp[b.pos,i2].float()
    for y in [k1,k2]:
        # Neither key can depend on a future question.
        torch.testing.assert_close(y,y[b.pos^1],atol=.002,rtol=.001)
    e=k1[PERM].reshape(4,2,2,-1)
    torch.testing.assert_close(e[:,:,0],e[:,:,1],atol=.002,rtol=.001)
    scale=att.scaling
    dkey=(k1-k2)*scale
    qq=q[:,0,h].float()
    t=(qq*dkey).sum(-1)
    torch.testing.assert_close(t,a[:,0].log()-a[:,1].log(),atol=.0002,rtol=.0002)
    return SimpleNamespace(b=b,j=j,h=h,q=qq,qraw=qraw,k1=k1*scale,k2=k2*scale,dk=dkey,
                           z=z,a=a,dv=dv,t=t,tokens=tok.tolist())

@dataclass
class Fit:
    q:torch.Tensor
    by_pair:dict
    intercept:float

def train(m,j,h,n=24):
    stats=defaultdict(list)
    q=[]
    x=list(itertools.islice(binding(),n*16))
    for i in range(0,len(x),16):
        r=get_tensors(m,x[i:i+16],j,h)
        q.append(r.qraw)
        for pair,t in zip(r.tokens,r.t.tolist()):stats[tuple(pair)].append(t)
    assert len(stats)==4 and set(map(len,stats.values()))=={4*n}
    return Fit(torch.cat(q).mean(0),{k:float(np.mean(v)) for k,v in stats.items()},
               float(np.mean(list(stats.values()))))

def simple(t,dk,tokens,cos,sin,f):
    """Pointwise correction. The order of prompts cannot affect this result."""
    qref=rotate(f.q[None,None,None,:],cos.float(),sin.float())[:,0,0]
    shift=(qref*dk).sum(-1)
    look=[f.by_pair.get(tuple(toks),f.intercept) for toks in tokens]
    return dict(meanq=shift,lexicon=t.new_tensor(look),constant=t.new_full(t.shape,f.intercept))

def separate(q,k1,k2,t):
    """Exact within-x,y ANOVA in s on Q and K, then average over x,y."""
    def mat(m):return m[PERM].reshape(4,4,-1)
    def avg(a):return a.mean(1,keepdim=True)
    def common(a):return a.mean(0,keepdim=True).expand(4,4).reshape(-1)[INV]
    def dot(a,b):return common((a*b).sum(-1))
    q,l,r=map(mat,(q,k1,k2))
    d=l-r
    a,b=avg(q),avg(d)
    p=common(mat(t).squeeze(-1))
    vals={'fixed':dot(a,b).expand_as(p),'drop_q':dot(q-a,b),'drop_k':dot(a,d-b),
          'mix':dot(q-a,d-b),'k_left':dot(a,l-avg(l)),'k_right':dot(a,avg(r)-r),'all_p':p}
    torch.testing.assert_close(vals['k_left']+vals['k_right'],vals['drop_k'],atol=5.e-5,rtol=.0001)
    rec=sum(vals[k] for k in ('fixed','drop_q','drop_k','mix'))
    torch.testing.assert_close(rec,p,atol=5.e-5,rtol=.0001)
    return vals

def step(v):return (v.sign()+1.)*.5

def apply(r,shares):
    b,j,h=r.b,r.j,r.h
    a=r.a
    mass=a.sum(-1)
    first=torch.stack([a[:,0]]+[g*mass for g in shares.values()],dim=1)
    assert torch.all(first>=0.) and torch.all(first<=mass[:,None]+1.e-7)
    heads=r.z.expand(-1,len(shares)+1,-1,-1).clone()
    heads[:,:,h]=r.z[:,:,h].float()+(first-a[:,:1]).unsqueeze(-1)*r.dv[:,None,:]
    pred=b.later(j,b.inputs[j].expand(-1,len(shares)+1,-1),heads)
    assert pred.isfinite().all()
    return pred

def batch(m,x,j,h,f):
    r=get_tensors(m,x,j,h)
    t,b=r.t,r.b
    ctr=simple(t,r.dk,r.tokens,b.cos,b.sin,f)
    parts=separate(r.q,r.k1,r.k2,t)
    same=(t+t[b.pos^1])*.5
    shares={'raw_hard':step(t),'uniform':torch.full_like(t,.5)}
    for name,d in {**ctr,'paired':same}.items():
        shares[name]=(t-d).sigmoid()
        shares[name+'_hard']=step(t-d)
        shares[name+'_reverse']=(t+d).sigmoid()
    shares.update({k:(t-d).sigmoid() for k,d in parts.items()})
    shares['route']=t.new_tensor([float(v[0]['order']==v[0]['q']) for v in x])
    pred=apply(r,shares)
    modes=['base',*shares]
    trace=torch.stack([t,*(ctr.values()),*(parts.values()),same],1).cpu().numpy()
    cols=['logodds',*ctr,*parts,'paired']
    y=pred.cpu().numpy()
    rows=[];audit=[]
    for i,item in enumerate(x):
        meta=item[0]
        audit.append({**{k:meta[k] for k in ('split','story','order','a','b','q','score')},
                      'id1':r.tokens[i][0],'id2':r.tokens[i][1],**dict(zip(cols,trace[i]))})
        if meta['score']:
            for mode,z in zip(modes,y[i]):rows.append(response(m.tag,item,mode,z))
    err=abs((pred[:,0,1]-pred[:,0,0])-(b.hf[:,1]-b.hf[:,0]))
    check=dict(split=meta['split'],story=meta['story'],n=b.n,mean_error=err.mean().item(),
               max_error=err.max().item(),n_diff=int((pred[:,0].argmax(-1)!=b.hf.argmax(-1)).sum()),
               unseen_pairs=sum(tuple(p) not in f.by_pair for p in r.tokens))
    return rows,audit,check

@torch.inference_mode()
def run(tag,data):
    m=Decoder(tag,16)
    j,h=load_spec(tag)['other_top1'][0]
    f=train(m,j,h)
    calibration=[dict(id1=p[0],id2=p[1],mean=v,global_mean=f.intercept,n=96)
                 for p,v in sorted(f.by_pair.items())]
    rows=[];audit=[];checks=[]
    for sp,n in TESTS.items():
        for i,x in enumerate(inputs(data,sp)):
            a,d,c=batch(m,x,j,h,f)
            assert c['unseen_pairs']==(16 if sp=='lexical' else 0)
            rows+=a;audit+=d;checks.append(c)
            if (i+1)%32==0:print(tag,sp,i+1,'of',n,round(time.time()-m.start,1),flush=True)
    name=OUT/f'{tag}_preference.csv'
    save(name,rows)
    save(OUT/f'{tag}_preference_trace.csv',audit)
    save(OUT/f'{tag}_preference_checks.csv',checks)
    save(OUT/f'{tag}_preference_fit.csv',calibration)
    analyze(name)

@torch.inference_mode()
def validate(data):
    from mechanism_checks import tiny
    torch.set_num_threads(2)
    torch.manual_seed(20817)
    for tag in ['g2','q15']:
        m=tiny(tag)
        j,h=2,1
        f=train(m,j,h,1)
        for sp in TESTS:
            x=next(inputs(data,sp))
            raw=get_tensors(m,x,j,h)
            a=simple(raw.t,raw.dk,raw.tokens,raw.b.cos,raw.b.sin,f)
            for i in range(16):
                idx=slice(i,i+1)
                ai=simple(raw.t[idx],raw.dk[idx],raw.tokens[idx],raw.b.cos[idx],raw.b.sin[idx],f)
                for k,v in a.items():torch.testing.assert_close(v[idx],ai[k])
            rows,detail,c=batch(m,x,j,h,f)
            assert len(rows)==8*23 and len(detail)==16
            assert c['unseen_pairs']==(16 if sp=='lexical' else 0)
            z=torch.randn(16,3)
            def arrange(x):return x.reshape(16,-1)[INV]
            k1=torch.randn(4,2,1,3).expand(4,2,2,3)
            k2=torch.randn(4,4,3)
            l,r=arrange(k1),arrange(k2)
            t=(z*(l-r)).sum(-1)
            effect=separate(z,l,r,t)
            for k in ['fixed','drop_k','k_left','k_right','drop_q','mix']:
                out=effect[k][PERM].view(4,4)
                torch.testing.assert_close(out,out[:1].expand_as(out))
                # The Q-by-K interaction may have nonzero covariance across statuses.
                if k not in ('fixed','mix'):assert abs(out.mean())<1.e-5
                if k=='mix':
                    qs=z[PERM].reshape(4,4,3)
                    ks=(l-r)[PERM].reshape(4,4,3)
                    cov=((qs*ks).mean(1)-qs.mean(1)*ks.mean(1)).sum(-1).mean()
                    torch.testing.assert_close(out.mean(),cov)
            torch.testing.assert_close(effect['all_p'][PERM].view(4,4)[0],t[PERM].view(4,4).mean(0))
        print(tag,'factorial identities, held-out words, single-row equivalence and replay validated.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=['g2','q15'])
    a=p.parse_args()
    data=list(layouts())
    check_population(data)
    if a.tag:run(a.tag,data)
    else:validate(data)
