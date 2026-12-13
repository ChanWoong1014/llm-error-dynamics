"""Counterfactual binding contrast. See notes/binding_plan.md.

Two questions x two assignments, holding the decision tokens at fixed slots.
Only the prespecified order contributes to answer metrics. The other order
is for diagnostics and cannot be used by a one-input algorithm.
"""
import argparse,random,time
from itertools import product
from collections import Counter
import numpy as np
import torch
from scope_data import OUT, PALETTE, save, fingerprint
from scope_run import Decoder, response, encode
from head_replay import FrozenPrefix
from head_test import load_spec
from routing import VERDICT
from scope_stats import analyze
from wording import frames, avoid, render
from address import WORDS, donor_address

N=128
SEED=905241

def inputs():
    from early_path import held_out
    seen=avoid()
    seen.update(fingerprint([r['obj'],r['second']],c) for r,_,_,c in held_out())
    for _,sets,c,_ in frames():
        seen.update(fingerprint(n,c) for n in sets)
    rng=random.Random(SEED)
    layouts=list(product([0,1],repeat=3))
    for i in range(N):
        if i%8==0:rng.shuffle(layouts)
        group,rev,eval_order=layouts[i%8]
        while True:
            names=rng.sample(WORDS,2)
            c=rng.sample(PALETTE,4)
            fp=fingerprint(names,c)
            if fp not in seen:break
        seen.add(fp)
        for order in (0,1):
            for r,p,s,keys in render((i,[names],c,(group,rev,order)),0):
                yield (dict(r,split='binding',score=int(eval_order==order)),p,s,keys)

def validate():
    x=list(inputs())
    assert len(x)==N*16==len(set(p for r,p,s,c in x))
    by=Counter((r['frame'],r['order']) for r,p,s,c in x if r['score'])
    assert len(by)==8 and set(by.values())=={N}
    for i,(r,p,s,c) in enumerate(x):
        assert x[i^1][1].splitlines()[:-1]==p.splitlines()[:-1]
        alt=x[donor_address(i)]
        assert alt[0]['own']==(r['a'],r['b'])[1-r['q']] and alt[3]==c
        assert alt[1].splitlines()[:-3]==p.splitlines()[:-3]
        assert [VERDICT.search(k)[0] for k in p.splitlines()[-3:-1]]==[
            VERDICT.search(k)[0] for k in alt[1].splitlines()[-3:-1]]
    print(N,'histories,',len(x),'prompts; paired interventions validated.')

def head_decomp(query,dkey,scale,other,reverse):
    """Q shape (batch,d), dkey = K(first) - K(second). No name labels.

    Signs are oriented per recipient: m, u, k already include x*y, x, y.
    """
    def dot(a,b):return (a*b).sum(1)*scale
    both=reverse[other]
    assert torch.equal(both,other[reverse])
    torch.testing.assert_close(dkey[other],dkey,atol=.002,rtol=.001)
    t=dot(query,dkey)
    p=(t+t[other]+t[reverse]+t[both])*.25
    u=(t-t[other]+t[reverse]-t[both])*.25
    k=(t+t[other]-t[reverse]-t[both])*.25
    m=(t-t[other]-t[reverse]+t[both])*.25
    qx=(query-query[other]+query[reverse]-query[both])*.25
    qxy=(query-query[other]-query[reverse]+query[both])*.25
    direct=dot(qx,(dkey-dkey[reverse])*.5)
    earlier=dot(qxy,(dkey+dkey[reverse])*.5)
    torch.testing.assert_close(t,p+u+k+m,atol=3.e-5,rtol=3.e-5)
    torch.testing.assert_close(m,direct+earlier,atol=.004,rtol=.001)
    return t,p,u,k,m,direct,earlier

def pair_share(t,other):
    """Maps two raw log odds to first-slot allocations. No ownership metadata."""
    def step(z):return .5*(z.sign()+1.)
    contrast=(t-t[other])/2
    return {'hard_raw':step(t),'uniform':torch.full_like(t,.5),
            'query_soft':contrast.sigmoid(),'query_hard':step(contrast),
            'query_reverse':1.-step(contrast)}

def positions(m,x,seq):
    # Locate the two words in reading order. Do not consult owners or outcomes.
    from scope_run import format_input
    idx=[]
    for (_,p,s,_),tokens in zip(x,seq):
        text=format_input(m,p,s)
        start=text.index(p)+len(p)-sum(len(l) for l in p.splitlines(keepends=True)[-3:])
        loc=m.t(text,add_special_tokens=False,return_offsets_mapping=True)
        ids=[]
        assert loc['input_ids']==tokens
        for hit in VERDICT.finditer(text,start,text.index(p)+len(p)):
            matches=[k for k,(a,b) in enumerate(loc['offset_mapping']) if b>hit.start() and a<hit.end()]
            assert len(matches)==1
            ids+=matches
        assert len(ids)==2 and ids[0]<ids[1]
        idx.append(ids)
    return torch.tensor(idx,device=m.device)

@torch.inference_mode()
def batch(m,x,j,h):
    b=FrozenPrefix(m,x)
    b.original()
    seq,_,_=encode(m,x)
    ix=b.pos
    other=ix^1
    rev=torch.tensor([donor_address(i) for i in range(b.n)],device=b.dev)
    slots=positions(m,x,seq)
    assert torch.equal(slots,slots[other]) and torch.equal(slots,slots[rev])
    assert torch.equal(b.last,b.last[other]) and torch.equal(b.last,b.last[rev])
    # All causal context up to the two decision tokens must be the same
    # for a pair of questions, and the assigned word at each slot is fixed.
    for i,(a,c) in enumerate(slots.tolist()):
        assert seq[i][:c+1]==seq[i^1][:c+1]
        assert sum(l!=r for l,r in zip(seq[i],seq[i^1]))==1
        assert sum(l!=r for l,r in zip(seq[i],seq[donor_address(i)]))==2
        assert all(seq[i][z]==seq[donor_address(i)][z] for z in (a,c))
    q,k,values=b.qkv(j,b.inputs[j])
    z,att=b.attend(j,q,k,values,weights=True)
    kp,vp=[x[:,h//b.r] for x in b.cache[j]]
    i1,i2=slots.T
    dkey=kp[ix,i1].float()-kp[ix,i2].float()
    dval=vp[ix,i1].float()-vp[ix,i2].float()
    scale=b.layers[j].self_attn.scaling
    logit,p,u,w,match,direct,earlier=head_decomp(q[:,0,h].float(),dkey,scale,other,rev)
    a=att[:,0,h].gather(1,slots)
    mass=a.sum(1)
    assert a.min()>0
    torch.testing.assert_close(logit,a[:,0].log()-a[:,1].log(),atol=.0002,rtol=.0002)
    # The estimators below do not see the object assignment.
    shares=pair_share(logit,other)
    # Mechanism controls. Four-way decomposition requires hypothetical swaps.
    ownfirst=torch.tensor([r['order']==r['q'] for r,*_ in x],device=b.dev).float()
    shares.update(erase_m=(logit-match).sigmoid(),erase_p=(logit-p).sigmoid(),
                  erase_direct=(logit-direct).sigmoid(),erase_earlier=(logit-earlier).sigmoid(),
                  only_m=match.sigmoid(),invert_m=(logit-2*match).sigmoid(),
                  route=ownfirst,anti=1.-ownfirst)
    assert all(torch.all((g>=0)&(g<=1)) for g in shares.values())
    modes=['base',*shares]
    first=torch.stack([a[:,0]]+[mass*g for g in shares.values()],1)
    # Exact redistribution up to casting the new z back to the model dtype.
    heads=z.expand(-1,len(modes),-1,-1).clone()
    heads[:,:,h]=z[:,:,h].float()+(first-a[:,:1]).unsqueeze(-1)*dval[:,None,:]
    pred=b.later(j,b.inputs[j].expand(-1,len(modes),-1),heads)
    assert torch.isfinite(pred).all()
    err=abs((pred[:,0,1]-pred[:,0,0])-(b.hf[:,1]-b.hf[:,0]))
    check=dict(n=b.n,mean_error=err.mean().item(),max_error=err.max().item(),
               n_diff=int((pred[:,0].argmax(-1)!=b.hf.argmax(-1)).sum()),
               max_identity_error=abs(match-direct-earlier).max().item(),
               max_key_diff=abs(dkey[other]-dkey).max().item())
    # Compare two distinct questions on an identical set of four colors.
    assert all(x[i][3]==x[i^1][3][2:]+x[i^1][3][:2] for i in range(b.n))
    contrast=pred[:,0]-pred[other,0][:,[2,3,0,1]]
    y=torch.cat([pred,contrast[:,None]],1).cpu().numpy();modes.append('score_diff')
    columns=['mass1','mass2','t','p','u','k','m','direct','earlier','raw','paired']
    detail=torch.stack([a[:,0],a[:,1],logit,p,u,w,match,direct,earlier,
                        shares['hard_raw'],shares['query_hard']],1).cpu().numpy()
    rows=[];audit=[]
    for i,item in enumerate(x):
        r=item[0]
        audit.append({**{k:r[k] for k in ('story','order','a','b','q','score')},**dict(zip(columns,detail[i]))})
        if r['score']:
            for mode,zs in zip(modes,y[i]):rows.append(response(m.tag,item,mode,zs))
    return rows,audit,check

def run(t):
    m=Decoder(t,16)
    j,h=load_spec(t)['other_top1'][0]
    x=list(inputs())
    rows=[];detail=[];checks=[]
    for i in range(0,len(x),16):
        a,d,c=batch(m,x[i:i+16],j,h)
        rows+=a;detail+=d;checks.append(dict(start=i,**c))
        if i%512==0:print(t,'binding',i,round(time.time()-m.start,1),flush=True)
    assert len(detail)==N*16 and len(rows)==N*8*15
    name=OUT/f'{t}_binding.csv'
    save(name,rows);save(OUT/f'{t}_binding_trace.csv',detail);save(OUT/f'{t}_binding_checks.csv',checks)
    analyze(name)
    print(t,'binding done',len(rows),round(time.time()-m.start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=['q15','g2','s17','k21','q3'])
    a=p.parse_args()
    validate()
    if a.tag:run(a.tag)
