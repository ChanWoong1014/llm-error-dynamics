"""Separate what is written into a verdict V from what a context reads out.

Interchange V differences, not raw hidden states. Hold choices, target, roles
and logical outcomes constant across a rule change or lexical substitution.
Controlled diagnostic passes and available-at-test interventions are separate.
"""
import argparse,itertools,time,random,json
from collections import Counter
import numpy as np
import torch
from scope_run import Decoder, response, infer, encode
from scope_data import OUT, save, PALETTE, NOUNS, fingerprint, colors, isolate
from scope_stats import analyze
from routing import attach, intervention, weighted_parts
from head_test import load_spec
from head_replay import FrozenPrefix
from polarity import project, direct, index
from semantic import policy
from wording import render, frames, avoid
from edge import fresh_inputs
from binding import inputs as binding
from early_path import held_out

N=96
SEED=341267
RANDOM=24
FRAMES=[name+'_'+suffix for name in ['word','syn','code'] for suffix in ['change','keep']]

def stories():
    seen=avoid()
    for _,ns,c,_ in frames():
        seen.update(fingerprint(n,c) for n in ns)
    for stream in (fresh_inputs(),held_out(),binding()):
        seen.update(fingerprint([r['obj'],r['second']],c) for r,_,_,c in stream)
    rng=random.Random(SEED)
    layouts=list(itertools.product(range(2),repeat=3))
    for s in range(N):
        if s%8==0:rng.shuffle(layouts)
        while True:
            ns=rng.sample(sum(NOUNS,[]),2)
            c=rng.sample(PALETTE,4)
            code=fingerprint(ns,c)
            if code not in seen:break
        seen.add(code)
        yield from render((s,[ns],c,layouts[s%8]),0)

def format_cases(pool,name,focus=False):
    kind,rule=name.split('_')
    src=((r,isolate(p),s,v) for r,p,s,v in pool) if focus else pool
    for r,p,s,v in policy(rule=='keep',kind=='code','focus' if focus else 'base',source=src):
        if kind=='syn':
            p=p.replace('accepted','approved').replace('rejected','denied')
        yield dict(r,split=name),p,s,v

def terms(m,items,j,h):
    b=attach(FrozenPrefix(m,items))
    assert all(b.aligned.values())
    b.original()
    z=b.clean[j][:,h].float()
    _,att=b.attend(j,*b.qkv(j,b.inputs[j]),weights=True)
    part=weighted_parts(b,j,att,*index(b,h))
    spans={k:(a[:,0],v[:,0]) for k,(a,v) in part.items()}
    assert all((q.sum(-1)==1).all() for q in b.spans.values())
    d=intervention('route',z,spans)-z
    direction=direct(b,j,h,'other')*b.sign('other')[:,None]
    assert direction.norm(dim=1).min()>1.e-7
    return b,z,spans['other'][0],d,direction

def unit(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)
def learn(m,j,h,reference):
    pool=list(colors('dev'))
    axes={};strength=[]
    for name in FRAMES[:2]:
        xx=list(format_cases(pool,name))
        deltas=[]
        for i in range(0,len(xx),m.bs):
            b,z,a,d,v=terms(m,xx[i:i+m.bs],j,h)
            deltas.append(v)
            strength.append((v*a).norm(dim=1))
            del b
        # Opposite rules can yield nearly cancelling directions. Construct
        # the plane in FP64 before casting to the model's intervention dtype.
        axes[name]=unit(torch.cat(deltas).double().mean(0))
    pos,neg=axes.values()
    common=unit(pos+neg).float();literal=unit(pos-neg).float()
    assert abs(float(common@literal))<1.e-5 and min((pos+neg).norm(),(pos-neg).norm())>1.e-5
    axes={name:u.float() for name,u in axes.items()}
    axes.update(common=common,literal=literal,original=reference)
    noise=torch.tensor(np.random.default_rng(956312).normal(size=(RANDOM,len(pos))),device=m.device,dtype=torch.float32)
    noise=unit(noise-project(noise,common)-project(noise,literal))
    assert max((noise@common).abs().max(),(noise@literal).abs().max())<1.e-4
    return axes,noise,torch.cat(strength).mean()

def later(b,j,h,base,diffs):
    x=b.clean[j][:,None].expand(-1,len(diffs),-1,-1).clone()
    x[:,:,h]=base[:,None,:]+torch.stack(diffs,1)
    y=b.later(j,b.inputs[j].expand(-1,len(diffs),-1),x)
    assert torch.isfinite(y).all()
    return y
def run_batch(m,j,h,sets,info,start):
    axes,noise,length=info
    # Only the serialized source vectors need to outlive a source replay.
    send={}
    for f,x in sets.items():
        b,z,a,d,v=terms(m,x,j,h)
        send[f]=v
        del b
    out=[];raw=[];randoms=[];checks=[]
    for name,x in sets.items():
        b,z,a,d,vector=terms(m,x,j,h)
        torch.testing.assert_close(vector,send[name],rtol=1.e-4,atol=1.e-4)
        proj={k:project(d,axis) for k,axis in axes.items()}
        plane=proj['common']+proj['literal']
        torch.testing.assert_close(project(d-plane,axes['word_change']),torch.zeros_like(d),atol=1.e-4,rtol=1.e-4)
        mods=dict(base=torch.zeros_like(d),one_route=d,**proj,plane=plane,residual=d-plane)
        y=later(b,j,h,z,list(mods.values()))
        err=abs(y[:,0,1]-y[:,0,0]-b.hf[:,1]+b.hf[:,0])
        checks.append(dict(split=name,start=start,n=b.n,mean_error=float(err.mean()),max_error=float(err.max()),
                           n_diff=int((y[:,0].argmax(-1)!=b.hf.argmax(-1)).sum())))
        for mode,logits in zip(mods,y.cpu().numpy().transpose(1,0,2)):
            out.extend(response(m.tag,item,mode,row) for item,row in zip(x,logits))
        # Length-matched random axes, same vectors throughout the heldout set.
        signed=plane.norm(dim=1,keepdim=True)*torch.where((d@axes['word_change'])[:,None]>=0,1.,-1.)
        placebo=later(b,j,h,z,[signed*r for r in noise])
        choices=placebo.argmax(-1).cpu().numpy()
        # Read a change in V produced under every other policy. For a given
        # recipient, the oracle difference direction is the only part varied.
        sign=b.sign('other')[:,None]
        mag=a*vector.norm(dim=1,keepdim=True)
        direct_v=vector*sign*a
        changes=dict(base=torch.zeros_like(d),original=direct_v,own_head=z[b.rel['own']]-z)
        for label,src in send.items():
            changes[label]=unit(src)*mag*sign
            changes['fixed_'+label]=unit(src)*length*sign
        torch.testing.assert_close(changes[name],direct_v,atol=1.e-5,rtol=1.e-4)
        pred=later(b,j,h,z,list(changes.values()))
        diff=pred[...,1]-pred[...,0]
        effects={key:(diff[:,c]-diff[:,0])*b.sign('own' if key=='own_head' else 'other')
                 for c,key in enumerate(changes) if c}
        # Casting the normalized vectors to half precision can alter near ties.
        sims={key:(unit(src)*unit(vector)).sum(-1) for key,src in send.items()}
        extra={'cos_'+key:value for key,value in sims.items()}
        cols={**effects,**extra,'scale':mag.ravel(),'atten':a.ravel(),'v_norm':vector.norm(dim=1),
              'plane_norm':plane.norm(dim=1),'delta_norm':d.norm(dim=1)}
        data=torch.stack(list(cols.values()),1).cpu().numpy()
        for i,(r,*_) in enumerate(x):
            meta={k:r[k] for k in ('split','story','a','b','q','own')}
            raw.append(dict(**meta,**dict(zip(cols,data[i]))))
            randoms.append(dict(**meta,**{f'r{k}':c for k,c in enumerate(choices[i])}))
        del b
    return out,raw,randoms,checks

@torch.inference_mode()
def run(tag,bs):
    assert bs%8==0
    m=Decoder(tag,bs)
    j,h=load_spec(tag)['other_top1'][0]
    meta=json.loads((OUT/f'{tag}_axis.json').read_bytes())
    assert (meta['layer'],meta['head'],meta['train'])==(j,h,'dev')
    info=learn(m,j,h,torch.tensor(meta['u'],device=m.device,dtype=torch.float))
    axes,noise,strength=info
    spec=dict(tag=tag,layer=j,head=h,split='dev',length=float(strength),seed=956312,
              axes={k:v.cpu().tolist() for k,v in axes.items()},random=noise.cpu().tolist())
    (OUT/f'{tag}_rule_axis.json').write_text(json.dumps(spec,indent=1)+'\n',encoding='utf8')
    x=list(stories())
    inputs={f:list(format_cases(x,f)) for f in FRAMES}
    out=[];raw=[];placebo=[];checks=[]
    for i in range(0,len(x),bs):
        a,b,c,d=run_batch(m,j,h,{k:v[i:i+bs] for k,v in inputs.items()},info,i)
        out+=a;raw+=b;placebo+=c;checks+=d
        if i%96==0:print(tag,'rules',i,round(time.time()-m.start,1),flush=True)
    for name in FRAMES:
        out+=infer(m,list(format_cases(x,name,True)),'focus')
    name=OUT/f'{tag}_rules.csv'
    assert len(raw)==N*8*6==len(placebo) and len(out)==len(raw)*10
    save(name,out);save(OUT/f'{tag}_rule_cross.csv',raw);save(OUT/f'{tag}_rule_random.csv',placebo)
    save(OUT/f'{tag}_rules_checks.csv',checks)
    analyze(name)
    print(tag,len(out),round(time.time()-m.start,1),flush=True)

def check():
    from mechanism_checks import tiny
    torch.set_num_threads(2);torch.manual_seed(6174)
    ref=list(colors('semantic'))
    for name in ['word_change','word_keep','code_change','code_keep']:
        for focus in [False,True]:
            assert list(format_cases(ref,name,focus))==list(policy(name.endswith('keep'),name.startswith('code'),
                                                           'focus' if focus else 'base'))
    x=list(stories())
    assert len(x)==N*8==len(set(item[1] for item in x))
    assert set(Counter((r['order'],r['frame']) for r,*_ in x).values())=={N}
    for tag in ['g2','k21','q15']:
        m=tiny(tag)
        with torch.inference_mode():
            sets={f:list(format_cases(x[:8],f)) for f in FRAMES}
            for c in ['word','syn','code']:
                y,z=[encode(m,sets[c+'_'+s])[0] for s in ('keep','change')]
                assert [len(a) for a in y]==[len(a) for a in z]
            info=learn(m,2,1,unit(torch.randn(m.layers[2].self_attn.head_dim)))
            a,b,c,d=run_batch(m,2,1,sets,info,0)
            assert len(b)==len(c)==48 and len(a)==432
            assert all(abs(float(row['original'])-float(row[row['split']]))<1.e-4 for row in b)
            print(tag,'six crossed conditions verified.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=['g2','k21','q15'])
    p.add_argument('--bs',type=int,default=16)
    a=p.parse_args()
    if not a.tag:check()
    else:run(a.tag,a.bs)
