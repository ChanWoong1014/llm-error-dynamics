"""Question-only crossover. Replace a single head component in the native model.
See notes/rewrite_plan.md. Pairs share the complete prefix through both verdicts.
"""
import argparse,hashlib,json,random,time
from pathlib import Path
from itertools import product
import torch
from scope_data import OUT,save,fingerprint,PALETTE
from address import WORDS
from wording import render
from writer import layouts as earlier,exclusions
from source_path import layouts as source
from scope_run import Decoder,encode,response
from head_test import load_spec
from binding import positions
from head_replay import rotate,tensorize
from free_calibration import (generation_config,FreeCalibrator,Fit,tokenize,decode,
                              response as free_response,atomic)

SEED=618773
N=128
SITE={'g2':[20,18],'q15':[16,7]}
# Three low bits describe which quantities come from the opposite prompt.
CUBE=('base','ratio','mass','pair','rest','rest_ratio','rest_mass','head')
FIXED=(*CUBE,'uniform','meanq')
FREE=('base','uniform','meanq_hard')
CACHE=OUT.parents[1]/'runs'/'rewrite'

def layouts():
    seen=exclusions()
    for histories in (earlier(),source()):
        seen.update(fingerprint(n,c) for _,n,c,_ in histories)
    rng=random.Random(SEED)
    order=list(product([0,1],repeat=3))
    for i in range(N):
        if i%8==0:rng.shuffle(order)
        while True:
            n=rng.sample(WORDS,2)
            c=rng.sample(PALETTE,4)
            key=fingerprint(n,c)
            if key not in seen:break
        seen.add(key)
        yield i,n,c,order[i%8]

def inputs(entry):
    i,n,c,k=entry
    items=[]
    for u in (0,16):
        for r,p,s,v in render((i,[n,n],c,k),u):
            items.append((dict(r,split='new' if u else 'old'),p,s,v))
    assert len(items)==16
    for a,b in zip(items[:8],items[8:],strict=True):
        assert a[1].splitlines()[:-1]==b[1].splitlines()[:-1] and a[1]!=b[1]
        assert a[2:]==b[2:] and a[2]=='The final color is'
        assert dict(a[0],split='new')==b[0]
    return items

def prepare(m,items):
    tokens,ids,sel=encode(m,items)
    words=positions(m,items,tokens)
    ids_in,mask,last=tensorize(tokens,m.device)
    assert torch.equal(words[:8],words[8:])
    prefix=torch.arange(ids_in.size(1),device=m.device)[None,:]<=words[:8,1:]+1
    assert (ids_in[:8][prefix]==ids_in[8:][prefix]).all()
    assert (last>words[:,1]+1).all()
    return ids_in,mask,last,words,ids,sel

def factors(z,p,v):
    """Recover residual U after casting z, without amplifying tiny remainders in storage."""
    mass=p.sum(1)
    assert ((mass>0)&(mass<1)).all()
    share=p[:,0]/mass
    pair=(p[:,:,None]*v).sum(1)
    rest=(z-pair)/(1-mass[:,None])
    return mass,share,rest

def combine(z,mass,share,rest,v,other):
    """Every tensor has a matched row in the same batch. Edit only the selected head."""
    def vector(m,r,u):
        return m[:,None]*(r[:,None]*v[:,0]+(1-r[:,None])*v[:,1])+(1-m[:,None])*u
    result={}
    for code,key in enumerate(CUBE):
        m=mass[other] if code&2 else mass
        r=share[other] if code&1 else share
        u=rest[other] if code&4 else rest
        out=vector(m,r,u)
        if code in (0,7):
            exact=z if code==0 else z[other]
            torch.testing.assert_close(out,exact,rtol=2.e-5,atol=4.e-6)
            out=exact
        result[key]=out
    torch.testing.assert_close(result['ratio']-z,
            ((share[other]-share)*mass)[:,None]*(v[:,0]-v[:,1]),rtol=.0001,atol=4.e-6)
    return result

@torch.inference_mode()
def fixed_batch(m,items,site,ref):
    ids_in,mask,last,words,ids,sel=prepare(m,items)
    ix=torch.arange(len(items),device=m.device)
    other=ix^8
    j,h=site
    cfg=m.m.config
    att=m.layers[j].self_attn
    d=att.head_dim
    hv=h//(cfg.num_attention_heads//cfg.num_key_value_heads)
    w=m.m.lm_head.weight[ids].float()
    select=torch.as_tensor(sel,device=m.device)
    col=slice(h*d,(h+1)*d)
    kv=slice(hv*d,(hv+1)*d)
    checks={};trace={}
    patch={}
    def read(att,args,kw):
        x=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        co,si=kw['position_embeddings']
        if co.size(0)==1:
            co=co.expand(len(x),-1,-1)
            si=si.expand(len(x),-1,-1)
        end=(ix,last)
        slots=(ix[:,None],words)
        q=rotate(att.q_proj(x)[:,:,col][end],co[end],si[end]).float()
        k=rotate(att.k_proj(x)[:,:,kv],co,si).float()
        v=att.v_proj(x)[:,:,kv].float()
        scores=((q[:,None]*k).sum(-1)*att.scaling).masked_fill(~mask.bool(),-torch.inf)
        dist=scores.softmax(1)
        pair=dist[slots]
        assert (pair>0).all()
        values=v[slots]
        checks['key_diff']=(k[slots]-k[slots][other]).abs().flatten(1).amax(1)
        checks['value_diff']=(values-values[other]).abs().flatten(1).amax(1)
        assert not checks['key_diff'].any() and not checks['value_diff'].any()
        non=scores.clone()
        non[slots]=-torch.inf
        u=(non.softmax(1)[:,:,None]*v).sum(1)
        dk=(k[slots][:,0]-k[slots][:,1])*att.scaling
        ratio=(q*dk).sum(-1)
        torch.testing.assert_close(ratio,pair[:,0].log()-pair[:,1].log(),atol=.0003,rtol=.0002)
        qref=rotate(ref[None],co[end].float(),si[end].float())
        subtract=(qref*dk).sum(-1)
        trace.update(pair=pair,v=values,u=u,t=ratio,subtract=subtract)
    def capture(_,args):
        z=args[0][ix,last,col].float()
        mass,share,rest=factors(z,trace['pair'],trace['v'])
        trace.update(z=z,mass=mass,share=share,rest=rest)
        checks['rest_error']=(rest-trace['u']).abs().amax(1)
        checks['native_error']=checks['rest_error']*(1-mass)
        assert checks['native_error'].max()<.075
        patch.update(combine(z,mass,share,rest,trace['v'],other))
        delta=trace['v'][:,0]-trace['v'][:,1]
        for name,p in (('uniform',torch.full_like(share,.5)),('meanq',(trace['t']-trace['subtract']).sigmoid())):
            patch[name]=z+((p-share)*mass)[:,None]*delta
        assert tuple(patch)==FIXED
        assert all(torch.isfinite(val).all() for val in patch.values())

    def score():
        r=m.m.model(input_ids=ids_in,attention_mask=mask,use_cache=False)
        logits=(r.last_hidden_state[ix,last].float()@w.T)/getattr(cfg,'logits_scaling',1.)
        return logits.gather(1,select)
    handles=[att.register_forward_pre_hook(read,with_kwargs=True),
             att.o_proj.register_forward_pre_hook(capture)]
    try:preds={'base':score()}
    finally:
        for handle in handles:handle.remove()
    def insert(_,args):
        y=args[0]
        assert torch.equal(y[ix,last,col].float(),trace['z'])
        out=y.clone()
        out[ix,last,col]=patch[mode].to(y.dtype)
        return (out,*args[1:])
    for mode in FIXED[1:]:
        handle=att.o_proj.register_forward_pre_hook(insert)
        try:preds[mode]=score()
        finally:handle.remove()
    out=[]
    for mode,pred in preds.items():
        out.extend(response(m.tag,item,mode,z) for item,z in zip(items,pred.cpu().tolist(),strict=True))
    checks.update(mass=trace['mass'],share=trace['share'],log_ratio=trace['t'],
                  subtract=trace['subtract'],first=words[:,0],second=words[:,1],end=last)
    logs=[]
    for (item,*_),vec in zip(items,torch.stack(list(checks.values()),1).cpu().tolist(),strict=True):
        keys={k:item[k] for k in ('story','split','a','b','q')}
        logs.append(dict(tag=m.tag,**keys,**dict(zip(checks,vec,strict=True))))
    return dict(rows=out,trace=logs)

@torch.inference_mode()
def free_batch(m,items,site,ref,limit=12,check=False):
    cfg,eos=generation_config(m,limit)
    x,pos=tokenize(m,[p for _,p,_,_ in items])
    fit=Fit(ref,{},0.)
    rows=[];logs=[]
    for mode in FREE:
        hook=FreeCalibrator(m,site,x,pos,mode,fit if mode=='meanq_hard' else None)
        ids=decode(m,x,cfg,hook)
        if mode=='base':
            log_ratio=hook.t
            if check:assert ids==decode(m,x,cfg)
        torch.testing.assert_close(hook.t,log_ratio,rtol=0,atol=1.e-6)
        rows.extend(free_response(m,item,mode,word,eos) for item,word in zip(items,ids,strict=True))
        vec=torch.stack([hook.t,hook.mass,hook.raw,hook.subtract,hook.share],1).cpu().tolist()
        for (meta,*_),v in zip(items,vec,strict=True):
            key={k:meta[k] for k in ('story','split','a','b','q')}
            logs.append(dict(tag=m.tag,**key,mode=mode,log_ratio=v[0],mass=v[1],raw=v[2],
                             subtract=v[3],share=v[4],native_error=hook.error,checked=int(check)))
    return dict(rows=rows,trace=logs)

def reference(m,task,site):
    if task=='fixed':
        d=json.loads((OUT/f'{m.tag}_writer_fit.json').read_bytes())
        avg=d['meanq']
    else:
        d=json.loads((OUT/f'{m.tag}_free_cal_fit.json').read_bytes())
        assert d['n']==384 and d['tag']==m.tag and [d['layer'],d['head']]==site
        avg=d['average']
    ref=torch.as_tensor(avg,device=m.device,dtype=torch.float32)
    assert ref.size()==(m.layers[site[0]].self_attn.head_dim,) and torch.isfinite(ref).all()
    return ref

def run(tag,task,resume):
    site=SITE[tag]
    assert site==load_spec(tag)['other_top1'][0]
    m=Decoder(tag,16)
    avg=reference(m,task,site)
    name=f'{tag}_rewrite_{task}'
    manifest=hashlib.sha256(json.dumps([name,site,avg.tolist(),torch.__version__]).encode())
    for file in ('rewrite.py','wording.py','scope_run.py','engine.py','head_replay.py','binding.py','free_calibration.py'):
        manifest.update(Path(__file__).with_name(file).read_bytes())
    manifest.update((OUT.parent/f'{tag}_model.json').read_bytes())
    CACHE.mkdir(parents=True,exist_ok=True)
    total=dict(rows=[],trace=[])
    for i,entry in enumerate(layouts()):
        items=inputs(entry)
        key=manifest.copy()
        key.update(json.dumps(items).encode())
        sig=key.hexdigest()
        cache=CACHE/f'{name}_{i:03d}.json'
        content=None
        if resume and cache.exists():
            prev=json.loads(cache.read_bytes())
            if prev['manifest']==sig:content=prev
        if content is None:
            content=(fixed_batch(m,items,site,avg) if task=='fixed' else
                     free_batch(m,items,site,avg,check=i%8==0))
            atomic(cache,dict(manifest=sig,**content))
        for k in total:total[k]+=content[k]
        if (i+1)%16==0:print(name,i+1,'/',N,round(time.time()-m.start,1),flush=True)
    assert len(total['rows'])==N*16*len(FIXED if task=='fixed' else FREE)
    assert len(total['trace'])==N*16*(1 if task=='fixed' else 3)
    save(OUT/(name+'_trace.csv'),total['trace'])
    save(OUT/(name+'.csv'),total['rows'])

@torch.inference_mode()
def check():
    from mechanism_checks import tiny
    torch.manual_seed(SEED);torch.set_num_threads(2)
    histories=list(layouts())
    assert len(set(fingerprint(n,c) for _,n,c,_ in histories))==len(histories)==N
    for i in range(0,N,8):
        assert len({x[-1] for x in histories[i:i+8]})==8
    ey=torch.arange(16)^8
    weights=torch.randn(16,8).softmax(1)
    vectors=torch.randn(16,8,37)
    vectors[8:,:2]=vectors[:8,:2]
    z=(weights[:,:,None]*vectors).sum(1)
    m,r,u=factors(z,weights[:,:2],vectors[:,:2])
    parts=combine(z,m,r,u,vectors[:,:2],ey)
    for p in range(8):
        a=m[ey] if p&2 else m
        b=r[ey] if p&1 else r
        donor=ey if p&4 else torch.arange(16)
        prob=weights[donor,2:]
        prob=prob/prob.sum(1,keepdim=True)*(1-a[:,None])
        expected=(prob[:,:,None]*vectors[donor,2:]).sum(1)
        expected+=(a*b)[:,None]*vectors[:,0]+(a*(1-b))[:,None]*vectors[:,1]
        torch.testing.assert_close(parts[CUBE[p]],expected)
    for tag in SITE:
        model=tiny(tag);site=[2,1]
        d=model.layers[2].self_attn.head_dim
        sample=inputs(histories[0])
        avg=torch.randn(d)
        for entry in histories:prepare(model,inputs(entry))
        for typ in (torch.float32,torch.float16):
            model.m.to(dtype=typ)
            z=fixed_batch(model,sample,site,avg)
            assert len(z['rows'])==16*len(FIXED)
            assert max(row['native_error'] for row in z['trace'])<.005
        model.m.float()
        z=free_batch(model,sample,site,avg,limit=2,check=True)
        assert len(z['rows'])==16*len(FREE)
        print(tag,'question pair, unmodified generation, native cube and eight reconstruction checks passed.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',choices=list(SITE))
    parser.add_argument('--task',choices=['fixed','free'])
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.tag and args.task:run(args.tag,args.task,args.resume)
    elif args.tag or args.task or args.resume:parser.error('Use --tag and --task together for model inference.')
    else:check()
