"""Held-out test of a single direction in value space: transfer, erasure and repair.

The angle is defined in the pre-output-projection coordinates of one query
head. This is a property of the chosen model parameterization, not a basis-
invariant statement. Nothing outside the indicated last-token site is edited.
"""
import argparse,json,time
import numpy as np
import torch
from engine import Decoder
from head_test import load_spec
from head_replay import FrozenPrefix
from scope_data import OUT,data,save,read
from scope_run import response
from scope_stats import analyze
from routing import attach,weighted_parts,intervention
from paired import ci

def index(b,h):
    return torch.zeros(1,device=b.dev,dtype=torch.long),torch.tensor([h],device=b.dev)
def project(z,u):
    return (z@u)[...,None]*u
def orthogonal(z):
    x,y=z.chunk(2,-1)
    return torch.cat((-y,x),-1)

def direct(b,j,h,relation):
    assert b.aligned[relation]
    mat=b.cache[j][1][b.pos,h//b.r,b.changed[relation]].float()
    return mat[b.rel[relation]]-mat

def learn(batches,j,h):
    x=[];z=[]
    for b in batches:
        b.original()
        # Both query choices are included. One paired row for each sign.
        x.append(direct(b,j,h,'other')*b.sign('other')[:,None])
        z.append(b.clean[j][:,h].float())
    delta=torch.cat(x,0)
    mu=delta.mean(0)
    scale=mu.norm()
    assert scale>1e-6 and torch.isfinite(mu).all()
    axis=mu/scale
    center=(torch.cat(z)@axis).mean()
    cosine=torch.nn.functional.cosine_similarity(delta,axis[None])
    return axis,center,dict(dev_cos=float(cosine.mean()),norm_mean_diff=float(scale),
                            dev_samples=len(delta),dev_mean_norm=float(delta.norm(dim=-1).mean()))

def cached(m,x):
    for i in range(0,len(x),m.bs):
        yield attach(FrozenPrefix(m,x[i:i+m.bs]))

def combine(b,j,h,u,center,checks,analyze_path=False):
    b.original()
    n=b.n
    hids=index(b,h)
    z0=b.clean[j][:,h].float()
    _,w=b.attend(j,*b.qkv(j,b.inputs[j]),weights=True)
    parts=weighted_parts(b,j,w,*hids)
    parts={k:(p[:,0],c[:,0]) for k,(p,c) in parts.items()}
    d=intervention('route',z0,parts)-z0
    p=project(d,u)
    q=orthogonal(p)
    # Keep the intervention sites unchanged across all conditions.
    torch.testing.assert_close(p.norm(dim=-1),q.norm(dim=-1),rtol=1e-5,atol=1e-5)
    torch.testing.assert_close((q*p).sum(-1),torch.zeros(n,device=b.dev),rtol=1e-5,atol=1e-5)
    torch.testing.assert_close(project(d-p,u),torch.zeros_like(p),rtol=1e-4,atol=1e-5)
    variants=dict(base=z0,one_route=z0+d,parallel=z0+p,residual=z0+(d-p),minus=z0-p,
                  equal_ortho=z0+q,center_z=z0+center*u-project(z0,u))
    behavioral=list(variants)
    info=dict(weight_self=parts['own'][0][:,0],weight_other=parts['other'][0][:,0],
              raw_length=d.norm(dim=-1),parallel_length=p.norm(dim=-1),axis_coordinate=z0@u)
    if analyze_path:
        for role in ('other','own'):
            v=direct(b,j,h,role)
            cosine=torch.nn.functional.cosine_similarity(v*b.sign(role)[:,None],u[None])
            info[role+'_cosine']=cosine
            for kind,x in [('head',z0[b.rel[role]]-z0),('direct',parts[role][0]*v)]:
                label=role+'_'+kind
                px=project(x,u)
                info[label+'_length']=x.norm(dim=-1)
                info[label+'_projected']=px.norm(dim=-1)
                variants[label]=z0+x
                variants[label+'_p']=z0+px
                variants[label+'_r']=z0+(x-px)
    width=len(variants)
    z=b.clean[j][:,None].expand(-1,width,-1,-1).clone()
    z[:,:,h]=torch.stack(list(variants.values()),1).to(z.dtype)
    y=b.later(j,b.inputs[j].expand(-1,width,-1),z)
    assert torch.isfinite(y).all()
    gap=y[...,1]-y[...,0]
    choices=y.argmax(dim=-1)
    err=abs(gap[:,0]-b.hf[:,1]+b.hf[:,0])
    r=b.items[0][0]
    checks.append(dict(domain=r['domain'],lang=r['lang'],split=r['split'],n=n,
                       n_diff=int((choices[:,0]!=b.hf.argmax(-1)).sum()),max_error=float(err.max()),
                       mean_error=float(err.mean())))
    detail=[]
    if analyze_path:
        for role in ('own','other'):
            idx=b.rel[role]
            info[role+'_flips']=(choices[idx,0]!=choices[:,0]).long()
            info[role+'_local']=((choices[idx,0]!=choices[:,0])&(choices[idx,0]<2)&(choices[:,0]<2)).long()
            info[role+'_total']=(gap[idx,0]-gap[:,0])*b.sign(role)
            for k,name in enumerate(variants):
                if not name.startswith(role+'_'):continue
                info[name+'_effect']=(gap[:,k]-gap[:,0])*b.sign(role)
                info[name+'_match']=((choices[:,k]==choices[idx,0])&(choices[:,k]!=choices[:,0])).long()
                info[name+'_choice']=choices[:,k]
        info['base_choice']=choices[:,0];info['margin']=gap[:,0]
        numeric={k:x.cpu().numpy() for k,x in info.items()}
        for i,(r,*_) in enumerate(b.items):
            detail.append(dict(story=r['story'],frame=r['frame'],order=r['order'],a=r['a'],b=r['b'],
                               q=r['q'],own=r['own'],**{k:x[i] for k,x in numeric.items()}))
    scores=y[:,:len(behavioral)].cpu().numpy()
    rows=[]
    for k,name in enumerate(behavioral):
        rows.extend(response(b.m.tag,item,name,val) for item,val in zip(b.items,scores[:,k]))
    return rows,detail

def summarize(tag):
    detail=read(OUT/f'{tag}_polarity_path.csv')
    assert len(detail)==96*8
    out=[]
    for k in list(detail[0])[7:]:
        if k.endswith('choice'):continue
        xs=np.array([float(x[k]) for x in detail])
        out.append(dict(metric=k,**ci(xs,96)))
    save(OUT/f'{tag}_polarity_effects.csv',out)

def tasks(core=False):
    yield list(data(split='signal'))
    if core:return
    from transfer import samples,EXTRA
    from semantic import policy
    for d,l in EXTRA:yield samples(d,l)
    for code in [False,True]:
        for keep in [False,True]:yield list(policy(keep,code))

@torch.inference_mode()
def run(tag,bs,core=False):
    assert bs%8==0
    m=Decoder(tag,bs)
    j,h=load_spec(tag)['other_top1'][0]
    u,center,meta=learn(cached(m,list(data(split='dev'))),j,h)
    print(tag,j,h,meta,flush=True)
    meta.update(tag=tag,layer=j,head=h,train='dev',u=u.cpu().tolist(),center=float(center))
    (OUT/f'{tag}_axis.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    checks=[];out=[]
    for x in tasks(core):
        details=[]
        path=x[0][0]['split']=='signal'
        for b in cached(m,x):
            rows,detail=combine(b,j,h,u,center,checks,path)
            out+=rows;details+=detail
            del b
        if path:
            save(OUT/f'{tag}_polarity_path.csv',details)
            summarize(tag)
        print(tag,x[0][0]['domain'],x[0][0]['split'],len(out),round(time.time()-m.start,1),flush=True)
    name=OUT/f'{tag}_polarity.csv'
    save(name,out);save(OUT/f'{tag}_polarity_checks.csv',checks)
    analyze(name)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='g2')
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--core',action='store_true')
    a=p.parse_args()
    run(a.tag,a.bs,a.core)
