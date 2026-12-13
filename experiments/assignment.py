"""Role matching in the network. Allocation functions see only log attention.

The recipient head is the same intervention site as before. For earlier
matching heads the assignment computed on one layer is applied farther on.
The alternative of intervening *at* the earlier head recomputes its suffix.
See notes/assignment_plan.md and notes/locator_plan.md.
"""
import argparse,itertools,random,time,json
from functools import lru_cache
from collections import Counter
import numpy as np
import torch
from scope_run import Decoder,encode,format_input
from scope_data import OUT,save,data,PALETTE
from head_test import load_spec
from head_replay import FrozenPrefix
from load_test import scenarios,prompt
from routing import VERDICT

N=48
ALIAS=[('bicycle','bike'),('sofa','couch'),('airplane','plane'),('automobile','car'),
       ('refrigerator','fridge'),('television','TV'),('photograph','photo'),
       ('motorcycle','motorbike'),('ship','vessel'),('telephone','phone'),
       ('stroller','baby carriage'),('elevator','lift')]

def aliases(replace):
    rng=random.Random(926871)
    orders=list(itertools.permutations(range(3)))*8
    rng.shuffle(orders)
    layouts=list(itertools.product(range(2),repeat=2))*12
    rng.shuffle(layouts)
    ids=[]
    # Each group of four stories uses every noun exactly once.
    for i in range(12):
        block=list(ALIAS);rng.shuffle(block)
        ids.extend([block[k:k+3] for k in range(0,12,3)])
    for s,pairs in enumerate(ids):
        names=[p[0] for p in pairs]
        cols=rng.sample(PALETTE,6)
        order=orders[s]
        for bits in itertools.product(range(2),repeat=3):
            for q in range(3):
                text=prompt(names,cols,order,layouts[s],bits,q)
                if replace:
                    for noun,alt in pairs:text=text.replace(f'Change for the {noun}:',f'Change for the {alt}:')
                labels=[PALETTE.index(x) for x in cols]
                r=dict(story=s,k=3,frame=''.join(map(str,layouts[s])),order=''.join(map(str,order)),
                       status=''.join(map(str,bits)),q=q,rank=order.index(q),own=bits[q],
                       n_agree=bits.count(bits[q])-1,old=labels[2*q],new=labels[2*q+1],
                       present=''.join(map(str,sorted(labels))),domain='multi')
                yield r,text,'The final color is',PALETTE

@lru_cache(maxsize=4)
def perms(n):
    return np.eye(n)[np.array(list(itertools.permutations(range(n))))]

def hard(x):
    w=(x>=x.max(-1,keepdims=True)-1.e-10).astype(float)
    return w/w.sum(-1,keepdims=True)
def assignment(x,reverse=False):
    p=perms(x.shape[-1])
    u=np.einsum('bij,pij->bp',x,p)
    w=hard(-u if reverse else u)
    return np.einsum('bp,pij->bij',w,p)
def sinkhorn(x):
    # Large/small log odds: stay strictly positive while normalizing.
    z=np.exp(x-x.max(2,keepdims=True))
    for i in range(512):
        z/=z.sum(1,keepdims=True)
        z/=z.sum(2,keepdims=True)
        if i%8==0 and np.abs(z.sum(1)-1).max()<1.e-8:break
    assert np.isfinite(z).all()
    return z
def plans(x,early,triple):
    assert x.shape==early.shape==triple.shape and x.shape[-1]==x.shape[-2]
    n=x.shape[-1];p=assignment(x)
    centered=hard(x-x.mean(1,keepdims=True))
    if n==2:np.testing.assert_allclose(p,centered)
    return dict(raw=hard(x),center=centered,perm=p,inverse=assignment(x,True),soft=sinkhorn(x),
                uniform=np.full_like(x,1./n),loc=assignment(early),loc_raw=hard(early),
                loc_three=assignment(triple))
def validate():
    a,b=list(aliases(False)),list(aliases(True))
    assert len(a)==len(b)==N*24
    for (r,p,s,v),(t,u,y,w) in zip(a,b):
        assert (r,s,v)==(t,y,w)
        assert [i for i,(l,k) in enumerate(zip(p.splitlines(),u.splitlines())) if l!=k]==[7,8,9]
    for pool in (a,b):
        assert set(Counter(r['order'] for r,*_ in pool).values())=={N*4}
        assert len({text for _,text,*_ in pool})==len(pool)
    rng=np.random.default_rng(10821)
    for k in (2,3,4):
        x=rng.normal(size=(100,k,k))
        x[0]=0
        a,b=rng.permutation(k),rng.permutation(k)
        test=x[:,a][:,:,b]
        p,q=plans(x,x,x),plans(test,test,test)
        for key,z in p.items():
            np.testing.assert_allclose(z[:,a][:,:,b],q[key],atol=1.e-7)
            np.testing.assert_allclose(z.sum(2),1.)
            np.testing.assert_allclose(z[0],1./k)
        shifted=x+rng.normal(size=(100,k,1))+rng.normal(size=(100,1,k))
        np.testing.assert_allclose(assignment(shifted),p['perm'])
        np.testing.assert_allclose(sinkhorn(shifted),p['soft'],atol=5.e-7)
        np.testing.assert_allclose(p['perm'].sum(1),1.)
    print('Order, offset, ties and aliases validated.',flush=True)

def positions(m,x,k):
    # Read only the status spans. No entity vocabulary, role or decision labels.
    out=[]
    for _,p,s,v in x:
        text=format_input(m,p,s)
        lines=p.splitlines(keepends=True)
        at=text.index(p)+sum(len(t) for t in lines[:-k-1])
        end=at+sum(len(t) for t in lines[-k-1:-1])
        offsets=m.t(text,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
        row=[]
        for hit in VERDICT.finditer(text,at,end):
            (i,)=[j for j,(a,f) in enumerate(offsets) if hit.start()<f and hit.end()>a]
            row.append(i)
        assert len(row)==k
        out.append(row)
    return torch.tensor(out,device=m.device)

def address_logit(b,pos,j):
    q,k,v=b.qkv(j,b.inputs[j])
    # Same positions and prefix, so row constants cancel. This is the
    # post-RoPE pair score before softmax, up to the official scaling.
    prefix=b.cache[j][0]
    sub=prefix[b.pos[:,None],:,pos].transpose(1,2)
    dots=(q[:,0,:,None].float()*sub.repeat_interleave(b.r,1).float()).sum(-1)
    return dots*b.layers[j].self_attn.scaling

@torch.inference_mode()
def discover(m,j,h):
    dev=list(data(split='dev'));scores=[]
    for i in range(0,len(dev),m.bs):
        x=dev[i:i+m.bs]
        b=FrozenPrefix(m,x);b.original()
        pos=positions(m,x,2)
        y=torch.stack([address_logit(b,pos,k) for k in range(j)],1)
        left=torch.tensor([r['order']==r['q'] for r,*_ in x],device=b.dev)
        signed=(y[...,0]-y[...,1])*(2.*left.float()-1)[:,None,None]
        scores.append((signed[::2]+signed[1::2]).cpu().numpy())
        del b
    scores=np.concatenate(scores).astype(float)
    assert scores.shape==(96,j,m.m.config.num_attention_heads)
    quality=-np.logaddexp(0.,-scores).mean(0)
    entries=[dict(layer=z,head=a,score=quality[z,a],hit=(scores[:,z,a]>0).mean(),gap=scores[:,z,a].mean())
             for z,a in np.ndindex(quality.shape)]
    entries.sort(key=lambda r:-r['score'])
    best=[[r['layer'],r['head']] for r in entries[:3]]
    save(OUT/f'{m.tag}_locator_scores.csv',entries)
    spec=dict(tag=m.tag,split='dev',recipient=[j,h],locator=best)
    (OUT/f'{m.tag}_locator.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print('Selected',spec,flush=True)
    return best

def receiver(b,pos,j,h):
    _,a=b.attend(j,*b.qkv(j,b.inputs[j]),weights=True)
    masses=a[:,0,h].gather(1,pos)
    direct=address_logit(b,pos,j)[:,h]
    # Compute ratios in log space to avoid underflow in very small heads.
    delta=direct-direct[:,:1];good=masses.min(1).values>1.e-30
    lp=masses[good].log()
    torch.testing.assert_close(lp-lp[:,:1],delta[good],atol=.0002,rtol=.0002)
    v=b.cache[j][1][b.pos[:,None],h//b.r,pos].float()
    return masses,v,direct

def replace(b,j,h,mass,v,shares,n):
    # Shares sum to 1 for every question. Non-verdict positions are unchanged.
    mm=mass[:n]
    values=v[:n]
    z=b.clean[j][:,None].expand(-1,len(shares),-1,-1).clone()
    changes=torch.tensor(np.stack(shares,1),device=b.dev,dtype=torch.float32)
    torch.testing.assert_close(changes.sum(-1),torch.ones_like(changes[:,:,0]))
    shifted=mm.sum(1)[:,None,None]*changes-mm[:,None,:]
    torch.testing.assert_close(shifted.sum(-1),torch.zeros_like(shifted[:,:,0]),atol=1.e-6,rtol=1.e-6)
    z[:n,:,h]=z[:n,:,h].float()+shifted@values
    return b.later(j,b.inputs[j].expand(-1,len(shares),-1),z)[:n]

def calculate(m,x,source,k,site,locator):
    n=len(x)
    # FrozenPrefix expects a multiple of eight. Padding rows never enter
    # a query group, evaluation, calibration, or an intervention.
    assert n%k==0
    for i in range(0,n,k):
        texts=[t.rsplit('\n',1)[0] for _,t,_,_ in x[i:i+k]]
        assert len(set(texts))==1 and len({a[1] for a in x[i:i+k]})==k
    padded=x+[x[-1]]*((-n)%8)
    b=FrozenPrefix(m,padded);b.original()
    pos=positions(m,padded,k)
    j,h=site;u,a=locator[0]
    mass,vals,score=receiver(b,pos,j,h)
    ma,vs,earlier=receiver(b,pos,u,a)
    triple=torch.stack([earlier]+[address_logit(b,pos,v)[:,w] for v,w in locator[1:]]).mean(0)
    def arrays(values):
        return values[:n].cpu().numpy().astype(float).reshape(-1,k,k)
    d,e,g=map(arrays,(score,earlier,triple))
    methods={name:y.reshape(-1,k) for name,y in plans(d,e,g).items()}
    # Only the role-informed reference receives the answer-to-slot map.
    methods['route']=np.eye(k)[[r['rank'] for r,*_ in x]]
    methods['base']=arrays(mass).reshape(-1,k)
    methods['base']/=methods['base'].sum(-1,keepdims=True)
    methods['loc_here']=methods['loc']
    roles=[q for q in methods if q not in ('base','loc_here')]
    later=replace(b,j,h,mass,vals,[methods[l] for l in roles],n)
    at_first=replace(b,u,a,ma,vs,[methods['loc_here']],n)
    scores=torch.cat([b.base[:n,None],later,at_first],dim=1)
    labels=['base',*roles,'loc_here']
    assert torch.isfinite(scores).all()
    y=scores.cpu().numpy()
    err=abs(scores[:,0]-b.hf[:n])
    check=dict(source=source,k=k,n=n,mean_error=err.mean().item(),max_error=err.max().item(),
               n_diff=int((scores[:,0].argmax(-1)!=b.hf[:n].argmax(-1)).sum()),
               sink_error=float(abs(methods['soft'].reshape(-1,k,k).sum(1)-1).max()))
    cols=['last','early','three']
    aux=[d.reshape(-1,k),e.reshape(-1,k),g.reshape(-1,k)]
    shares=mass[:n].sum(-1).cpu().numpy();eshare=ma[:n].sum(-1).cpu().numpy()
    rows=[];trace=[]
    for i,(r,*_) in enumerate(x):
        meta=dict(source=source,**{c:r[c] for c in ('k','story','status','q','rank','own','old','new')})
        trace.append(dict(**meta,mass=shares[i],early_mass=eshare[i],
                          **{f'{key}{c}':arr[i,c] if c<k else '' for key,arr in zip(cols,aux) for c in range(4)}))
        for l,name in enumerate(labels):
            z=y[i,l]
            rows.append(dict(**meta,mode=name,credit=methods[name][i,r['rank']],choice=int(z.argmax()),
                             **{f'z{c}':z[c] for c in range(8)}))
    return rows,trace,check

@torch.inference_mode()
def run(tag,bs):
    assert bs%8==0
    m=Decoder(tag,bs)
    site=load_spec(tag)['other_top1'][0]
    loc=discover(m,*site)
    pool=[];trace=[];checks=[]
    for source,k,x in [('load',k,list(scenarios(k))) for k in (2,3,4)]+[
                      ('lexical',3,list(aliases(False))),('alias',3,list(aliases(True)))]:
        width=bs//k*k
        for i in range(0,len(x),width):
            a,b,c=calculate(m,x[i:i+width],source,k,site,loc)
            pool+=a;trace+=b;checks.append(c)
        print(tag,source,k,len(pool),round(time.time()-m.start,1),flush=True)
    assert len(trace)==N*(8+24+64+2*24) and len(pool)==len(trace)*12
    save(OUT/f'{tag}_assignment_trace.csv',trace)
    save(OUT/f'{tag}_assignment_checks.csv',checks)
    save(OUT/f'{tag}_assignment.csv',pool)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=['g2','q15','q3','k21','s17'])
    p.add_argument('--bs',type=int,default=16)
    a=p.parse_args()
    validate()
    if a.tag:run(a.tag,a.bs)
