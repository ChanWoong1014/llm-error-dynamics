"""Read or modify only the last-query allocation between the two fact tokens."""
from collections import defaultdict
import math
import torch
import native as n
import panel as p
import signal_data as sd
import fact_data as d
import mapprobe_data as mp


def setup(m,records):
    """Detect the two fact tokens literally. Do not assign answer semantics."""
    batch=n.tokens(m,records)
    seq,tid,mask,last,w,scale=batch
    assert len(seq)==16 and mask.all() and (last==last[0]).all()
    indexes=[]
    values=[]
    vocab={word:m.t.encode(" "+word,add_special_tokens=False) for word in records[0][3]}
    assert len(vocab)==8 and all(len(x)==1 for x in vocab.values())
    for row,(_,prompt,_,palette) in zip(seq,records,strict=True):
        lines=prompt.splitlines()
        words=[s[:-1].rsplit(" ",1)[1] for s in lines[2:4]]
        assert len(set(words))==2 and set(words)<=set(palette)
        ids=[vocab[word][0] for word in words]
        assert all(row.count(v)==1 for v in ids)
        indexes.append(tuple(row.index(v) for v in ids))
        values.append([palette.index(word) for word in words])
    assert len(set(indexes))==1 and indexes[0][0]<indexes[0][1]
    return batch,indexes[0],d.condition(records),values


def projections(a,m,qi,key,val,positions,view=None):
    """Reproduce the full causal softmax at the unpadded last position."""
    heads=m.m.config.num_attention_heads
    kvheads=m.m.config.num_key_value_heads
    if view is None:
        view=torch.arange(heads,device=qi.device)
    kh=view//(heads//kvheads)
    # query already rotated [batch, wanted heads, d], key/value [batch, KV, position, d]
    k=key.index_select(1,kh).float()
    scores=(k*qi.float().unsqueeze(2)).sum(-1)*a.scaling
    alpha=scores.softmax(-1)
    i,j=positions
    first,second=alpha[:,:,i],alpha[:,:,j]
    g=scores[:,:,i]-scores[:,:,j]
    v1=val[:,:,i].index_select(1,kh).float()
    v2=val[:,:,j].index_select(1,kh).float()
    return first,second,g,v1-v2


@torch.inference_mode()
def screen(m,records):
    batch,positions,condition,values=setup(m,records)
    seq,tid,mask,last,w,scale=batch
    net=m.m.model
    heads=m.m.config.num_attention_heads
    hooks=[]
    observations=[]
    final=[]
    def readq(_,args,out):
        observations.append(out[:,-1].clone())
    def readnorm(_,args):
        final.append(args[0][:,-1].clone())
    try:
        for layer in m.layers:
            hooks.append(layer.self_attn.q_proj.register_forward_hook(readq))
        hooks.append(net.norm.register_forward_pre_hook(readnorm))
        output=net(input_ids=tid,attention_mask=mask,use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(final)==1 and len(observations)==len(m.layers)
    z=output.last_hidden_state[:,-1].float()@w.T/scale
    inv=torch.rsqrt(final[0].float().square().mean(-1,keepdim=True)+net.norm.variance_epsilon)
    ori=condition[0]
    # Which two slots are original/proposed enters only this development projection.
    before,after=torch.tensor(values,device=m.device).T[[ori,1-ori]]
    read=(w[after]-w[before])*net.norm.weight.float()*inv/scale
    co,si=net.rotary_emb(final[0][:,None],last[:,None])
    data=defaultdict(list)
    checks=[]
    for j,(q,layer) in enumerate(zip(observations,m.layers,strict=True)):
        att=layer.self_attn
        k,v=output.past_key_values[j][:2]
        query=n.rotate(q.view(16,heads,att.head_dim),co,si)
        i1,i2,g,delta=projections(att,m,query,k,v,positions)
        # Exact pre-o_proj displacement removed by uniform allocation over i,j.
        erase=.5*(i1-i2)[:,:,None]*delta
        linear=(read@att.o_proj.weight.float()).reshape_as(erase)
        projected=(erase*linear).sum(-1)*getattr(layer,"residual_multiplier",1.)
        allvals=dict(gap=g,projected=projected,mass=i1+i2)
        for name,vec in allvals.items():
            data[name].append(vec.T)
        checks.append(((i1+i2)*torch.sigmoid(g)-i1).abs().max())
    out={k:torch.stack(v).contiguous().cpu().numpy().astype("<f4",copy=False) for k,v in data.items()}
    peak=torch.stack(checks).max().item()
    assert peak<2.e-6 and torch.isfinite(z).all()
    pack={k:mp.pack(a.tobytes()) for k,a in out.items()}
    d.unpack(pack,len(m.layers),heads)
    return dict(features=pack,condition=condition,positions=positions,
                sha=p.fingerprint([p.fingerprint(x) for x in seq]),base=z.tolist(),peak=peak)


def update(scores,mode,offset):
    if mode in ("A","D","A_control","D_control"):
        return torch.zeros_like(scores)
    if mode in ("subtract","add","control"):
        return scores+(offset if mode=="add" else -offset)
    assert mode in ("center","joint") and scores.shape[0]==16
    z=scores.reshape(4,4,-1)
    if mode=="center":
        return (z-z.mean(1,keepdim=True)).reshape_as(scores)
    sign=z.new_tensor(sd.signs()).view(4,4,1)
    return (sign*(z*sign).mean(1,keepdim=True)).reshape_as(scores)

def edit_site(m,index,ids,mode,positions,offset,hooks,checks):
    att=m.layers[index].self_attn
    h=m.m.config.num_attention_heads
    kv=m.m.config.num_key_value_heads
    d0=att.head_dim
    assert len(set(ids))==len(ids)
    view=torch.tensor(ids,device=m.device)
    means=torch.tensor(offset,dtype=torch.float32,device=m.device)
    book={}
    def angles(_,args,kwargs):
        book["angles"]=kwargs["position_embeddings"]
    def readq(_,args,out):
        co,si=book["angles"]
        q=out[:,-1].reshape(len(out),h,d0).index_select(1,view)
        book["q"]=n.rotate(q,co[:,-1:],si[:,-1:])
    def readk(_,args,out):
        co,si=book["angles"]
        k=out.view(len(out),-1,kv,d0)
        book["k"]=n.rotate(k,co[:,:,None],si[:,:,None]).transpose(1,2)
    def readv(_,args,out):
        book["v"]=out.view(len(out),-1,kv,d0).transpose(1,2)
    def replace(_,args):
        f,s,g,v=projections(att,m,book["q"],book["k"],book["v"],positions,view)
        new=update(g,mode,means)
        weight=(f+s)*torch.sigmoid(new)
        removed=f-weight
        displacement=removed[:,:,None]*v
        before=args[0][:,-1].reshape(len(f),h,d0)
        change=before.index_select(1,view).float()-displacement
        # Check against the full unmodified output using a separate full reduction.
        kh=view//(h//kv)
        weights=(book["k"].index_select(1,kh).float()*book["q"].float()[:,:,None]).sum(-1)*att.scaling
        weights=weights.softmax(-1)
        original=(weights[:,:,:,None]*book["v"].index_select(1,kh).float()).sum(2)
        reconstruction=((original-before.index_select(1,view).float()).abs()/(1+original.abs())).max()
        checks.append(torch.stack([reconstruction,removed.abs().mean(),displacement.abs().mean(),
                         (f+s).mean(),(weight-(f+s)).clamp_min(0).max()]))
        final=before.clone().index_copy_(1,view,change.to(before.dtype))
        value=args[0].clone()
        value[:,-1]=final.reshape(len(f),-1)
        book.clear()
        return value,*args[1:]
    hooks.extend([att.register_forward_pre_hook(angles,with_kwargs=True),
        att.q_proj.register_forward_hook(readq),att.k_proj.register_forward_hook(readk),
        att.v_proj.register_forward_hook(readv),att.o_proj.register_forward_pre_hook(replace)])


@torch.inference_mode()
def apply(m,batch,positions,condition,method,spec):
    seq,tid,mask,last,w,scale=batch
    assert method in d.MODES and mask.all() and (last==last[0]).all()
    by_layer=defaultdict(list)
    for j,h in d.frozen_sites(spec,method):
        by_layer[j].append(h)
    checks=[]
    hooks=[]
    try:
        for j,ids in by_layer.items():
            offset=[spec["mu"][f"{condition[0]}{condition[1]}"][f"{j}.{h}"] for h in ids]
            edit_site(m,j,ids,method,positions,offset,hooks,checks)
        out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    logits=out.last_hidden_state[:,-1].float()@w.T/scale
    assert torch.isfinite(logits).all() and len(checks)==len(by_layer)
    if checks:
        summary=torch.stack(checks)
        assert torch.isfinite(summary).all() and summary[:,0].max()<.012 and summary[:,4].max()<1.e-6
        meta=[summary[:,0].max().item(),*summary[:,1:].mean(0).tolist()]
    else:
        meta=[0.]*5
    return dict(z=logits.tolist(),check=meta)


@torch.inference_mode()
def block(m,records,spec):
    batch,positions,condition,_=setup(m,records)
    rows={name:apply(m,batch,positions,condition,name,spec) for name in d.MODES}
    return dict(condition=condition,positions=positions,rows=rows,
                sha=p.fingerprint([p.fingerprint(x) for x in batch[0]]))
