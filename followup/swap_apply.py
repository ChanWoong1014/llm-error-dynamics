"""Attention intervention on paired short prompts. Only two current value weights move."""
from collections import defaultdict
import torch
import native as n
import cue_run as readout
import fact_apply as fa
import swap_data as d


def register(m,idx,columns,targets,positions,hooks,records):
    """Overwrite conditional odds at one layer and keep its current pair mass."""
    a=m.layers[idx].self_attn
    nh=m.m.config.num_attention_heads
    nk=m.m.config.num_key_value_heads
    width=a.head_dim
    chosen=torch.tensor(columns,device=m.device)
    mapping=chosen//(nh//nk)
    memory={}
    def before(_,args,kwargs):
        memory["angles"]=kwargs["position_embeddings"]
    def query(_,args,out):
        co,si=memory["angles"]
        q=out[:,-1].reshape(len(out),nh,width).index_select(1,chosen)
        memory["q"]=n.rotate(q,co[:,-1:],si[:,-1:])
    def key(_,args,out):
        co,si=memory["angles"]
        k=out.view(len(out),-1,nk,width)
        memory["k"]=n.rotate(k,co[:,:,None],si[:,:,None]).transpose(1,2)
    def value(_,args,out):
        memory["v"]=out.view(len(out),-1,nk,width).transpose(1,2)
    def apply(_,args):
        qi,k,v=[memory[k] for k in ("q","k","v")]
        f,s,g,dv=fa.projections(a,m,qi,k,v,positions,chosen)
        first=(f+s)*targets.sigmoid()
        moved=first-f
        delta=moved[:,:,None]*dv
        x=args[0]
        heads=x[:,-1].reshape(len(x),nh,width)
        old=heads.index_select(1,chosen).float()
        changed=old+delta
        # Independently evaluate two complete attention reductions. No donor value appears.
        dot=(k.index_select(1,mapping).float()*qi.float()[:,:,None]).sum(-1)*a.scaling
        prob=dot.softmax(-1)
        vals=v.index_select(1,mapping).float()
        original=(prob[:,:,:,None]*vals).sum(2)
        r,t=positions
        replacement=prob.clone()
        replacement[:,:,r]=first
        replacement[:,:,t]=f+s-first
        direct=(replacement[:,:,:,None]*vals).sum(2)
        def err(v,w):
            return ((v-w).abs()/(1+w.abs())).amax()
        # Total mass, movement, displacement and odds change are saved as head sums.
        records.append(torch.stack([err(old,original),err(direct-original,delta),
            (replacement.sum(2)-1).abs().amax(),(f+s).mean(0).sum(),
            moved.abs().mean(0).sum(),delta.norm(dim=2).mean(0).sum(),
            (targets-g).abs().mean(0).sum()]))
        z=heads.clone().index_copy_(1,chosen,changed.to(heads.dtype))
        y=x.clone()
        y[:,-1]=z.flatten(1)
        memory.clear()
        return y,*args[1:]
    hooks.extend((a.register_forward_pre_hook(before,with_kwargs=True),
        a.q_proj.register_forward_hook(query),a.k_proj.register_forward_hook(key),
        a.v_proj.register_forward_hook(value),a.o_proj.register_forward_pre_hook(apply)))


@torch.inference_mode()
def transfer(m,batch,positions,sites,goals):
    seq,ids,mask,last,w,scale=batch
    assert mask.all() and (last==last[0]).all()
    assert len(goals)==len(sites)==len(set(sites))>0
    groups=defaultdict(list)
    for j,h in sites:
        assert len(goals[j,h])==len(seq)==16
        groups[j].append(h)
    records=[]
    hooks=[]
    try:
        for idx,cols in groups.items():
            g=torch.tensor([goals[idx,h] for h in cols],device=m.device,dtype=torch.float32).T
            register(m,idx,cols,g,positions,hooks,records)
        out=m.m.model(input_ids=ids,attention_mask=mask,use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    z=out.last_hidden_state[:,-1].float()@w.T/scale
    assert len(records)==len(groups) and torch.isfinite(z).all()
    measurements=torch.stack(records)
    checks=measurements[:,:3].amax(0).tolist()
    sizes=(measurements[:,3:].sum(0)/len(sites)).tolist()
    assert torch.isfinite(measurements).all()
    assert checks[0]<.012 and checks[1]<2.e-5 and checks[2]<2.e-6,checks
    return dict(log=d.u.c.matrix(z.tolist(),8,16),check=checks,change=sizes)


def features(readings,sites,orientation):
    # cue_run logs proposed minus original. Restore literal first minus second.
    z=d.u.c.unpack(readings["log"],8+3*len(sites),16)
    return {site:[row[8+3*i]*orientation for row in z] for i,site in enumerate(sites)}


@torch.inference_mode()
def block(m,inputs,groups,control):
    sites=sorted(set().union(*groups.values()))
    assert len(sites)==sum(map(len,groups.values()))
    basic=[readout.item(m,obs,sites) for obs in inputs]
    setup=[fa.setup(m,obs) for obs in inputs]
    assert len({condition for batch,positions,condition,words in setup})==1
    orientation=2*setup[0][2][0]-1
    observed=[features(obs,sites,orientation) for obs in basic]
    def output(i,j,group):
        batch,positions,_,_=setup[i]
        assert list(positions)==basic[i]["meta"]["positions"]
        choose=groups[group]
        target={site:observed[j][site] for site in choose}
        return transfer(m,batch,positions,choose,target)
    edits={k:{g:[output(i,j,g),output(j,i,g)] for g in groups} for k,(i,j) in d.design().items()}
    tests={g:[output(i,i,g) for i in range(len(inputs))] for g in groups} if control else {}
    return dict(basic=basic,pairs=edits,identity=tests)
