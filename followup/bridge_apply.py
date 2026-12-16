"""Local single-site attention rearrangements on intact four-object inputs."""
import torch

import bridge_data as d
import cross_apply as ca
import cross_text as ct
import native as n
import panel as p


def observe(m,pair,query,keys,group,hooks):
    layer,head=pair
    cfg=m.m.config
    att=m.layers[layer].self_attn
    h,k,dim=cfg.num_attention_heads,cfg.num_key_value_heads,att.head_dim
    kv=head//(h//k)
    select=slice(head*dim,(head+1)*dim)
    book={}
    def angle(_,args,kw):
        co,si=kw["position_embeddings"]
        book["co"],book["si"]=co,si
    def read_q(_,args,out):
        index=query if query>=0 else out.shape[1]+query
        part=out[:,index].reshape(len(out),h,dim)[:,head]
        book["q"]=n.rotate(part,book["co"][:,index],book["si"][:,index]).float()
    def read_k(_,args,out):
        part=out.view(len(out),-1,k,dim)[:,:,kv]
        book["k"]=n.rotate(part,book["co"],book["si"]).float()
    def read_v(_,args,out):
        book["v"]=out.view(len(out),-1,k,dim)[:,:,kv].float()
    def done(_,args):
        assert not group
        end=query+1 if query>=0 else book["v"].shape[1]
        assert max(keys)<end
        score=(book["k"][:,:end]*book["q"][:,None]).sum(-1)*att.scaling
        probs=score.softmax(1)
        exact=(probs[:,:,None]*book["v"][:,:end]).sum(1)
        orig=args[0][:,query,select].clone()
        error=((exact-orig.float()).abs()/(1+exact.abs())).amax(1)
        group.update(layer=layer,select=select,query=query,qk=score[:,keys],
                w=probs[:,keys],v=book["v"][:,keys],orig=orig,err=error)
        book.clear()
    hooks.extend([att.register_forward_pre_hook(angle,with_kwargs=True),
                  att.q_proj.register_forward_hook(read_q),att.k_proj.register_forward_hook(read_k),
                  att.v_proj.register_forward_hook(read_v),att.o_proj.register_forward_pre_hook(done)])


def forward(m,batch):
    _,tid,mask,_,w,scale=batch
    out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    return out.last_hidden_state[:,-1].float()@w.T/scale


@torch.inference_mode()
def base(m,records,sites):
    batch=n.tokens(m,records)
    seq,tid,mask,last,w,scale=batch
    assert len(seq)==16 and mask.all() and (last==tid.shape[1]-1).all()
    assert (len(records),w.shape[0])==(16,8)
    slots,query,size=ca.positions(m,records)
    assert size==tid.shape[1] and max(slots)<query
    assert (tid[:,query:query+1]==tid[0,query]).all()
    names=tid[:,[j-2 for j in slots]]
    matched=names==tid[:,query:query+1]
    assert (matched.sum(1)==1).all() and (matched==matched[0]).all()
    own=matched.int().argmax(1)
    assert all(int(own[0])==ct.literal_site(record) for record in records)
    blocks={name:{} for name in sites}
    hooks=[]
    try:
        for name,pair in sites.items():
            at,keys=(query,[v-1 for v in slots]) if name.startswith("N") else (-1,slots)
            observe(m,pair,at,keys,blocks[name],hooks)
        scores=forward(m,batch)
    finally:
        for hook in hooks:
            hook.remove()
    assert all(set(z)=={"layer","select","query","qk","w","v","orig","err"} for z in blocks.values())
    return dict(states=blocks,logits=scores,positions=slots,query=query,labels=tid[:,slots],
                full=size,batch=batch,own=own)


def targets(base,center):
    blocks=base["states"]
    ind=base["own"]
    first=blocks["R"]["qk"].argmax(1)
    picked=blocks["N"]["qk"].argmax(1)
    labels=base["labels"]
    def earliest(j):
        return (labels==labels.gather(1,j[:,None])).int().argmax(1)
    one=lambda j:torch.nn.functional.one_hot(j,4).float()
    own=one(ind)
    other=one((ind+1)%4)
    flat=torch.full_like(own,.25)
    dist={}
    for head in d.HEADS[:4]:
        dist.update({head+"_flat":flat,head+"_own":own,head+"_next":other})
    for h,mean in center.items():
        dist[h+"_center"]=(blocks[h]["qk"]-mean).softmax(1)
    dist.update(R_route=one(picked),F=one(earliest(first)),NF=one(earliest(picked)),NC=one(picked))
    assert set(dist)==set(d.EDIT)
    return dist


@torch.inference_mode()
def edit(m,batch,site,dist):
    weights,values,orig=site["w"],site["v"],site["orig"]
    shifted=dist*weights.sum(1,keepdim=True)
    diff=shifted-weights
    delta=(diff[:,:,None]*values).sum(1)
    update=(orig.float()+delta).to(orig.dtype)
    seen=[]
    def act(_,args):
        assert not seen
        query,span=site["query"],site["select"]
        tensor=args[0].clone()
        seen.append((tensor[:,query,span].float()-orig.float()).abs().amax(1))
        tensor[:,query,span]=update
        return tensor,*args[1:]
    att=m.layers[site["layer"]].self_attn
    hook=att.o_proj.register_forward_pre_hook(act)
    try:
        ans=forward(m,batch)
    finally:
        hook.remove()
    assert len(seen)==1
    # moved mass, requested L2, actual L2, error in mass, drift at hook input
    audit=torch.stack((diff.abs().sum(1)*.5,delta.norm(dim=1),
             (update.float()-orig.float()).norm(dim=1),diff.sum(1).abs(),seen[0]),1)
    return ans,audit


def token_match(m,full,pre):
    rows=d.c.reduced(full)
    short=[]
    for j in (0,16):
        short.extend(n.tokens(m,rows[j:j+16])[0])
    return d.c.record_hash([p.fingerprint(z) for item in pre for z in item["batch"][0]],
                           [p.fingerprint(z) for z in short])


@torch.inference_mode()
def block(m,full,sites):
    pre=[base(m,records,sites) for records in full]
    centers={h:torch.stack([item["states"][h]["qk"] for item in pre]).mean(0) for h in ("R","R0")}
    assert all(torch.equal(x["labels"],pre[0]["labels"]) for x in pre)
    assert {int(x["own"][0]) for x in pre}==set(range(4))
    assert all(len({v[k] for v in pre})==1 for k in ("query","full"))
    logits={k:[] for k in d.MODES}
    movement={k:[] for k in d.EDIT}
    directions={k:[] for k in d.EDIT}
    features={k:[] for k in d.HEADS}
    for item in pre:
        logits["B"].append(item["logits"])
        for key,site in item["states"].items():
            features[key].append(torch.cat((site["qk"],site["w"],site["err"][:,None],
                         site["orig"].float().norm(dim=1,keepdim=True)),1))
        for key,dist in targets(item,centers).items():
            z,audit=edit(m,item["batch"],item["states"][d.EDIT[key]],dist)
            logits[key].append(z)
            movement[key].append(audit)
            directions[key].append(dist)
    values=torch.cat(list(map(torch.cat,movement.values())))
    assert values[:,3].max()<1.e-6 and values[:,4].max()==0
    assert torch.cat(list(map(torch.cat,features.values())))[:,8].max()<.012
    def save(mapping,ncols):
        buf=torch.stack([torch.cat(a) for a in mapping.values()]).tolist()
        return {k:d.c.matrix(v,ncols,64) for k,v in zip(mapping,buf,strict=True)}
    return dict(logits=save(logits,8),movement=save(movement,5),features=save(features,10),
                directions=save(directions,4),signature=token_match(m,full,pre),
                full=pre[0]["full"],slots=pre[0]["positions"],query=pre[0]["query"])
