"""V96 row readers and direct rescoring. Only text and frozen model components."""
from itertools import product
import torch

import blend_apply as ba
import blend_data as bd
import cross_data as c
import cross_text as ct
import native as n
import panel as p

LOCATIONS=tuple(product(("noun","last"),("colon","label")))


def key(h,q,k):
    return h+"_"+q+"_"+k


def positions(m,records):
    """Locate the question noun and verdict slots from punctuation and token text."""
    _,body,suffix,_=records[0]
    full=n.format_input(m,body,suffix)
    tokens=m.t.encode(full,add_special_tokens=False)
    text=[m.t.decode([i]) for i in tokens]
    slots=[i+5 for i,t in enumerate(text) if t=="Change" and text[i+1:i+3]==[" for"," the"]]
    assert len(slots)==4 and all(text[j-1]==":" and text[j+1].startswith(".") for j in slots)
    mark,=[j for j,v in enumerate(text) if j>slots[-1] and v=="?"]
    return slots,mark-1,len(text)


def observe(m,h,site,slots,query,store,hooks):
    layer,head=site
    attention=m.layers[layer].self_attn
    d=attention.head_dim
    heads=m.m.config.num_attention_heads
    kv=m.m.config.num_key_value_heads
    kh=head//(heads//kv)
    points=[query,-1]
    columns=[i+off for i in slots for off in (-1,0)]
    book={}
    def angle(_,args,kw):
        angles=kw["position_embeddings"]
        book["q_angle"]=[a[:,points] for a in angles]
        book["k_angle"]=[a[:,columns] for a in angles]
    def collect_q(_,args,out):
        v=out.reshape(out.shape[0],out.shape[1],heads,d)[:,points,head]
        book["query"]=n.rotate(v,*book["q_angle"]).float()
    def collect_k(_,args,out):
        v=out.reshape(out.shape[0],out.shape[1],kv,d)[:,columns,kh]
        book["key"]=n.rotate(v,*book["k_angle"]).float()
    def done(_,args,out):
        q,k=book["query"],book["key"]
        z=(q[:,:,None]*k[:,None]).sum(-1)*attention.scaling
        assert z.shape==(len(q),2,8)
        score=z.view(len(q),2,4,2)
        for u,(a,b) in enumerate(LOCATIONS):
            j=key(h,a,b)
            assert j not in store
            store[j]=score[:,u//2,:,u%2]
        book.clear()
    hooks.extend([attention.register_forward_pre_hook(angle,with_kwargs=True),
                  attention.q_proj.register_forward_hook(collect_q),
                  attention.k_proj.register_forward_hook(collect_k),
                  attention.register_forward_hook(done)])


@torch.inference_mode()
def whole(m,records,sites,readers):
    words=ct.labels(records[0])
    slots,query,length=positions(m,records)
    scores={}
    hooks=[]
    try:
        for name,site in readers.items():
            observe(m,name,site,slots,query,scores,hooks)
        base,meta=ba.whole(m,records,words,sites,"B")
    finally:
        for hook in hooks:
            hook.remove()
    assert meta["positions"]==slots and meta["length"]==length
    assert len(scores)==len(readers)*4
    early=torch.tensor([row["early"] for row in base],device=m.device)
    torch.testing.assert_close(early,scores["R_last_label"],atol=2.e-5,rtol=1.e-5)
    assert (early.argmax(1)==scores["R_last_label"].argmax(1)).all()
    keys=sorted(scores)
    arrays=torch.stack([scores[k] for k in keys])
    assert torch.isfinite(arrays).all()
    modal=dict(zip(keys,arrays.tolist(),strict=True))
    modal["R_last_label"]=[r["early"] for r in base]
    boosted,extra=ba.whole(m,records,words,sites,"F")
    assert extra["length"]==length and extra["positions"]==slots
    for u,v in zip(base,boosted,strict=True):
        assert all(u[k]==v[k] for k in ("sha","anchor","early"))
    modal["B"]=[x["logits"] for x in base]
    modal["F"]=[x["logits"] for x in boosted]
    return modal,[x["sha"] for x in base],dict(full=length,query=query,slots=slots),max(
            meta["relative"],extra["relative"])


def site_set(tag):
    return dict(R=p.HEADS[tag][0],**c.SELECTED[tag])


@torch.inference_mode()
def block(m,full,sites,readers):
    matrices={}
    ids=[]
    peak=0.
    coords=None
    for records in full:
        modal,hashes,meta,error=whole(m,records,sites,readers)
        assert len(hashes)==16
        ids.extend(hashes)
        if coords is None:
            coords=meta
        assert coords==meta
        peak=max(peak,error)
        for method,v in modal.items():
            matrices.setdefault(method,[]).extend(v)
    vectors={method:c.matrix(v,8 if method in ("B","F") else 4,64) for method,v in matrices.items()}
    compact=c.reduced(full)
    short=[]
    for j in (0,16):
        rows,length=ba.reduced(m,compact[j:j+16])
        assert coords.setdefault("short",length)==length
        short.extend(rows)
    digest=c.record_hash(ids,[row["sha"] for row in short])
    vectors["U"]=c.matrix([row["logits"] for row in short],8,32)
    return dict(matrices=vectors,inputs=digest,meta=coords,peak=peak)


@torch.inference_mode()
def direct(m,records,reader):
    """First read a fixed single head, then four real short passes per input.

    Passes need no reference answer, hidden full table, other questions or F.
    """
    slots,query,length=positions(m,records)
    scores={}
    hooks=[]
    try:
        observe(m,"N",reader,slots,query,scores,hooks)
        seq,tid,mask,last,w,scale=n.tokens(m,records)
        assert tid.shape[1]==length and mask.all()
        m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    loc=scores["N_noun_colon"].tolist()
    selected=list(map(ct.best,loc))
    items=[ct.quartet(r,a) for r,a in zip(records,selected,strict=True)]
    replies=[ba.reduced(m,list(group))[0] for group in zip(*items,strict=True)]
    out=[]
    for i,rows in enumerate(zip(*replies,strict=True)):
        values=ct.difference([z["logits"] for z in rows])
        out.append(dict(sha=p.fingerprint(seq[i]),loc=loc[i],index=selected[i],
                        units=list(rows),x=values,answer=ct.best(values)))
    return out
