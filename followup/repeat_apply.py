"""R48V frozen readouts and direct input-only scoring."""
import torch

import allocation as a
import cross_apply as ca
import cross_text as t
import native as n
import panel as p
import repeat_data as d
import repeat_decode as dc


@torch.inference_mode()
def full(m,records,head):
    assert len(records)==16
    slots,query,length=ca.positions(m,records)
    scores={}
    handles=[]
    try:
        ca.observe(m,"N",head,slots,query,scores,handles)
        seq,ids,mask,last,weights,scale=n.tokens(m,records)
        assert ids.shape==(16,length) and mask.all()
        output=m.m.model(input_ids=ids,attention_mask=mask,use_cache=True)
    finally:
        for hook in handles:
            hook.remove()
    logits=output.last_hidden_state[:,-1].float()@weights.T/scale
    dots=scores["N_noun_colon"]
    assert logits.shape==(16,8) and dots.shape==(16,4)
    assert torch.isfinite(logits).all() and torch.isfinite(dots).all()
    return logits.tolist(),dots.tolist(),list(map(p.fingerprint,seq)),dict(slots=slots,query=query,full=length)


def direct(m,records,head):
    # Each state contributes four query variants in order of first mention.
    assert all(t.prompts(records[j])[0]==records[j::4] for j in range(4))
    original,scores,hashes,_=full(m,records,head)
    chosen=[a.routes(scores[s::4])[0]["perm"] for s in range(4)]
    crops=[t.quartet(item,chosen[i%4][i//4]) for i,item in enumerate(records)]
    short=[ca.ba.reduced(m,list(rows))[0] for rows in zip(*crops,strict=True)]
    result=[]
    for s,route in enumerate(chosen):
        grids=[[values[k]["logits"] for values in short] for k in range(s,16,4)]
        votes,_,_=dc.score(grids)
        result.append(dict(B=original[s::4],N=scores[s::4],sha=hashes[s::4],sites=route,
                           U=grids,votes=votes))
    return result


def block(m,records,head,probe):
    origins=[]
    loc=[]
    hashes=[]
    detail=None
    for group in records:
        z,names,signature,points=full(m,group,head)
        if detail is None:
            detail=points
        assert points==detail
        origins.extend(z)
        loc.extend(names)
        hashes.extend(signature)
    crops=[]
    short=d.short(records)
    for j in range(0,64,16):
        resp,length=ca.ba.reduced(m,short[j:j+16])
        assert detail.setdefault("short",length)==length
        crops.extend(row["logits"] for row in resp)
        hashes.extend(row["sha"] for row in resp)
    out=dict(B=d.c.matrix(origins,8,64),N=d.c.matrix(loc,4,64),U=d.c.matrix(crops,8,64),
             sha=p.fingerprint(hashes),meta=detail)
    if probe:
        out["direct"]=direct(m,[records[q][x] for q,x in d.PROBES],head)
    return out
