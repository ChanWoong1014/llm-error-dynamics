"""The two J passes use only literal inputs, their selected rows and local weights."""
import torch

import native as n
import panel as p
import blend_data as bd
import single_pass as sp


def rank(values):
    return max(range(len(values)),key=values.__getitem__)


@torch.inference_mode()
def whole(m,records,words,heads,mode):
    """Estimate the row and use it at the receiving head in this single forward."""
    assert mode in ("B","C","F")
    seq,tid,mask,last,w,scale=n.tokens(m,records)
    assert mask.all() and (last==last[0]).all()
    slots=n.locate(m,records,words)
    assert (slots[0].diff()>0).all() and (slots==slots[0]).all() and (slots<last[:,None]).all()
    yes,no=(m.t.encode(" "+a,add_special_tokens=False) for a in words)
    ids=tid.gather(1,slots)
    assert len(yes)==len(no)==1 and yes!=no and ((ids==yes[0])|(ids==no[0])).all()
    batch=seq,dict(input_ids=tid,attention_mask=mask),slots,ids==yes[0],w,scale
    hook,scores=sp.fixed(m,batch,mode,sites=heads)
    assert not hook.handles and not hook.saved
    assert torch.equal(hook.j,hook.early[:,0].argmax(1))
    assert torch.equal(hook.source,torch.arange(len(seq),device=tid.device))
    if mode=="F":
        same=ids==ids.gather(1,hook.j[:,None])
        assert torch.equal(hook.to,same.int().argmax(1)) and hook.use.all()
    elif mode=="C":
        assert torch.equal(hook.to,hook.j) and hook.use.all()
    else:
        assert not hook.use.any()
    rows=[]
    data=zip(seq,hook.j.tolist(),hook.to.tolist(),hook.early[:,0].tolist(),scores.tolist(),strict=True)
    for tokens,j,dest,early,z in data:
        assert j==rank(early)
        rows.append(dict(sha=p.fingerprint(tokens),anchor=j,dest=dest,early=early,logits=z))
    return rows,dict(positions=slots[0].tolist(),length=len(seq[0]),relative=hook.error)


@torch.inference_mode()
def reduced(m,records):
    """No intervention on a compacted prompt."""
    seq,tid,mask,last,w,scale=n.tokens(m,records)
    assert mask.all() and (last==last[0]).all()
    out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    z=(out.last_hidden_state[:,-1].float()@w.T)/scale
    assert torch.isfinite(z).all()
    return [dict(sha=p.fingerprint(x),logits=v) for x,v in zip(seq,z.tolist(),strict=True)],len(seq[0])


def respond(m,records,words,heads):
    # No history, target object, reference answer or access to stored logits.
    original,meta=whole(m,records,words,heads,"F")
    edits=[bd.compact(rec,a["anchor"]) for rec,a in zip(records,original,strict=True)]
    short,length=reduced(m,edits)
    out=[]
    for a,b in zip(original,short,strict=True):
        scores=[(x+y)*.5 for x,y in zip(a["logits"],b["logits"],strict=True)]
        out.append(dict(original=a,compact=b,winner=rank(scores),scores=scores))
    return out,dict(**meta,unit_length=length)
