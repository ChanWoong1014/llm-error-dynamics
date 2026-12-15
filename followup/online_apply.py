"""Run the correction on independent literal prompts using four F forwards."""
import json
import torch

import native as n
import panel as p
import single_pass as sp
from online_text import variants,decision


def sites(tag):
    path=p.ROOT/"results"/"stage2"/(tag+"_locator.json")
    spec=json.loads(path.read_bytes())
    assert spec["split"]=="dev" and tag==spec["tag"]
    loc,recipient=spec["locator"],spec["recipient"]
    assert [loc[0],recipient]==p.HEADS[tag]
    return loc,recipient


@torch.inference_mode()
def one_forward(m,records,words,heads):
    seq,tid,mask,last,w,scale=n.tokens(m,records)
    assert (last==tid.shape[1]-1).all() and mask.all()
    slots=n.locate(m,records,words)
    ids=tid.gather(1,slots)
    yes,no=(m.t.encode(" "+a,add_special_tokens=False) for a in words)
    assert len(yes)==len(no)==1 and yes!=no
    assert ((ids==yes[0])|(ids==no[0])).all()
    batch=seq,dict(input_ids=tid,attention_mask=mask),slots,ids==yes[0],w,scale
    hook,scores=sp.fixed(m,batch,"F",sites=heads)
    assert not hook.handles and not hook.saved
    assert torch.equal(hook.j,hook.early[:,0].argmax(1))
    expected=(ids==ids.gather(1,hook.j[:,None])).int().argmax(1)
    assert torch.equal(hook.to,expected) and hook.use.all()
    assert torch.equal(hook.source,torch.arange(len(seq),device=tid.device))
    return [dict(sha=p.fingerprint(tokens),anchor=int(anchor),first=int(first),logits=z)
            for tokens,anchor,first,z in zip(seq,hook.j.tolist(),expected.tolist(),scores.tolist(),strict=True)]


@torch.inference_mode()
def apply(m,records,words,heads):
    """Each records[i] is the only source of text for its own correction."""
    att=[m.layers[j].self_attn for j in (heads[0][0][0],heads[1][0])]
    def count():
        return sum(len(q._forward_hooks)+len(q._forward_pre_hooks)
                   for a in att for q in (a,a.o_proj,a.q_proj,a.k_proj,a.v_proj))
    initial=count()
    base=one_forward(m,records,words,heads)
    edits=[variants(record,words,obj["anchor"]) for record,obj in zip(records,base,strict=True)]
    columns=[one_forward(m,list(group),words,heads) for group in zip(*edits,strict=True)]
    assert count()==initial
    result=[]
    for original,views in zip(base,zip(*columns,strict=True),strict=True):
        choice=decision(original["logits"],[v["logits"] for v in views])
        result.append(dict(original=original,variants=list(views),**choice))
    return result
