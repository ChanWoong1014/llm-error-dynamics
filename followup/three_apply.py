"""One frozen name-to-colon locator, now with three verdicts and nine answers."""
import torch
import panel as p
import native as n
import three_text as w
import three_data as d


def landmark(t,first):
    text=[t.decode([x]) for x in first]
    rows=[j+5 for j,v in enumerate(text) if v=="Change" and text[j+1:j+3]==[" for"," the"]]
    assert len(rows)==3 and all(text[j-1]==":" and text[j+1].startswith(".") for j in rows)
    noun,=[j-1 for j,v in enumerate(text) if j>rows[-1] and v=="?"]
    return rows,noun


@torch.inference_mode()
def infer(m,records,reader=None):
    seq,ids,mask,last,weights,scale=n.tokens(m,records)
    assert mask.all() and (last==last[0]).all() and len(records)==9 and len(weights)==9
    net=m.m.model
    hooks=[]
    keep=[]
    meta=dict(length=len(seq[0]))
    cfg=m.m.config
    if reader is not None:
        index,h=reader
        rows,position=landmark(m.t,seq[0])
        meta.update(labels=rows,query=position)
        key_ids=[j-1 for j in rows]
        assert all(all(v[k]==seq[0][k] for k in key_ids) for v in seq)
        att=m.layers[index].self_attn
        def get_q(_,args,y):
            keep.append(y[:,position].reshape(len(seq),cfg.num_attention_heads,-1)[:,h].clone())
        hooks.append(att.q_proj.register_forward_hook(get_q))
    try:
        full=net(input_ids=ids,attention_mask=mask,use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    z=full.last_hidden_state[:,-1].float()@weights.T/scale
    assert torch.isfinite(z).all()
    loc=None
    if reader is not None:
        assert len(keep)==1
        kh=h//(cfg.num_attention_heads//cfg.num_key_value_heads)
        k=full.past_key_values[index][0][:,kh,key_ids].float()
        co,si=net.rotary_emb(full.last_hidden_state[:,:1],ids.new_tensor([[position]]))
        q=n.rotate(keep[0][:,None],co,si).float()
        dot=(q*k).sum(-1)*att.scaling
        assert dot.shape==(9,3) and torch.isfinite(dot).all()
        loc=dot.tolist()
    return z.tolist(),loc,list(map(p.fingerprint,seq)),meta


def direct(m,records,reader):
    # No lookup table or labels of related questions are passed.
    base,dots,ids,info=infer(m,records,reader)
    slots=list(map(w.best,dots))
    examples=[w.grid(x,a) for x,a in zip(records,slots,strict=True)]
    outputs=[infer(m,list(rows)) for rows in zip(*examples,strict=True)]
    out=[]
    for i,j in enumerate(slots):
        votes=[z[0][i] for z in outputs]
        sig=[z[2][i] for z in outputs]
        scores=w.scores(votes)
        out.append(dict(sha=ids[i],B=base[i],sites=dots[i],position=j,short=sig,logits=votes,
                        I=scores["I"],answer=w.best(scores["I"])))
    return out


def block(m,full,reader,check):
    big=[]
    dots=[]
    small=[]
    hashes=[]
    expected=None
    for j in range(0,81,9):
        z,u,ids,info=infer(m,full[j:j+9],reader)
        if expected is None:
            expected=info
        assert info==expected
        big.extend(z)
        dots.extend(u)
        hashes.extend(ids)
    shorts=d.short(full)
    for j in range(0,27,9):
        z,_,ids,info=infer(m,shorts[j:j+9])
        assert expected.setdefault("short",info["length"])==info["length"]
        small.extend(z)
        hashes.extend(ids)
    result=dict(B=d.cross.matrix(big,9,81),U=d.cross.matrix(small,9,27),
               N=d.cross.matrix(dots,3,81),sha=p.fingerprint(hashes),meta=expected)
    if check:
        result["direct"]=direct(m,[full[27*q+x] for q,x in d.MIXED],reader)
    return result
