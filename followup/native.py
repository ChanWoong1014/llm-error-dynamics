"""Native last-position interventions, single fixed head, paired keys.

The CPU analysis modules never import this module. No prefix replay. Each
model outcome comes from the full decoder with the same batch shape.
"""
import os
import sys
import re
import torch
import panel as p

os.environ.update(TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(p.ROOT/"experiments"))
from engine import Decoder
from scope_run import encode, format_input
from head_replay import rotate, tensorize

DEPENDENCIES = ["followup/panel.py", "followup/native.py", "experiments/engine.py",
                "experiments/granite_context.py", "experiments/scope_run.py",
                "experiments/head_replay.py"]


def load(tag):
    if not torch.cuda.is_available() or not __debug__:
        raise RuntimeError("Local CUDA and active assertions required")
    p.check_weights(tag)
    m = Decoder(tag,16,granite_day=14)
    assert m.device=="cuda" and m.m.dtype==torch.float16 and not m.m.training
    assert not torch.backends.cuda.matmul.allow_tf32
    return m


def provenance(tag,names):
    import transformers
    info,stamp = p.manifest(tag)
    sources = {name:p.filehash(p.ROOT/name) for name in DEPENDENCIES+names}
    return dict(tag=tag, model=info["repo"], revision=info["rev"], manifest=stamp, sites=p.sites(tag),
                chat_date=14 if tag=="g2" else None, torch=str(torch.__version__), dtype="float16",
                transformers=transformers.__version__, cuda=torch.version.cuda, card=torch.cuda.get_device_name(),
                sources=sources)


def locate(m,records,words,pattern=None):
    # Read the literal verdict spans independently from each prompt. No
    # entity identification, owner lookup, target answer or sibling inputs.
    if pattern is None:
        pattern = r"^Change for the [^\n:]+: ({}|{})\.$".format(*map(re.escape,words))
    pattern=re.compile(pattern,re.MULTILINE)
    slots=[]
    for _,prompt,suffix,_ in records:
        text=format_input(m,prompt,suffix)
        start=text.index(prompt)
        offsets=m.t(text,add_special_tokens=False,return_offsets_mapping=True)["offset_mapping"]
        row=[]
        for hit in pattern.finditer(prompt):
            left,right=hit.span(1)
            idx,=[i for i,(a,b) in enumerate(offsets) if a<start+right and b>start+left]
            row.append(idx)
        assert len(row)==4
        slots.append(row)
    return torch.tensor(slots,device=m.device)


def heads(m,sites):
    return [(m.layers[layer].self_attn,h) for layer,h in sites]


def observe(m,tid,mask,last,sites,w,scale):
    queries={}
    output={}
    def getq(layer,h):
        def hook(module,args,y):
            assert layer not in queries
            dim=m.layers[layer].self_attn.head_dim
            queries[layer]=y[torch.arange(len(y),device=y.device),last,h*dim:(h+1)*dim].clone()
        return hook
    def getz(layer,h):
        def hook(module,args):
            assert layer not in output
            dim=m.layers[layer].self_attn.head_dim
            output[layer]=args[0][torch.arange(len(args[0]),device=tid.device),last,h*dim:(h+1)*dim].clone()
        return hook
    hooks=[]
    for layer,h in sites:
        att=m.layers[layer].self_attn
        hooks.append(att.q_proj.register_forward_hook(getq(layer,h)))
        hooks.append(att.o_proj.register_forward_pre_hook(getz(layer,h)))
    try:
        full=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(queries)==len(output)==len(sites)
    idx=torch.arange(len(tid),device=m.device)
    scores=(full.last_hidden_state[idx,last].float() @ w.T)/scale
    cos,sin=m.m.model.rotary_emb(full.last_hidden_state[:,:1],last[:,None])
    cfg=m.m.config
    group=cfg.num_attention_heads//cfg.num_key_value_heads
    obs=[]
    for layer,h in sites:
        att=m.layers[layer].self_attn
        q=rotate(queries[layer],cos[:,0],sin[:,0])
        keys,values=full.past_key_values[layer]
        key,value=keys[:,h//group].float(),values[:,h//group].float()
        dots=(q.float()[:,None]*key).sum(-1)*att.scaling
        weight=dots.masked_fill(~mask.bool(),-torch.inf).softmax(1)
        check=(weight[:,:,None]*value).sum(1)
        err=(check-output[layer].float()).abs()
        # FP16 SDPA returns the actual base head. Apply only a float32 delta
        # to that slice, preserving the clean rounding error in all modes.
        rel=(err/(1+check.abs())).max()
        if float(rel)>.012:
            raise ValueError(f"Attention reconstruction error {layer} {h} {float(rel)}")
        obs.append(dict(q=q.float(), k=key, v=value, z=output[layer], a=weight, dot=dots,
                        scale=att.scaling, error=float(err.max()), relative=float(rel)))
    return scores,obs


def intervene(m,tid,mask,last,site,z,w,scale):
    layer,h=site
    att=m.layers[layer].self_attn
    d=att.head_dim
    seen=[]
    idx=torch.arange(len(tid),device=m.device)
    def hook(module,args):
        x=args[0].clone()
        assert z.dtype==x.dtype
        x[idx,last,h*d:(h+1)*d]=z
        seen.append(1)
        return x,*args[1:]
    handle=att.o_proj.register_forward_pre_hook(hook)
    try:
        out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    finally:
        handle.remove()
    assert seen==[1]
    return (out.last_hidden_state[idx,last].float() @ w.T)/scale


def tokens(m,records):
    seq,ids,select=encode(m,records)
    tid,mask,last=tensorize(seq,m.device)
    assert len(set(tuple(x) for x in select.tolist()))==1
    w=m.m.lm_head.weight[[ids[i] for i in select[0]]].float()
    scale=getattr(m.m.config,"logits_scaling",1.)
    return seq,tid,mask,last,w,scale


def projected_delta(x,slots,tid):
    # For each position find its counterfactual by *token differences alone*.
    # No ground-truth query label or mapping of names to positions is used.
    idx=torch.arange(len(tid),device=tid.device)
    delta=[]
    for j in range(slots.shape[1]):
        at=slots[:,j]
        flipped=tid.clone()
        ix=tid[idx,at]
        low,high=torch.unique(ix).unbind()
        flipped[idx,at]=torch.where(ix==low,high,low)
        hits=(flipped[:,None]==tid[None,:]).all(-1)
        assert hits.sum(1).eq(1).all()
        donor=hits.int().argmax(1)
        assert donor[donor].eq(idx).all()
        before=x["k"][idx,at]
        after=x["k"][donor,at]
        diff=((after-before)*x["q"]).sum(-1)*x["scale"]
        direct=(after*x["q"]).sum(-1)*x["scale"] - x["dot"][idx,at]
        torch.testing.assert_close(diff,direct,atol=2e-5,rtol=2e-5)
        delta.append(diff*.5)
    return torch.stack(delta,dim=1)


def alternatives(early,late,labels,delta):
    e=early.argmax(1)
    same=(labels==labels.gather(1,e[:,None]))
    first=same.int().argmax(1)
    def bit(x):
        return torch.nn.functional.one_hot(x,4).float()
    return dict(C=bit(e), U=torch.full_like(early,.25), F=bit(first),
                D=(late+delta).softmax(1), X=(late-delta).softmax(1),
                P=(late+delta.roll(1,1)).softmax(1))


@torch.inference_mode()
def block(m,records,words,control=False,keep=p.DIRECT,pattern=None):
    sites=p.HEADS[m.tag]
    seq,tid,mask,last,w,scale=tokens(m,records)
    slots=locate(m,records,words,pattern)
    assert len(seq)==16 and (last==last[0]).all() and (slots==slots[0]).all()
    assert (slots<last[:,None]).all()
    ids=tid.gather(1,slots)
    yes,no=(m.t.encode(" "+v,add_special_tokens=False) for v in words)
    assert len(yes)==len(no)==1 and yes!=no
    assert ((ids==yes[0])|(ids==no[0])).all()
    base,(a,b)=observe(m,tid,mask,last,sites,w,scale)
    idx=torch.arange(len(tid),device=m.device)
    early=a["dot"].gather(1,slots)
    late=b["dot"].gather(1,slots)
    actual=b["a"].gather(1,slots)
    donor=projected_delta(b,slots,tid)
    mass=actual.sum(1,keepdim=True)
    assert (mass>0).all()
    torch.testing.assert_close(actual/mass,late.softmax(1),atol=1e-5,rtol=1e-5)
    value=b["v"][idx[:,None],slots]
    variants=alternatives(early,late,ids,donor)
    scores={"B":base}
    if control:
        check=intervene(m,tid,mask,last,sites[-1],b["z"],w,scale)
        assert torch.equal(check,base),float((check-base).abs().max())
    residual=0.
    for name,share in variants.items():
        if name not in keep:
            continue
        shift=mass*share-actual
        residual=max(residual,float(shift.sum(1).abs().max()))
        z=(b["z"].float()+(shift[:,:,None]*value).sum(1)).to(b["z"].dtype)
        scores[name]=intervene(m,tid,mask,last,sites[-1],z,w,scale)
    assert residual<2.e-6
    assert all(bool(torch.isfinite(x).all()) for x in scores.values())
    same=ids==ids.gather(1,early.argmax(1,keepdim=True))
    first=same.int().argmax(1)
    match=first==early.argmax(1)
    if "C" in scores and "F" in scores:
        assert torch.equal(scores["C"][match],scores["F"][match])
    arrays=dict(e=early,l=late,d=donor,**scores)
    values={k:x.tolist() for k,x in arrays.items()}
    stats=dict(at=slots[0].tolist(), labels=[yes[0],no[0]], length=int(last[0])+1,
               peak=max(a["error"],b["error"]), rel=max(a["relative"],b["relative"]),
               residual=residual, identity=control, matches=int(match.sum()))
    rows=[]
    texts=(ids==yes[0]).int().tolist()
    extras=torch.stack((a["a"].gather(1,slots).sum(1),mass[:,0]),1).tolist()
    for i,encoded in enumerate(seq):
        row=dict(input_sha=p.fingerprint(encoded), bits=p.digits(texts[i]),
                 emass=extras[i][0], lmass=extras[i][1])
        for stem,col in values.items():
            row.update({stem+str(j):v for j,v in enumerate(col[i])})
        rows.append(row)
    return rows,stats
