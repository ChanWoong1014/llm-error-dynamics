"""Native SGD probes. Raw utterances and arbitrary generations stay out of exports."""
import argparse
import json
import time
import torch

import dialogue_data as d
import dialogue_tokens as t
import panel as p
import native as n

CACHE=p.ROOT/"runs"/"dialogue_pairs"
BS=16


def ablate_word(b,which,spans):
    # Exclude the specified word from this one head's final softmax. For
    # all other rows the output is unchanged and no extra score is published.
    mask=torch.zeros_like(b["a"],dtype=torch.bool)
    for i,words in enumerate(spans):
        if words:
            mask[i,words[which]]=True
    removed=b["a"].masked_fill(~mask,0.).sum(1)
    remaining=b["a"].masked_fill(mask,0.)
    assert (remaining.sum(1)>.000001).all()
    new=remaining/remaining.sum(1,keepdim=True)
    shift=torch.where(mask.any(1,keepdim=True),new-b["a"],torch.zeros_like(new))
    assert shift.sum(-1).abs().max()<2e-6
    delta=(shift[:,:,None]*b["v"]).sum(1)
    return (b["z"].float()+delta).to(b["z"].dtype),removed


@torch.inference_mode()
def batch(m,records,control):
    infos,seq,answers,spans=zip(*records)
    tid,mask,last=n.tensorize(seq,m.device)
    idx=torch.arange(len(seq),device=m.device)
    w=m.m.lm_head.weight[answers[0]].float()
    scale=getattr(m.m.config,"logits_scaling",1.)
    layer,head=p.HEADS[m.tag][-1]
    assert 0<head<m.m.config.num_attention_heads-1
    choices=[]
    def get_best(mod,args,out):
        final=out[idx,last]
        token=m.m.lm_head(final).argmax(-1)
        # Do not save arbitrary model outputs.
        outcome=torch.full_like(token,2)
        for i,key in enumerate(answers[0]):
            outcome[token==key]=i
        choices.append(outcome.tolist())
    hook=m.m.model.norm.register_forward_hook(get_best)
    try:
        base,(b,)=n.observe(m,tid,mask,last,[(layer,head)],w,scale)
    finally:
        hook.remove()
    assert len(choices)==1
    supplied={"B":base}
    def apply(h,z):
        return n.intervene(m,tid,mask,last,(layer,h),z,w,scale)
    if control:
        assert torch.equal(base,apply(head,b["z"]))
    for method,h in [("H",head),("L",head-1),("R",head+1)]:
        supplied[method]=apply(h,torch.zeros_like(b["z"]))
    masses={}
    if any(spans):
        for mode,j in [("W",0),("N",1)]:
            patched,amount=ablate_word(b,j,spans)
            supplied[mode]=apply(head,patched)
            masses[mode]=amount.tolist()
        other=torch.tensor([not z for z in spans],device=m.device)
        for mode in ("W","N"):
            assert torch.equal(supplied[mode][other],base[other])
    assert all(torch.isfinite(x).all() for x in supplied.values())
    out=[]
    z={k:v.tolist() for k,v in supplied.items()}
    for i,info in enumerate(infos):
        row=dict(**info,sha=p.fingerprint(seq[i]),length=len(seq[i]),top=choices[0][i])
        for mode in ("B","H","L","R","W","N"):
            use=mode not in ("W","N") or spans[i]
            row[mode+"0"]=z[mode][i][0] if use else ""
            row[mode+"1"]=z[mode][i][1] if use else ""
        for mode,j in [("W",0),("N",1)]:
            row[mode+"mass"]=masses[mode][i] if spans[i] else ""
            row[mode+"tokens"]=len(spans[i][j]) if spans[i] else ""
        out.append(row)
    return dict(rows=out,check=dict(n=len(records),identity=control,peak=b["error"],rel=b["relative"]))


def run(tag,limit):
    sample=d.items()
    assert p.csv_bytes([meta for meta,_ in sample])==d.SAMPLE.read_bytes()
    m=n.load(tag)
    rows=t.validate(m.t,d.examples(sample))
    config=n.provenance(tag,["followup/dialogue_data.py","followup/dialogue_tokens.py",
                           "followup/dialogue_run.py","followup/dialogue_plan.md"])
    config.update(batch=BS,answer_tokens=rows[0][2],source=p.filehash(d.SOURCE),
                  prior=p.filehash(d.PREVIOUS),sample=p.filehash(d.SAMPLE),
                  inputs=p.fingerprint([r[1] for r in rows]),prefix=t.PREFIX)
    stamp=p.fingerprint(config)
    folder=CACHE/tag/stamp
    out=[]
    checks=[]
    start=time.monotonic()
    for batch_id,k in enumerate(range(0,len(rows),BS)):
        if batch_id==limit or (CACHE/"STOP").exists():
            print("Partial only",batch_id)
            return
        path=folder/f"{batch_id:03d}.json"
        if path.exists():
            saved=json.loads(path.read_bytes())
            part=saved["data"]
            assert saved["stamp"]==stamp and saved["i"]==batch_id and p.fingerprint(part)==saved["hash"]
        else:
            part=batch(m,rows[k:k+BS],batch_id%16==0)
            p.atomic(path,p.json_bytes(dict(data=part,hash=p.fingerprint(part),stamp=stamp,i=batch_id)))
        out.extend(part["rows"])
        checks.append(part["check"])
        if batch_id%32==0:
            print(tag,len(out),"/",len(rows),"seconds",round(time.monotonic()-start,1),flush=True)
    assert len(out)==len(rows)==3428
    names="index kind slot query sha length top B0 B1 H0 H1 L0 L1 R0 R1 W0 W1 N0 N1 Wmass Wtokens Nmass Ntokens".split()
    csv=p.csv_bytes([{k:r[k] for k in names} for r in out])
    report=p.json_bytes(dict(config=config,stamp=stamp,rows=p.sha(csv),checks=checks))
    for suffix,raw in [("csv",csv),("json",report)]:
        path=p.OUT/f"dialogue_{tag}.{suffix}"
        if path.exists() and path.read_bytes()!=raw:
            raise ValueError("Different export "+path.name)
        if not path.exists():
            p.atomic(path,raw)
    print(tag,len(out),"completed",p.sha(csv),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=list(p.HEADS))
    ap.add_argument("--limit",type=int,help="Maximum batches")
    a=ap.parse_args()
    run(a.tag,a.limit)
