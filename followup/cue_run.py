"""Measure two-position scores in matched short inputs; retain the unaltered logits."""
import argparse
from collections import defaultdict
import json
import time
import torch

import panel as p
import native as n
import mapprobe_data as mp
import cue_data as u
import fact_apply as fa


@torch.inference_mode()
def item(m,records,sites):
    batch,positions,condition,_=fa.setup(m,records)
    seq,tid,mask,last,w,scale=batch
    groups=defaultdict(list)
    for j,h in sites:
        groups[j].append(h)
    net=m.m.model
    heads=m.m.config.num_attention_heads
    queries={}
    def query(j,indices):
        def capture(module,args,v):
            queries[j]=v[:,-1].reshape(16,heads,-1)[:,indices]
        return capture
    hooks=[]
    try:
        for j,indices in groups.items():
            att=m.layers[j].self_attn
            hooks.append(att.q_proj.register_forward_hook(query(j,indices)))
        out=net(input_ids=tid,attention_mask=mask,use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    z=out.last_hidden_state[:,-1].float()@w.T/scale
    co,si=net.rotary_emb(out.last_hidden_state[:,-1:],last[:,None])
    trace=[z]
    seen=[]
    orientation=2*condition[0]-1
    for j,indices in groups.items():
        a=m.layers[j].self_attn
        key,values=out.past_key_values[j][:2]
        q=n.rotate(queries[j],co,si)
        f,s,g,_=fa.projections(a,m,q,key,values,positions,torch.tensor(indices,device=tid.device))
        trace.append(torch.stack([g*orientation,(f-s)*orientation,f+s],-1).flatten(1))
        seen.extend((j,h) for h in indices)
    assert seen==sites
    packed=u.c.matrix(torch.cat(trace,1).tolist(),8+3*len(sites),16)
    return dict(log=packed,sha=p.fingerprint(list(map(p.fingerprint,seq))),
                meta=dict(positions=list(positions),length=len(seq[0])))


def block(m,rows,sites):
    return {name:item(m,obs,sites) for name,obs in rows.items()}


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Assertions required")
    if (u.CACHE/"STOP").exists():
        return
    bank=u.c.bank()
    heads={k:u.sites(plan) for k,plan in u.spec(tag).items()}
    token=json.loads(u.TOKENFILE.read_bytes())[tag]
    m=n.load(tag)
    cfg=n.provenance(tag,u.sources(tag))
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(u.JOBS),batch=16,heads=heads)
    stamp=p.fingerprint(cfg)
    print(tag,"matched wording",stamp,flush=True)
    start=time.monotonic()
    entries=[]
    for j,job in enumerate(u.JOBS):
        if j==limit or (u.CACHE/"STOP").exists():
            print("Paused",j,stamp)
            return
        i,dom,o=job
        row=mp.checkpoint(u.CACHE/tag/stamp,j,job,stamp,
             lambda:block(m,u.trials(bank[i],dom,o),heads[dom]))
        assert p.fingerprint({k:v["sha"] for k,v in row["result"].items()})==token["jobs"][j]
        assert {k:v["meta"] for k,v in row["result"].items()}==token["sizes"][dom]
        entries.append(row)
        if j==0 or (j+1)%8==0:
            print(tag,j+1,len(u.JOBS),round(time.monotonic()-start,1),flush=True)
    data=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(data)<95000000
    mp.sealed(p.OUT/f"cue_{tag}.json",data)
    print(tag,"verified",len(data),p.sha(data))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=u.bd.TAGS)
    parser.add_argument("--limit",type=int)
    a=parser.parse_args()
    run(a.tag,a.limit)
