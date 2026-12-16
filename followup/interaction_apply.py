"""The four-input operator and a matched-site control, with no labels passed."""
import torch

import fact_apply as fa
import interaction_data as d
import panel as p
import repeat_apply as ra


def arm(spec,mode):
    if mode!="sham":
        return mode,spec
    # Same number and layers, different heads. Offset is unused in the joint projection.
    return "joint",dict(spec,sites=dict(spec["sites"],H=spec["sites"]["control"]))


@torch.inference_mode()
def changed(model,records,spec,modes):
    batch,positions,condition,_=fa.setup(model,records)
    rows={k:fa.apply(model,batch,positions,condition,*arm(spec,k)) for k in modes}
    return dict(condition=condition,positions=positions,rows=rows,
            sha=p.fingerprint([p.fingerprint(x) for x in batch[0]]))


@torch.inference_mode()
def direct(model,original,head,spec):
    """Four literal questions repeated to match the reference batch size."""
    assert len(original)==16 and original[:4]*4==original
    _,dots,hashes,_=ra.full(model,original,head)
    assert dots[:4]*4==dots and hashes[:4]*4==hashes
    sites=list(map(d.t.best,dots[:4]))
    records=[rec for prompt,a in zip(original[:4],sites,strict=True)
             for rec in d.canonical(prompt,a)]
    out=changed(model,records,spec,d.FRESH)
    return dict(full=hashes[:4],dots=dots[:4],picked=sites,**out)


def run_one(model,key,part,pairs,spec):
    full=d.inputs(key)
    records=d.pack(full,pairs)
    modes=d.f.MODES if key[0]=="V96" else d.FRESH
    out=changed(model,records,spec,modes)
    if d.probe(key,part):
        out["direct"]=direct(model,d.example_rows(full),d.c.SELECTED[model.tag]["N"],spec)
    return dict(pairs=pairs,**out)
