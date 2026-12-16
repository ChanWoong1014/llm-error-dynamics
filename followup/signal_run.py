"""Short prompts and last-position residual edits. All runs use the full decoder."""
import argparse
import time
import torch

import native as n
import panel as p
import blend_data as bd
import mapprobe_data as mp
import signal_data as d


def alter(x,mode):
    """Recombine only the joint coefficient within each matched quartet."""
    assert len(x)==16 and x.ndim==2 and mode in d.PATCH
    signs=x.new_tensor(d.signs(),dtype=torch.float32).view(4,4,1)
    h=x.float().view(4,4,-1)
    v=(h*signs).mean(1)
    size=v.norm(dim=1,keepdim=True)
    if mode=="roll":
        direction=v.roll(v.shape[1]//3,dims=-1)
    elif mode=="donor":
        direction=v.roll(1,dims=0)
        # In a degenerate zero-donor fixture use the scrambled direction.
        denom=direction.norm(dim=1,keepdim=True)
        direction=torch.where(denom>0,direction*(size/denom.clamp_min(1.e-20)),
                              v.roll(v.shape[1]//3,dims=-1))
    else:
        direction=v
    diff=(1 if mode=="erase" else 2)*signs*direction[:,None]
    y=(h-diff).to(x.dtype).float()
    # Keep actual FP16 displacement as well as ideal norm.
    return y.view_as(x).to(x.dtype),torch.stack([size.flatten(),diff.norm(dim=2).mean(1),
          (y-h).norm(dim=2).mean(1),(y*signs).mean(1).norm(dim=1)],dim=-1)


def run_one(m,batch,trace=False,patch=None):
    seq,tid,mask,last,w,scale=batch
    assert len(seq)==16
    layers=m.layers
    net=m.m.model
    hooks=[]
    stage=[]
    stats=[]
    def read(_,args):
        stage.append(args[0][:,-1].clone())
    def write(_,args):
        h=args[0].clone()
        h[:,-1],summary=alter(h[:,-1],patch[1])
        stats.append(summary)
        return (h,*args[1:])
    try:
        if trace:
            assert patch is None
            for layer in layers:
                hooks.append(layer.input_layernorm.register_forward_pre_hook(read))
                hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(read))
            hooks.append(net.norm.register_forward_pre_hook(read))
        if patch:
            depth=patch[0]
            site=net.norm if depth==len(layers) else layers[depth]
            hooks.append(site.register_forward_pre_hook(write))
        out=net(input_ids=tid,attention_mask=mask,use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    z=out.last_hidden_state[:,-1].float()@w.T/scale
    assert len(stats)==int(bool(patch))
    if trace:
        assert len(stage)==2*len(layers)+1
        h=net.norm(torch.stack(stage))
        curve=(h.float()@w.T)/scale
        torch.testing.assert_close(curve[-1],z,rtol=1.e-5,atol=3.e-5)
        assert torch.isfinite(curve).all()
    if patch:
        assert torch.isfinite(stats[0]).all()
    assert torch.isfinite(z).all()
    return z.tolist(),curve.tolist() if trace else None,stats[0].tolist() if patch else None


@torch.inference_mode()
def block(m,items,depths):
    trials={}
    for name,records in items.items():
        batch=n.tokens(m,records)
        seq,tid,mask,last,w,scale=batch
        assert mask.all() and (last==last[0]).all()
        main=name==d.VAR[0]
        z,curve,_=run_one(m,batch,trace=main)
        trials[name]=dict(sha=[p.fingerprint(x) for x in seq],length=len(seq[0]),z=z)
        if main:
            trace=curve
            interventions={}
            for depth in depths:
                for mode in d.PATCH:
                    logits,_,stat=run_one(m,batch,patch=(depth,mode))
                    interventions[f"{depth}_{mode}"]=dict(z=logits,norm=stat)
    return dict(base=trials,curve=trace,edits=interventions)


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Assertions required")
    stop=d.CACHE/"STOP"
    if stop.exists():
        print("Stopped before loading")
        return
    bank=bd.bank()
    m=n.load(tag)
    cfg=n.provenance(tag,d.SOURCES)
    depths=d.cuts(len(m.layers))
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(d.JOBS),batch=16,
               prior=p.filehash(p.OUT/f"blend_{tag}.json"),depths=list(depths))
    stamp=p.fingerprint(cfg)
    print(tag,"signal",stamp,flush=True)
    entries=[]
    start=time.monotonic()
    for j,job in enumerate(d.JOBS):
        if j==limit or stop.exists():
            print("Paused",j,stamp,flush=True)
            return
        i,dom,o=job
        unit=mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,
             lambda:block(m,d.batches(bank[i],dom,o),depths))
        entries.append(unit)
        if j==0 or (j+1)%4==0:
            print(tag,j+1,"/",len(d.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    out=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(out)<95000000
    mp.sealed(p.OUT/f"signal_{tag}.json",out)
    print(tag,"complete",len(out),p.sha(out),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=bd.TAGS)
    ap.add_argument("--limit",type=int)
    a=ap.parse_args()
    run(a.tag,a.limit)
