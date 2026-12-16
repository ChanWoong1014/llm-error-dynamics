"""V96 subset: all eight interventions on three non-overlapping head groups."""
import argparse
import time

import fact_apply as f
import native as n
import overlap_data as d
import panel as p


def block(m,records,settings,instructions):
    batch,pos,condition,_=f.setup(m,records)
    rows={}
    for name,(mode,picks) in instructions.items():
        # A means equal allocation in fact_apply. H supplies sites for +/- mu.
        override=dict(mu=settings["mu"],sites={"A":picks,"H":picks})
        rows[name]=f.apply(m,batch,pos,condition,mode,override)
    return dict(condition=condition,positions=pos,rows=rows,
                sha=p.fingerprint([p.fingerprint(seq) for seq in batch[0]]))


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Assertions required")
    stop=d.CACHE/"STOP"
    if stop.exists():
        return
    spec=d.plan(tag)
    mapping=d.instructions(tag)
    bank=d.c.bank()
    model=n.load(tag)
    assert (len(model.layers),model.m.config.num_attention_heads)==d.d.COUNT[tag]
    cfg=n.provenance(tag,d.sources(tag))
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(d.JOBS),batch=16,
               modes=list(d.NAMES),mapping=p.fingerprint(mapping))
    stamp=p.fingerprint(cfg)
    print(tag,"overlap",stamp,flush=True)
    entries=[]
    start=time.monotonic()
    for j,job in enumerate(d.JOBS):
        if j==limit or stop.exists():
            print("Paused",j,stamp,flush=True)
            return
        i,dom,o=job
        record=d.d.mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,lambda:block(model,
                d.d.prompts(bank[i],dom,o),spec[dom],mapping[dom]))
        entries.append(record)
        if not j or (j+1)%8==0:
            print(tag,j+1,len(d.JOBS),round(time.monotonic()-start,1),flush=True)
    data=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(data)<70000000
    d.d.mp.sealed(p.OUT/f"overlap_{tag}.json",data)
    print(tag,"verified",len(data),p.sha(data),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.c.bd.TAGS)
    ap.add_argument("--limit",type=int)
    args=ap.parse_args()
    run(args.tag,args.limit)
