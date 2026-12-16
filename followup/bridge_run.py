"""Local-only, one-site routing interventions for already scored V96 histories."""
import argparse
import json
import time

import bridge_data as d
import bridge_apply as a
import native as n
import panel as p


def run(tag,limit):
    assert __debug__
    stop=d.CACHE/"STOP"
    if stop.exists():
        print("Stopped before loading")
        return
    sites=d.sites(tag)
    bank=d.c.bank()
    meta=json.loads(d.c.TOKENS.read_bytes())[tag]
    base=p.filehash(p.OUT/f"cross_{tag}.json")
    m=n.load(tag)
    count=m.m.config.num_attention_heads
    for head in ("R","N"):
        layer,k=sites[head]
        assert sites[head+"0"]==[layer,(k+count//2)%count]
    cfg=n.provenance(tag,d.SOURCES)
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(d.JOBS),batch=16,positions=sites,
               reference=base,operations=d.EDIT)
    stamp=p.fingerprint(cfg)
    print(tag,"bridge",stamp,flush=True)
    entries=[]
    start=time.monotonic()
    for j,job in enumerate(d.JOBS):
        if j==limit or stop.exists():
            print("Paused",j,stamp,flush=True)
            return
        i,dom=job
        item=d.c.mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,
                    lambda:a.block(m,d.prompts(bank[i],dom),sites))
        z=item["result"]
        assert z["signature"]==meta["signatures"][d.reference(i,dom)]
        assert all(z[k]==meta["sizes"][dom][k] for k in ("query","slots","full"))
        entries.append(item)
        print(tag,j+1,"/",len(d.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    out=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(out)<40000000
    d.c.mp.sealed(p.OUT/f"bridge_{tag}.json",out)
    print(tag,"bridge complete",len(out),p.sha(out),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.c.bd.TAGS)
    parser.add_argument("--limit",type=int)
    a0=parser.parse_args()
    run(a0.tag,a0.limit)
