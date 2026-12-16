"""Resumable single-GPU lexical intervention on the locked R48V subset."""
import argparse
from collections import Counter
import time

import framing_apply as a
import framing_data as d
import native as n
import panel as p


def run(tag,limit):
    stop=d.CACHE/"STOP"
    if stop.exists():
        print("Paused by STOP")
        return
    table,queue=d.design(tag)
    groups=d.sw.sites(tag)
    cfg=n.provenance(tag,d.sources(tag))
    cfg.update(d.configs(tag,table,queue))
    stamp=p.fingerprint(cfg)
    print(tag,"framing",stamp,len(queue),Counter(k[-1] for k in queue),flush=True)
    m=n.load(tag)
    assert (len(m.layers),m.m.config.num_attention_heads)==d.it.f.COUNT[tag]
    start=time.monotonic()
    entries=[]
    for j,(job,pairs) in enumerate(queue.items()):
        if j==limit or stop.exists():
            print("Paused",j,stamp)
            return
        rec=d.it.c.mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,
                 lambda:a.block(m,job,pairs,groups))
        assert tuple(map(tuple,rec["result"]["pairs"]))==pairs
        entries.append(rec)
        if j==0 or (j+1)%16==0:
            print(tag,j+1,len(queue),round(time.monotonic()-start,1),flush=True)
    raw=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(raw)<35000000
    d.it.c.mp.sealed(p.OUT/f"framing_{tag}.json",raw)
    print(tag,"framing complete",len(raw),p.sha(raw),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Active assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("q15","g2"))
    ap.add_argument("--limit",type=int)
    a0=ap.parse_args()
    run(a0.tag,a0.limit)
