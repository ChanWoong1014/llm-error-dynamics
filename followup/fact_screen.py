"""J96-only estimator of the signed direct contribution from each pair of tokens."""
import argparse
import time

import blend_data as bd
import fact_data as d
import fact_apply as fa
import mapprobe_data as mp
import native as n
import panel as p


def run(tag,limit=None):
    assert __debug__
    stop=d.CACHE/"STOP"
    if stop.exists():
        return
    bank=bd.bank()
    m=n.load(tag)
    assert (len(m.layers),m.m.config.num_attention_heads)==d.COUNT[tag]
    cfg=n.provenance(tag,d.SOURCES)
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(d.JOBS),batch=16,
               origin=p.filehash(p.OUT/f"signal_{tag}.json"))
    stamp=p.fingerprint(cfg)
    entries=[]
    start=time.monotonic()
    print(tag,"J96 fact screen",stamp)
    for j,job in enumerate(d.JOBS):
        if j==limit or stop.exists():
            print("Paused",j)
            return
        i,dom,o=job
        unit=mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,lambda:fa.screen(m,d.prompts(bank[i],dom,o)))
        entries.append(unit)
        if j==0 or (j+1)%12==0:
            print(tag,j+1,len(d.JOBS),round(time.monotonic()-start,1))
    data=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(data)<95000000
    mp.sealed(p.OUT/f"fact_screen_{tag}.json",data)
    print(tag,len(data),p.sha(data))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--limit",type=int)
    a=parser.parse_args()
    run(a.tag,a.limit)
