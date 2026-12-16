"""Fixed V96 intervention on short inputs. No full-prompt results used."""
from itertools import product
import argparse
import json
import time

import blend_data as bd
import cross_data as c
import fact_data as d
import fact_apply as fa
import mapprobe_data as mp
import native as n
import panel as p

JOBS=list(product(range(96),bd.DOMAINS,range(2)))


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Assertions required")
    stop=d.CACHE/"STOP"
    if stop.exists():
        return
    filename=f"results/followup/fact_{tag}_spec.json"
    plan=json.loads((p.ROOT/filename).read_bytes())
    assert plan["inputs"]==p.filehash(p.OUT/f"fact_screen_{tag}.json")
    assert plan["source"]==p.filehash(p.ROOT/"followup"/"fact_select.py")
    assert plan["tag"]==tag
    extra=["followup/"+name for name in ("fact_select.py","fact_run.py","cross_data.py","cross_plan.md")]
    bank=c.bank()
    m=n.load(tag)
    assert (len(m.layers),m.m.config.num_attention_heads)==d.COUNT[tag]
    cfg=n.provenance(tag,d.COMMON+extra+[filename])
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(JOBS),batch=16,modes=list(d.MODES))
    stamp=p.fingerprint(cfg)
    print(tag,"V96 fact",stamp)
    entries=[]
    start=time.monotonic()
    for j,job in enumerate(JOBS):
        if j==limit or stop.exists():
            print("Paused",j,stamp)
            return
        i,dom,o=job
        row=mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,
            lambda:fa.block(m,d.prompts(bank[i],dom,o),plan["groups"][dom]))
        entries.append(row)
        if j==0 or (j+1)%16==0:
            print(tag,j+1,len(JOBS),round(time.monotonic()-start,1))
    data=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(data)<95000000
    mp.sealed(p.OUT/f"fact_{tag}.json",data)
    print(tag,"complete",len(data),p.sha(data))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--limit",type=int)
    a=parser.parse_args()
    run(a.tag,a.limit)
