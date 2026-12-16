"""Exhaustive matched evaluation on V96. Append-only local model checkpoints."""
import argparse
import json
import time

import blend_data as bd
import cross_apply as ca
import cross_data as d
import mapprobe_data as mp
import native as n
from online_apply import sites
import panel as p


def solve(m,full,heads,readers,meta,i,j):
    result=ca.block(m,full,heads,readers)
    assert result["inputs"]==meta["signatures"][j]
    assert result["meta"]==meta["sizes"][d.JOBS[j][1]]
    if i in d.DIRECT:
        # An independently executed mixed batch, not the homogeneous case table.
        items=[full[q][x] for q,x in d.MIXED]
        result["direct"]=ca.direct(m,items,readers["N"])
    return result


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Assertions required")
    stop=d.CACHE/"STOP"
    if stop.exists():
        print("Stopped before loading")
        return
    d.report()
    bank=d.bank()
    heads=sites(tag)
    readers=ca.site_set(tag)
    meta=json.loads(d.TOKENS.read_bytes())[tag]
    m=n.load(tag)
    cfg=n.provenance(tag,d.SOURCES)
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(d.JOBS),batch=16,
               development={f:p.filehash(p.OUT/f) for f in (
                    f"blend_{tag}.json",f"shift_{tag}_summary.csv",f"mapprobe_{tag}_screen.csv","cohorts.json")},
               readers=readers,locator=heads[0],recipient=heads[1],
               locator_hash=p.filehash(p.ROOT/"results"/"stage2"/f"{tag}_locator.json"))
    stamp=p.fingerprint(cfg)
    print(tag,"V96",stamp,flush=True)
    entries=[]
    start=time.monotonic()
    for j,job in enumerate(d.JOBS):
        if j==limit or stop.exists():
            print("Paused",j,stamp,flush=True)
            return
        i,*other=job
        unit=mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,
             lambda:solve(m,d.prompts(bank[i],*other),heads,readers,meta,i,j))
        entries.append(unit)
        if j==0 or (j+1)%16==0:
            print(tag,j+1,"/",len(d.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    out=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(out)<95000000
    mp.sealed(p.OUT/f"cross_{tag}.json",out)
    print(tag,"complete",len(out),p.sha(out),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=bd.TAGS)
    ap.add_argument("--limit",type=int)
    a=ap.parse_args()
    run(a.tag,a.limit)
