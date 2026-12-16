"""Exhaustive three-state falsification test using the previously chosen N head."""
import argparse
import json
import time

import native as n
import panel as p
import mapprobe_data as mp
import three_apply as apply
import three_data as d


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Assertions required")
    stop=d.CACHE/"STOP"
    if stop.exists():
        return
    d.design()
    d.cross.report()
    bank=d.bank()
    reader=d.cross.SELECTED[tag]["N"]
    token=json.loads(d.TOKEN.read_bytes())[tag]
    m=n.load(tag)
    cfg=n.provenance(tag,d.SOURCES)
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(d.JOBS),batch=9,reader=reader,
               screen=p.filehash(p.OUT/f"mapprobe_{tag}_screen.csv"))
    stamp=p.fingerprint(cfg)
    entries=[]
    start=time.monotonic()
    print(tag,"three values",stamp,flush=True)
    for j,job in enumerate(d.JOBS):
        if j==limit or stop.exists():
            print("Paused",j,stamp)
            return
        i,dom,form,pi=job
        rec=mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,
            lambda:apply.block(m,d.build(bank[i],dom,form,pi),reader,i in d.DIRECT))
        assert rec["result"]["sha"]==token["jobs"][j]
        assert rec["result"]["meta"]==token["sizes"][dom+"_"+form]
        entries.append(rec)
        if j==0 or (j+1)%24==0:
            print(tag,j+1,len(d.JOBS),round(time.monotonic()-start,1),flush=True)
    raw=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(raw)<95000000
    mp.sealed(p.OUT/f"three_{tag}.json",raw)
    print(tag,"complete",len(raw),p.sha(raw))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.bd.TAGS)
    parser.add_argument("--limit",type=int)
    a=parser.parse_args()
    run(a.tag,a.limit)
