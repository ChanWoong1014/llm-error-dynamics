"""One serial local R48V run, with a hash-stamped checkpoint per input group."""
import argparse
import json
import time

import native as n
import panel as p
import repeat_apply as a
import repeat_data as d


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Assertions required")
    stop=d.CACHE/"STOP"
    if stop.exists():
        return
    d.design()
    d.c.report()
    bank=d.bank()
    token=json.loads(d.TOKEN.read_bytes())[tag]
    head=d.c.SELECTED[tag]["N"]
    model=n.load(tag)
    cfg=n.provenance(tag,d.SOURCES)
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(d.JOBS),reader=head,batch=16,
               screen=p.filehash(p.OUT/f"mapprobe_{tag}_screen.csv"))
    stamp=p.fingerprint(cfg)
    print(tag,"R48V",stamp,flush=True)
    entries=[]
    start=time.monotonic()
    for j,job in enumerate(d.JOBS):
        if j==limit or stop.exists():
            print("Paused",j,stamp,flush=True)
            return
        i,dom,vocab,mode,o=job
        record=d.c.mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,lambda:a.block(model,
            d.prompts(bank[i],dom,vocab,mode,o),head,i in d.DIRECT))
        assert token["jobs"][j]==record["result"]["sha"]
        assert token["sizes"][dom]==record["result"]["meta"]
        entries.append(record)
        if not j or (j+1)%16==0:
            print(tag,j+1,len(d.JOBS),round(time.monotonic()-start,1),flush=True)
    data=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(data)<80000000
    d.c.mp.sealed(p.OUT/f"repeat_{tag}.json",data)
    print(tag,"R48V complete",len(data),p.sha(data),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.c.bd.TAGS)
    ap.add_argument("--limit",type=int)
    args=ap.parse_args()
    run(args.tag,args.limit)
