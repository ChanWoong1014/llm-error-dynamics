"""One local, resumable supplement per model after the main experiments."""
import argparse
from collections import Counter
import time

import interaction_data as d
import interaction_apply as a
import native as n
import panel as p


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Use active assertions")
    stop=d.CACHE/"STOP"
    if stop.exists():
        print("Paused by STOP")
        return
    d.c.report()
    specs=d.specification(tag)
    table,queue=d.layout(tag)
    config=n.provenance(tag,d.SOURCES+d.files(tag))
    config.update(batch=16,jobs=p.fingerprint(list(queue.items())),keys=p.fingerprint(list(table)),
                  modes=list(d.FRESH),reader=d.c.SELECTED[tag]["N"])
    stamp=p.fingerprint(config)
    print(tag,"supplement",stamp,len(queue),Counter(k[0] for k in queue),flush=True)
    model=n.load(tag)
    assert (len(model.layers),model.m.config.num_attention_heads)==d.f.COUNT[tag]
    entries=[]
    start=time.monotonic()
    for j,(job,pairs) in enumerate(queue.items()):
        if j==limit or stop.exists():
            print("Paused",j,stamp)
            return
        key=job[:4]
        row=d.c.mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,
               lambda:a.run_one(model,key,job[4],pairs,specs[key[2]]))
        assert tuple(map(tuple,row["result"]["pairs"]))==pairs
        entries.append(row)
        if j==0 or (j+1)%16==0:
            print(tag,j+1,len(queue),round(time.monotonic()-start,1),flush=True)
    data=p.json_bytes(dict(config=config,stamp=stamp,entries=entries))
    assert len(data)<35000000
    d.c.mp.sealed(p.OUT/f"interaction_{tag}.json",data)
    print(tag,"supplement complete",len(data),p.sha(data),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.c.bd.TAGS)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    run(args.tag,args.limit)
