"""Run 12 fixed attention-odds exchanges per V96 16-question batch. Offline."""
import argparse
import time
import native as n
import mapprobe_data as mp
import panel as p
import swap_data as d
import swap_apply as sw


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Assertions required")
    if (d.CACHE/"STOP").exists():
        return
    bank=d.u.c.bank()
    heads=d.sites(tag)
    model=n.load(tag)
    cfg=n.provenance(tag,d.sources(tag))
    cfg.update(histories=p.fingerprint(bank),jobs=p.fingerprint(d.JOBS),batch=16,heads=d.freeze(heads),
               arms=list(map(list,d.ARMS)),pairs=d.design(),control=list(d.SELF_CHECK))
    stamp=p.fingerprint(cfg)
    print(tag,"cross-prompt odds",stamp,flush=True)
    start=time.monotonic()
    entries=[]
    for j,job in enumerate(d.JOBS):
        if j==limit or (d.CACHE/"STOP").exists():
            print("Paused",j,stamp,flush=True)
            return
        i,o=job
        packet=mp.checkpoint(d.CACHE/tag/stamp,j,job,stamp,
             lambda:sw.block(model,d.inputs(bank[i],o),heads,i in d.SELF_CHECK))
        entries.append(packet)
        if j==0 or (j+1)%2==0:
            print(tag,j+1,len(d.JOBS),round(time.monotonic()-start,1),flush=True)
    data=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(data)<95000000
    mp.sealed(p.OUT/f"swap_{tag}.json",data)
    print(tag,"complete",len(data),p.sha(data),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.u.bd.TAGS)
    parser.add_argument("--limit",type=int)
    a=parser.parse_args()
    run(a.tag,a.limit)
