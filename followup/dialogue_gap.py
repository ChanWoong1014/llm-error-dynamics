"""Exploratory slot separation within the same SGD example. See dialogue_gap.md."""
import argparse
from functools import lru_cache
import math
import random

import dialogue_stats as main
import panel as p

SEED = 901283
REPS = 20000
FIELDS = ("target", "stable", "common", "gap")


def compare(service, e, c):
    t,u=e
    a,b=c
    dt,du=t-a,u-b
    m=(dt+du)/2
    d=(t-u)-(a-b)
    for got,expected in [(m-d/2,du),(m+d/2,dt)]:
        if not math.isclose(got,expected,rel_tol=1e-12,abs_tol=1e-11):
            raise ValueError("inconsistent score identity")
    both=t>0 and u>0
    return dict(service=service, target=dt,stable=du,common=m,gap=d,
                error_e=int(u>0), error_base=int(b>0), rank=int(t>u), tie=int(t==u),
                prior_rank=int(a>b), prior_tie=int(a==b),both=int(both),
                rank_both=int(both and t>u), tie_both=int(both and t==u))


@lru_cache(maxsize=1)
def samples(n):
    rng=random.Random(SEED)
    return [bytes(rng.choices(range(n),k=n)) for _ in range(REPS)]


def limits(group,field):
    vals=[r[field] for r in group]
    n=len(vals)
    dist=sorted(sum(map(vals.__getitem__,idx)) for idx in samples(n))
    return {field+"_"+k:round(dist[math.ceil(REPS*q)-1]/n,6)
            for k,q in (("low",.025),("high",.975))}


def summary(rows):
    n=len(rows)
    counts={k:sum(r[k] for r in rows) for k in rows[0] if k not in (*FIELDS,"service")}
    return dict(n=n,**counts,error_pp=round(100*(counts["error_e"]-counts["error_base"])/n,6),
                **{k:round(math.fsum(r[k] for r in rows)/n,6) for k in FIELDS})


def table(tag,base,rows):
    groups=sorted(set(r["service"] for r in rows))
    allrows=dict(tag=tag,ref=base,**summary(rows))
    for key in FIELDS:
        allrows.update(limits(rows,key))
    services=[]
    for service in groups:
        subset=[r for r in rows if r["service"]==service]
        outside=[r for r in rows if r["service"]!=service]
        services.append(dict(tag=tag,ref=base,service=service,**summary(subset),
                             omit_pp=summary(outside)["error_pp"]))
    allrows.update(services=len(groups),
                   equal_pp=round(100*math.fsum((r["error_e"]-r["error_base"])/r["n"]
                                                for r in services)/len(groups),6),
                   omit_low=min(r["omit_pp"] for r in services),
                   omit_high=max(r["omit_pp"] for r in services))
    if sum(r["n"] for r in services)!=len(rows):
        raise ValueError("incomplete service grouping")
    return allrows,services


def run(tag,write):
    sample,raw=main.load(tag)
    def score(i,kind):
        z=main.classify(raw,i,sample[i],kind,"B")
        return tuple(z[x]["dual_score"] for x in ("target","stable"))
    totals,details=[],[]
    for base in ("S","A"):
        rows=[compare(r["service"],score(i,"E"),score(i,base)) for i,r in enumerate(sample)]
        result,group=table(tag,base,rows)
        paired=list(p.read_csv(p.OUT/f"dialogue_{tag}_paired.csv"))
        old,=[r for r in paired if r["rule"]=="dual" and r["field"]=="stable_fp"
              and r["comparison"]=="EB-"+base+"B" and r["group"]=="all"]
        if result["error_pp"]!=float(old["pp"]):
            raise ValueError("paired error mismatch")
        totals.append(result)
        details.extend(group)
    for name,values in [("gap",totals),("services",details)]:
        p.export(p.OUT/f"dialogue_{tag}_{name}.csv",p.csv_bytes(values),write)
    print(tag,"paired separation",len(sample),"dialogues",len(group),"services")


def test():
    r=compare("x",(4,2),(-1,-1))
    check=(r["common"],r["gap"],r["rank_both"],r["error_e"],r["error_base"])
    if check!=(4,2,1,1,0):
        raise AssertionError(check)
    b=compare("y",(2,2),(0,0))
    z=compare("x",(-3,-1),(1,1))
    result,parts=table("t","S",[r,b,z])
    if (result["tie_both"],result["both"],result["rank"],result["prior_tie"])!=(1,2,1,3):
        raise AssertionError(result)
    if (result["equal_pp"],result["omit_low"],result["omit_high"])!=(50,0,100):
        raise AssertionError(parts)
    if limits([b,b,b],"gap")!={"gap_low":0,"gap_high":0}:
        raise AssertionError("constant series")
    print("Paired diagnostic identities, ties, resampling and service checks passed")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--tag",choices=p.HEADS)
    group.add_argument("--self-test",action="store_true")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    test() if args.self_test else run(args.tag,args.write)
