"""Exploratory C48 same-place value check. See donor_note.md."""
import argparse
from collections import Counter
from functools import lru_cache
import math

import confirm_stats as stats
import confirm_data as data
import panel as p

GROUPS="all identical different owner owner_yes owner_no other_stable other_changed gate_on".split()
STEPS=("E-C","F-E","F-C","S-C")
PATTERNS=[format(i,"03b") for i in range(8)]


def strata(owner,j,f,own,e_own,gate):
    assert 0<=f<=j<4 and 0<=owner<4
    if j==f:
        assert e_own==own
        return ["all","identical"]
    parts=["all","different"]
    if j==owner:
        assert own==e_own
        parts.extend(["owner","owner_yes" if own else "owner_no"])
    else:
        parts.append("other_stable" if e_own==own else "other_changed")
    if gate:
        parts.append("gate_on")
    return parts


def details(h,rows,r):
    owner=h["order"].index(str(r["query"]))
    j,f,use=stats.selection(r)
    src={k:rows[int(r[k+"_source"])*4+r["query"]] for k in ("E","S")}
    assert r["own"]==int(r["bits"][owner])
    if f==j:
        assert all(r[f"C_{k}"]==r[f"F_{k}"]==r[f"E_{k}"] for k in range(8))
    for k in ("E","S"):
        assert r["bits"][j:]==src[k]["bits"][j:]
        assert src[k]["query"]==r["query"]
    if j==owner:
        assert all(z["own"]==r["own"] for z in src.values())
    groups=strata(owner,j,f,r["own"],src["E"]["own"],use["G"])
    answer={m:stats.result(r,m,False) for m in ("B","C","E","F","S","G","GF")}
    hit={m:int(v==r["gold"]) for m,v in answer.items()}
    pattern="".join(str(hit[k]) for k in "CEF")
    counts=Counter(dict(n=1,ES_up=int(hit["E"] and not hit["S"]),ES_down=int(hit["S"] and not hit["E"]),S_changed=int(src["S"]["own"]!=r["own"]),
                        E_changed=int(src["E"]["own"]!=r["own"]),
                        C=hit["C"],E=hit["E"],F=hit["F"],S=hit["S"],
                        G=hit["G"],GF=hit["GF"]))
    counts["p"+pattern]+=1
    for key in STEPS:
        a,b=key.split("-")
        counts[a+b+"_up"]=int(hit[a] and not hit[b])
        counts[a+b+"_down"]=int(hit[b] and not hit[a])
        counts[a+b+"_diff"]=int(answer[a]!=answer[b])
    q=r["query"]
    ex=dict(index=r["i"],state=r["b"],q=q,object=h["names"][q],
            original=p.PALETTE[int(h["colors"][2*q])],proposed=p.PALETTE[int(h["colors"][2*q+1])],
            order="|".join(h["names"][int(v)] for v in h["order"]),owner=owner,j=j,f=f,
            bits=r["bits"],E_bits=src["E"]["bits"],S_bits=src["S"]["bits"],
            gate=int(use["G"]),gold=p.PALETTE[r["gold"]],pattern=pattern,
            **{k:p.PALETTE[v] for k,v in answer.items()})
    return groups,counts,ex


@lru_cache(maxsize=32)
def resample(seq):
    if len(set(seq))==1:
        return [sum(seq)]*stats.REPS
    return [sum(map(seq.__getitem__,idx)) for idx in stats.draws()]


def contrast(group,key,items):
    a,b=key.split("-")
    n=tuple(z["n"] for z in items)
    dif=tuple(z[a]-z[b] for z in items)
    dist=sorted(100*x/y for x,y in zip(resample(dif),resample(n)) if y>0)
    assert sum(n)>0 and dist
    return dict(group=group,change=key,n=sum(n),delta=sum(dif),pp=round(100*sum(dif)/sum(n),6),
                low=round(dist[math.ceil(.025*len(dist))-1],6),
                high=round(dist[math.ceil(.975*len(dist))-1],6),valid_draws=len(dist))


def run(write):
    raw=stats.evidence("fixed")
    bank=data.bank()
    counts={k:[] for k in GROUPS}
    examples={}
    after={k:[Counter() for _ in bank] for k in ("row1","row2","row3","row4","same0","same1","same2","same3")}
    for h,rows in zip(bank,raw,strict=True):
        stats.check_rows(rows,"fixed")
        current={g:Counter() for g in GROUPS}
        for r in rows:
            groups,z,record=details(h,rows,r)
            for label in groups:
                current[label].update(z)
            if record["j"]==record["owner"]:
                j=record["j"]
                same=record["bits"][:j].count(record["bits"][j])
                diff=lambda b:sum(a!=v for a,v in zip(record["E_bits"],record[b]))
                assert diff("S_bits")==j and diff("bits")==same
                if not j:
                    assert all(r[f"S_{k}"]==r[f"C_{k}"]==r[f"E_{k}"] for k in range(8))
                for key in (f"row{j+1}",f"same{same}"):
                    after[key][record["index"]].update(z)
            g="owner" if "owner" in groups else "other" if "different" in groups else "equal"
            examples.setdefault(g+"_"+record["pattern"],record)
            if z["GF"]!=z["G"]:
                examples.setdefault("GF_gain" if z["GF"] else "GF_loss",record)
        for label,z in current.items():
            counts[label].append(z)
        assert current["all"]["n"]==64
        for field in current["all"]:
            assert current["all"][field]==current["identical"][field]+current["different"][field]
            assert current["different"][field]==sum(current[g][field] for g in
                    ("owner","other_changed","other_stable"))
        assert current["owner"]["E_changed"]==current["owner"]["S_changed"]==0
        assert current["all"]["GF"]-current["all"]["G"]==current["gate_on"]["F"]-current["gate_on"]["C"]
    keys="n E_changed S_changed C E F S G GF".split()+["p"+z for z in PATTERNS]
    for k in STEPS:
        keys.extend(k.replace("-","")+"_"+t for t in ("up","down","diff"))
    totals=[]
    paired=[]
    for group,items in counts.items():
        flat={k:sum(z[k] for z in items) for k in keys}
        assert sum(flat["p"+z] for z in PATTERNS)==flat["n"]
        assert flat["F"]-flat["C"]==flat["FC_up"]-flat["FC_down"]
        totals.append(dict(group=group,histories=sum(bool(x["n"]) for x in items),**flat))
        if flat["n"]:
            paired.extend(contrast(group,key,items) for key in STEPS)
    post=[]
    for group,items in after.items():
        if sum(z["n"] for z in items)==0:
            continue
        for target in ["E-C","E-S"]:
            key=target.replace("-","")
            delta=contrast(group,target,items)
            up=sum(r[key+"_up"] for r in items)
            down=sum(r[key+"_down"] for r in items)
            assert up-down==delta["delta"]
            post.append(dict(analysis="posthoc",**delta,up=up,down=down,
                             histories_with_change=sum(bool(z[key+"_up"]+z[key+"_down"]) for z in items)))
    for k,rows in [("summary",totals),("paired",paired),("rows",post),
                   ("examples",[dict(case=key,**r) for key,r in sorted(examples.items())])]:
        p.export(p.OUT/f"donor_{k}.csv",p.csv_bytes(rows),write)
    print("Donor check",[(r["group"],r["n"],r["E"]-r["C"],r["F"]-r["E"]) for r in totals])


def test():
    assert strata(3,1,1,1,1,True)==["all","identical"]
    assert strata(2,2,0,0,0,False)==["all","different","owner","owner_no"]
    assert "other_changed" in strata(0,2,1,1,0,True)
    import unittest.mock as mock
    with mock.patch.object(stats,"REPS",200):
        seq=[Counter(n=i+1,C=i,E=i+1) for i in range(48)]
        r=contrast("g","E-C",seq)
        assert r["n"]==1176 and r["delta"]==48 and r["valid_draws"]==200
        assert r["low"]<r["pp"]<r["high"]
        stats.draws.cache_clear()
        resample.cache_clear()
    print("Donor groups and paired ratio checks passed")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    op=ap.add_mutually_exclusive_group()
    op.add_argument("--write",action="store_true")
    op.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    test() if args.self_test else run(args.write)
