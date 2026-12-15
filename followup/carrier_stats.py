"""R48 first-position intervention analysis. All counts use saved outputs only."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
import json
import math
import random

import carrier_data as cd
import panel as p
import rule_data as d
import rule_stats as rs


SEED=718227
REPS=20000
EDGES=[(v,v|(8>>j),j) for v,j in product(range(16),range(4)) if not v&(8>>j)]


def verify():
    previous=rs.verify("g2")
    info=json.loads((p.OUT/"carrier_g2.json").read_bytes())
    cfg=info["config"]
    assert info["stamp"]==p.fingerprint(cfg) and info["sha"]==p.filehash(p.OUT/"carrier_g2.csv")
    assert cfg["conditions"]==cd.CONDITIONS and cfg["groups"]==list(cd.SCORES)
    assert cfg["prior"]==p.filehash(p.OUT/"rule_g2.json") and cfg["prior_multi"]==previous["rows"]["multi"]
    for k in ("tag","sites","chat_date","revision","model","dtype","torch","transformers","batch","bank","manifest"):
        assert cfg[k]==previous["config"][k],k
    assert set(cfg["sources"])>=set(["followup/carrier_data.py","followup/carrier_run.py","followup/carrier_plan.md"])
    for path,sha in cfg["sources"].items():
        assert (p.ROOT/path).resolve().is_relative_to(p.ROOT)
        assert p.filehash(p.ROOT/path)==sha,path
    expected={(i,c,q,k) for i,c,q in cd.BLOCKS for k in (0,8)}
    for batch in info["checks"]:
        i,c,q,k=[batch[f] for f in ("index","condition","q","start")]
        expected.remove((i,c,q,k))
        assert batch["token_swap"] and batch["relative"]<=.012 and batch["residual"]<2e-6
        assert len(set(batch["positions"]))==4 and batch["positions"]==sorted(batch["positions"])
        assert batch["positions"][-1]<batch["length"]-1
        assert batch["identity"]==(int(cfg["bank"][i]["order"][0])==q)
    assert not expected and info["negative_after"]==64
    assert sum(x["identity"] for x in info["checks"])==384
    return info


def decode(row,h,q,v,r):
    labels=cd.bits(h,v)
    assert row["bits"]==labels
    e=[float(row[f"e{k}"]) for k in range(4)]
    a=[float(row[f"a{k}"]) for k in range(4)]
    assert all(map(math.isfinite,a)) and min(a)>=0 and 0<sum(a)<1.00001
    top,first,rules=cd.selection(e,labels,1-r)
    old,new=map(int,h["colors"][2*q:2*q+2])
    choices={}
    measured={}
    ties=0
    for arm in cd.SCORES:
        logits=[float(row[f"{arm}{j}"]) for j in range(8)]
        assert all(map(math.isfinite,logits))
        peak=max(logits)
        pred=logits.index(peak)
        ties+=int(logits.count(peak)>1)
        choices[arm]=pred
        measured[arm]=(logits[new]-logits[old],int(pred==new)-int(pred==old))
    if first==top:
        assert all(row[f"C{k}"]==row[f"F{k}"] for k in range(8))
    if not r:
        assert rules["GM"]==rules["G"] and rules["GMF"]==rules["GF"]
    bit=int(format(v,"04b")[q])
    return dict(gold=d.truth(h,q,bit,r),proposal=bit^r,
                pred={key:choices[arm] for key,arm in rules.items()},
                active={key:int(arm!="B") for key,arm in rules.items()},values=measured,
                first_weight=a[0],match=int(first==top),ties=ties)


def read():
    info=verify()
    ref=cd.reference()
    bank=d.bank()
    blocks=defaultdict(dict)
    seen=Counter()
    for row in p.read_csv(p.OUT/"carrier_g2.csv"):
        i,c,q,v,r=[int(row[k]) for k in ("index","condition","q","state","r")]
        sha,base,weights=ref.pop((i,c,q,v,r))
        assert row["sha"]==sha
        assert base==[row[f"B{k}"] for k in range(8)]
        assert weights==[row[f"a{k}"] for k in range(4)]
        data=decode(row,bank[i],q,v,r)
        blocks[i,c][q,v,r]=data
        seen["ties"]+=data["ties"]
        seen["same_position"]+=data["match"]
        seen["identical_inputs"]+=1
    assert not ref and len(blocks)==192 and all(len(g)==128 for g in blocks.values())
    assert sum(x["matches"] for x in info["checks"])==seen["same_position"]
    assert seen["identical_inputs"]==24576
    seen["after_control"]=info["negative_after"]
    seen["identity_batches"]=sum(x["identity"] for x in info["checks"])
    return blocks,dict(seen)


def effects(group,first):
    data=defaultdict(Counter)
    mask=8>>first
    for q,v in product(range(4),range(16)):
        if v&mask:
            continue
        site="self" if q==first else "peer"
        for j,metric in enumerate(("margin","choice")):
            y={(r,b,s,t):group[q,v|(b*mask),r]["values"][cd.method(r,b,s,t)][j]
               for r,b,s,t in product(range(2),repeat=4)}
            data[site,metric].update(cd.split_effect(y))
            data[site,metric]["pairs"]+=1
    return data


def score(group,direction):
    rows={(v,q):group[q,v,direction] for q,v in product(range(4),range(16))}
    results={}
    for key in cd.METHODS:
        item=Counter()
        valid={}
        for index,r in rows.items():
            hit=r["pred"][key]==r["gold"]
            valid[index]=hit
            base=r["pred"]["B"]==r["gold"]
            item.update(dict(applied=r["active"][key],correct=int(hit),fixed=int(hit and not base),
                        lost=int(base and not hit),old_lost=int(base and not hit and not r["proposal"])))
        for left,right,j in EDGES:
            assert all((rows[left,q]["gold"]!=rows[right,q]["gold"])==(j==q) for q in range(4))
            item["edits"]+=int(all(valid[left,q] and valid[right,q] for q in range(4)))
            item["flips"]+=sum(rows[left,q]["pred"][key]!=rows[right,q]["pred"][key] for q in range(4) if q!=j)
        results[key]=item
        assert item["correct"]==results["B"]["correct"]+item["fixed"]-item["lost"]
        assert item["applied"]>=item["fixed"]+item["lost"]
    if not direction:
        assert results["G"]==results["GM"] and results["GF"]==results["GMF"]
    return results


@lru_cache(maxsize=1)
def samples():
    rng=random.Random(SEED)
    return [bytes(rng.choices(range(48),k=48)) for _ in range(REPS)]


def interval(sequence):
    assert len(sequence)==48 and all(map(math.isfinite,sequence))
    avg=math.fsum(sequence)/48
    if min(sequence)==max(sequence):
        return avg,avg,avg
    ranked=sorted(sum(map(sequence.__getitem__,indices)) for indices in samples())
    return avg,ranked[math.ceil(REPS*.025)-1]/48,ranked[math.ceil(REPS*.975)-1]/48


def tables(blocks):
    history=defaultdict(Counter)
    behavior=defaultdict(Counter)
    bank=d.bank()
    for (i,c),group in blocks.items():
        code,timing,_=d.GRID[c]
        assert timing=="before"
        for (place,outcome),values in effects(group,int(bank[i]["order"][0])).items():
            history[code,place,outcome,i].update(values)
        for r in (0,1):
            for name,counts in score(group,r).items():
                behavior[code,r,name,i].update(counts)
    summary,actions,paired,per=[],[],[],[]
    for code,place,outcome in product(d.WORDS,("peer","self"),("margin","choice")):
        header=dict(code=code,place=place,outcome=outcome)
        entries=[history[code,place,outcome,i] for i in range(48)]
        size=48 if place=="peer" else 16
        assert all(item["pairs"]==size for item in entries)
        for i,t in enumerate(entries):
            per.append(dict(**header,index=i,pairs=size,**{k:round(t[k]/size,10) for k in sorted(t) if k!="pairs"}))
        for term in sorted(set(entries[0])-{"pairs"}):
            sequence=tuple(t[term]/size for t in entries)
            mean,lo,hi=interval(sequence)
            summary.append(dict(**header,term=term,histories=48,pairs=size*48,
                        mean=round(mean,9),low=round(lo,9),high=round(hi,9),
                        positive=sum(t>0 for t in sequence),negative=sum(t<0 for t in sequence)))
    previous={(r["code"],r["term"]):int(r["count"]) for r in p.read_csv(p.OUT/"rule_g2_summary.csv")
              if r["timing"]=="before" and r["task"]=="multi" and r["term"] in ("normal","reverse")}
    for code,r in product(d.WORDS,(0,1)):
        for name in cd.METHODS:
            total=Counter()
            for i in range(48):
                total.update(behavior[code,r,name,i])
            assert 0<=total["edits"]<=3072 and 0<=total["flips"]<=9216
            if name=="B":
                assert total["correct"]==previous[code,"reverse" if r else "normal"]
            actions.append(dict(code=code,r=r,method=name,questions=6144,edges=3072,unrelated=9216,**total))
        for key in cd.PAIRS:
            a,b=key.split("-")
            deltas=[behavior[code,r,a,i]["edits"]-behavior[code,r,b,i]["edits"] for i in range(48)]
            mean,lo,hi=interval(deltas)
            assert math.isclose(mean*48,sum(deltas),abs_tol=1.e-9)
            paired.append(dict(code=code,r=r,contrast=key,delta=sum(deltas),denominator=3072,
                          pp=round(100*mean/64,6),low=round(100*lo/64,6),high=round(100*hi/64,6)))
    assert len(summary)==96 and len(per)==384 and len(actions)==32 and len(paired)==28
    return dict(summary=summary,histories=per,actions=actions,paired=paired)


def interpret(summary):
    t={row["term"]:row for row in summary if (row["code"],row["place"],row["outcome"])==("ar","peer","margin")}
    direction=t["donor"]["low"]>0
    consistent=all(t[k]["low"]>0 for k in ("v00","v10")) and all(t[k]["high"]<0 for k in ("v01","v11"))
    return dict(exploratory=True,seed=SEED,reps=REPS,donor_positive=direction,
                both_receivers_follow_donor=direction and consistent)


def run(write):
    blocks,checks=read()
    data=tables(blocks)
    result=dict(**checks,**interpret(data["summary"]))
    for name,values in data.items():
        p.export(p.OUT/f"carrier_g2_{name}.csv",p.csv_bytes(values),write)
    p.export(p.OUT/"carrier_g2_check.json",p.json_bytes(result),write)
    print("First-verdict value substitution",result)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",choices=["g2"],default="g2")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    run(args.write)
