"""Verify single-pass results and evaluate held-out generation by history."""
import argparse
import json
import math
import random
from collections import Counter,defaultdict
from functools import lru_cache

import panel as p
import confirm_data as d

EDGES=[(a,b) for a in range(16) for b in range(a+1,16) if (a^b).bit_count()==1]
SEED=610377
REPS=20000


def evidence(task):
    path=p.OUT/f"confirm_{task}.csv"
    info=json.loads(path.with_suffix(".json").read_bytes())
    cfg=info["config"]
    assert p.filehash(path)==info["sha"] and p.fingerprint(cfg)==info["stamp"]
    assert cfg["tag"]=="g2" and cfg["manifest"]==p.manifest("g2")[1]
    assert cfg["task"]==task and cfg["methods"]==d.TASKS[task] and cfg["locators"]==d.sites()[0]
    assert info["relative"]<.012
    for z,sha in cfg["sources"].items():
        assert (p.ROOT/z).resolve().is_relative_to(p.ROOT)
        assert p.filehash(p.ROOT/z)==sha,z
    bank=p.histories() if task=="repeat" else d.bank()
    assert cfg["panels"]==bank
    if task=="repeat":
        assert cfg["reference"]==p.filehash(p.OUT/"gate_g2_ar.csv")
    buckets=defaultdict(list)
    seen=set()
    for row in p.read_csv(path):
        i,q,b=map(int,[row["index"],row["q"],row["state"]])
        assert 0<=i<len(bank) and 0<=q<4 and 0<=b<16
        assert (i,q,b) not in seen
        seen.add((i,q,b))
        h=bank[i]
        bits=format(b,"04b")
        assert row["bits"]=="".join(bits[int(k)] for k in h["order"])
        row.update(i=i,b=b,query=q,own=int(bits[q]),gold=int(h["colors"][2*q+int(bits[q])]))
        buckets[i].append(row)
    assert len(seen)==len(bank)*64
    return [sorted(buckets[i],key=lambda r:(r["b"],r["query"])) for i in range(len(bank))]


def result(row,method,free,strict=False):
    if free:
        return int(row[method+("_strict" if strict else "_choice")])
    scores=[float(row[f"{method}_{j}"]) for j in range(8)]
    assert all(map(math.isfinite,scores))
    return scores.index(max(scores))


def selection(row):
    labels=row["bits"]
    e=[[float(row[f"e{i}_{j}"]) for j in range(4)] for i in range(3)]
    assert all(math.isfinite(x) for array in e for x in array)
    idx=[x.index(max(x)) for x in e]
    assert row["picks"]==p.digits(idx)
    j=idx[0]
    g=labels[j]=="1" and 19*math.fsum(math.exp(x-e[0][j]) for k,x in enumerate(e[0]) if k!=j)<1
    f=labels.index(labels[j])
    n=sum(labels[k]=="1" for k in idx[1:])
    use=dict(G=g,GF=g,V=g and n>=1,V2=g and n==2,B=False)
    return j,f,use


def check_rows(rows,task):
    mismatches=Counter()
    free=task=="free"
    for r in rows:
        j,f,use=selection(r)
        for mode in d.TASKS[task]:
            dest=f if mode in ("F","GF","V","V2") else j
            assert int(r[mode+"_to"])==dest
            assert int(r[mode+"_use"])==int(use.get(mode,True))
            if mode in ("E","S"):
                source=int(r[mode+"_source"])
                donor=rows[source*4+r["query"]]
                assert donor["b"]==source and donor["query"]==r["query"]
                prefix=str(int(r["bits"][j])^int(mode=="E"))*j
                assert donor["bits"]==prefix+r["bits"][j:]
                if source==r["b"]:
                    assert all(r[f"C_{k}"]==r[f"{mode}_{k}"] for k in range(8))
            if task=="repeat" or mode not in ("G","GF","V","V2"):
                continue
            ref=("C" if mode=="G" else "F") if use[mode] else "B"
            if free:
                mismatches["ids"]+=int(r[mode+"_ids"]!=r[ref+"_ids"])
                assert (-1<=int(r[mode+"_strict"])<8 and -1<=int(r[mode+"_choice"])<8)
            else:
                mismatches["logits"]+=int(any(r[f"{mode}_{k}"]!=r[f"{ref}_{k}"] for k in range(8)))
            mismatches["choices"]+=int(result(r,mode,free)!=result(r,ref,free))
    return mismatches


def verify_repeat(banks):
    old={r["input_sha"]:r for r in p.read_csv(p.OUT/"gate_g2_ar.csv")}
    assert len(old)==6144
    peak=early=0.
    actions=changed=unequal=different=0
    for rows in banks:
        check_rows(rows,"repeat")
        for r in rows:
            prior=old.pop(r["input_sha"])
            assert (r["index"],r["state"],r["q"])==(prior["index"],prior["state"],prior["q"])
            e=[float(prior["e"+str(j)]) for j in range(4)]
            early=max(early,max(abs(float(r[f"e0_{k}"])-e[k]) for k in range(4)))
            j=e.index(max(e))
            use=prior["bits"][j]=="1" and 1/sum(math.exp(x-e[j]) for x in e)>.95
            actions+=int(r["G_use"])
            changed+=int(use!=bool(int(r["G_use"])))
            original=[float(prior[("C" if use else "B")+str(k)]) for k in range(8)]
            direct=[float(r[f"G_{k}"]) for k in range(8)]
            different+=int(original!=direct)
            unequal+=int(original.index(max(original))!=direct.index(max(direct)))
            peak=max(peak,max(abs(x-y) for x,y in zip(original,direct)))
    assert not old
    return dict(samples=6144,applied=actions,changed_gate=changed,changed_choice=unequal,
                nonidentical_rows=different,peak_logit=peak,peak_early=early)

def by_rule(rows,task,strict=False):
    free=task=="free"
    out={}
    passed={}
    for m in d.TASKS[task]:
        y=[result(r,m,free,strict) for r in rows]
        passed[m]=[v==r["gold"] for v,r in zip(y,rows)]
        correct=passed[m]
        base=passed["B"]
        good=[all(correct[4*a:4*a+4]) for a in range(16)]
        out[m]=dict(applied=sum(int(r[m+"_use"]) for r in rows),
                    correct=sum(correct),states=sum(good),edits=sum(good[a] and good[b] for a,b in EDGES),
                    invalid=y.count(-1),fixed=sum(v and not w for v,w in zip(correct,base)),
                    lost=sum(w and not v for v,w in zip(correct,base)))
        for own in (0,1):
            cells=[k for k,r in enumerate(rows) if r["own"]==own]
            out[m]["fix"+str(own)]=sum(correct[k] and not base[k] for k in cells)
            out[m]["loss"+str(own)]=sum(base[k] and not correct[k] for k in cells)
        assert out[m]["correct"]==sum(base)+out[m]["fixed"]-out[m]["lost"]
    return out


@lru_cache(maxsize=1)
def draws():
    rng=random.Random(SEED)
    return [bytes(rng.choices(range(48),k=48)) for _ in range(REPS)]


def summary(hist):
    assert len(hist)==48
    counts=[]
    contrasts=[]
    for rule in hist[0]:
        counts.append(dict(method=rule,n=3072,edges=1536,
                           **{k:sum(x[rule][k] for x in hist) for k in hist[0][rule]}))
    for a,b in [("GF","G"),("GF","B"),("GF","F"),("F","C"),("G","C"),("G","B"),("V","GF"),("V2","GF"),
                ("E","C"),("F","E"),("S","C"),("E","S")]:
        if a not in hist[0] or b not in hist[0]:
            continue
        for key,size in [("edits",32),("loss0",32),("correct",64)]:
            seq=[x[a][key]-x[b][key] for x in hist]
            if min(seq)==max(seq):
                lo=hi=sum(seq)
            else:
                samples=sorted(sum(map(seq.__getitem__,ids)) for ids in draws())
                lo=samples[math.ceil(.025*REPS)-1]
                hi=samples[math.ceil(.975*REPS)-1]
            def pp(x):
                return round(x*100/(size*48),6)
            contrasts.append(dict(method=a,reference=b,metric=key,delta=sum(seq),pp=pp(sum(seq)),lo=pp(lo),
                                  hi=pp(hi),pos=sum(x>0 for x in seq),neg=sum(x<0 for x in seq)))
    return counts,contrasts


def run(task,write):
    banks=evidence(task)
    if task=="repeat":
        result=verify_repeat(banks)
        p.export(p.OUT/"confirm_repeat_check.json",p.json_bytes(result),write)
        print("repeat",result)
        return
    total=Counter()
    for rows in banks:
        total.update(check_rows(rows,task))
    table=[]
    pairs=[]
    stories=[]
    for scoring in ["lead","strict"] if task=="free" else ["fixed"]:
        hist=[by_rule(rows,task,scoring=="strict") for rows in banks]
        counts,comparisons=summary(hist)
        table.extend(dict(scoring=scoring,**r) for r in counts)
        pairs.extend(dict(scoring=scoring,**r) for r in comparisons)
        for i,record in enumerate(hist):
            stories.extend(dict(scoring=scoring,index=i,method=m,**rec) for m,rec in record.items())
    for name,rows in (("summary",table),("paired",pairs),("histories",stories)):
        p.export(p.OUT/f"confirm_{task}_{name}.csv",p.csv_bytes(rows),write)
    info=dict(cohort=task,questions=3072,direct_gate_checks=4*3072,
              mismatches=dict(total),seed=SEED,replicates=REPS)
    p.export(p.OUT/f"confirm_{task}_check.json",p.json_bytes(info),write)
    print(task,[(r["scoring"],r["method"],r["edits"]) for r in table],dict(total),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task",choices=list(d.TASKS))
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    for task in [args.task] if args.task else d.TASKS:
        run(task,args.write)
