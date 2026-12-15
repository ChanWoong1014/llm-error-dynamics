"""Independent count from native row scores. No imports from gate_stats."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import math

import panel as p


def audit(tag,code):
    stem=f"gate_{tag}_{code}"
    table={r["method"]:r for r in p.read_csv(p.OUT/(stem+"_summary.csv")) if r["group"]=="all"}
    bank=p.histories()
    hits=defaultdict(Counter)
    successes={key:set() for key in ["B","C","G","U","F","D","X","P","H","A","R","GF"]}
    decisions=Counter()
    applied=Counter()
    evidence=defaultdict(Counter)
    seen=set()
    for row in p.read_csv(p.OUT/(stem+".csv")):
        i,q,b=[int(row[k]) for k in ("index","q","state")]
        assert (i,q,b) not in seen
        seen.add((i,q,b))
        h=bank[i]
        own=(b>>(3-q))&1
        gold=int(h["colors"][2*q+own])
        e=[float(row[f"e{k}"]) for k in range(4)]
        j=max(range(4),key=e.__getitem__)
        # Equivalent threshold using odds against the three alternatives.
        high=19*math.fsum(math.exp(v-e[j]) for k,v in enumerate(e) if k!=j)<1
        positive=row["bits"][j]=="1"
        which=int(h["order"][j])
        assert positive==bool(b>>(3-which)&1)
        flags={"G":positive and high,"A":positive,"H":high,"R":high and not positive,"GF":positive and high}
        correct={}
        for rule in successes:
            selected=rule
            if rule in flags:
                selected=("F" if rule=="GF" else "C") if flags[rule] else "B"
            applied[rule]+=selected!="B"
            yes=all(float(row[f"{selected}{k}"])<float(row[f"{selected}{gold}"]) for k in range(gold))
            yes &= all(float(row[f"{selected}{k}"])<=float(row[f"{selected}{gold}"]) for k in range(gold+1,8))
            correct[rule]=yes
            if yes:
                hits[rule][i,b]+=1
        relation="target" if q==which else "same" if own==positive else "opposite"
        a=evidence[own,relation,int(high)]
        a["n"]+=1
        a["use"]+=flags["G"]
        for k in ("B","C","G"):
            a[k]+=correct[k]
            a[k+"_fixed"]+=int(correct[k] and not correct["B"])
            a[k+"_lost"]+=int(not correct[k] and correct["B"])
        for k in successes:
            decisions[k,"correct"]+=correct[k]
            decisions[k,"loss"+str(own)]+=int(correct["B"] and not correct[k])
            decisions[k,"fix"+str(own)]+=int(not correct["B"] and correct[k])
    assert len(seen)==6144
    for key in successes:
        y=hits[key]
        complete={(i,b) for (i,b),n in y.items() if n==4}
        for a,b in combinations(range(16),2):
            if (a^b).bit_count()==1:
                successes[key].update((i,a,b) for i in range(96) if (i,a) in complete and (i,b) in complete)
        expected=dict(correct=decisions[key,"correct"],applied=applied[key],states=len(complete),
                      edits=len(successes[key]),edit_fix=len(successes[key]-successes["B"]),
                      edit_loss=len(successes["B"]-successes[key]))
        for name in ("loss0","loss1","fix0","fix1"):
            expected[name]=decisions[key,name]
        for k,v in expected.items():
            if v!=int(table[key][k]):
                raise ValueError((stem,key,k,v,table[key][k]))
    keys=["n","use","B","C","G","C_fixed","G_fixed","C_lost","G_lost"]
    return [dict(tag=tag,code=code,own=o,relation=r,high=h,**{k:x[k] for k in keys})
            for (o,r,h),x in sorted(evidence.items())]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel",nargs=2)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    for tag,style in [tuple(a.panel)] if a.panel else p.PANELS:
        if (tag,style) not in p.PANELS:
            raise ValueError("unknown panel")
        out=audit(tag,style)
        p.export(p.OUT/f"gate_{tag}_{style}_sources.csv",p.csv_bytes(out),a.write)
        print(tag,style,"12 rules exactly matched, including edits and losses")
