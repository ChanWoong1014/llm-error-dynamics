"""Post-hoc replay of the C48 use flags across two answer contexts.

Only the yes/no choice to intervene is moved. Inputs, scores, selected row,
answer format and grading stay with the receiving context.
"""
import argparse
from collections import Counter
from itertools import product
import math

import confirm_stats as c
import panel as p
from wording import impact
from prefix_stats import interval

FORMS=("fixed","free")
MODES=("B","C","F","G","GF")
COMPARISONS=("G-C","GF-G","GF-F","G-B")


def outcomes(y,gold):
    hits=[x==k for x,k in zip(y,gold,strict=True)]
    assert len(hits)==64
    states=[all(hits[i:i+4]) for i in range(0,64,4)]
    edges=[states[a] and states[b] for a,b in c.EDGES]
    return dict(correct=sum(hits),edits=sum(edges),invalid=y.count(-1)),edges


def controls(fixed,free):
    # Post-hoc controls. Match the per-history count, not the questions.
    budget=sum(int(r["G_use"]) for r in fixed)
    yes=[]
    for k,r in enumerate(free):
        j=int(r["picks"][0])
        if r["bits"][j]!="1":
            continue
        logits=[float(r[f"e0_{i}"]) for i in range(4)]
        peak=1/math.fsum(math.exp(x-logits[j]) for x in logits)
        assert (peak>.95)==bool(int(r["G_use"]))
        yes.append((-peak,k))
    assert len(yes)>=budget
    yes.sort()
    top={j for _,j in yes[:budget]}
    all_yes={j for _,j in yes}
    tied=int(0<budget<len(yes) and yes[budget-1][0]==yes[budget][0])
    return dict(matched=[int(j in top) for j in range(len(free))],
                approval=[int(j in all_yes) for j in range(len(free))]),tied


def calculate():
    data={k:c.evidence(k) for k in FORMS}
    reported={}
    for k in FORMS:
        for row in p.read_csv(p.OUT/f"confirm_{k}_histories.csv"):
            reported[int(row["index"]),row["scoring"],row["method"]]=row
    diff=Counter()
    detail=[]
    for i in range(48):
        fixed,free=[data[k][i] for k in FORMS]
        for a,b in zip(fixed,free,strict=True):
            assert all(a[k]==b[k] for k in ("b","query","gold","bits"))
            x,y=a["G_use"]=="1",b["G_use"]=="1"
            assert a["GF_use"]==a["G_use"] and b["GF_use"]==b["G_use"]
            diff["fixed_only"]+=int(x and not y)
            diff["free_only"]+=int(y and not x)
            diff["both"]+=int(x and y)
            diff["neither"]+=int(not (x or y))
            diff["same_pick_switch"]+=int(x!=y and a["picks"][0]==b["picks"][0])
            diff["same_label_switch"]+=int(x!=y and a["bits"][int(a["picks"][0])]==b["bits"][int(b["picks"][0])])
            diff["rejected_switch"]+=int(x!=y and not b["own"])
            diff["picked_different"]+=int(a["picks"][0]!=b["picks"][0])
        other,tie=controls(fixed,free)
        diff["budget_tie_histories"]+=tie
        diff["both_matched_and_fixed"]+=sum(x and int(r["G_use"]) for r,x in zip(fixed,other["matched"]))
        for scoring in ("fixed","lead","strict"):
            rx="fixed" if scoring=="fixed" else "free"
            rows=data[rx][i]
            gold=[r["gold"] for r in rows]
            pred={m:[c.result(r,m,rx=="free",scoring=="strict") for r in rows] for m in MODES}
            for policy in (*FORMS,*(other if rx=="free" else ())):
                use=other[policy] if policy in other else [int(r["G_use"]) for r in data[policy][i]]
                record=dict(index=i,scoring=scoring,policy=policy,applied=sum(use))
                edge={}
                for m in MODES:
                    if m in ("G","GF"):
                        dest="C" if m=="G" else "F"
                        y=[pred[dest if flag else "B"][j] for j,flag in enumerate(use)]
                    else:
                        y=pred[m]
                    result,edge[m]=outcomes(y,gold)
                    result["fixed"]=sum(v==z and w!=z for v,z,w in zip(y,gold,pred["B"]))
                    result["lost"]=sum(v!=z and w==z for v,z,w in zip(y,gold,pred["B"]))
                    result["loss0"]=sum(v!=z and w==z and not r["own"]
                                        for v,z,w,r in zip(y,gold,pred["B"],rows))
                    if rx==policy:
                        assert y==pred[m]
                        assert all(int(reported[i,scoring,m][k])==v for k,v in result.items())
                    record.update({m+"_"+k:v for k,v in result.items()})
                for pair in COMPARISONS:
                    a,b=pair.split("-")
                    record[pair+"_win"]=sum(x and not y for x,y in zip(edge[a],edge[b]))
                    record[pair+"_loss"]=sum(y and not x for x,y in zip(edge[a],edge[b]))
                detail.append(record)
    assert sum(diff[k] for k in ("fixed_only","free_only","both","neither"))==3072
    totals=[]
    buckets={}
    for scoring,choice in product(("fixed","lead","strict"),(*FORMS,"matched","approval")):
        if scoring=="fixed" and choice not in FORMS:
            continue
        subset=[r for r in detail if r["scoring"]==scoring and r["policy"]==choice]
        assert [r["index"] for r in subset]==list(range(48))
        buckets[scoring,choice]=subset
        terms={k:sum(r[k] for r in subset) for k in list(subset[0])[3:]}
        totals.append(dict(scoring=scoring,policy=choice,hybrid=choice not in FORMS or (scoring=="fixed")!=(choice=="fixed"),**terms))
    comparison=[]
    for score,pair,(metric,size) in product(("lead","strict"),COMPARISONS,(("edits",32),("correct",64))):
        a,b=pair.split("-")
        parts=[]
        for i in range(48):
            cells=[buckets[k][i] for k in product(("fixed",score),FORMS)]
            parts.append(impact([z[a+"_"+metric]-z[b+"_"+metric] for z in cells]))
        for key in ("total","choice","response"):
            seq=tuple(z[key] for z in parts)
            delta=interval(seq,size*2).copy()
            comparison.append(dict(scoring=score,contrast=pair,metric=metric,component=key,
                                   estimate=delta.pop("delta")/2,denominator=delta.pop("n")//2,**delta))
    policy=[]
    for score,m,(before,after),(metric,size) in product(("lead","strict"),("G","GF"),
            (("free","fixed"),("matched","fixed"),("approval","fixed"),("free","approval"),("free","matched")),
            (("edits",32),("correct",64),("lost",64),("loss0",32))):
        pairs=zip(buckets[score,after],buckets[score,before],strict=True)
        col=m+"_"+metric
        seq=tuple(a[col]-b[col] for a,b in pairs)
        policy.append(dict(scoring=score,method=m,contrast=after+"-"+before,metric=metric,**interval(seq,size)))
    return dict(changes=[dict(diff)],histories=detail,cells=totals,paired=comparison,policy=policy)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    opt=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions on")
    for name,rows in calculate().items():
        p.export(p.OUT/f"context_{name}.csv",p.csv_bytes(rows),opt.write)
    print("Checked 48 paired histories, ten cells, 48 descriptive contrasts and 80 policy replays")
