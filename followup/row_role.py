"""Exploratory crossing of target and forced row within equal-word blocks."""
import argparse
from collections import Counter
from itertools import combinations

import panel as p
import offset_data as d
import offset_stats as m
from offset_cases import success_cells


def block(a,b,c,d):
    """a = aa, b = ab, c = ba, d = bb. Both queries see the same verdicts."""
    assert {a,b,c,d}<={False,True}
    return dict(aa=a,ab=b,ba=c,bb=d,left=a-b,right=d-c,owner=a-b+d-c,earlier=a-b+c-d,
                owner_wins=(a and not b)+(d and not c),other_wins=(b and not a)+(c and not d),
                earlier_wins=(a and not b)+(c and not d),later_wins=(b and not a)+(d and not c))


def history(h,records):
    order=[int(q) for q in h["order"]]
    assert sorted(order)==list(range(4))
    groups={k:Counter() for k in ("all","0","1")}
    hits={key:{} for key in ("O","OF","OL","US")}
    changed=Counter()
    for s in range(16):
        bits="".join(format(s,"04b")[i] for i in order)
        grid={}
        for owner,q in enumerate(order):
            row=records[s,q]
            assert row["bits"]==bits
            gold=int(h["colors"][2*q+int(bits[owner])])
            choices=[j for j,word in enumerate(bits) if word==bits[owner]]
            for j in choices:
                grid[owner,j]=m.answer(row,"R"+str(j))[0]==gold
            hits["US"][s,q]=any(grid[owner,j] for j in choices)
            for name,j in (("O",owner),("OF",choices[0]),("OL",choices[-1])):
                hits[name][s,q]=grid[owner,j]
                changed[name]+=int(j!=owner)
        for left,right in combinations(range(4),2):
            if bits[left]!=bits[right]:
                continue
            values=block(grid[left,left],grid[left,right],grid[right,left],grid[right,right])
            for g in ("all",bits[left]):
                groups[g].update(values)
                groups[g]["blocks"]+=1
    for group,c in groups.items():
        assert c["blocks"]==(48 if group=="all" else 24)
        assert c["owner"]==c["owner_wins"]-c["other_wins"]==c["left"]+c["right"]
        assert c["earlier"]==c["earlier_wins"]-c["later_wins"]==c["left"]-c["right"]
    # In each of 14 mixed states two targets move. In each uniform state three move.
    assert changed["OF"]==changed["OL"]==34
    ans={}
    for method,ok in hits.items():
        ans[method]=dict(correct=sum(ok.values()),edits=len(success_cells(ok)),moves=changed[method],
                         fixed=sum(ok[key] and not ref for key,ref in hits["O"].items()),
                         lost=sum(ref and not ok[key] for key,ref in hits["O"].items()))
    for name in ("O","OF","OL"):
        assert all(ans[name][k]<=ans["US"][k] for k in ("correct","edits"))
        assert ans[name]["correct"]==ans["O"]["correct"]+ans[name]["fixed"]-ans[name]["lost"]
    return groups,ans


def estimate(seq,n):
    assert len(seq)==48
    lo,hi=m.interval(tuple(seq))
    def percent(v):
        return round(100*v/n,6)
    return dict(denominator=n,delta=sum(seq),pp=percent(sum(seq)),low=percent(lo),high=percent(hi),
                pos=sum(v>0 for v in seq),neg=sum(v<0 for v in seq))


def collect(tag,rows,totals):
    assert len(rows)==48
    cross,oracle=[],[]
    for group in ("all","0","1"):
        members=[g[group] for g,_ in rows]
        stats=Counter()
        for one in members:
            stats.update(one)
        fields="blocks aa ab ba bb owner_wins other_wins earlier_wins later_wins".split()
        for term in ("left","right","owner","earlier"):
            n=stats["blocks"]*(1 if term in ("left","right") else 2)
            cross.append(dict(tag=tag,group=group,term=term,**{k:stats[k] for k in fields},
                              **estimate([one[term] for one in members],n)))
    for metric,n in (("correct",3072),("edits",1536)):
        numbers={name:sum(r[name][metric] for _,r in rows) for name in ("O","OF","OL","US")}
        for name in ("O","US"):
            assert numbers[name]==int(totals[name][metric])
        for a,b in (("OF","O"),("OL","O"),("OF","OL")):
            seq=[v[a][metric]-v[b][metric] for _,v in rows]
            wins=sum(v[a]["fixed"] for _,v in rows) if metric=="correct" and b=="O" else ""
            loss=sum(v[a]["lost"] for _,v in rows) if metric=="correct" and b=="O" else ""
            oracle.append(dict(tag=tag,metric=metric,contrast=a+"-"+b,**numbers,
                               wins_over_owner=wins,loss_to_owner=loss,**estimate(seq,n)))
    return cross,oracle


def run(tag,write):
    stem="offset_"+tag+"_"
    records=m.evidence(tag,d.freeze(tag))
    rows=[history(h,s) for h,s in zip(d.bank(),records,strict=True)]
    totals={x["method"]:x for x in p.read_csv(p.OUT/(stem+"summary.csv"))}
    cross,oracle=collect(tag,rows,totals)
    for suffix,data in (("roles",cross),("targets",oracle)):
        p.export(p.OUT/(stem+suffix+".csv"),p.csv_bytes(data),write)
    print(tag,"matched same-label blocks and forced owner controls",
          [(r["term"],r["delta"],r["low"],r["high"]) for r in cross[:4]])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=p.HEADS,required=True)
    ap.add_argument("--write",action="store_true")
    options=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(options.tag,options.write)
