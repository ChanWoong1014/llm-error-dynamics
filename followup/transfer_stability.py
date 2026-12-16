"""Post-hoc sensitivity of the V96 point estimates to excluding shared histories.

No interval is recomputed. Each exclusion removes the same input histories for
every model, task, prompt and method. We do not add a new decision criterion.
"""
from itertools import combinations

from transfer_rows import one,rows


def margins():
    # Positive is favorable. For damage and switches, zero also passes.
    answer={}
    for model in ("g2","q15"):
        for task in ("color","location"):
            def read(method):
                keys=dict(domain=task,code="ab",rule=1,method=method)
                unit=sorted(rows("cross.histories",model,**keys),key=lambda row:int(row["index"]))
                assert [int(r["index"]) for r in unit]==list(range(96))
                assert all((r["questions"],r["edges"],r["unrelated"])==("128","64","192") for r in unit)
                summary=one("cross.summary",model,**keys)
                for field in ("questions","edges","unrelated","correct","edits","lost","switch"):
                    assert sum(int(r[field]) for r in unit)==int(summary[field])
                return unit

            x=read("N_X")
            compare={"B":["edits","correct"],"J":["edits","correct","lost","switch"]}
            if model=="q15":
                compare.update(R_X=["edits"],N_U=["edits"])
            for other,metrics in compare.items():
                baseline=read(other)
                for metric in metrics:
                    strict=metric not in ("lost","switch")
                    v=[(int(a[metric])-int(b[metric]))*(1 if strict else -1)
                       for a,b in zip(x,baseline,strict=True)]
                    assert sum(v)>=int(strict)
                    answer[model,task,other,metric]=(int(strict),v)
    assert len(answer)==28 and sum(s for s,_ in answer.values())==20
    return answer


def failure(values,required):
    # Excluding the k largest margins leaves the smallest possible sum.
    # Keep at least one unit. An unattainable failure is represented by None.
    order=sorted(range(len(values)),key=values.__getitem__,reverse=True)
    remain=sum(values)
    for k,i in enumerate(order):
        if remain<required:
            return k
        remain-=values[i]
    return None


def audit(source,size):
    assert size in (1,3)
    n=96//size
    columns={k:(r,[sum(v[i:i+size]) for i in range(0,96,size)]) for k,(r,v) in source.items()}
    assert all(len(v)==n for _,v in columns.values())
    all_met=[i for i in range(n) if all(v[i]>=r for r,v in columns.values())]
    reversed_at=[i for i in range(n) if any(v[i]<0 for _,v in columns.values())]
    possible=[(failure(v,r),k) for k,(r,v) in columns.items()]
    first=min((j,k) for j,k in possible if j is not None)
    assert first[1]==("g2","color","J","lost")
    target=sorted(columns[first[1]][1],reverse=True)
    k=first[0]
    assert (sum(target),sum(target[k-1:]),sum(target[k:]))==(288,2 if size==1 else 5,-1)
    # Confirm the optimum without sorting, by a separate minimum-sum DP
    # for each possible number of retained units in each comparison.
    minimum=n
    for r,v in columns.values():
        best=[0]+[float("inf")]*n
        for i,x in enumerate(v):
            for retain in range(i+1,0,-1):
                best[retain]=min(best[retain],best[retain-1]+x)
        minimum=min([minimum]+[n-j for j in range(1,n+1) if best[j]<r])
    assert minimum==first[0]
    return len(all_met),reversed_at,minimum


def report():
    for v in ((-1,1,1,4),(-2,-1,2,4),(0,0,0),(1,1,1),(5,),(-1,)):
        for req in (0,1):
            brute=[len(v)-j for j in range(1,len(v)+1)
                   if any(sum(s)<req for s in combinations(v,j))]
            assert failure(v,req)==min(brute,default=None)
    d=margins()
    bad={(model,task,alt,metric,i):v for (model,task,alt,metric),(_,series) in d.items()
         for i,v in enumerate(series) if v<0}
    assert {key for key in bad if key[0]=="q15"}=={
        ("q15",task,"J","switch",i) for task,i in (("color",67),("color",86),("location",86))}
    assert [bad["q15",task,"J","switch",i] for task,i in
            (("color",67),("color",86),("location",86))]==[-15,-7,-9]
    assert bad["g2","color","J","edits",54]==-64
    h=audit(d,1)
    c=audit(d,3)
    assert h==(66,[54,67,86],37) and c==(31,[18],22)
    return {"JointHistories":h[0],"JointCycles":c[0],"ReversedHistories":len(h[1]),
            "DropHistories":h[2],"DropCycles":c[2]}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the sensitivity check")
    print(report())
