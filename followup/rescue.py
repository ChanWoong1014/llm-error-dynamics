"""Within H96: Do fixes rescue the very errors induced by averaging?

The subsets are selected by B and M outcomes. Counts are descriptive,
not an independent test of the correction or a mediation analysis.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product
import cancellation_core as cc
import orbit_ci as ci
import orbit_core as oc
import orbit_data as d
import orbit_metrics as m
import orbit_read as reader
import orbit_stats as comparison
from online_text import decision
import panel as p

POLICIES=("B","M","F","TB","TC","T","S")
GROUPS=("all","born","born_clean","born_wrong","removed","both_switch","neither")
PANELS=("summary","paired","pairs","endpoints","slices")


def recovery(out,gold):
    pairs=defaultdict(Counter)
    ends=defaultdict(Counter)
    for j,x in product((1,2,3),range(8)):
        k=(j,x),(j,x+8)
        g=gold[k[0]]
        assert g==gold[k[1]]
        ans={method:tuple(cc.top(out[method][u]) for u in k) for method in POLICIES}
        before,after=ans["B"],ans["M"]
        a,b=(int(u!=v) for u,v in (before,after))
        groups=["all"]
        if b and not a:
            groups+=["born","born_clean" if before[0]==g else "born_wrong"]
        elif a and not b:
            groups.append("removed")
        else:
            groups.append("both_switch" if a else "neither")
        for method,(u,v) in ans.items():
            for name in groups:
                pairs[name,method].update(dict(n=1,both=int(u==v==g),stable_wrong=int(u==v!=g),
                    switch=int(u!=v),one=int((u==g)!=(v==g)),neither=int(u!=g and v!=g)))
            for old,mid,new in zip(before,after,(u,v),strict=True):
                group=str(int(old==g))+str(int(mid==g))
                ends[group,method].update(n=1,right=int(new==g),wrong=int(new!=g),
                                         same_base=int(new==old),same_mid=int(new==mid))
    for method in POLICIES:
        for name in GROUPS:
            pairs[name,method].update(dict.fromkeys(("n","both","stable_wrong","switch","one","neither"),0))
        for name in ("00","01","10","11"):
            ends[name,method].update(dict.fromkeys(("n","right","wrong","same_base","same_mid"),0))
        assert sum(ends[name,method]["n"] for name in ("00","01","10","11"))==48
        assert pairs["all",method]["n"]==24
        for name in GROUPS:
            z=pairs[name,method]
            assert z["n"]==z["both"]+z["stable_wrong"]+z["switch"]==z["both"]+z["one"]+z["neither"]
            if name=="born":
                assert all(z[t]==pairs["born_clean",method][t]+pairs["born_wrong",method][t] for t in z)
    return pairs,ends


def guarded(rows,early):
    out={}
    accepted=0
    n=0
    for key in m.POINTS:
        j,x=key
        states=m.same_design(early[key],x,m.SELECT)
        z=decision(rows[key][0]["F"],[rows[j,u][0]["F"] for u in states])
        scores=z["answer_scores"] if z["unanimous"] else rows[key][0]["F"]
        assert cc.top(scores)==z["S"]
        accepted+=z["unanimous"]
        n+=z["S"]!=z["F"]
        out[key]=scores
    return out,accepted,n


def assess(rows,small,other,gold,with_m):
    out,early,_,_=m.predict(rows,other,small,with_m)
    names=("B","F","T","S")
    out["S"],unanimous,changed=guarded(rows,early)
    a={k:out[k] for k in names}
    z=oc.counts(a,early,gold,False)
    assert z["S"]["vs_F_fix"]<=z["T"]["vs_F_fix"] and z["S"]["vs_F_lose"]<=z["T"]["vs_F_lose"]
    assert 0<=changed<=unanimous<=64
    assert all(cc.top(out["S"][k]) in (cc.top(out["F"][k]),cc.top(out["T"][k])) for k in m.POINTS)
    for method in names:
        z[method]["unanimous"]=unanimous
        z[method]["S_changed"]=changed
    return z,recovery(out,gold) if with_m else ({},{})


def calculation(tag):
    records,small,_=reader.read(tag)
    bank=d.bank()
    match={(r["code"],int(r["rule"]),r["method"]):r for r in p.read_csv(p.OUT/("orbit_"+tag+"_summary.csv"))
           if r["group"]=="all"}
    tables={k:[] for k in PANELS}
    total_pairs=defaultdict(Counter)
    total_ends=defaultdict(Counter)
    for c,rule in product(d.CODES,d.RULES):
        hist=defaultdict(Counter)
        sums=defaultdict(Counter)
        for i,o in product(range(96),range(2)):
            h=bank[i]
            rows,reduced=m.index(records,small,h,i,c,rule,o)
            other,_=m.index(records,small,h,i,c,rule,1-o)
            gold={(j,x):d.target(h,int(h["order"][j]),cc.internal(h,x),rule) for j,x in m.POINTS}
            z,(pairs,ends)=assess(rows,reduced,other,gold,d.branch(c,rule))
            for k,v in z.items():
                hist[i,k].update(v)
                sums[k].update(v)
                tables["slices"].append(dict(code=c,rule=rule,index=i,order=o,method=k,**v))
            for totals,histograms in ((total_pairs,pairs),(total_ends,ends)):
                for key,value in histograms.items():
                    totals[key].update(value)
        for k,row in sums.items():
            if k!="S":
                source=match[c,rule,k]
                assert all(int(source[j])==row[j] for j in row if j in source)
            tables["summary"].append(dict(code=c,rule=rule,method=k,**row))
        den={**ci.DEN,"vs_F_fix":"questions","vs_F_lose":"questions"}
        for second in ("T","F"):
            for metric,denominator in den.items():
                seq=[hist[i,"S"][metric]-hist[i,second][metric] for i in range(96)]
                values=ci.effect(seq,sums["S"][denominator])
                tables["paired"].append(comparison.clean(dict(code=c,rule=rule,
                             contrast="S-"+second,metric=metric,**values)))
    for table,groups,name in ((total_pairs,GROUPS,"pairs"),(total_ends,("00","01","10","11"),"endpoints")):
        for group,k in product(groups,POLICIES):
            tables[name].append(dict(group=group,method=k,**table[group,k]))
    source,=[v for v in p.read_csv(p.OUT/("orbit_"+tag+"_trace_counts.csv"))
             if v["group"]=="all" and v["method"]=="M"]
    for s in ("born","born_clean","removed"):
        assert total_pairs[s,"T"]["n"]==int(source[s])
    assert total_ends["10","T"]["n"]==int(source["lost"])
    assert total_ends["01","T"]["n"]==int(source["fixed"])
    for k in POLICIES[:-1]:
        assert total_pairs["all",k]["switch"]==int(match["ab",1,k]["first_switch"])
    return tables


def run(tag,write):
    tables=calculation(tag)
    for name,a in tables.items():
        p.export(p.OUT/("rescue_"+tag+"_"+name+".csv"),p.csv_bytes(a),write)
    print(tag,"matched failure analysis and unanimity fallback",len(tables["slices"]),"rows")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=d.TAGS,required=True)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    run(args.tag,args.write)
