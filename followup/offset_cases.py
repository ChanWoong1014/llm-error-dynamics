"""Post hoc overlap and availability checks for O48 at the original thresholds."""
import argparse
from collections import Counter

import panel as p
import offset_data as d
import offset_stats as s

PAIRS=("T-C","T-B","O-T","J-K","T-J","T-K","T-N","T-P","T-X","US-O","U4-US","UB-U4","UB-B")
MODES=tuple(s.REAL)+s.UPPER


def success_cells(flags):
    assert len(flags)==64
    correct={v for v in range(16) if all(flags[v,x] for x in range(4))}
    return {(v,v^(8>>j)) for v in correct for j in range(4)
            if not (v&(8>>j)) and (v^(8>>j)) in correct}


def table(tag):
    lookup=d.freeze(tag)
    by_history=s.evidence(tag,lookup)
    baseline={r["method"]:r for r in p.read_csv(p.OUT/f"offset_{tag}_summary.csv")}
    totals={k:Counter() for k in MODES}
    overlaps={k:Counter() for k in PAIRS}
    cases=[]
    for i,(h,inputs) in enumerate(zip(d.bank(),by_history,strict=True)):
        valid={k:{} for k in MODES}
        selected={k:{} for k in s.REAL}
        for (v,q),r in sorted(inputs.items()):
            owner=list(map(int,h["order"])).index(q)
            correct=int(h["colors"][2*q+int(format(v,"04b")[q])])
            # Read all saved candidate scores directly. The selector receives only labels and early scores.
            actions=d.select(r["bits"],d.scores(r),lookup["table"])
            actions["O"]=owner
            pred={x:max(range(8),key=lambda k:float(r[x+"_"+str(k)])) for x in d.SCORES}
            for m,j in actions.items():
                selected[m][v,q]=pred["B" if j is None else f"R{j}"]
                valid[m][v,q]=selected[m][v,q]==correct
            valid["US"][v,q]=any(pred[f"R{j}"]==correct and r["bits"][j]==r["bits"][owner] for j in range(4))
            valid["U4"][v,q]=correct in [pred[f"R{j}"] for j in range(4)]
            valid["UB"][v,q]=correct in pred.values()
            if selected["T"][v,q]!=selected["C"][v,q]:
                cases.append(dict(tag=tag,index=i,state=v,q=q,name=h["names"][q],bits=r["bits"],
                            owner=owner,c=actions["C"],t=actions["T"],gold=correct,B=pred["B"],
                            C=selected["C"][v,q],T=selected["T"][v,q]))
        sets={}
        for name in MODES:
            sets[name]=({z for z in valid[name] if valid[name][z]},success_cells(valid[name]))
            totals[name].update(dict(correct=len(sets[name][0]),edits=len(sets[name][1])))
        for pair in PAIRS:
            first,second=pair.split("-")
            out=overlaps[pair]
            for n,unit in enumerate(("answers","edits")):
                a,b=sets[first][n],sets[second][n]
                out.update({unit+"_first":len(a-b),unit+"_second":len(b-a),
                            unit+"_shared":len(a&b),unit+"_different_histories":int(a!=b)})
    for name,stats in totals.items():
        for k,x in stats.items():
            assert int(baseline[name][k])==x,(name,k)
    assert len(cases)>=overlaps["T-C"]["answers_first"]+overlaps["T-C"]["answers_second"]
    group=[dict(tag=tag,contrast=key,**items) for key,items in overlaps.items()]
    # Keep a header when the two selectors agree for all inputs.
    raw=p.csv_bytes(cases) if cases else b"tag,index,state,q,name,bits,owner,c,t,gold,B,C,T\n"
    return p.csv_bytes(group),raw,len(cases)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=list(p.HEADS),required=True)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    assert len(success_cells({(v,q):True for v in range(16) for q in range(4)}))==32
    assert len(success_cells({(v,q):(v,q)!=(7,2) for v in range(16) for q in range(4)}))==28
    overlap,cases,n=table(a.tag)
    for name,body in (("overlap",overlap),("cases",cases)):
        p.export(p.OUT/f"offset_{a.tag}_{name}.csv",body,a.write)
    print(a.tag,"verified question and edge intersections. Different top answers T vs C",n)
