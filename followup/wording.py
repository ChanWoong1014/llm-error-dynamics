"""Post-hoc cross-wording switch replay at fixed B/C answer branches.

Do not treat the two artificial off-diagonal cells as single-input methods.
"""
import argparse
from collections import Counter
from itertools import product

import panel as p
import gate_stats as g

STYLES=("ar","pd")
IX=list(product(range(16),range(4)))


def impact(components):
    """Symmetric two-factor change decomposition, in twice the count units."""
    aa,ap,pa,pp=components
    out=dict(total=2*(pp-aa),choice=(ap-aa)+(pp-pa),response=(pa-aa)+(pp-ap))
    assert out["choice"]+out["response"]==out["total"]
    return out


def outcomes(r,policy):
    base=[r[j]["pred"]["B"]==r[j]["gold"] for j in IX]
    masks=[policy[j]["flags"]["G"] for j in IX]
    hits=[r[j]["pred"]["C" if use else "B"]==r[j]["gold"] for j,use in zip(IX,masks)]
    return dict(applied=sum(masks),correct=sum(hits),fixed=sum(x and not y for x,y in zip(hits,base)),
                lost=sum(y and not x for x,y in zip(hits,base)),
                loss0=sum(y and not x and r[j]["own"]==0 for j,x,y in zip(IX,hits,base)),
                edits=sum(g.edits(g.states(hits))))


def compute(tag):
    panels={k:g.read_panel(tag,k) for k in STYLES}
    published={k:{(int(r["index"]),r["method"]):r for r in
                    p.read_csv(p.OUT/f"gate_{tag}_{k}_histories.csv")} for k in STYLES}
    diff=Counter()
    details=[]
    parts=[]
    for i in range(96):
        active={k:panels[k][i] for k in STYLES}
        for key in IX:
            a,b=[active[k][key] for k in STYLES]
            assert all(a[m]==b[m] for m in ("gold","labels","owner","own"))
            for m in ("B","C"):
                diff["answer_"+m]+=a["pred"][m]!=b["pred"][m]
            diff["first_row"]+=a["eidx"]!=b["eidx"]
            diff["first_label"]+=a["a"]!=b["a"]
            x,y=[r["flags"]["G"] for r in (a,b)]
            diff["ar_only"]+=x and not y
            diff["pd_only"]+=y and not x
            diff["both"]+=x and y
            diff["neither"]+=not (x or y)
            diff["same_row_switch"]+=x!=y and a["eidx"]==b["eidx"]
        cells=[]
        for r,s in product(STYLES,repeat=2):
            cell=outcomes(active[r],active[s])
            assert cell["applied"]==int(published[s][i,"G"]["applied"])
            if r==s:
                assert all(int(published[r][i,"G"][k])==v for k,v in cell.items())
            c=published[r][i,"C"]
            delta={k:cell[k]-int(c[k]) for k in ("edits","correct","loss0")}
            cells.append(delta)
            details.append(dict(tag=tag,index=i,response=r,choice=s,**cell,
                         **{k+"_vs_C":v for k,v in delta.items()}))
        parts.append({k:impact([d[k] for d in cells]) for k in cells[0]})
    assert diff["ar_only"]+diff["pd_only"]+diff["both"]+diff["neither"]==6144
    table=[]
    for r,s in product(STYLES,repeat=2):
        rows=[x for x in details if (x["response"],x["choice"])==(r,s)]
        assert len(rows)==96
        cols=[k for k in rows[0] if k not in ("tag","index","response","choice")]
        table.append(dict(tag=tag,response=r,choice=s,hybrid=r!=s,**{k:sum(x[k] for x in rows) for k in cols}))
    pairs=[]
    for k,n in (("edits",32),("correct",64),("loss0",32)):
        for field in ("total","choice","response"):
            values=[part[k][field] for part in parts]
            item=g.bootstrap(values,n*2,k)
            pairs.append(dict(tag=tag,metric=k,component=field,estimate=sum(values)/2,denominator=96*n,
                         **{f:item[f] for f in ("pp","low","high","positive","negative","zero")}))
    return dict(cells=table,paired=pairs,histories=details,changes=[dict(tag=tag,**diff)])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=("g2","q15"),required=True)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions on")
    # Pure switch and pure response effects on a synthetic 2x2 table.
    assert impact([1,3,1,3])==dict(total=4,choice=4,response=0)
    assert impact([1,1,3,3])==dict(total=4,choice=0,response=4)
    assert impact([0,0,0,1])==dict(total=2,choice=1,response=1)
    data=compute(args.tag)
    for suffix,rows in data.items():
        p.export(p.OUT/f"wording_{args.tag}_{suffix}.csv",p.csv_bytes(rows),args.write)
    print(args.tag,"edits",[(r["component"],r["estimate"],r["low"],r["high"])
          for r in data["paired"] if r["metric"]=="edits"])


if __name__=="__main__":
    main()
