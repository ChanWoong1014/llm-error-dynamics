"""Outcome reconciliation, agreement and record isolation, without model access."""
from itertools import product
import cancellation_core as cc
import orbit_data as d
import orbit_metrics as m
import online_text as direct
import online_stats as analysis
import panel as p
import rescue
import rule_data as rd
from test_orbit import synthetic


def run():
    assert __debug__
    compared=0
    for h in d.bank()[::12]:
        for q,c,o,r in product(range(4),d.CODES,range(2),d.RULES):
            records=d.prompt(h,c,r,o,q)
            for v,j in product(range(16),range(4)):
                compared+=1
                group=direct.variants(records[v],rd.WORDS[c],j)
                matched=sorted(records.index(record) for record in group)
                want=m.same_design(j,cc.physical(h,v),m.SELECT)
                assert matched==sorted(cc.internal(h,x) for x in want)
    try:
        direct.variants(({},"No rows","",p.PALETTE),("A","B"),0)
    except ValueError:
        pass
    else:
        raise ValueError("Failed to reject missing rows")
    def vec(i):
        return tuple(1.*(u==i) for u in range(8))
    z=direct.decision(vec(2),[vec(4),vec(4),vec(3)])
    assert z["F"]==z["S"]==2 and z["T"]==4 and not z["unanimous"]
    z=direct.decision(vec(2),[vec(4)]*3)
    assert z["T"]==z["S"]==4 and z["unanimous"]
    rows,sm,g=synthetic()
    stats,(p0,u0)=rescue.assess(rows,sm,rows,g,True)
    assert p0["born_clean","T"]["both"]==24 and u0["10","T"]["right"]==24
    assert u0["10","M"]["wrong"]==24 and p0["neither","T"]["n"]==0
    assert stats["S"]["S_changed"]==0 and stats["S"]["unanimous"]==64
    rows,sm,g=synthetic(True)
    stats,unused=rescue.assess(rows,sm,rows,g,False)
    assert stats["S"]["unanimous"]==63 and stats["S"]["edits"]==32 and stats["T"]["edits"]==28
    def row(j):
        return dict(anchor=0,first=0,sha=str(j),logits=vec(j))
    base=row(1)
    views=[row(5),row(3),row(2)]
    _,actual,err=analysis.collect(base,views,base,views[::-1],1)
    assert actual["set_exact"]==actual["position"]==actual["t"]==actual["s"]==1 and err["t"]==0
    wrong=dict(base,anchor=1)
    _,actual,err=analysis.collect(wrong,[row(4)]*3,base,views,1)
    assert actual["set_exact"]==actual["position"]==actual["t"]==actual["s"]==0 and err["t"]>0
    print(compared,"independent three-prompt transformations, fallback, common damaged answers and mismatch reporting verified")


if __name__=="__main__":
    run()
