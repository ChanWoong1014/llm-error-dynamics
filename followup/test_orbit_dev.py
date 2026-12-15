"""Adversarial fixtures for the three-bit identities and strict scoring."""
from itertools import product,combinations
from random import Random
import math
import cancellation_core as cc
import orbit_core as oc


def checks():
    assert __debug__
    rng=Random(86521)
    props=oc.properties()
    assert len({r["pattern"] for r in props})==35
    assert [r["pattern"] for r in props if all(r["k"+str(i)]==0 for i in range(1,7))]==["0356"]
    assert sum(all(r["k"+str(i)]==0 for i in (1,2,4)) for r in props)==4
    for site,x in product(range(4),range(16)):
        locs=[j for j in range(4) if j!=site]
        initial=format(x,"04b")
        for m in range(8):
            word=list(initial)
            for k,j in enumerate(locs):
                if format(m,"03b")[k]=="1":
                    word[j]=str(1-int(initial[j]))
            assert int("".join(word),2)==oc.MOVES[site,x][m]
        possible=sorted(y for y in range(16) if format(y,"04b")[site]==initial[site])
        assert sorted(oc.MOVES[site,x])==possible
        all_designs={tuple(sorted((x,*sub))) for sub in combinations([u for u in possible if x!=u],3)}
        assert {tuple(sorted(oc.MOVES[site,x][m] for m in g)) for g in oc.QUADS}==all_designs
        random_table=[tuple(rng.gauss(1,4) for c in range(8)) for j in range(16)]
        oc.energy(random_table,site,int(initial[site]))
        for k in range(1,8):
            # Single known order with a large, state-dependent common shift.
            def make(y):
                z=[int(format(y,"04b")[j]) for j in locs]
                terms=[(-1)**b for b,keep in zip(z,format(k,"03b")) if keep=="1"]
                sign=math.prod(terms)
                return tuple((sign if j%2 else -sign)+7*y for j in range(8))
            basis=[make(y) for y in range(16)]
            row=oc.energy(basis,site,int(initial[site]))
            assert row["total"]==row["k"+str(k)]==row["degree"+str(k.bit_count())]==1
            v=oc.estimated_scores(basis,site,x)
            for name,keep in (("pair",k.bit_count()==2),("even",k==7),("full",False)):
                assert cc.center(v[name])==(cc.center(basis[x]) if keep else (0,)*8)
    keys=list(product(range(4),range(16)))
    gold={(i,x):int(bool(x&cc.BITS[i])) for i,x in keys}
    good={(m,j):[tuple(float(c==gold[j,x]) for c in range(8)) for x in range(16)]
            for m,j in product(oc.BASE,range(4))}
    hit={(j,x):j for j,x in keys}
    p=oc.predictions(good,hit)
    p.update(oc.labels(good,hit))
    rows=oc.counts(p,hit,gold,True)
    for name,r in rows.items():
        if not name.endswith("_shift"):
            assert r["edits"]==r["edits_low"]==32 and r["switch"]==0 and r["lost"]==0
        else:
            assert r["edits"]==0 and r["switch"]==0 and r["lost"]==32
    miss=hit.copy()
    miss[0,8]=1
    p=oc.predictions(good,miss,False)
    r=oc.counts(p,miss,gold,True)["F_even"]
    assert r["edits"]==r["edits_low"]==28 and r["edits_high"]==32
    assert r["lost"]==r["ties"]==r["vs_F_loss_miss"]==1
    z=tuple(.9 if c==6 else 1 if c==5 else 0 for c in range(8))
    p["B"][1,0]=z
    bounds=oc.coarse_bounds(p["B"],gold)
    assert bounds["edits_high"]==bounds["edits_low"]==28
    print("35 masks, all 7 pure orders, contrast reconstruction, anchor errors, stable wrong answers, ties and graph bounds passed")


if __name__=="__main__":
    checks()
