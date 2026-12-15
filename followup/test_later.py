"""Small known-answer fixtures for the H96 controls, no machine learning dependencies."""
from collections import Counter
from itertools import product
import random

import cancellation_core as cc
import later_data as ld
import later_stats as s
import orbit_metrics as met
import test_orbit as prev


def examples():
    rows={}
    for j,x in met.POINTS:
        g=2*j+int(bool(x&cc.BITS[j]))
        good=tuple(float(i==g) for i in range(8))
        bad=tuple(float(i==(g^1)) for i in range(8))
        damage=bad if j and x>=8 else good
        core={k:good for k in ld.ARMS+ld.ROUTES+("Z1","K")}
        for k in ("M","MW","Z1"):
            core[k]=damage
        for k in ("Last","Equal","Head","C"):
            core[k]=bad
        rows[j,x]=(core,j,(4.,2.25,3.,12.25),g)
    return rows


def verify():
    rows=examples()
    report,pred,gold=s.evaluate(rows)
    assert report["B"]["edits"]==32 and report["M"]["edits"]==12
    assert report["M"]["first_switch"]==24 and report["M"]["lost"]==24
    for k in ("F","F0","Last0","C0","T","TLast0","MP","MD"):
        assert report[k]["correct"]==64 and report[k]["switch"]==0
    for k in ("Last","TLast","THead","TC","TEqual"):
        assert report[k]["correct"]==report[k]["switch"]==0
    ac=s.new_detail()
    s.detail(ac,rows,pred,gold)
    assert ac["profiles"]["0101"]==24
    assert ac["pairs"]["born_clean","MD"]==Counter(n=24,both=24,wrong=0,split=0)
    assert ac["endpoints"]["10","M"]["right"]==0 and ac["endpoints"]["10","MP"]["right"]==24
    fixture=s.aggregate((i,o,rows) for i,o in product(range(96),range(2)))
    r=s.decisions(fixture["paired"])
    assert r["larger_decrease"]=="P" and all(r[k] for k in r if k!="larger_decrease")
    pp={(r["contrast"],r["metric"]):r for r in fixture["paired"]}
    assert pp["MP_avg","first_switch"]["low"]==-100
    assert pp["MW_avg","first_switch"]["high"]==0
    assert pp["MD-MP","first_switch"]["high"]==0
    for item in fixture["paired"]:
        item.update(low=0,high=0)
    r=s.decisions(fixture["paired"])
    assert r["larger_decrease"]=="uncertain" and not any(r[k] for k in r if k!="larger_decrease")


def matched():
    rng=random.Random(91143)
    for _ in range(3):
        src,small,gold=prev.synthetic()
        rows={}
        for j,x in met.POINTS:
            scores,e=src[j,x]
            for k in scores:
                scores[k]=tuple(rng.random() for _ in range(8))
            early=tuple(rng.random() for _ in range(4))
            src[j,x]=scores,early
            raw={k:scores.get(k,scores["F"]) for k in ld.ARMS+ld.ROUTES+("Z1","K")}
            if not j:
                for k in ld.ARMS:
                    raw[k]=raw["B"]
            rows[j,x]=raw,cc.top(early),(0,0,0,0),gold[j,x]
        old,_,_,_,_,out,early=met.evaluate(src,src,small,gold,True)
        obs=s.score(rows)
        new,_,_=s.evaluate(rows)
        for k in s.MATCH:
            assert obs[k]==out[k]
            assert all(z==old[k][m] for m,z in new[k].items())


if __name__=="__main__":
    assert __debug__
    ld.design()
    verify()
    matched()
    print("Later controls, paired contrasts, threshold boundaries and shared H96 readouts match")
