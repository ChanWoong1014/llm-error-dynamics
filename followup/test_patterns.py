"""End-to-end synthetic check with nonzero, asymmetric donor effects."""
from itertools import product
import math
from unittest.mock import patch

import carrier_data as cd
import donor_patterns as dp
import rule_data as d


def artificial(_):
    bank=d.bank()
    for i,c,q in cd.BLOCKS:
        h=bank[i]
        code,_,_=d.GRID[c]
        first=int(h["order"][0])
        old,new=map(int,h["colors"][2*q:2*q+2])
        for state,r in product(range(16),(0,1)):
            b=int(format(state,"04b")[first])
            arms={}
            for name,s,t in (("B",r,b),("W",r,1-b),("I",1-r,b),("J",1-r,1-b)):
                # For ar the proposal-vs-original interpretation is decisive.
                # For ab the second symbol always favors the proposal.
                if code=="ar":
                    m=.2+.3*(2*t-1)-.5*(2*s-1)+2.2*(2*(s^t)-1)
                else:
                    m=.1-3.5*(2*t-1)
                logits=[-10.]*8
                logits[old]=0.
                logits[new]=m
                arms[name]=logits
            yield (i,c,q,state,r),arms


def main():
    dp.selftest()
    bank=d.bank()
    with patch.object(dp,"records",artificial):
        history,pairs=dp.classify(True,bank)
    for (code,i),t in history.items():
        assert t["receivers"]==192
        if code=="ar":
            assert t["mapping"]==t["mapping_direct"]==192
            values=(.3,-.5,2.2)
        else:
            assert t["word"]==t["word_reverse"]==192
            values=(-3.5,0,0)
        for col,x in zip(dp.FIRST,values,strict=True):
            assert math.isclose(t["score_"+col]/192,x,abs_tol=1e-8)
            assert math.isclose(t["score_"+col+"2"]/192,x*x,abs_tol=1e-8)
        assert math.isclose(t["score_total"]/192,sum(x*x for x in values),abs_tol=1.e-8)
    if (dp.p.OUT/"rule_g2_order_paired.csv").exists():
        rows=dp.subgroups(pairs,bank,True)
        assert len(rows)==16 and sum(r["pairs"] for r in rows)==9216
        assert all(z["full"]==z["flip"]==z["pairs"] and not z["new_loss"] for z in rows)
    print("4096 top patterns and 18432 synthetic receiver checks passed")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
