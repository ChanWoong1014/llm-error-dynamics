"""Counterfactual score comparisons centred on the inferred row only."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
import cancellation_core as cc
import orbit_core as oc

POOLS=("src","pair","even","full","abs0","abs1","match0","match1","match2","match3")
SUBTRACT=(False,True)
BOTH=(False,True)


@lru_cache(maxsize=None)
def sources(where,x):
    bit=cc.BITS[where]
    anchor=x&bit
    vals=oc.MOVES[where,x]
    alt=oc.MOVES[where,anchor]
    groups=dict(src=(x,),pair=(x,vals[7]),even=tuple(vals[i] for i in oc.EVEN),full=vals,
                abs0=tuple(alt[i] for i in oc.EVEN),abs1=tuple(alt[i] for i in oc.ODD))
    for n in range(4):
        groups["match"+str(n)]=tuple(u for u in alt if sum(bool(u&b)==bool(anchor)
                                          for b in cc.BITS if bit!=b)==n)
    assert tuple(groups)==POOLS
    return {k:(v,tuple(u^(15 if k.startswith("match") else bit) for u in v))
            for k,v in groups.items()}


def centered(a,b):
    return tuple((c-d)/2 for c,d in zip(a,b,strict=True))


def name(arm,pool,subtract=False,twice=False):
    return f"{arm}_{pool}"+("_sub" if subtract else "")+("_both" if twice else "")


def evaluate(table,other,where,x,keys=POOLS,sub=SUBTRACT,reorder=BOTH):
    # other contains answers for the swapped order of the two rule sentences.
    # It is never used to change the chosen anchor.
    result={}
    for k in keys:
        p,q=sources(where,x)[k]
        for two in reorder:
            blocks=(table,other) if two else (table,)
            average=lambda group:cc.mean(*(block[y] for block in blocks for y in group))
            pos=average(p)
            neg=average(q) if True in sub else None
            for subtract in sub:
                n=len(blocks)*(len(p)+(len(q) if subtract else 0))+int(x not in p)
                result[k,subtract,two]=(centered(pos,neg) if subtract else pos,n)
    return result


def candidates(stacks,other,early):
    out=defaultdict(dict)
    cost=defaultdict(Counter)
    for (m,site),table in stacks.items():
        for x in range(16):
            for k,(z,n) in evaluate(table,other[m,site],early[site,x],x).items():
                method=name(m,*k)
                out[method][site,x]=z
                cost[method][n]+=1
    return out,cost


def own_edges(scores,gold,early):
    result=Counter(paired_hit=0,both_hit=0,wrong_anchor_pair=0,once=0,
                   inverse=0,constant=0,other=0,both_good=0,margin0=0.,margin1=0.,
                   bias=0.,response=0.,weak_response=0,one_side=0,both_strict=0)
    for site,nuisance in product(range(4),range(8)):
        pair=[(site,oc.MOVES[site,bit*cc.BITS[site]][nuisance]) for bit in (0,1)]
        g0,g1=[gold[k] for k in pair]
        a,b=[scores[k] for k in pair]
        y,z=cc.top(a),cc.top(b)
        m=a[g0]-a[g1]
        n=b[g1]-b[g0]
        response=(m+n)/2
        bias=(m-n)/2
        result["bias"]+=abs(bias)
        result["response"]+=response
        result["margin0"]+=m
        result["margin1"]+=n
        result["weak_response"]+=int(response<=0)
        result["one_side"]+=int((m>0)!=(n>0))
        result["both_strict"]+=int(m>0 and n>0)
        good=(y==g0 and z==g1)
        hit=all(early[k]==site for k in pair)
        result["paired_hit"]+=int(hit)
        result["both_hit"]+=int(hit and good)
        result["wrong_anchor_pair"]+=int(not hit and not good)
        result["once"]+=int((y==g0)!=(z==g1))
        outcome=("both_good" if good else "constant" if y==z else
                 "inverse" if (y,z)==(g1,g0) else "other")
        result[outcome]+=1
    assert sum(result[k] for k in ("both_good","constant","inverse","other"))==32
    return result
