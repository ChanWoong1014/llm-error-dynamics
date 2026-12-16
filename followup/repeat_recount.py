"""Independent literal, matching, edit and interval checks for R48V."""
import argparse
from collections import defaultdict,Counter
from functools import lru_cache
from itertools import permutations
import json
from math import fsum
from operator import itemgetter
import random

import check_allocation as check
import cross_recount as b
import panel as p
import repeat_data as d


def support(values):
    # Use floating-point means here, scaled sums in the primary implementation.
    rows=[[v/4 for v in row] for row in values]
    residual=[[x-fsum(row)/8 for x in row] for row in rows]
    column=[fsum(v)/4 for v in zip(*rows)]
    lows=[fsum(sorted(v)[:2])/2 for v in zip(*residual)]
    def top_two(v):
        return tuple(sorted(sorted(range(8),key=lambda k:(-v[k],k))[:2]))
    return dict(join=check.solve(tuple(values)),open=(tuple(range(8)),)*4,
        top=tuple(top_two(v) for v in rows),
        center=tuple(top_two([x-u for x,u in zip(z,column)]) for z in rows),
        low=tuple(top_two([x-u for x,u in zip(z,lows)]) for z in residual))


def recount(groups,z,dom):
    scores=d.c.unpack(z["B"],8,64)
    locations=d.c.unpack(z["N"],4,64)
    short=d.c.unpack(z["U"],8,64)
    index={record[1]:v for record,v in zip(d.short(groups),short,strict=True)}
    assert len(index)==64
    truth={}
    answers=defaultdict(dict)
    packed=defaultdict(list)
    pools=defaultdict(list)
    for x in range(16):
        matrix=locations[x::16]
        sites=max(permutations(range(4)),key=lambda js:fsum(row[j] for row,j in zip(matrix,js)))
        rows=[check.info(2,g[x],(0,dom,"ab")) for g in groups]
        def logits(q,site):
            return check.vectors(2,groups[q][x],site,None,index)
        terms=[logits(q,j) for q,j in enumerate(sites)]
        sets=support([v[0] for v in terms])
        for name,allow in sets.items():
            pools[name].append(allow)
        for j,(q,actual,state,target,candidates,_) in enumerate(rows):
            key=actual,state
            assert j==q and key not in truth
            truth[key]=target
            votes=dict(B=b.top(scores[16*q+x]))
            gathered=terms[q][1]
            for form in ("X","U"):
                for k,sets_by_q in sets.items():
                    votes["perm_"+k+"_"+form]=b.top(gathered[form],sets_by_q[q])
            votes["perm_mask_X"]=b.top(gathered["X"],candidates[sites[q]])
            for name,pick in (("N",b.top(matrix[q],range(4))),("W",actual)):
                views=logits(q,pick)[1]
                votes[name+"_X"]=b.top(views["X"])
                votes[name+"_mask_X"]=b.top(views["X"],candidates[pick])
                if name=="N":
                    votes["N_U"]=b.top(views["U"])
            for k,y in votes.items():
                answers[k][key]=y
                packed[k].append(y)
            packed["gold"].append(target)
    assert len(truth)==64 and len(answers)==17
    summary={m:b.raw.recount(guess,truth,answers["B"]) for m,guess in answers.items()}
    return summary,{name:p.digits(v for q in range(4) for v in ns[q::4]) for name,ns in packed.items()},pools


@lru_cache(None)
def sampler(n):
    generator=random.Random(995549)
    return [itemgetter(*(j*n+int(generator.random()*n) for j in (0,1) for _ in range(n))) for _ in range(20000)]


def intervals(prefix,hist,orders):
    total=0
    for r in p.read_csv(p.OUT/(prefix+"intervals.csv")):
        dom,vocab,mode,contrast,metric=[r[k] for k in ("domain","vocab","mode","contrast","metric")]
        den=int(r["den"])
        assert metric in ("correct","edits","lost","switch")
        if contrast.endswith("_Afirst-Bfirst"):
            method=contrast.removesuffix("_Afirst-Bfirst")
            def delta(i):
                return orders[i,dom,vocab,mode,0,method][metric]-orders[i,dom,vocab,mode,1,method][metric]
        else:
            left,right=contrast.split("-")
            def delta(i):
                return hist[i,dom,vocab,mode,left][metric]-hist[i,dom,vocab,mode,right][metric]
        xs=[delta(i) for i in range(48)]
        assert abs(100*sum(xs)/den-float(r["change"]))<1.e-8
        for n,key in ((24,""),(8,"cycle_")):
            step=24//n
            series=tuple(sum(xs[j:j+step]) for j in range(0,48,step))
            if len(set(series))==1:
                lo=hi=sum(series)
            else:
                draws=sorted(sum(take(series)) for take in sampler(n))
                lo,hi=draws[500],draws[19500]
            for label,x in (("low",lo),("high",hi)):
                assert abs(x*100/den-float(r[key+label]))<1.e-8
        total+=1
    assert total==224
    return total


def verify(tag):
    prefix=f"repeat_{tag}_"
    raw=json.loads((p.OUT/f"repeat_{tag}.json").read_bytes())
    bank=d.bank()
    hist=defaultdict(Counter)
    orders={}
    count=0
    ref=p.read_csv(p.OUT/(prefix+"predictions.csv"))
    for job,record,r in zip(d.JOBS,raw["entries"],ref,strict=True):
        i,dom,vocab,mode,o=job
        assert tuple(r[k] for k in d.KEYS)==tuple(map(str,job)) and tuple(record["job"])==job
        full=d.prompts(bank[i],dom,vocab,mode,o)
        results,packed,_=recount(full,record["result"],dom)
        assert all(r[name]==answer for name,answer in packed.items())
        for name,v in results.items():
            hist[i,dom,vocab,mode,name].update(v)
            orders[(*job,name)]=v
            count+=64
    assert count==835584
    for row in p.read_csv(p.OUT/(prefix+"histories.csv")):
        ref=hist[int(row["index"]),row["domain"],row["vocab"],row["mode"],row["method"]]
        assert all(int(row[k])==ref[k] for k in
               ("questions","edges","unrelated","correct","edits","switch","lost","fixed","own_both"))
    print(tag,"R48V",count,"answers and",intervals(prefix,hist,orders),"intervals independently verified")


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.c.bd.TAGS)
    verify(ap.parse_args().tag)
