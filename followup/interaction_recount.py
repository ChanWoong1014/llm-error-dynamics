"""Recount all independent votes and paired effects without the intervention decoder."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
import json
from math import fsum
from operator import itemgetter
from random import Random

import cross_data as c
import panel as p
import repeat_data as r
import transfer_order as check
from transfer_rows import rows


@lru_cache(None)
def samples(size,n):
    rng=Random(995549 if size==48 else 901223)
    return [itemgetter(*rng.choices(range(n),k=n),*rng.choices(range(n,2*n),k=n)) for _ in range(20000)]


@lru_cache(maxsize=2048)
def span(size,series):
    if len(set(series))==1:
        return sum(series),sum(series)
    trial=sorted(sum(f(series)) for f in samples(size,len(series)//2))
    return trial[500],trial[19500]


def intervals(ests,hist):
    seen=set()
    for row in ests:
        scope,dom,left,right,name=[row[k] for k in ("scope","domain","left","right","metric")]
        ident=scope,dom,left,right,name
        assert ident not in seen
        seen.add(ident)
        size=96 if scope=="V96" else 48
        den={"correct":128,"edits":64,"switch":192,"lost":128}[name]*size
        assert int(row["den"])==den and int(row["histories"])==size
        diffs=[hist[i,scope,dom,left][name]-hist[i,scope,dom,right][name] for i in range(size)]
        assert sum(diffs)==int(row["delta"])
        expected=dict(change=sum(diffs),bank0=2*sum(diffs[:size//2]),bank1=2*sum(diffs[size//2:]))
        for k,prefix in ((1,""),(3,"cycle_")):
            lo,hi=span(size,tuple(sum(diffs[j:j+k]) for j in range(0,size,k)))
            expected[prefix+"low"]=lo
            expected[prefix+"high"]=hi
        assert all(abs(x*100/den-float(row[name]))<1.e-8 for name,x in expected.items())
    assert len(seen)==272


def vectors(tag):
    # A dictionary of stored vectors per literal question/selected line.
    units={}
    bank=c.bank()
    fact=json.loads((p.OUT/f"fact_{tag}.json").read_bytes())
    for entry in fact["entries"]:
        i,dom,o=entry["job"]
        for q in range(4):
            site=bank[i]["order"].index(str(q))
            units[("V96",i,dom,o),q,site]={k:v["z"][4*q:4*q+4] for k,v in entry["result"]["rows"].items()}
    raw=json.loads((p.OUT/f"interaction_{tag}.json").read_bytes())
    for block in raw["entries"]:
        unit=tuple(block["job"][:4])
        for j,(q,site) in enumerate(block["result"]["pairs"]):
            u=unit,q,site
            vals={k:b["z"][4*j:4*j+4] for k,b in block["result"]["rows"].items()}
            if u in units:
                for op in vals:
                    for x,y in zip(vals[op],units[u][op],strict=True):
                        assert max(abs(a-b) for a,b in zip(x,y,strict=True))<.0002
            else:
                units[u]=vals
    return units


def signs(digits,gold):
    # Bit x holds only if every question is correct in state x.
    correct=sum(1<<i for i,(a,b) in enumerate(zip(digits,gold,strict=True)) if a==b)
    win=correct & (correct>>16) & (correct>>32) & (correct>>48) & 65535
    edges=sum(1<<k for k,(x,y) in enumerate(check.EDGES) if win>>x&1 and win>>y&1)
    return correct,edges


def compare(answers,target,baseline,anchor):
    result=check.measure(answers,target)
    yes,both=signs(answers,target)
    orig=signs(baseline,target)[0]
    assert result["correct"]==yes.bit_count() and result["edits"]==both.bit_count()
    a,b=signs(anchor,target)
    result.update(lost=(orig&~yes).bit_count(),fixed=(yes&~orig).bit_count(),
        gain_answers=(yes&~a).bit_count(),loss_answers=(a&~yes).bit_count(),
        gain_edits=(both&~b).bit_count(),loss_edits=(b&~both).bit_count())
    return result


def recount(key,full,scores,record,lookup):
    modes=["base","center","joint","subtract","control"]
    if key[0]!="V96":
        modes.append("sham")
    ops=[("N" if k=="base" else k)+"_"+v for k in modes for v in ("U","X")]
    expected=defaultdict(str)
    count=ties=0
    for j,(q,x) in enumerate(product(range(4),range(16))):
        site=scores[j].index(max(scores[j]))
        assert str(site)==record["sites"][j]
        item=full[q][x]
        y=check.label(item)
        assert y==record["gold"][j]
        label=item[1].splitlines()[10+site].split()[-1]
        assert label in ("A.","B.")
        k=int(label=="A.")
        for method in modes:
            z=lookup[key,q,site][method]
            mixed=[fsum((v[1],v[2],-v[0],-v[3]))*(1-2*k) for v in zip(*z,strict=True)]
            for out,vec in (("U",z[2+k]),("X",mixed)):
                name=("N" if method=="base" else method)+"_"+out
                answer=vec.index(max(vec))
                expected[name]+=str(answer)
                ties+=int(vec.count(max(vec))>1)
                count+=1
    assert all(expected[method]==record[method] for method in ops)
    results={}
    for method in ops+["B","Afirst_X","perm_join_X","N_mask_X","perm_center_X"]:
        if record[method]:
            results[method]=compare(record[method],record["gold"],record["B"],record["N_X"])
    return results,count,ties


def verify(tag):
    table={(row["scope"],int(row["index"]),row["domain"],int(row["order"])):row
            for row in rows("interaction.predictions",tag)}
    assert len(table)==768
    lookup=vectors(tag)
    hist=defaultdict(Counter)
    summary=defaultdict(Counter)
    ordered=defaultdict(Counter)
    n=tied=0
    for first in (True,False):
        bank=c.bank() if first else r.bank()
        filename=("cross_" if first else "repeat_")+tag+".json"
        for block in json.loads((p.OUT/filename).read_bytes())["entries"]:
            i,dom,a,b,o=block["job"]
            rec=block["result"]
            if first and (a,b)==("ab",1):
                scope="V96"
                full=c.prompts(bank[i],dom,a,b,o)
                scores=rec["matrices"]["N_noun_colon"]
            elif not first and a=="new":
                scope=b
                full=r.prompts(bank[i],dom,a,b,o)
                scores=rec["N"]
            else:
                continue
            key=scope,i,dom,o
            units,number,ties=recount(key,full,c.unpack(scores,4,64),table.pop(key),lookup)
            for k,vals in units.items():
                hist[i,scope,dom,k].update(vals)
                summary[scope,dom,k].update(vals)
                ordered[scope,dom,o,k].update(vals)
            n+=number
            tied+=ties
    assert not table and n==384*64*22
    for name,values in (("summary",summary),("order",ordered),("histories",hist)):
        for row in rows("interaction."+name,tag):
            key=row["scope"],row["domain"],row["method"]
            if name=="order":
                key=(*key[:2],int(row["order"]),key[2])
            elif name=="histories":
                key=(int(row["index"]),*key)
            totals=values[key]
            assert all(int(row[k])==v for k,v in totals.items())
    assert tied==sum(int(row["ties"] or 0) for row in rows("interaction.summary",tag))
    intervals(rows("interaction.intervals",tag),hist)
    print(tag,"recounted",n,"N-based votes,",tied,"tied, 272 paired effects")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=c.bd.TAGS)
    verify(ap.parse_args().tag)
