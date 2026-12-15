"""N48 prospective design. Compact, standard-library only."""
from itertools import combinations_with_replacement,product
from collections import Counter
import panel as p
import pathway_data as prev
import rule_data as rd

NOUNS="album anchor basket board boot bottle brush camera chain clock mirror phone"
SEED=901211
HASH="ba7da889818867b4dbbd9dc1d94a7a0d6fa7c815cc5382d35763bc572ba2d3a8"
CACHE=p.ROOT/"runs"/"balance"
CODES=("ab","ar")
JOBS=list(product(range(48),CODES,(0,1),range(4)))
TAGS=("index","code","order","q")
BITS="VWDT"
VECTORS=BITS+"K"
PRODUCTS=tuple(a+b for a,b in combinations_with_replacement(VECTORS,2))
ARMS=tuple("z"+str(i)+"_" for i in range(16))+("k_","mid_","swap_","c_","f_")
SOURCES=["followup/balance_plan.md","followup/balance_run.py","followup/balance_data.py",
         "followup/rule_run.py","followup/rule_data.py","followup/pathway_data.py"]
flags=prev.flags
paired=prev.paired
gold=prev.gold
prompt=prev.prompt


def bank():
    data=p.make_bank(SEED,NOUNS)
    assert p.fingerprint(data)==HASH and len(JOBS)==768
    assert len(set(NOUNS.split()))==12 and not (set(NOUNS.split())&set(prev.NOUNS.split()))
    assert set(Counter(h["order"] for h in data).values())=={2}
    return data


def design():
    import json
    groups=json.loads((p.OUT/"cohorts.json").read_bytes())["groups"]
    before={w for g in ("G96","C48","R48","O48","P48") for w in groups[g]["nouns"]}
    assert len(before)==72 and not before&set(NOUNS.split())
    for h in bank():
        for q,x in product(range(4),range(16)):
            y=paired(h,x)
            assert x==paired(h,y) and flags(h,y)[1:]==flags(h,x)[1:]
            assert gold(h,q,x)==rd.truth(h,q,int(format(x,"04b")[q]),1)
            assert (gold(h,q,x)!=gold(h,q,y))==(q==int(h["order"][0]))
    print("N48",len(JOBS),"batches",len(ARMS),"native readouts",HASH)


if __name__=="__main__":
    design()
