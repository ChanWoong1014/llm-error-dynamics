"""Frozen P48 design. Only standard-library imports, no data writes."""
from collections import Counter
from itertools import product

import panel as p
import rule_data as rd

NOUNS="arch bookmark chalk crate dock envelope paddle pole puzzle rack slide tunnel"
SEED=891107
HASH="b9b606cec85eacb882f0f35aa06fa651d6788f46dbc046d28f7c66e9ff295eda"
CACHE=p.ROOT/"runs"/"pathway"
CODES=("ab","ar")
JOBS=list(product(range(48),CODES,(0,1),range(4)))
ARMS=tuple("h"+str(i)+"_" for i in range(8))+("mid_","c_","f_")
TAGS=("index","code","order","q")
SOURCES=["followup/pathway_plan.md","followup/pathway_run.py","followup/pathway_data.py",
         "followup/rule_run.py","followup/rule_data.py"]


def bank():
    data=p.make_bank(SEED,NOUNS)
    assert p.fingerprint(data)==HASH
    assert Counter(h["order"] for h in data)==Counter({s:2 for s in {k["order"] for k in data}})
    assert sorted(Counter(h["frame"] for h in data).values())==[12]*4
    assert len(JOBS)==768 and set(NOUNS.split()).isdisjoint(rd.NOUNS.split())
    return data


def prompt(h,code,order,q):
    assert code in CODES and order in (0,1) and q in range(4)
    return rd.multi(h,q,code,"before",order,1)


def flags(h,state):
    return "".join(format(state,"04b")[int(i)] for i in h["order"])


def paired(h,state):
    return state^(8>>int(h["order"][0]))


def gold(h,q,state):
    # Reversed key. A or accepted uses old, B or rejected uses proposed.
    return int(h["colors"][2*q+1-int(format(state,"04b")[q])])


def source(mask):
    """Absolute P, S, A, X source bits to (receiver word, relative replacements)."""
    assert mask in range(16)
    return mask>>3,(mask&7)^(7 if mask&8 else 0)


def design():
    data=bank()
    for h in data:
        for q,state in product(range(4),range(16)):
            alt=paired(h,state)
            assert paired(h,alt)==state and alt!=state
            assert flags(h,state)[1:]==flags(h,alt)[1:]
            assert flags(h,state)[0]!=flags(h,alt)[0]
            assert (gold(h,q,state)!=gold(h,q,alt))==(q==int(h["order"][0]))
            assert gold(h,q,state)==rd.truth(h,q,int(format(state,"04b")[q]),1)
    assert {source(u) for u in range(16)}==set(product(range(2),range(8)))
    assert all(source(u)[0]==1-source(u^15)[0] and source(u)[1]==source(u^15)[1] for u in range(16))
    print("P48 established",len(JOBS),"paired batches",HASH)


if __name__=="__main__":
    design()
