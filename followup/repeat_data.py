"""R48V. Paired one-token changes to break uniqueness of the candidate inventory."""
from collections import Counter
from itertools import permutations,product
import json
import random

import cross_data as c
import cross_text as t
import panel as p
import three_data as prior

BANKS=((995503,"adapter cart clipboard display holder hook light meter recorder timer tool wrapper"),
       (995539,"blueprint contract coupon draft invoice list menu novel receipt report sheet sketch"))
FRESH={"color":"orange silver tan ruby lime mint azure rust".split(),
       "location":"school hotel station factory hospital market restaurant shop".split()}
VOCAB=("old","new")
MATCH=("single","shared")
DOMAINS=c.bd.DOMAINS
KEYS=("index","domain","vocab","mode","order")
JOBS=list(product(range(48),DOMAINS,VOCAB,MATCH,range(2)))
CACHE=p.ROOT/"runs"/"repeat"
TOKEN=p.ROOT/"followup"/"repeat_tokens.json"
DIRECT=(0,24)
# Four states, all questions per state. Sixteen rows in total.
STATES=(0,6,9,15)
PROBES=tuple(product(c.RANGE,STATES))
SOURCES=["followup/"+s for s in ("repeat_plan.md","repeat_data.py","repeat_tokens.py","repeat_tokens.json",
         "repeat_run.py","repeat_apply.py","repeat_decode.py","cross_data.py","cross_apply.py","cross_text.py","blend_data.py",
         "blend_apply.py","orbit_data.py","rule_data.py","three_data.py","mapprobe_data.py","allocation.py")]


def bank():
    old={v for h in c.bank()+prior.bank() for v in h["names"]}
    old.update(w for row in json.loads((p.OUT/"cohorts.json").read_bytes())["groups"].values() for w in row.get("nouns",[]))
    nouns={v for seed,group in BANKS for v in group.split()}
    words=[v for dom in DOMAINS for v in prior.palette(dom)+FRESH[dom]]
    assert len(old)==174 and len(nouns)==24 and old.isdisjoint(nouns)
    assert len(set(words))==len(words)==34 and nouns.isdisjoint(words)
    out=[]
    for seed,group in BANKS:
        assignments=[(i,j,r) for i,j in permutations(c.RANGE,2) for r in (0,1)]
        random.Random(seed+101).shuffle(assignments)
        for h,swap in zip(p.make_bank(seed,group,size=24),assignments,strict=True):
            out.append(dict(h,swap=swap))
    return out


def variant(h,mode):
    assert mode in MATCH
    if mode=="single":
        return h
    i,j,r=h["swap"]
    values=list(h["colors"])
    values[2*j+(1-r)]=values[2*i+r]
    return dict(h,colors="".join(values))


def palette(dom,vocab):
    assert vocab in VOCAB
    return c.bd.palette(dom) if vocab=="old" else FRESH[dom]


def prompts(h,dom,vocab,mode,order):
    full=c.prompts(variant(h,mode),dom,"ab",1,order)
    if vocab=="old":
        return full
    palette=FRESH[dom]
    replace=dict(zip(c.bd.palette(dom),palette,strict=True))
    def change(item):
        info,text,prefix,_=item
        lines=text.splitlines()
        for i in range(2,10):
            before,word=lines[i][:-1].rsplit(" ",1)
            lines[i]=before+" "+replace[word]+"."
        return info,"\n".join(lines),prefix,palette
    return [list(map(change,group)) for group in full]


def short(groups):
    # Per question and site store the four variants of the B-labelled input.
    # The A-labelled input uses the same rows in the reverse order within each pair.
    return [u for group in groups for site in c.RANGE for u in t.quartet(group[0],site)]


def design():
    seen=bank()
    for h in seen:
        a=h["colors"]
        b=variant(h,"shared")["colors"]
        assert len(set(a))==8 and sorted(Counter(b).values())==[1]*6+[2]
        assert sum(u!=v for u,v in zip(a,b,strict=True))==1
        assert all(b[2*j]!=b[2*j+1] for j in c.RANGE)
    assert len(seen)==len({p.fingerprint(h) for h in seen})==48
    assert len(JOBS)==768 and len(set(JOBS))==768
    print("R48V",p.fingerprint(seen),"paired one-word changes",len(JOBS),"groups")


if __name__=="__main__":
    design()
