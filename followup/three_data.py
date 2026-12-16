"""Independent three-role falsification. Equal role and label support."""
from collections import Counter
from itertools import product,permutations,combinations
import json
import random

import panel as p
import blend_data as bd
import cross_data as cross

POOLS=((956003,"binder canvas certificate controller device dictionary instrument manual parcel"),
       (956051,"alarm container drawing drive kit lens machine panel torch"))
LABEL=("A","B","C")
ROLES=("original","temporary","proposed")
ALIAS=("initial","interim","suggested")
DOMAINS=bd.DOMAINS
FORMS=("same","alias")
XYZ=range(3)
PERMS=tuple(permutations(XYZ))
STATES=tuple(product(XYZ,repeat=3))
ASK=tuple(product(XYZ,range(27)))
PAIRS=tuple((a,b,next(j for j in XYZ if STATES[a][j]!=STATES[b][j]))
            for a,b in combinations(range(27),2) if sum(x!=y for x,y in zip(STATES[a],STATES[b]))==1)
CACHE=p.ROOT/"runs"/"three"
JOBS=list(product(range(48),DOMAINS,FORMS,range(6)))
SHORT=list(product(XYZ,repeat=3))
assert len(PAIRS)==len(ASK)==81 and len(JOBS)==1152


def bank():
    histories=[]
    old={v for h in cross.bank() for v in h["names"]}
    old.update(w for r in json.loads((p.OUT/"cohorts.json").read_bytes())["groups"].values() for w in r.get("nouns",[]))
    names={w for _,v in POOLS for w in v.split()}
    assert len(names)==18 and len(old)==156 and old.isdisjoint(names)
    for seed,words in POOLS:
        rng=random.Random(seed)
        vocab=words.split()
        assert len(vocab)==9
        first,row,header=[rng.sample(list(PERMS)*4,24) for _ in XYZ]
        for i in range(24):
            if i%3==0:
                seq=rng.sample(vocab,9)
            start=(i%3)*3
            histories.append(dict(seed=seed,index=i,names=seq[start:start+3],values=rng.sample(range(9),9),
                                  facts=first[i],rows=row[i],header=header[i]))
    assert Counter(w for h in histories for w in h["names"])==Counter({w:8 for w in names})
    return histories


TOKEN=p.ROOT/"followup"/"three_tokens.json"
DIRECT=(0,24)
MIXED=tuple((j%3,(j*5+3)%27) for j in range(9))
SOURCES=["followup/"+s for s in ("three_plan.md","three_data.py","three_text.py",
       "three_apply.py","three_run.py","three_tokens.py","three_tokens.json","cross_data.py",
       "blend_data.py","orbit_data.py","rule_data.py","mapprobe_data.py")]


def palette(dom):
    assert dom in DOMAINS
    return [*bd.palette(dom),"gold" if dom=="color" else "lab"]


def build(h,dom,form,permutation):
    assert form in FORMS
    colors=palette(dom)
    action="paint" if dom=="color" else "move"
    intro=f"Each object has its own {action} decision. Treat the labels as codes and use the key below."
    mapping=PERMS[permutation]
    rules=" ".join(f"The label {LABEL[k]} selects the {ROLES[mapping[k]]} {dom}." for k in h["header"])
    det=" the" if dom=="location" else ""
    roles=ALIAS if form=="alias" else ROLES
    facts=[]
    for q in XYZ:
        for role in h["facts"]:
            word=colors[h["values"][3*q+role]]
            verb="was" if role==0 else "is"
            facts.append(f"The {roles[role]} {dom} of the {h['names'][q]} {verb}{det} {word}.")
    decisions=[["Change for the "+h["names"][q]+": "+LABEL[s[q]]+"." for q in h["rows"]] for s in STATES]
    prefix=[intro,rules,*facts]
    questions=[f"What is the final {dom} of the {word}? Give only the {dom}." for word in h["names"]]
    end=f"The final {dom} is{det}"
    return [({"domain":"multi"},"\n".join((*prefix,*decisions[x],questions[q])),end,colors)
            for q,x in ASK]


def short(full):
    from three_text import cut
    return [cut(full[27*q+13*b],a) for q,a,b in SHORT]


def target(h,pi,q,x):
    return h["values"][3*q+PERMS[pi][STATES[x][q]]]


def design():
    stories=bank()
    for base in (0,24):
        for f in ("rows","facts","header"):
            assert Counter(h[f] for h in stories[base:base+24])==Counter({v:4 for v in PERMS})
    for dom in DOMAINS:
        words=palette(dom)
        assert len(set(words))==9 and set(words).isdisjoint(w for h in stories for w in h["names"])
    assert len(set(h["seed"] for h in stories))==2
    assert len(set(p.fingerprint(x) for x in stories))==len(stories)==48
    print("Three values",p.fingerprint(stories),len(JOBS),"batches of groups")


if __name__=="__main__":
    design()
