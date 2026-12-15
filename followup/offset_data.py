"""Frozen action choices for the disjoint four-row experiment.

Only the calibration reader can access the old data. The row selector takes
one input's four early scores, its verdict tokens, and the frozen table.
It cannot see a recipient answer, the owner, other questions or gold.
"""
import math
import json
from collections import Counter,defaultdict
from statistics import mean

import panel as p

NOUNS="battery bucket door filter handle laptop plug pump speaker stamp switch wire"
SEED=923071
WORDS=p.WORDS["ar"]
LABELS=tuple(format(k,"04b") for k in range(16))
ACTIONS=("B","C","P","N","T","X","G","K","J")
SCORES=("B","R0","R1","R2","R3")


def bank():
    import confirm_data as cd
    import rule_data as rd
    old=set(rd.NOUNS.split()+cd.NOUNS.split())
    old.update(w for h in p.histories() for w in h["names"])
    assert old.isdisjoint(NOUNS.split())
    return p.make_bank(SEED,NOUNS)


def complement(bits):
    return format(int(bits,2)^15,"04b")


def lookup(observations,n):
    """One mean score per position for each of 16 equally common arrays."""
    by=defaultdict(list)
    for bits,values in observations:
        assert bits in LABELS and len(values)==4 and all(map(math.isfinite,values))
        by[bits].append(values)
    assert set(by)==set(LABELS) and all(len(x)==n for x in by.values())
    full={b:list(map(mean,zip(*by[b]))) for b in LABELS}
    single={z:[mean(full[b][i] for b in LABELS if b[i]==z) for i in range(4)] for z in "01"}
    pos=list(map(mean,zip(*full.values())))
    return dict(per_array=n,full=full,single=single,position=pos)


def select(bits,early,mu):
    assert bits in LABELS and len(early)==4 and all(map(math.isfinite,early))
    def winner(v):
        cols=[s-x for s,x in zip(early,v)]
        return cols.index(max(cols))
    c=early.index(max(early))
    conf=1/math.fsum(math.exp(x-early[c]) for x in early)
    t=winner(mu["full"][bits])
    one=[mu["single"][a][i] for i,a in enumerate(bits)]
    actions=dict(B=None,C=c,P=winner(mu["position"]),N=winner(one),T=t,
                 X=winner(mu["full"][complement(bits)]),
                 G=c if bits[c]=="1" and conf>.95 else None,
                 K=c if bits[c]=="0" else None,J=t if bits[t]=="0" else None)
    assert tuple(actions)==ACTIONS
    return actions


def scores(r):
    return [float(r[f"e{k}"]) for k in range(4)]


def freeze(tag):
    path=p.OUT/f"gate_{tag}_ar.csv"
    meta=json.loads(path.with_suffix(".json").read_bytes())
    assert meta["rows"]==p.filehash(path)
    assert meta["config"]["banks"]==p.histories()
    assert meta["config"]["tag"]==tag and meta["config"]["style"]=="ar"
    past=list(p.read_csv(path))
    assert len(past)==6144
    assert {(int(r["index"]),int(r["state"]),int(r["q"])) for r in past}=={
             (i,b,q) for i in range(96) for b in range(16) for q in range(4)}
    def train(rows,n):
        return lookup(((r["bits"],scores(r)) for r in rows),n)
    full=train(past,384)
    # Reproduce the exploratory split, keeping its results out of selection.
    half=train([r for r in past if int(r["index"])<48],192)
    hits=Counter()
    stories=p.histories()
    for r in past:
        if int(r["index"])<48:
            continue
        owner=stories[int(r["index"])]["order"].index(r["q"])
        choices=select(r["bits"],scores(r),half)
        for m in ("C","P","N","T","X"):
            hits[m]+=int(choices[m]==owner)
    return dict(tag=tag,source=path.name,sha=meta["rows"],table=full,
                observed_second_half=dict(questions=3072,hits=dict(hits)))
