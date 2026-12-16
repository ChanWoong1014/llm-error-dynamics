"""Fixed disjoint subsets of the four average and rule-sensitive heads on J96."""
from collections import Counter
from itertools import product
import json

import cross_data as c
import fact_data as d
import panel as p

BITS={1:"shared",2:"average_only",4:"rule_only"}
SITES=("selected","control")
OPS=("flat","minus")
HIST=(*range(24),*range(48,72))
JOBS=tuple(product(HIST,c.bd.DOMAINS,range(2)))
CACHE=p.ROOT/"runs"/"overlap"
NAMES=("base",*(f"{op}_{site}_{k}" for op,site,k in product(OPS,SITES,range(1,8))),"plus")
COMMON={"base":"base","flat_selected_3":"A","flat_selected_5":"D",
        "flat_control_3":"A_control","flat_control_5":"D_control",
        "minus_selected_7":"subtract","minus_control_7":"control"}
assert len(NAMES)==30 and len(JOBS)==192


def sources(tag):
    return d.COMMON+["followup/"+s for s in ("overlap_plan.md","overlap_data.py","overlap_run.py",
        "fact_select.py","cross_plan.md","cross_data.py")]+[f"results/followup/fact_{tag}_spec.json"]


def groups(spec,heads):
    declared=spec["sites"]
    named={name:tuple(map(tuple,v)) for name,v in declared.items()}
    assert spec["method"]=="joint"
    calculated,method=d.paired_control({k:list(named[k]) for k in ("A","D")},heads)
    assert method=="joint" and all(set(calculated[k])==set(named[k]) for k in declared)
    def separate(a,b):
        x,y=set(named[a]),set(named[b])
        assert len(x)==len(y)==4 and len(x&y) in (2,3)
        return {1:x&y,2:x-y,4:y-x}
    selected=separate("A","D")
    control=separate("A_control","D_control")
    for bit in BITS:
        assert Counter(l for l,h in selected[bit])==Counter(l for l,h in control[bit])
    return dict(selected=selected,control=control)


def arms(subsets):
    result={"base":("base",[])}
    for op,site,k in product(OPS,SITES,range(1,8)):
        chosen=sorted(pair for bit,g in subsets[site].items() if bit&k for pair in g)
        assert chosen and len(set(chosen))==len(chosen)
        result[f"{op}_{site}_{k}"]=("A" if op=="flat" else "subtract",chosen)
    result["plus"]=("add",sorted(subsets["selected"][2]))
    assert tuple(result)==NAMES
    return result


def plan(tag):
    path=p.OUT/f"fact_{tag}_spec.json"
    meta=json.loads(path.read_bytes())
    assert meta["tag"]==tag and meta["inputs"]==p.filehash(p.OUT/f"fact_screen_{tag}.json")
    assert meta["source"]==p.filehash(p.ROOT/"followup"/"fact_select.py")
    selected=meta["groups"]
    for dom in c.bd.DOMAINS:
        spec=selected[dom]
        options=arms(groups(spec,d.COUNT[tag][1]))
        for k,v in COMMON.items():
            assert set(options[k][1])==set(map(tuple,d.frozen_sites(spec,v)))
    return selected


def instructions(tag):
    return {dom:arms(groups(spec,d.COUNT[tag][1])) for dom,spec in plan(tag).items()}


if __name__=="__main__":
    for model in c.bd.TAGS:
        print(model,p.fingerprint(instructions(model)))
