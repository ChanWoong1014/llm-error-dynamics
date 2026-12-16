"""Map already frozen N scores to unique quartets. No answers enter this file."""
from collections import Counter
from functools import lru_cache
from itertools import product
import json

import cross_data as c
import cross_text as t
import fact_data as f
import panel as p
import repeat_data as r

CACHE=p.ROOT/"runs"/"interaction"
SCOPE=("V96","single","shared")
FRESH=("base","subtract","control","center","joint","sham")
SOURCES=sorted(set(c.SOURCES+r.SOURCES+f.COMMON+["followup/"+s for s in (
    "interaction_data.py","interaction_apply.py","interaction_run.py","interaction_plan.md",
    "fact_select.py","transfer_predict.py")]))
Q=range(4)
# Stored in fact order: reversed rule B,A then ordinary rule B,A.
# For the B-labelled ordinary input, natural / label / rule / both = 2,3,0,1.
NAT=(2,3,0,1)
EXAMPLES=(0,6,9,15)


def files(tag):
    return [f"results/followup/{s}" for s in (
        f"mapprobe_{tag}_screen.csv",f"fact_{tag}_spec.json",f"cross_{tag}.json",
        f"fact_{tag}.json",f"repeat_{tag}.json",f"fact_screen_{tag}.json")]


def specification(tag):
    plan=json.loads((p.OUT/f"fact_{tag}_spec.json").read_bytes())
    assert plan["tag"]==tag and plan["inputs"]==p.filehash(p.OUT/f"fact_screen_{tag}.json")
    assert plan["source"]==p.filehash(p.ROOT/"followup"/"fact_select.py")
    for spec in plan["groups"].values():
        sites=spec["sites"]
        active,other=sites["H"],sites["control"]
        assert sorted(x[0] for x in active)==sorted(x[0] for x in other)
        assert len(active)==len(set(map(tuple,active))) and not any(x in active for x in other)
    return plan["groups"]


@lru_cache(None)
def bank(first):
    return c.bank() if first else r.bank()


def inputs(key):
    group,i,dom,o=key
    h=bank(group=="V96")[i]
    if group=="V96":
        return c.prompts(h,dom,"ab",1,o)
    return r.prompts(h,dom,"new",group,o)


def raw(tag,first):
    """Take only original group inputs and unedited scores. No target columns."""
    kind="cross" if first else "repeat"
    data=json.loads((p.OUT/f"{kind}_{tag}.json").read_bytes())
    config=data["config"]
    assert data["stamp"]==p.fingerprint(config) and config["tag"]==tag
    assert (config["readers"]["N"] if first else config["reader"])==c.SELECTED[tag]["N"]
    jobs=c.JOBS if first else r.JOBS
    assert config["histories"]==p.fingerprint(bank(first)) and config["jobs"]==p.fingerprint(jobs)
    for job,entry in zip(jobs,data["entries"],strict=True):
        i,dom,a,b,o=job
        if (first and (a,b)!=("ab",1)) or (not first and a!="new"):
            continue
        assert job==tuple(entry["job"]) and entry["stamp"]==data["stamp"]
        rec=entry["result"]
        assert entry["sha"]==p.fingerprint(rec)
        score=rec["matrices"]["N_noun_colon"] if first else rec["N"]
        yield ("V96" if first else b,i,dom,o),c.unpack(score,4,64)


def picks(dots):
    assert len(dots)==64
    return tuple(t.best(row) for row in dots)


def required(key,sites):
    """Cache every accessed (question, row) pair. V96 already has all name matches."""
    group,i,dom,o=key
    needed={(q,sites[16*q+x]) for q,x in c.POINTS}
    if group=="V96":
        # Only a cache comparison, never used to reroute any answer.
        done={(q,bank(True)[i]["order"].index(str(q))) for q in Q}
        needed=(needed-done)|(done if i in c.DIRECT else set())
    return tuple(sorted(needed))


def layout(tag):
    table={k:v for first in (True,False) for k,v in raw(tag,first)}
    assert Counter(k[0] for k in table)=={"V96":384,"single":192,"shared":192}
    queue={}
    for key,dots in table.items():
        needed=required(key,picks(dots))
        for offset in range(0,len(needed),4):
            items=needed[offset:offset+4]
            # Padding only repeats this quartet. Heads never mix distinct groups of four.
            queue[(*key,offset//4)]=items+items[:1]*(4-len(items))
    return table,queue


def bit(record,site):
    row=t.ROW.fullmatch(record[1].splitlines()[10+site])
    return "BA".index(row[2])


def canonical(record,site):
    """Put both possible observed statuses in the same order before batching."""
    seq=t.quartet(record,site)
    b=bit(record,site)
    return [seq[j^b] for j in NAT]


def pack(full,pairs):
    seq=[s for q,a in pairs for s in canonical(full[q][0],a)]
    assert len(seq)==16
    f.condition(seq)
    return seq


def oriented(rows,b):
    assert len(rows)==4 and b in (0,1)
    return [rows[j^b] for j in NAT]


def vote(rows,b):
    z=oriented(rows,b)
    return dict(U=t.best(z[0]),X=t.best(t.difference(z)))


def probe(key,part):
    group,i,dom,o=key
    return group!="V96" and i in r.DIRECT and part==0


def example_rows(full):
    return [full[q][x] for q,x in enumerate(EXAMPLES)]*4
