"""Locked wording checks. No new locator, outcome information or model import."""
from collections import Counter
from itertools import product
import re

import interaction_data as it
import panel as p
import swap_data as sw

CACHE=p.ROOT/"runs"/"framing"
PLAN="followup/framing_plan.md"
ARMS=("base","intro","field","both")
REFERENCE=("base","both")
DOMAINS=("color","location")
META=("model","revision","manifest","dtype","chat_date","torch","transformers")
CHECK=(0,24)
KEYS=tuple(product(range(48),DOMAINS,range(2)))
SOURCES=sorted(set(it.SOURCES+sw.u.FILES+[PLAN]+["followup/"+f for f in (
    "framing_data.py","framing_run.py","framing_apply.py","framing_tokens.py",
    "swap_data.py","swap_apply.py","cue_run.py","swap_plan.md")]))


def sources(tag):
    return sorted(set(SOURCES+[f"results/followup/{name}" for name in (
        f"repeat_{tag}.json",f"mapprobe_{tag}_screen.csv",f"fact_{tag}_spec.json",f"fact_screen_{tag}.json")]))


def render(record,domain,arm):
    """Change only the introductory action and/or seven whole-word field mentions."""
    assert domain in DOMAINS and arm in ARMS
    if arm=="base":
        return record
    meta,body,suffix,options=record
    lines=body.splitlines()
    assert len(lines)==6 and len(set(options))==8
    intro=dict(color="paint",location="move")[domain]
    if arm in ("intro","both"):
        assert lines[0].count(intro+" decision")==1
        lines[0]=lines[0].replace(intro+" decision","update decision")
    if arm in ("field","both"):
        pattern=re.compile(r"\b"+domain+r"\b")
        lines[1:]=[pattern.sub("code",s) for s in lines[1:]]
        suffix=pattern.sub("code",suffix)
        assert not pattern.search("\n".join(lines+[suffix]))
        assert sum(len(re.findall(r"\bcode\b",line)) for line in lines+[suffix])==7
    return meta,"\n".join(lines),suffix,options


def full(key):
    i,dom,o=key
    return it.inputs(("single",i,dom,o))


def reference_pairs(key):
    # Only determines which additional diagnostic rows to cache. The applied
    # method must always pick its row from the original dot products.
    groups=full(key)
    return tuple((q,it.t.literal_site(groups[q][0])) for q in it.Q)


def batches(key,selected):
    assert len(selected)==64 and all(a in it.Q for a in selected)
    exact=reference_pairs(key)
    required={(q,selected[16*q+x]) for q,x in it.c.POINTS}
    missing=sorted(required-set(exact))
    yield exact
    for offset in range(0,len(missing),4):
        part=tuple(missing[offset:offset+4])
        yield part+part[:1]*(4-len(part))


def design(tag):
    table={(i,dom,o):dots for (group,i,dom,o),dots in it.raw(tag,False) if group=="single"}
    assert tuple(table)==KEYS and len(table)==192
    queue={}
    for key,dots in table.items():
        for part,pairs in enumerate(batches(key,it.picks(dots))):
            queue[(*key,part)]=pairs
    assert Counter(num for *_,num in queue)[0]==192
    return table,queue


def configs(tag,table,queue):
    return dict(jobs=p.fingerprint(list(queue.items())),dots=p.fingerprint(list(table.items())),
                batch=16,heads=sw.freeze(sw.sites(tag)),arms=list(ARMS),
                histories=p.fingerprint(it.bank(False)),reader=it.c.SELECTED[tag]["N"])


def prompts(key,pairs):
    baseline=it.pack(full(key),pairs)
    result={name:[render(r,key[1],name) for r in baseline] for name in ARMS}
    assert len({it.f.condition(batch) for batch in result.values()})==1
    return result


def identity(job):
    i,_,_,part=job
    return part==0 and i in CHECK
