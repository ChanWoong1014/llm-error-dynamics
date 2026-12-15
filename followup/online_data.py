"""H96 reuse only. Chronological positions for execution validation."""
from itertools import product
import panel as p
import orbit_data as d

CACHE=p.ROOT/"runs"/"online"
JOBS=[(16,i,o,q) for i,o,q in product(range(96),range(2),range(4))]
JOBS.extend((1,i,o,q) for i,o,q in product((0,1,2,48,49,50),range(2),range(4)))
assert len(JOBS)==816
KEYS=("batch","index","order","q")
NAMES=("original","v0","v1","v2")
SOURCES=["followup/"+k+".py" for k in ("online_data","online_run","online_text","online_apply",
               "orbit_data","single_pass","confirm_data","rule_data","rule_run")]+["followup/online_plan.md"]


def states(size,i,o,q):
    return range(16) if size==16 else ((i+o+q)%16,)


def records(h,batch,i,o,q):
    prompts=d.prompt(h,"ab",1,o,q)
    return [prompts[v] for v in states(batch,i,o,q)]
