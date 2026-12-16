"""V96: restricted attention readout vs actual use. CPU definitions."""
from itertools import product
from math import exp,fsum

import cross_data as c
import panel as p

CACHE=p.ROOT/"runs"/"bridge"
HIST=(*range(12),*range(48,60))
JOBS=list(product(HIST,c.bd.DOMAINS))
HEADS=("N","N0","R","R0","T")
# T is the receiver of the old F operation.
EDIT={f"{h}_{op}":h for h in HEADS[:4] for op in ("flat","own","next")}
EDIT.update(R_center="R",R0_center="R0",R_route="R",F="T",NF="T",NC="T")
MODES=("B",*EDIT)
MIXTURES=("F_R","F_N","NF_R","NF_N","NC_N","N_U","N_X")
SOURCES=c.SOURCES+["followup/"+k for k in ("bridge_plan.md","bridge_data.py",
            "bridge_apply.py","bridge_run.py")]
assert len(JOBS)==48 and len(MODES)==19 and len(set(SOURCES))==len(SOURCES)


def sites(tag):
    total=dict(g2=32,q15=12)[tag]
    normal=c.SELECTED[tag]["N"]
    old,receiver=p.sites(tag)
    assert old[0]<receiver[0] and normal[0]<old[0]
    def other(pair):
        return [pair[0],(pair[1]+total//2)%total]
    return dict(N=normal,N0=other(normal),R=old,R0=other(old),T=receiver)


def prompts(history,domain):
    return c.prompts(history,domain,"ab",1,0)


def reference(i,dom):
    return c.JOBS.index((i,dom,"ab",1,0))


def reweight(key,site,row,rt,nt,center):
    """Independent scalar check of all destinations. rt and nt are literal observed picks."""
    if key.endswith("_flat"):
        return [.25]*4
    if key.endswith("_center"):
        e=[exp(x-max(center)) for x in center]
        return [x/fsum(e) for x in e]
    if key.endswith("_own"):
        j=site
    elif key.endswith("_next"):
        j=(site+1)%4
    elif key in ("F","NF"):
        j=row.index(row[rt if key=="F" else nt])
    elif key in ("NC","R_route"):
        j=nt
    else:
        raise KeyError(key)
    return [float(k==j) for k in range(4)]
