"""Development IDs and independent verification for two value-token interventions."""
from itertools import product
from math import isfinite
import struct

import blend_data as bd
import mapprobe_data as mp
import panel as p
import signal_data as sd

JOBS=sd.JOBS
CACHE=p.ROOT/"runs"/"fact"
COUNT={"g2":(40,32),"q15":(28,12)}
FEATURES=("gap","projected","mass")
COMMON=["followup/"+s for s in ("fact_plan.md","fact_data.py","fact_apply.py",
        "blend_data.py","orbit_data.py","rule_data.py","mapprobe_data.py","signal_data.py")]
SOURCES=COMMON+["followup/fact_screen.py"]
MODES=("base","A","A_control","D","D_control","subtract","add","control","center","joint")


def prompts(h,dom,o):
    """Exactly the unmodified J96 U format. One quartet per inquired object."""
    inputs={(q,r):bd.prompt(h,dom,"ab",r,o,q) for q,r,b in sd.GRID if b==0}
    return [bd.compact(inputs[q,r][b*15],h["order"].index(str(q))) for q,r,b in sd.GRID]


def condition(records):
    """Index the role order and label order from the literal text, not its answer."""
    values=[]
    for _,text,_,_ in records:
        lines=text.splitlines()
        assert len(lines)==6 and lines[1].startswith("The label ")
        values.append((int(lines[2].startswith("The proposed ")),int(lines[1].startswith("The label B "))))
    assert len(set(values))==1
    return values[0]


def unpack(data,layers,heads):
    assert set(data)==set(FEATURES)
    n=16*layers*heads
    values={}
    for label,packed in data.items():
        buf=mp.unpack(packed,4*n)
        columns=tuple(struct.iter_unpack("<16f",buf))
        assert len(columns)==layers*heads and all(isfinite(x) for row in columns for x in row)
        if label=="mass":
            assert all(0<=x<=1.00001 for row in columns for x in row)
        values[label]=columns
    return values


def paired_control(site_groups,heads):
    """Match each selected head to an unused one at the same layer if possible."""
    active=sorted(set().union(*site_groups.values()))
    def make(items):
        paired={}
        for l,j in items:
            for off in range(heads):
                alt=(l,(j+heads//2+off)%heads)
                if alt not in active and alt not in paired.values():
                    paired[l,j]=alt
                    break
        return paired
    paired=make(active)
    if len(paired)==len(active):
        controls={k:sorted(paired[a] for a in grp) for k,grp in site_groups.items()}
        method="joint"
    else:
        controls={k:sorted(make(sorted(grp)).values()) for k,grp in site_groups.items()}
        method="split"
    assert set(controls)==set(site_groups)=={"A","D"}
    for k,v in controls.items():
        assert len(set(v))==len(site_groups[k])==4
        assert sorted(l for l,j in v)==sorted(l for l,j in site_groups[k])
        assert set(v).isdisjoint(active)
    allctrl=sorted(set().union(*controls.values()))
    return dict(**site_groups,H=active,A_control=controls["A"],D_control=controls["D"],control=allctrl),method


def frozen_sites(spec,mode):
    assert mode in MODES
    if mode=="base":
        return []
    if mode in ("subtract","add","joint","center"):
        mode="H"
    return spec["sites"][mode]
