"""Matched short-prompt diagnostics on J96 development histories only."""
from itertools import product
import re
import panel as p
import blend_data as bd
import mapprobe_data as mp

HIST=mp.HIST
JOBS=list(product(HIST,bd.DOMAINS,range(2)))
GRID=list(product(range(4),range(2),range(2)))  # object, direction, label
TIMES=("was_is","is_was","is_is","was_was")
VAR=tuple(name+suffix for name in TIMES for suffix in ("","_turn"))+("swap","answer","neutral")
PATCH=("erase","invert","roll","donor")
CACHE=p.ROOT/"runs"/"signal"
SOURCES=["followup/"+k for k in ("signal_plan.md","signal_data.py","signal_run.py",
         "blend_data.py","orbit_data.py","rule_data.py","mapprobe_data.py")]


def cuts(n):
    a=(n//2,n*3//4,n*9//10,n)
    assert len(set(a))==4
    return a


def variant(row,name,dom):
    assert name in VAR
    info,text,suffix,candidates=row
    lines=text.splitlines()
    assert len(lines)==6 and "Change for the " in lines[4]
    if name=="answer":
        suffix="Answer:"
    elif name=="neutral":
        # Matched code prompt, changing only the eight values across domains.
        lines=[x.replace("paint decision","update decision").replace("move decision","update decision")
               .replace("color","code").replace("location","code") for x in lines]
        if dom=="location":
            for j in (2,3):
                pre,det,end=lines[j].rsplit(" ",2)
                assert det=="the"
                lines[j]=pre+" "+end
        suffix="Answer:"
    elif name=="swap":
        a,b=lines[2].rsplit(" ",1)
        c,d=lines[3].rsplit(" ",1)
        lines[2],lines[3]=a+" "+d,c+" "+b
    else:
        orig,prop=name.removesuffix("_turn").split("_")
        for j in (2,3):
            kind=lines[j].split()[1]
            verb={"original":orig,"proposed":prop}[kind]
            # Only the verb after the one-word noun may change.
            lines[j],count=re.subn(r"(?<= of the )(\S+) (?:is|was) ",r"\1 "+verb+" ",lines[j])
            assert count==1
        if name.endswith("_turn"):
            lines[2],lines[3]=lines[3],lines[2]
    value=info,"\n".join(lines),suffix,candidates
    if name=="was_is":
        assert value==row
    return value


def batches(h,dom,o):
    prompts={(q,r):bd.prompt(h,dom,"ab",r,o,q) for q,r,b in GRID if b==0}
    native=[bd.compact(prompts[q,r][b*15],h["order"].index(str(q))) for q,r,b in GRID]
    return {v:[variant(x,v,dom) for x in native] for v in VAR}


def signs():
    return [(2*b-1)*(1-2*r) for q,r,b in GRID]


def ids(h,q,variant):
    a,b=map(int,h["colors"][q*2:q*2+2])
    return (b,a) if variant=="swap" else (a,b)
