"""V96 matched verbal cue diagnostics. The two 24-history subsets are reused."""
from itertools import product
import json
import re
import panel as p
import blend_data as bd
import cross_data as c
import fact_data as d
import signal_data as sd

HIST=(*range(24),*range(48,72))
JOBS=list(product(HIST,bd.DOMAINS,range(2)))
TEMPLATES=(tuple(product(("native",),sd.TIMES,("is","was","answer")))+
           tuple(product(("plain","article"),sd.TIMES[:2],("is","was")))+
           (("colon","none","answer"),))
BASE="native.was_is.is"
GROUPS=("A","D","A_control","D_control")
CACHE=p.ROOT/"runs"/"cue"
FILES=d.COMMON+["followup/"+x for x in ("cue_data.py","cue_plan.md","cue_run.py",
     "cross_data.py","cross_plan.md","cue_tokens.json","cue_tokens.py")]
TOKENFILE=p.ROOT/"followup"/"cue_tokens.json"
assert len(TEMPLATES)==21 and len(JOBS)==192


def form(row,dom,mode,tense,answer):
    info,body,affix,palette=row
    if mode=="colon":
        lines=body.splitlines()
        for i in (2,3):
            lines[i],count=re.subn(" (?:was|is) ",": ",lines[i])
            assert count==1
        return info,"\n".join(lines),"Answer:",palette
    v=sd.variant(row,tense,dom)
    if mode=="native":
        suffix="Answer:" if answer=="answer" else affix.replace(" is"," "+answer)
        return info,v[1],suffix,palette
    assert mode in ("plain","article") and answer in ("is","was")
    text=sd.variant(v,"neutral",dom)[1].splitlines()
    if mode=="article":
        for i in (2,3):
            front,last=text[i].rsplit(" ",1)
            text[i]=front+" the "+last
    suffix="The final code "+answer+(" the" if mode=="article" else "")
    return info,"\n".join(text),suffix,palette


def trials(h,dom,order):
    original=d.prompts(h,dom,order)
    variants={".".join(k):[form(row,dom,*k) for row in original] for k in TEMPLATES}
    assert variants[BASE]==original and len(variants)==21
    return variants


def spec(tag):
    return json.loads((p.OUT/f"fact_{tag}_spec.json").read_bytes())["groups"]


def sites(plan):
    return sorted(set(tuple(x) for grp in GROUPS for x in plan["sites"][grp]))


def sources(tag):
    return FILES+[f"results/followup/fact_{tag}_spec.json"]
