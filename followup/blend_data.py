"""Fresh paired color and location prompts for a single final test of J."""
from collections import Counter
from itertools import product
import json
import panel as p
import orbit_data as d
import rule_data as rd

VOCAB=((920207,"hat ball book cup bag file sign pen token photo key plate"),
       (920209,"scanner calendar wallet router chart package cap pad case journal sensor document"))
DOMAINS=("color","location")
ROOMS="office hall library studio gym warehouse store gallery".split()
TAGS=d.TAGS
JOBS=list(product(range(96),DOMAINS,("ab","ar"),(1,0),range(2),range(4)))
KEYS=("index","domain","code","rule","order","q")
MODES=("only","unit")
ARMS=("B","C","F","Unit")
CACHE=p.ROOT/"runs"/"blend"
SOURCES=["followup/"+k+".py" for k in ("blend_data","blend_run","blend_apply","blend_tokens",
         "orbit_data","rule_data","rule_run","single_pass","confirm_data","online_apply","online_text")]
SOURCES+=["followup/blend_plan.md","followup/blend_tokens.json"]


def bank():
    histories=[]
    for seed,names in VOCAB:
        part=p.make_bank(seed,names)
        assert len(part)==48 and set(Counter(h["frame"] for h in part).values())=={12}
        assert set(Counter(h["order"] for h in part).values())=={2}
        histories+=part
    return histories


def palette(domain):
    assert domain in DOMAINS
    return p.PALETTE if domain=="color" else ROOMS


def prompt(h,domain,c,r,o,q):
    base=d.prompt(h,c,r,o,q)
    if domain=="color":
        return base
    assert domain=="location"
    rows=[]
    facts=[]
    for fact in p.facts(h):
        prefix,word=fact[:-1].rsplit(" ",1)
        facts.append(prefix.replace(" color of the "," location of the ")+" the "+ROOMS[p.PALETTE.index(word)]+".")
    intro="Each object has its own move decision. Treat the labels as codes and use the key below."
    rules=rd.heading(rd.WORDS[c],o,r).replace(" color."," location.")
    for _,text,_,_ in base:
        decisions=text.splitlines()[10:14]
        ask=f"What is the final location of the {h['names'][q]}? Give only the location."
        body="\n".join([intro,rules,*facts,*decisions,ask])
        assert len(body.splitlines())==15
        rows.append(({"domain":"multi"},body,"The final location is the",ROOMS))
    return rows


def compact(record,site,kind="unit"):
    """Use only one literal prompt plus its predicted verdict position."""
    info,text,suffix,candidates=record
    assert kind in MODES and site in range(4)
    lines=text.splitlines()
    assert len(lines)==15
    line=lines[10+site]
    assert line.startswith("Change for the ")
    chosen=line.split(": ")[0].removeprefix("Change for the ")
    facts=[s for s in lines[2:10] if kind=="only" or f" of the {chosen} " in s]
    assert len(facts)==(8 if kind=="only" else 2)
    return info,"\n".join([*lines[:2],*facts,line,lines[-1]]),suffix,candidates


def design():
    bank0=bank()
    old=json.loads((p.OUT/"cohorts.json").read_bytes())["groups"]
    old={w for k,r in old.items() if k!="J96" for w in r.get("nouns",[])}
    names={w for h in bank0 for w in h["names"]}
    assert len(old)==108 and len(names)==24 and names.isdisjoint(old)
    assert len(JOBS)==6144 and len(set(ROOMS))==8
    assert not set(ROOMS)&(names|set(p.PALETTE))
    print("Fresh histories",p.fingerprint(bank0),len(JOBS),"batches",flush=True)


if __name__=="__main__":
    design()
