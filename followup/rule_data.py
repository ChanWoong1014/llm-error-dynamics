"""Orthogonal rule direction, sentence order, timing and label family."""
from itertools import product
import panel as p

SEED=814927
NOUNS="banner branch cover deck folder gate lid mask paper patch shell stand"
WORDS={"ar":("accepted","rejected"),"ab":("A","B")}
GRID=list(product(WORDS,["before","after"],range(2)))
INTRO="Each object has its own paint decision. Treat the labels as codes and use the key below."
SUFFIX="The final color is"
TAGS=["g2","q15"]


def bank():
    out=p.make_bank(SEED,NOUNS)
    old={w for h in p.histories() for w in h["names"]}
    assert old.isdisjoint(NOUNS.split())
    return out


def heading(words,rev,direction):
    a,b=words
    values=["proposed","original"]
    rules=[f"The label {a} selects the {values[direction]} color.",
           f"The label {b} selects the {values[1-direction]} color."]
    if rev:
        rules.reverse()
    return " ".join(rules)


def multi(h,q,code,timing,rev,direction):
    words=WORDS[code]
    rule=heading(words,rev,direction)
    intro=INTRO+("\n"+rule if timing=="before" else "")
    tail=rule if timing=="after" else ""
    return p.prompts(h,q,words,intro=intro,tail=tail,suffix=SUFFIX)


def single(h,code,timing,rev,direction):
    rows=[]
    for q in range(4):
        full=multi(h,q,code,timing,rev,direction)
        for bit in (0,1):
            info,prompt,suffix,answers=full[bit*15]
            other=[h["names"][i] for i in range(4) if i!=q]
            text="\n".join(line for line in prompt.splitlines()
                           if not any(" the "+name+" " in line or " the "+name+":" in line for name in other))
            assert len(text.splitlines())==6
            assert text.count("Change for the ")==1
            rows.append((info,text,suffix,answers))
    return rows


def truth(h,q,bit,direction):
    return int(h["colors"][2*q+(bit^direction)])


def index_grid():
    return [dict(code=c,timing=t,rev=r) for c,t,r in GRID]
