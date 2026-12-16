"""Literal-input operations for V96. No history, row answers or correctness labels."""
from itertools import permutations
from math import fsum
import re

from blend_data import compact

RULE=re.compile(r"(The label )(\S+)( selects the )(\S+)( (?:color|location)\.)")
ROW=re.compile(r"Change for the (\w+): (\w+)\.")
NAME=re.compile(r"^The (?:original|proposed) (?:color|location) of the (\w+) ")
ASK=re.compile(r"What is the final (?:color|location) of the (\w+)\?")
PERMS=tuple(permutations(range(4)))


def prompts(record):
    """Four possible questions in order of first appearance in facts."""
    info,text,suffix,palette=record
    lines=text.splitlines()
    assert len(lines)==15
    names=list(dict.fromkeys(NAME.match(line)[1] for line in lines[2:10]))
    start,end=ASK.match(lines[-1]).span(1)
    assert len(names)==len(set(names))==4
    original=names.index(lines[-1][start:end])
    items=[]
    for token in names:
        question=lines[-1][:start]+token+lines[-1][end:]
        items.append((info,"\n".join([*lines[:-1],question]),suffix,palette))
    assert items[original]==record
    return items,original


def labels(record):
    rules=list(RULE.finditer(record[1].splitlines()[1]))
    assert len(rules)==2 and rules[0][2]!=rules[1][2] and rules[0][4]!=rules[1][4]
    return tuple(x[2] for x in rules)


def literal_site(record):
    """Explicit lexical lookup, used as a structural control only."""
    lines=record[1].splitlines()
    sought=ASK.match(lines[-1])[1]
    return [ROW.fullmatch(x)[1] for x in lines[10:14]].index(sought)


def quartet(record,index,*,short=True,reorder=False):
    """Make a matched group without interpreting a label, question or value.

    Keep rule order fixed. Flip its two RHS strings and/or the chosen row's
    label. Everything outside these exact spans remains identical.
    """
    assert 0<=index<4
    words=labels(record)
    info,text,suffix,palette=compact(record,index) if short else record
    lines=text.splitlines()
    pos=4 if short else 10+index
    a,b=list(RULE.finditer(lines[1]))
    assert a[0]+" "+b[0]==lines[1]
    def render(match,new):
        return "".join(new if k==4 else match[k] for k in range(1,6))
    row=ROW.fullmatch(lines[pos])
    k=words.index(row[2])
    def item(rule,bit):
        logic=([render(a,b[4]),render(b,a[4])] if rule else [a[0],b[0]])
        changed=list(lines)
        changed[1]=" ".join(reversed(logic) if reorder else logic)
        changed[pos]=lines[pos][:row.start(2)]+words[k^bit]+lines[pos][row.end(2):]
        return info,"\n".join(changed),suffix,palette
    return [item(r,b) for r in (0,1) for b in (0,1)]


def best(v):
    return max(range(len(v)),key=v.__getitem__)


def assign(scores):
    """Input is a numeric 4x4 matrix. It contains no row names."""
    assert len(scores)==4 and all(len(x)==4 for x in scores)
    weights=[fsum(row[j] for row,j in zip(scores,perm)) for perm in PERMS]
    index=best(weights)
    return PERMS[index],weights.count(weights[index])>1


def difference(z):
    """Signed mixed difference of four unnormalised score vectors."""
    a,b,c,d=z
    return tuple(((u-v)+(t-w))*.25 for u,v,w,t in zip(a,b,c,d,strict=True))


def contrast(z):
    a,b,c,d=z
    return {"U":a,
            "flip":tuple((x-y)*.5 for x,y in zip(a,b,strict=True)),
            "rule":tuple((x-y)*.5 for x,y in zip(a,c,strict=True)),
            "double":tuple((x+y)*.5 for x,y in zip(a,d,strict=True)),
            "X":difference(z)}


def mask(record,index,scores):
    """Optional two-answer restriction uses the fact values explicitly."""
    _,text,_,candidates=compact(record,index)
    allowed=[line[:-1].rsplit(" ",1)[1] for line in text.splitlines()[2:4]]
    assert len(set(allowed))==2 and set(allowed)<=set(candidates)
    return max((k for k,v in enumerate(candidates) if v in allowed),key=scores.__getitem__)
