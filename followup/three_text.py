"""Read one literal prompt. No answer index or external matching table."""
import re
from math import fsum

RULE=re.compile(r"(The label )(\S+)( selects the )(\S+)( (?:color|location)\.)")
ROW=re.compile(r"Change for the (\w+): (\w+)\.")
QUESTION=re.compile(r"What is the final (?:color|location) of the (\w+)\?")
ALL=range(3)


def cut(record,site):
    header,text,tail,options=record
    lines=text.splitlines()
    assert len(lines)==15 and site in ALL
    row=lines[11+site]
    name=ROW.fullmatch(row)[1]
    facts=[s for s in lines[2:11] if f" of the {name} " in s]
    assert len(facts)==3
    return header,"\n".join([*lines[:2],*facts,row,lines[-1]]),tail,options


def literal(record):
    lines=record[1].splitlines()
    name=QUESTION.match(lines[-1])[1]
    return [ROW.fullmatch(line)[1] for line in lines[11:14]].index(name)


def grid(record,site):
    """First input is unchanged. Shift the rule slots and the label independently."""
    header,text,tail,palette=cut(record,site)
    lines=text.splitlines()
    rules=list(RULE.finditer(lines[1]))
    assert len(rules)==3 and lines[1]==" ".join(x[0] for x in rules)
    labels=[r[2] for r in rules]
    assert len(set(labels))==len({r[4] for r in rules})==3
    item=ROW.fullmatch(lines[5])
    start=labels.index(item[2])
    rows=[]
    for shift in ALL:
        table=[]
        for j,x in enumerate(rules):
            table.append("".join([x[1],x[2],x[3],rules[(j+shift)%3][4],x[5]]))
        for jump in ALL:
            blue=list(lines)
            blue[1]=" ".join(table)
            blue[5]=lines[5][:item.start(2)]+labels[(start+jump)%3]+lines[5][item.end(2):]
            rows.append((header,"\n".join(blue),tail,palette))
    assert rows[0]==(header,text,tail,palette)
    return rows


def best(z):
    return max(range(len(z)),key=z.__getitem__)


def scores(values):
    """Multiply contrasts by 3 or 9 to avoid floating-point division near ties."""
    assert len(values)==9 and all(len(x)==9 for x in values)
    matrices={"U":[],"label":[],"rule":[],"I":[],"same":[],"same_center":[]}
    for v in zip(*values):
        row=fsum(v[:3])
        col=fsum(v[::3])
        total=fsum(v)
        # shift + jump = 0 mod 3 leaves the selected right hand side unchanged.
        same=fsum(v[k] for k in (0,5,7))
        matrices["U"].append(v[0])
        matrices["label"].append(3*v[0]-row)
        matrices["rule"].append(3*v[0]-col)
        matrices["I"].append(9*v[0]-3*row-3*col+total)
        matrices["same"].append(same)
        matrices["same_center"].append(3*same-total)
    return matrices


def restricted(record,site,z):
    _,text,_,candidates=cut(record,site)
    values=[line[:-1].rsplit(" ",1)[-1] for line in text.splitlines()[2:5]]
    assert len(set(values))==3 and set(values)<=set(candidates)
    return max((k for k,word in enumerate(candidates) if word in values),key=z.__getitem__)
