"""V96. Matched change of two value-token attention odds. CPU-only definitions."""
from itertools import product
import panel as p
import cue_data as u

CACHE=p.ROOT/"runs"/"swap"
JOBS=list(product(u.HIST,range(2)))
BASE=u.BASE
ANSWER="native.was_is.answer"
PLAIN="plain.was_is.is"
ARTICLE="article.was_is.is"
GROUPS=("H","control")
SELF_CHECK=(0,12,48,60)
PAIRS={
    "native":(("location",BASE),("color",BASE)),
    "answer":(("location",ANSWER),("color",ANSWER)),
    "plain":(("location",PLAIN),("color",PLAIN)),
    "article":(("location",ARTICLE),("color",ARTICLE)),
}
for domain in u.bd.DOMAINS:
    PAIRS["the_"+domain]=((domain,ARTICLE),(domain,PLAIN))
    PAIRS["prefix_"+domain]=((domain,BASE),(domain,ANSWER))
    for verbs in ("was_is","is_was"):
        PAIRS[verbs+"_"+domain]=((domain,"native."+verbs+".is"),(domain,"native."+verbs+".was"))
ARMS=sorted({point for pair in PAIRS.values() for point in pair})
assert len(JOBS)==96 and len(PAIRS)==12 and len(ARMS)==14
assert {k for _,k in ARMS}<={".".join(x) for x in u.TEMPLATES}


def design():
    return {name:[ARMS.index(x) for x in pair] for name,pair in PAIRS.items()}


def sources(tag):
    rep=u.sources(tag)+["followup/"+x for x in ("swap_plan.md","swap_data.py","swap_run.py","swap_apply.py")]
    assert len(rep)==len(set(rep))
    return rep


def sites(tag):
    groups=u.spec(tag)
    k=u.d.COUNT[tag][1]
    actual=sorted({tuple(x) for d in groups.values() for x in d["sites"]["H"]})
    ctrl=[]
    for l,h in actual:
        for i in range(k):
            other=(l,(h+k//2+i)%k)
            if other not in actual+ctrl:
                ctrl.append(other)
                break
        else:
            raise ValueError("No control at layer "+str(l))
    assert len(actual)==len(set(ctrl))==10 and set(actual).isdisjoint(ctrl)
    assert [x[0] for x in actual]==[x[0] for x in ctrl]
    return dict(H=actual,control=ctrl)


def inputs(history,o):
    table={dom:u.trials(history,dom,o) for dom in u.bd.DOMAINS}
    groups=[table[dom][name] for dom,name in ARMS]
    assert len(groups)==14 and all(len(g)==16 for g in groups)
    assert len(set(u.d.condition(g) for g in groups))==1
    def values(row):
        _,text,_,palette=row
        return tuple(palette.index(x[:-1].split()[-1]) for x in text.splitlines()[2:4])
    assert len({tuple(map(values,g)) for g in groups})==1
    return groups


def freeze(group):
    return {k:[list(x) for x in g] for k,g in group.items()}
