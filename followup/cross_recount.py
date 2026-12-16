"""Second implementation of every V96 decision by literal prompt lookup.

Does not call the primary predictor, shift scoring, orbit intervals, or h-based
target function to derive any prediction. Checks all edges by Hamming distance.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product,permutations
from math import fsum
from operator import itemgetter
import random
import re

import blend_data as bd
import blend_recount as literal
import cross_data as c
import cross_read as cr
import cross_text as source
import panel as p
import recount_correction as raw

PERMS=tuple(permutations(range(4)))
W={"U":(1,0,0,0),"flip":(1,-1,0,0),"rule":(1,0,-1,0),
   "double":(1,0,0,1),"X":(1,-1,-1,1)}
Q=range(4)


def top(z,allowed=range(8)):
    return min(allowed,key=lambda j:(-z[j],j))


def add(u,v):
    return [a+b for a,b in zip(u,v,strict=True)]


def apply(vectors,k):
    return [fsum(a*y for a,y in zip(W[k],v,strict=True)) for v in zip(*vectors,strict=True)]


def inputs(h,dom,code,tables):
    original={}
    lookup={}
    small={}
    for r,o in product((1,0),range(2)):
        groups=c.prompts(h,dom,code,r,o)
        original[r,o]=groups
        for j,item in enumerate(v for g in groups for v in g):
            assert item[1] not in lookup
            lookup[item[1]]=tables[r,o]["B"][j]
        for j,item in enumerate(c.reduced(groups)):
            assert item[1] not in small
            small[item[1]]=tables[r,o]["U"][j]
    return original,lookup,small


def control(small,item,site):
    """Retrieve the eight candidates from the literal crop and its three edits."""
    edits=source.quartet(item,site)
    vectors=[small[row[1]] for row in edits]
    return {name:apply(vectors,name) for name in W}


def recount(groups,lookup,small,t,dom,code):
    gold={}
    outputs=defaultdict(dict)
    individual={}
    # Query order is fixed by first occurrence in the literal facts.
    text=groups[0][0][1]
    owners=list(dict.fromkeys(re.findall(r"of the (\w+) (?:was|is) ",text)))
    assert len(owners)==4
    for x in range(16):
        observed=source.prompts(groups[0][x])[0]
        assert observed==[g[x] for g in groups]
        matrix=t["R_last_label"][x::16]
        opt=max(PERMS,key=lambda perm:fsum(row[j] for row,j in zip(matrix,perm)))
        for q in Q:
            i=q*16+x
            record=groups[q][x]
            j,bits,y=literal.parse(record,dom,code)
            assert (j,bits) not in gold
            gold[j,bits]=y
            def emit(name,scores,allowed=range(8)):
                pred=top(scores,allowed)
                outputs[name][j,bits]=pred
                individual[name,q,x]=pred
            emit("B",lookup[record[1]])
            emit("F",t["F"][i])
            routes={"W":j,"R":top(t["R_last_label"][i],Q),"P":opt[q],
                    "L":top(t["L_last_label"][i],Q),"N":top(t["N_noun_colon"][i],Q)}
            routes.update(first=0,next=(routes["N"]+1)%4)
            for label,a in routes.items():
                views=control(small,record,a)
                if label in ("first","next"):
                    emit(label+"_X",views["X"])
                    continue
                for method,v in views.items():
                    emit(label+"_"+method,v)
                emit("J" if label=="R" else label+"_J",add(t["F"][i],views["U"]))
                if label!="N":
                    continue
                other=[small[row[1]] for row in source.quartet(record,a,reorder=True)]
                for method in ("U","flip","rule","double"):
                    emit("N_"+method+"_both",add(views[method],apply(other,method)))
                group=source.quartet(record,a,short=False)
                v=[lookup[line[1]] for line in group]
                emit("N_full",apply(v,"X"))
                # When rules change, leave only other objects' meanings intact.
                words=literal.LABELS[code]
                opposite=dict(zip(words,reversed(words)))
                def adjust(row):
                    lines=row[1].splitlines()
                    for site in Q:
                        if a!=site:
                            before,word=lines[10+site][:-1].rsplit(" ",1)
                            lines[10+site]=before+" "+opposite[word]+"."
                    return lookup["\n".join(lines)]
                emit("N_keep",apply([*v[:2],*(adjust(b) for b in group[2:])],"X"))
                chosen=record[1].splitlines()[10+a].split(":")[0].split()[-1]
                answer_words=[v.split()[-1].rstrip(".") for v in record[1].splitlines()[2:10]
                              if " of the "+chosen+" " in v]
                assert len(answer_words)==2
                allowed=sorted(record[3].index(v) for v in answer_words)
                for method in ("U","X"):
                    emit("N_mask_"+method,views[method],allowed)
    assert len(gold)==64 and len(outputs)==42
    counts={name:raw.recount(o,gold,outputs["B"]) for name,o in outputs.items()}
    return counts,individual,gold


def draws(n):
    rng=random.Random(901223)
    return [itemgetter(*(block*n+int(rng.random()*n) for block in range(2) for _ in range(n))) for _ in range(20000)]


def intervals(tag,totals):
    design={k:draws(k) for k in (48,16)}
    checked=0
    for row in p.read_csv(p.OUT/f"cross_{tag}_intervals.csv"):
        if row["code"]!="ab" or row["rule"]!="1":
            continue
        contrast=row["contrast"]
        if contrast not in ("N_X-B","N_X-J","N_X-R_X","N_X-N_U","interaction",
                            "N_X-N_flip_both","N_X-N_rule_both","N_X-N_double_both"):
            continue
        key=row["domain"],row["code"],1
        field=row["metric"]
        def diff(i):
            def at(method):
                return totals[(*key,i,method)][field]
            if contrast=="interaction":
                return at("N_X")-at("N_U")-at("R_X")+at("R_U")
            one,two=contrast.split("-")
            return at(one)-at(two)
        seq=tuple(map(diff,range(96)))
        den={"edits":6144,"correct":12288,"switch":18432,"lost":12288,"own_both":6144}[field]
        assert sum(seq)==int(float(row["delta"])) and int(row["denominator"])==den
        for n in (48,16):
            data=seq if n==48 else tuple(sum(seq[k:k+3]) for k in range(0,96,3))
            many=sorted(sum(draw(data)) for draw in design[n])
            for part,index in zip(("low","high"),(500,19500)):
                col=part if n==48 else "cycle_"+part
                assert abs(float(row[col])-100*many[index]/den)<1.e-7
        checked+=1
    assert checked==74
    return checked


def verify(tag):
    meta={}
    predictions=iter(p.read_csv(p.OUT/f"cross_{tag}_predictions.csv"))
    counts=defaultdict(Counter)
    bank=c.bank()
    correct=examples=0
    for (i,dom,code),t in cr.load(tag,meta):
        groups,lookup,small=inputs(bank[i],dom,code,t)
        for r,o in product((1,0),range(2)):
            row=next(predictions)
            assert (int(row["index"]),row["domain"],row["code"],int(row["rule"]),int(row["order"]))==(i,dom,code,r,o)
            vals,individual,gold=recount(groups[r,o],lookup,small,t[r,o],dom,code)
            for q,x in c.POINTS:
                site,bits,y=literal.parse(groups[r,o][q][x],dom,code)
                assert y==gold[site,bits]==int(row["gold"][q*16+x])
                correct+=1
                for name in vals:
                    assert individual[name,q,x]==int(row[name][q*16+x]),(row["index"],q,x,name)
                    examples+=1
            for name,v in vals.items():
                counts[dom,code,r,i,name].update(v)
        if (i+1)%32==0 and (dom,code)==("location","ar"):
            print(tag,i+1,"recounted",flush=True)
    assert correct==98304 and examples==42*correct and next(predictions,None) is None
    for row in p.read_csv(p.OUT/f"cross_{tag}_histories.csv"):
        key=row["domain"],row["code"],int(row["rule"]),int(row["index"]),row["method"]
        for metric in ("questions","edges","unrelated","correct","edits","lost","fixed","own_both","switch"):
            assert int(row[metric])==counts[key][metric],(key,metric)
    n=intervals(tag,counts)
    print(tag,correct,"parser targets,",examples,"decisions,",n,"primary intervals verified twice")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    verify(parser.parse_args().tag)
