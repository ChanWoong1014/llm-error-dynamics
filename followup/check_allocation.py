"""Independent assignment, decision and damage checks from the two raw studies.

The main solver visits subsets. This version replicates row slots, solves a square
minimum-cost matching and checks its dual certificate. No assignment imports.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from math import fsum
import json
import re

import cross_recount as b
import three_recount as t
import panel as p


def minimise(cost):
    """Primal-dual shortest augmenting paths, one free row at a time."""
    n=len(cost)
    u,v,match,prev=([0]*(n+1) for _ in range(4))
    for i in range(1,n+1):
        slack=[float("inf")]*(n+1)
        used=set()
        match[0]=i
        j=0
        while match[j]:
            used.add(j)
            a=match[j]
            for y in range(1,n+1):
                if y not in used:
                    c=cost[a-1][y-1]-u[a]-v[y]
                    if c<slack[y]:
                        slack[y],prev[y]=c,j
            nxt=min((x for x in range(1,n+1) if x not in used),key=slack.__getitem__)
            delta=slack[nxt]
            for y in range(n+1):
                if y in used:
                    u[match[y]]+=delta
                    v[y]-=delta
                else:
                    slack[y]-=delta
            j=nxt
        while j:
            match[j]=match[prev[j]]
            j=prev[j]
    assert sorted(match[1:])==list(range(1,n+1))
    assert all(x>=u[i]+v[j] for i,r in enumerate(cost,1) for j,x in enumerate(r,1))
    assert sum(cost[a-1][j] for j,a in enumerate(match[1:]))==sum(u)+sum(v[1:])
    return [i-1 for i in match[1:]]


@lru_cache(maxsize=8192)
def solve(rows):
    n,m=len(rows),len(rows[0])
    assert m%n==0 and all(len(v)==m for v in rows)
    repeat=m//n
    scale=max(x.as_integer_ratio()[1] for v in rows for x in v)
    cost=[]
    for i,v in enumerate(rows):
        cells=[]
        for j,x in enumerate(v):
            num,den=x.as_integer_ratio()
            # Encode the membership bit string after the integer objective.
            # The total secondary weight is strictly less than 2^(m*n).
            weight=((num*(scale//den))<<(m*n))+(1<<(m*n-1-i*m-j))
            cells.append(-weight)
        cost.extend([cells]*repeat)
    choice=minimise(cost)
    grouped=tuple(tuple(j for j,index in enumerate(choice) if index//repeat==q) for q in range(n))
    assert all(len(g)==repeat for g in grouped)
    return grouped


def batches(k,tag):
    if k==2:
        bank=b.c.bank()
        for (i,dom,code),data in b.cr.load(tag,{}):
            groups,_,small=b.inputs(bank[i],dom,code,data)
            for (r,o),sets in groups.items():
                raw=data[r,o]
                yield (i,dom,code,r,o),[item for group in sets for item in group],small,raw["N_noun_colon"],raw["B"]
    else:
        bank=t.d.bank()
        entries=json.loads((p.OUT/f"three_{tag}.json").read_bytes())["entries"]
        for offset in range(0,len(entries),6):
            sets={}
            tables={}
            for entry in entries[offset:offset+6]:
                i,dom,form,mapping=entry["job"]
                assert (i,dom,form,mapping)==t.d.JOBS[offset+len(sets)]
                sets[mapping]=t.d.build(bank[i],dom,form,mapping)
                tables[mapping]={name:t.d.cross.unpack(entry["result"][name],cols,count)
                    for name,cols,count in (("B",9,81),("U",9,27),("N",3,81))}
            index=t.index(sets,tables)
            for key,items in sets.items():
                yield (i,dom,form,key),items,index,tables[key]["N"],tables[key]["B"]


def info(k,record,scope):
    if k==2:
        text=record[1]
        owners=list(dict.fromkeys(re.findall(r"of the (\w+) (?:was|is) ",text)))
        noun,=re.findall(r"What is the final \w+ of the (\w+)\?",text)
        rows=re.findall(r"^Change for the (\w+): (\w+)\.$",text,flags=re.MULTILINE)
        site,bits,y=b.literal.parse(record,*scope[1:3])
        words=[tuple(sorted(record[3].index(line.split()[-1][:-1]) for line in text.splitlines()[2:10]
                            if f" of the {obj} " in line)) for obj,label in rows]
        return owners.index(noun),site,bits,y,words,None
    name,labels,roles,facts,lines=t.parse(record)
    site=[a for a,v in lines].index(name)
    owners=list(dict.fromkeys(a for a,_ in facts))
    words=[tuple(sorted(y for (q,r),y in facts.items() if q==obj)) for obj,_ in lines]
    outcome=facts[name,dict(zip(labels,roles))[dict(lines)[name]]]
    return owners.index(name),site,"".join(v for q,v in lines),outcome,words,(name,labels,roles,lines)


def vectors(k,record,site,desc,lookup):
    if k==2:
        row=[lookup[x[1]] for x in b.source.quartet(record,site)]
        signals=dict(U=row[0],X=b.apply(row,"X"))
    else:
        noun,labels,roles,lines=desc
        obj,mark=lines[site]
        row=[]
        weights=defaultdict(list)
        for rhs in (roles,roles[1:]+roles[:1],roles[2:]+roles[:2]):
            for label in labels:
                row.append(lookup[noun,obj,label,rhs])
                weights["I"].append((2 if label==mark else -1)*(2 if rhs==roles else -1))
                weights["P"].append(2 if rhs[labels.index(label)]==roles[labels.index(mark)] else -1)
        signals={key:[fsum(w*x for w,x in zip(ws,col)) for col in zip(*row)] for key,ws in weights.items()}
        signals["U"]=lookup[noun,obj,mark,roles]
    return tuple(fsum(c) for c in zip(*row)),signals


def tally(k,job,group,lookup,raw,base,row):
    methods=list(row)[len(job):]
    assert len(methods)==(20 if k==2 else 30)
    n=4 if k==2 else 3
    m=n*k
    stride=k**n
    cached={}
    gold,initial={},{}
    answers=defaultdict(dict)
    stats=defaultdict(Counter)
    for x in range(stride):
        items=group[x::stride]
        matrix=tuple(raw[x::stride])
        inputs=[info(k,item,job) for item in items]
        assert [a for a,*_ in inputs]==list(range(n))
        independent=tuple(v.index(max(v)) for v in matrix)
        joint=tuple(g[0] for g in solve(matrix))
        routes={"ind":independent,"perm":joint,"literal":tuple(v[1] for v in inputs)}
        for route,choice in routes.items():
            votes=[]
            for item,(q,site,bits,y,words,desc),picked in zip(items,inputs,choice,strict=True):
                z=(q,picked,bits[picked])
                if z not in cached:
                    cached[z]=vectors(k,item,picked,desc,lookup)
                votes.append(cached[z])
            areas=tuple(v[0] for v in votes)
            groups=solve(areas) if route!="literal" else None
            for ((q,site,bits,y,words,desc),picked,(_,signals)) in zip(inputs,choice,votes,strict=True):
                key=site,bits
                pos=q*stride+x
                gold[key]=y
                initial[key]=base[pos].index(max(base[pos]))
                assert len(set(words[site]))==k and y in words[site]
                menu=dict(open=tuple(range(m)),mask=words[picked])
                if route!="literal":
                    menu["join"]=groups[q]
                    menu["top"]=tuple(sorted(sorted(range(m),key=areas[q].__getitem__,reverse=True)[:k]))
                for mode,subset in menu.items():
                    for form,out in signals.items():
                        name=route+"_"+mode+"_"+form
                        guess=min(subset,key=lambda j:(-out[j],j))
                        assert int(row[name][pos])==guess,(job,pos,name)
                        assert key not in answers[name]
                        answers[name][key]=guess
                        totals=stats[name]
                        totals["row_hit"]+=site==picked
                        totals["exact_set"]+=words[site]==subset
                        totals["overlap"]+=sum(j in subset for j in words[site])
                        totals["contains"]+=y in subset
                        totals["correct_inexact"]+=guess==y and words[site]!=subset
                        if guess!=y:
                            kind="removed" if y not in subset else "order" if guess in words[site] else "other"
                            totals["miss_"+kind]+=1
    assert set(answers)==set(methods) and len(gold)==len(initial)==len(group)
    original=answers["ind_open_X" if k==2 else "ind_open_I"]
    for method,ans in answers.items():
        assert ans.keys()==gold.keys()
        counts=b.raw.recount(ans,gold,initial) if k==2 else t.counts(gold,ans,initial)
        totals=stats[method]
        totals.update(counts)
        totals["recovered"]=sum(y==ans[x] and original[x]!=ans[x] for x,y in gold.items())
        totals["damaged"]=sum(y==original[x] and original[x]!=ans[x] for x,y in gold.items())
    return stats


def verify(k,tag):
    prefix=f"allocation{k}_{tag}_"
    rows=iter(p.read_csv(p.OUT/(prefix+"predictions.csv")))
    hist=defaultdict(Counter)
    groups=defaultdict(Counter)
    n=0
    fields=("domain","code","rule") if k==2 else ("domain","form")
    for job,items,lookup,raw,base in batches(k,tag):
        row=next(rows)
        assert tuple(row.values())[:len(job)]==tuple(str(x) for x in job)
        for name,stats in tally(k,job,items,lookup,raw,base,row).items():
            header=tuple(str(x) for x in job[:-1])+(name,)
            hist[header].update(stats)
            groups[header[1:]].update(stats)
            n+=len(items)
    assert next(rows,None) is None
    assert n==(1966080 if k==2 else 2799360)
    for subset,keys,coll in (("histories",("index",*fields),hist),("summary",fields,groups)):
        for r in p.read_csv(p.OUT/(prefix+subset+".csv")):
            stats=coll.pop(tuple(r[key] for key in (*keys,"method")))
            for f in r:
                if f not in (*keys,"method","tokens","full","short"):
                    assert int(r[f])==stats[f],(subset,r["method"],f,r[f],stats[f])
        assert not coll
    print(tag,k,"independent matching, literal scoring and Hamming checks passed",n,"answers")


def main(k):
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag",choices=["q15","g2"])
    verify(k,cli.parse_args().tag)
