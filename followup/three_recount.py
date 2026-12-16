"""Independent lexical rule scoring, cyclic contrasts and Hamming-distance edges."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations,product
from math import fsum
from operator import itemgetter
import json
import random
import re
import panel as p
import three_data as d

ALIAS={"initial":"original","interim":"temporary","suggested":"proposed"}
LABELS="ABC"
WORDS=tuple("".join(v) for v in product(LABELS,repeat=3))
EDGES=[(x,y,next(k for k in range(3) if x[k]!=y[k])) for x,y in combinations(WORDS,2)
       if sum(u!=v for u,v in zip(x,y))==1]
assert len(EDGES)==81


def parse(record):
    _,text,_,candidates=record
    name,=re.findall(r"What is the final \w+ of the (\w+)\?",text)
    values=re.findall(r"The (\w+) \w+ of the (\w+) (?:is|was) (?:the )?(\w+)\.",text)
    facts={(obj,ALIAS.get(role,role)):candidates.index(word) for role,obj,word in values}
    signs=tuple(re.findall(r"The label ([ABC]) selects the (\w+) \w+\.",text))
    labels,rhs=zip(*signs)
    assert set(labels)==set(LABELS) and set(rhs)=={"original","temporary","proposed"}
    decisions=re.findall(r"^Change for the (\w+): ([ABC])\.$",text,flags=re.MULTILINE)
    assert len(decisions) in (1,3) and len(facts)==3*len(decisions)
    return name,tuple(labels),tuple(rhs),facts,decisions


def index(groups,tabs):
    rep={}
    for mapping,full in groups.items():
        for item,z in zip(d.short(full),tabs[mapping]["U"],strict=True):
            q,keys,rhs,facts,change=parse(item)
            name,b=change[0]
            assert set(v[0] for v in facts)=={name}
            label=(q,name,b,rhs)
            assert label not in rep
            rep[label]=z
    assert len(rep)==162
    return rep


def which(v,subset=range(9)):
    return min(subset,key=lambda j:(-v[j],j))


def predict(full,table,rep):
    gold={}
    answer=defaultdict(dict)
    history={}
    cache={}
    for ix,item in enumerate(full):
        q,keys,rhs,facts,decisions=parse(item)
        site=[n for n,b in decisions].index(q)
        word="".join(x for n,x in decisions)
        assert (site,word) not in gold
        gold[site,word]=facts[q,dict(zip(keys,rhs))[dict(decisions)[q]]]
        estimates=table["N"][ix]
        j=estimates.index(max(estimates))
        def ballot(a):
            name,letter=decisions[a]
            key=q,name,letter,rhs
            if key in cache:
                return cache[key]
            options=sorted(v for (subject,_),v in facts.items() if subject==name)
            target=rhs[keys.index(letter)]
            choices={}
            terms=defaultdict(list)
            for mapping in (rhs,rhs[1:]+rhs[:1],rhs[2:]+rhs[:2]):
                for token in LABELS:
                    z=rep[q,name,token,mapping]
                    row=mapping==rhs
                    col=letter==token
                    effect=mapping[keys.index(token)]==target
                    weights=dict(label=(2 if col else -1)*row,rule=(2 if row else -1)*col,
                                 I=(2 if col else -1)*(2 if row else -1),
                                 same=int(effect),same_center=2 if effect else -1)
                    for label,k in weights.items():
                        terms[label].append([x*k for x in z])
            scores={label:[fsum(x) for x in zip(*xs)] for label,xs in terms.items()}
            scores["U"]=rep[key]
            choices={label:which(v) for label,v in scores.items()}
            for k in ("U","I"):
                choices["mask_"+k]=which(scores[k],options)
            cache[key]=choices
            return choices
        preds=dict(**ballot(j),B=which(table["B"][ix]),W_I=ballot(site)["I"],
                   next_I=ballot((j+1)%3)["I"])
        for name,pred in preds.items():
            answer[name][site,word]=pred
        history[ix]=(gold[site,word],preds)
    assert len(gold)==81 and len(answer)==11
    return gold,answer,history


def counts(gold,pred,base):
    correct={k:gold[k]==y for k,y in pred.items()}
    out=Counter(questions=len(pred),edges=0,unrelated=0,triples=0,switch=0,edits=0,own_all=0,
        correct=sum(correct.values()),lost=sum(not correct[k] and gold[k]==base[k] for k in gold),
        fixed=sum(correct[k] and gold[k]!=base[k] for k in gold))
    for x,y,j in EDGES:
        out["edges"]+=1
        out["edits"]+=int(all(correct[q,z] for q,z in product(range(3),(x,y))))
        for q in range(3):
            assert (gold[q,x]!=gold[q,y])==(q==j)
            if q!=j:
                out["unrelated"]+=1
                out["switch"]+=int(pred[q,x]!=pred[q,y])
    groups=defaultdict(list)
    for (j,w),ok in correct.items():
        groups[j,w[:j]+w[j+1:]].append(ok)
    assert all(len(v)==3 for v in groups.values()) and len(groups)==27
    out["triples"]=len(groups)
    out["own_all"]=sum(map(all,groups.values()))
    return out


def intervals(tag,hist):
    indices={}
    for n in (8,24):
        rng=random.Random(956063)
        indices[n]=[itemgetter(*(block*n+int(rng.random()*n) for block in range(2) for i in range(n)))
                    for j in range(20000)]
    verified=0
    for row in p.read_csv(p.OUT/f"three_{tag}_intervals.csv"):
        if row["contrast"] not in ("I-B","I-U") or row["measure"] not in ("correct","edits"):
            continue
        key=row["domain"],row["form"]
        k=row["measure"]
        method=row["contrast"].split("-")[1]
        seq=tuple(hist[(i,*key,"I")][k]-hist[(i,*key,method)][k] for i in range(48))
        assert abs(sum(seq)*100/23328-float(row["change"]))<1.e-8
        for n in (8,24):
            sample=seq if n==24 else [sum(seq[i:i+3]) for i in range(0,48,3)]
            vals=sorted(sum(pick(sample)) for pick in indices[n])
            for u,index in zip(("low","high"),(500,19500)):
                field=("cycle_" if n==8 else "")+u
                assert abs(vals[index]*100/23328-float(row[field]))<1.e-8
        verified+=1
    assert verified==16


def verify(tag):
    raw=json.loads((p.OUT/f"three_{tag}.json").read_bytes())
    stored=iter(p.read_csv(p.OUT/f"three_{tag}_predictions.csv"))
    bank=d.bank()
    hist=defaultdict(Counter)
    total=0
    for k in range(0,len(raw["entries"]),6):
        groups={}
        tables={}
        for j in range(k,k+6):
            rec=raw["entries"][j]
            i,dom,form,pi=rec["job"]
            groups[pi]=d.build(bank[i],dom,form,pi)
            tables[pi]={name:d.cross.unpack(rec["result"][name],cols,length)
                      for name,cols,length in (("B",9,81),("N",3,81),("U",9,27))}
        rep=index(groups,tables)
        for j in range(6):
            gold,outputs,state=predict(groups[j],tables[j],rep)
            row=next(stored)
            assert (int(row["index"]),row["domain"],row["form"],int(row["mapping"]))==(i,dom,form,j)
            for x,(truth,preds) in state.items():
                assert truth==int(row["gold"][x])
                assert all(int(row[name][x])==pred for name,pred in preds.items())
                total+=1
            for label,values in outputs.items():
                hist[i,dom,form,label].update(counts(gold,values,outputs["B"]))
    assert total==93312 and next(stored,None) is None and len(hist)==2112
    for row in p.read_csv(p.OUT/f"three_{tag}_histories.csv"):
        ref=hist[int(row["index"]),row["domain"],row["form"],row["method"]]
        assert all(int(row[k])==v for k,v in ref.items())
    intervals(tag,hist)
    print(tag,total,"three-way parser targets and",total*11,"predictions checked")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.bd.TAGS)
    verify(parser.parse_args().tag)
