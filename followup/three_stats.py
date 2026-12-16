"""Three specified roles with a held-out 3 x 3 score table."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import isfinite

import three_data as d
import three_text as t
import panel as p
from records import verify_model
from paired48 import effect
from shift import emit

SEED=956063
COST={"B":(1,0),"U":(1,1),"label":(1,3),"rule":(1,3),"I":(1,9),
      "same":(1,3),"same_center":(1,9),"W_I":(0,9),"mask_I":(1,9),
      "mask_U":(1,1),"next_I":(1,9)}
OTHER=("B","U","label","rule","same","same_center","W_I","mask_I","next_I")
DEN=dict(correct=23328,edits=23328,switch=46656,lost=23328,own_all=7776)
TRIPLES=[(q,[x for x,b in enumerate(d.STATES) if b[:q]+b[q+1:]==other])
         for q in d.XYZ for other in product(d.XYZ,repeat=2)]
assert len(TRIPLES)==27 and all(len(v)==3 for q,v in TRIPLES)


def unpack(row):
    return {"B":d.cross.unpack(row["B"],9,81),"N":d.cross.unpack(row["N"],3,81),
            "U":d.cross.unpack(row["U"],9,27)}


def read(tag,report):
    data=json.loads((p.OUT/f"three_{tag}.json").read_bytes())
    cfg=data["config"]
    stamp=data["stamp"]
    assert cfg["tag"]==tag and stamp==p.fingerprint(cfg)
    verify_model(tag,cfg)
    assert cfg["histories"]==p.fingerprint(d.bank()) and cfg["jobs"]==p.fingerprint(d.JOBS)
    assert cfg["reader"]==d.cross.SELECTED[tag]["N"] and cfg["batch"]==9
    screen=p.OUT/f"mapprobe_{tag}_screen.csv"
    assert cfg["screen"]==p.filehash(screen)
    locator,=[r for r in p.read_csv(screen) if r["kind"]=="all" and r["form"]=="native"]
    assert [int(locator[k]) for k in ("layer","head")]==cfg["reader"]
    assert (locator["query"],locator["key"])==("noun","colon")
    assert set(d.SOURCES)<=cfg["sources"].keys()
    for rel,sha in cfg["sources"].items():
        path=(p.ROOT/rel).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==sha
    token=json.loads(d.TOKEN.read_bytes())[tag]
    hashes=[]
    tables={}
    report.update(stamp=stamp,jobs=0,direct=0,peak_direct=0.,sizes=token["sizes"])
    for j,(job,entry) in enumerate(zip(d.JOBS,data["entries"],strict=True)):
        i,dom,form,pi=job
        assert entry["stamp"]==stamp and tuple(entry["job"])==job
        raw=entry["result"]
        assert p.fingerprint(raw)==entry["sha"] and token["jobs"][j]==raw["sha"]
        assert raw["meta"]==token["sizes"][dom+"_"+form]
        hashes.append(entry["sha"])
        assert ("direct" in raw)==(i in d.DIRECT)
        tab=unpack(raw)
        if "direct" in raw:
            tab["direct"]=raw["direct"]
        assert pi not in tables
        tables[pi]=tab
        report["jobs"]+=1
        if pi==5:
            assert len(tables)==6
            yield (i,dom,form),tables
            tables={}
    assert not tables and report["jobs"]==1152
    report["entries"]=p.fingerprint(hashes)


def indexed(prompts,tables):
    """Cache by literal request text instead of any ground-truth index."""
    lookup={}
    for pi,group in prompts.items():
        for u,s in zip(d.short(group),tables[pi]["U"],strict=True):
            assert u[1] not in lookup
            lookup[u[1]]=s
    assert len(lookup)==162
    return lookup


def match(a,b):
    delta=max(abs(x-y) for x,y in zip(a,b,strict=True))
    assert all(isfinite(w) for w in a) and t.best(a)==t.best(b) and delta<.0002
    return delta


def predictions(full,tab,lookup,report):
    answer={method:{} for method in COST}
    diagnostics=Counter()
    route={}
    direct={k:v for k,v in zip(d.MIXED,tab["direct"],strict=True)} if "direct" in tab else {}
    cache={}
    def score(record,site):
        # A compacted input is independent of the two discarded labels.
        key=t.cut(record,site)[1]
        if key not in cache:
            items=t.grid(record,site)
            logits=[lookup[r[1]] for r in items]
            cache[key]=logits,t.scores(logits)
        return cache[key]
    for j,(q,x) in enumerate(d.ASK):
        record=full[j]
        chosen=t.best(tab["N"][j])
        route[q,x]=chosen
        diagnostics["ties"]+=int(tab["N"][j].count(max(tab["N"][j]))>1)
        z,scores=score(record,chosen)
        answer["B"][q,x]=t.best(tab["B"][j])
        for name,v in scores.items():
            answer[name][q,x]=t.best(v)
        for suffix in ("I","U"):
            answer["mask_"+suffix][q,x]=t.restricted(record,chosen,scores[suffix])
        answer["next_I"][q,x]=t.best(score(record,(chosen+1)%3)[1]["I"])
        # Literal matching control is never used by the main predictor.
        site=t.literal(record)
        answer["W_I"][q,x]=t.best(score(record,site)[1]["I"])
        diagnostics["questions"]+=1
        diagnostics["row_hit"]+=int(chosen==site)
        diagnostics["score_ties"]+=int(scores["I"].count(max(scores["I"]))>1)
        if (q,x) in direct:
            obs=direct[q,x]
            assert obs["position"]==chosen and obs["answer"]==answer["I"][q,x]
            diff=max(match(obs["B"],tab["B"][j]),match(obs["sites"],tab["N"][j]),
                     match(obs["I"],scores["I"]),*(match(a,b) for a,b in zip(obs["logits"],z,strict=True)))
            report["direct"]+=1
            report["peak_direct"]=max(report["peak_direct"],diff)
    for x,y,a in d.PAIRS:
        for q in d.XYZ:
            diagnostics["own_shift" if a==q else "unrelated_shift"]+=int(route[q,x]!=route[q,y])
    return answer,diagnostics


def totals(answer,gold,base):
    right={k:answer[k]==v for k,v in gold.items()}
    result=Counter(questions=81,edges=81,unrelated=162,triples=27,
        correct=sum(right.values()),fixed=sum(right[k] and base[k]!=v for k,v in gold.items()),
        lost=sum(not right[k] and base[k]==v for k,v in gold.items()),
        edits=sum(all(right[q,x] and right[q,y] for q in d.XYZ) for x,y,a in d.PAIRS),
        switch=sum(answer[q,x]!=answer[q,y] for x,y,a in d.PAIRS for q in d.XYZ if q!=a),
        own_all=sum(all(right[q,x] for x in variants) for q,variants in TRIPLES))
    assert result["correct"]==sum(base[k]==v for k,v in gold.items())+result["fixed"]-result["lost"]
    return result


def intervals(histories):
    for dom,form,other in product(d.DOMAINS,d.FORMS,OTHER):
        for key,den in DEN.items():
            left,right=("I",other)
            seq=[(histories[i,dom,form,left][key]-histories[i,dom,form,right][key])*4800/den
                   for i in range(48)]
            yield dict(domain=dom,form=form,contrast=left+"-"+right,measure=key,den=den,
                       **effect(SEED,seq))
    # Compare the two lexical forms within the same histories.
    for dom,name in product(d.DOMAINS,("I","U","B","mask_I")):
        for key in ("correct","edits","own_all"):
            den=DEN[key]
            seq=[(histories[i,dom,"alias",name][key]-histories[i,dom,"same",name][key])*4800/den
                  for i in range(48)]
            yield dict(domain=dom,form="alias_minus_same",contrast=name,measure=key,den=den,**effect(SEED,seq))


def build(tag):
    report={}
    bank=d.bank()
    hist=defaultdict(Counter)
    route=defaultdict(Counter)
    allpred=[]
    groups=defaultdict(Counter)
    for (i,dom,form),tabs in read(tag,report):
        h=bank[i]
        full={pi:d.build(h,dom,form,pi) for pi in tabs}
        lookup=indexed(full,tabs)
        for pi,tab in tabs.items():
            answers,diag=predictions(full[pi],tab,lookup,report)
            gold={(q,x):d.target(h,pi,q,x) for q,x in d.ASK}
            for x,y,a in d.PAIRS:
                assert all((gold[q,x]!=gold[q,y])==(q==a) for q in d.XYZ)
            for method,pred in answers.items():
                val=totals(pred,gold,answers["B"])
                groups[dom,form,method].update(val)
                hist[i,dom,form,method].update(val)
            diag["outside"]+=sum(answers["mask_I"][k]!=answers["I"][k] for k in gold)
            diag["rescued"]+=sum(answers["mask_I"][k]==v!=answers["I"][k] for k,v in gold.items())
            diag["hurt"]+=sum(answers["mask_I"][k]!=v==answers["I"][k] for k,v in gold.items())
            route[dom,form].update(diag)
            allpred.append(dict(index=i,domain=dom,form=form,mapping=pi,
               gold=p.digits(gold[k] for k in d.ASK),**{n:p.digits(a[k] for k in d.ASK) for n,a in answers.items()}))
        if (i+1)%16==0 and (dom,form)==("location","alias"):
            print(tag,i+1,"three-way histories checked",flush=True)
    assert len(allpred)==1152 and report["direct"]==432
    tables=[]
    for (dom,form,k),v in groups.items():
        assert (v["questions"],v["edges"],v["unrelated"],v["triples"])==(23328,23328,46656,7776)
        f,s=COST[k]
        size=report["sizes"][dom+"_"+form]
        tables.append(dict(domain=dom,form=form,method=k,full=f,short=s,
                           tokens=f*size["length"]+s*size["short"],**v))
    estimates=list(intervals(hist))
    verdict=[]
    for dom,form in product(d.DOMAINS,d.FORMS):
        records=[row for row in estimates if row["domain"]==dom and row["form"]==form and
               row["contrast"] in ("I-B","I-U") and row["measure"] in ("correct","edits")]
        assert len(records)==4
        def better(column):
            return int(all(row[column]>0 for row in records))
        verdict.append(dict(domain=dom,form=form,primary=int(form=="same"),positive=better("change"),
            meets=better("change")*better("low"),cycle=better("cycle_low"),
            banks=better("bank0")*better("bank1")))
    return dict(summary=tables,selection=emit(route,("domain","form")),
        histories=emit(hist,("index","domain","form","method")),
        predictions=allpred,intervals=estimates,decisions=verdict),report


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    tables,report=build(a.tag)
    for key,rows in tables.items():
        p.export(p.OUT/("three_"+a.tag+"_"+key+".csv"),p.csv_bytes(rows),a.write)
    p.export(p.OUT/f"three_{a.tag}_audit.json",p.json_bytes(report),a.write)
    print(a.tag,"three-way verified",report["direct"],report["peak_direct"])
    print(*tables["decisions"],sep="\n")
