"""Aggregate H96 scores and recompose interventions. No tokenizer or GPU."""
import argparse
from collections import Counter,defaultdict
from itertools import product
from math import fsum,isfinite

import cancellation_core as cc
import orbit_data as d
import orbit_core as oc
import orbit_metrics as m
import orbit_ci as ci
import orbit_read as read
import panel as p

SLICES=("all","order0","order1","bank0","bank1")
TABLES=("summary","histories","paired","triples","responsiveness","transitions","trace_counts","unique")


def digits(value):
    if isinstance(value,float):
        assert isfinite(value)
        return round(value,10)
    return value


def clean(row):
    return {k:digits(v) for k,v in row.items()}


def format_row(z):
    a=dict(z)
    a["unique_prompts"]=a.pop("prompts")/z["questions"]
    if "margin_sum" in a:
        a["mean_margin"]=a.pop("margin_sum")/z["questions"]
    if "right_hit" in z:
        assert z["correct"]==z["right_hit"]+z["right_miss"]
    return clean(a)


def responses(z):
    a=dict(z)
    n=z["nonpositive_n"]+z["biased_n"]+z["strict_n"]
    for k in ("margin0","margin1","bias","response"):
        a[k]/=n
    assert z["both_good"]+z["constant"]+z["inverse"]+z["other"]==n
    return clean(dict(edges=n,**a))


def ordered_examples(examples,bank,key,out,early,gold):
    """Keep the first of each transition in index, order, site and state order."""
    i,c,r,o=key
    if not d.branch(c,r):
        return
    h=bank[i]
    for site,x in m.POINTS:
        question=int(h["order"][site])
        k=(site,x)
        answers={name:cc.top(out[name][k]) for name in ("B","F","TB","TC","T","M","M_direct","M_attn","M_mlp")}
        g=gold[k]
        tags=[]
        if answers["F"]!=g==answers["T"]:
            tags.append("gain")
        if answers["F"]==g!=answers["T"]:
            tags.append("loss")
            if early[k]!=site:
                tags.append("wrong_row")
        if answers["M"]!=g==answers["B"] and site!=0 and answers["M_direct"]==g:
            tags.append("downstream_loss")
        if site and x<8:
            right=(site,x|8)
            if answers["B"]==g==cc.top(out["B"][right]) and answers["M"]!=cc.top(out["M"][right]):
                tags.append("born_clean")
                if answers["T"]==g==cc.top(out["T"][right]):
                    tags.append("both_recovered")
        for tag in tags:
            if tag in examples:
                continue
            report=[]
            for v in (x,x^8):
                cell=site,v
                j=early[cell]
                values=m.same_design(j,v,m.SELECT)
                report.append(dict(state=cc.internal(h,v),bits=format(v,"04b"),anchor=j,answer=gold[cell],
                    variants=[dict(state=cc.internal(h,u),bits=format(u,"04b"),
                                   logits=out["F"][site,u]) for u in values],
                    fields={name:dict(pred=cc.top(out[name][cell]),logits=out[name][cell]) for name in answers}))
            examples[tag]=dict(index=i,code=c,rule=r,order=o,q=question,site=site,
                object=h["names"][question],first=h["names"][int(h["order"][0])],pair=report)


def add_history(entries,i,o,stats,triples):
    for k in list(stats)+["Mean56"]:
        if k=="Mean56":
            z={key:fsum(v[key] for v in triples.values())/56 for key in ci.DEN}
        else:
            z={key:stats[k][key] for key in ci.DEN}
        vals=entries[i,k]
        vals.update(z)
        vals.update({name+"_o"+str(o):v for name,v in z.items()})
        if k=="B":
            vals.update({denom:stats[k][denom] for denom in set(ci.DEN.values())})


def aggregate(bank,data,crops,c,r,tables,examples):
    s=defaultdict(Counter)
    u=defaultdict(Counter)
    a=defaultdict(Counter)
    parts=defaultdict(Counter)
    trace=defaultdict(Counter)
    hist=defaultdict(Counter)
    names=m.BASE+(m.DIAG if d.branch(c,r) else ())
    for i,o in product(range(len(bank)),range(2)):
        h=bank[i]
        rows,small=m.index(data,crops,h,i,c,r,o)
        alt,_=m.index(data,crops,h,i,c,r,1-o)
        gold={(j,x):d.target(h,int(h["order"][j]),cc.internal(h,x),r) for j,x in m.POINTS}
        z,ed,moves,paths,triples,out,early=m.evaluate(rows,alt,small,gold,d.branch(c,r))
        add_history(hist,i,o,z,triples)
        ordered_examples(examples,bank,(i,c,r,o),out,early,gold)
        for k in names:
            tables["histories"].append(dict(code=c,rule=r,index=i,order=o,method=k,**format_row(z[k])))
        for group in ("all","order"+str(o),"bank"+str(i//48)):
            for k in names:
                s[group,k].update(z[k])
                u[group,k].update(ed[k])
                for part,t in moves[k].items():
                    parts[group,k,part].update(t)
            for k,v in paths.items():
                trace[group,k].update(v)
            for k,v in triples.items():
                a[group,k].update(v)
    for group in SLICES:
        base=dict(code=c,rule=r,group=group)
        for k in names:
            row=s[group,k]
            assert row["edges"]==(6144 if group=="all" else 3072)
            assert row["edges"]*2==row["questions"] and row["unrelated"]==3*row["edges"]
            assert s[group,"B"]["correct"]+row["fixed"]-row["lost"]==row["correct"]
            assert row["correct"]==s[group,"F"]["correct"]+row["vs_F_fix"]-row["vs_F_lose"]
            tables["summary"].append(dict(**base,method=k,**format_row(row)))
            tables["responsiveness"].append(dict(**base,method=k,**responses(u[group,k])))
            for part in ("right_position","wrong_same","wrong_flip","moved"):
                tables["transitions"].append(dict(**base,method=k,anchor=part,**parts[group,k,part]))
        for k,v in trace.items():
            if k[0]==group:
                tables["trace_counts"].append(dict(**base,method=k[1],**v))
        for pattern in m.TRIPLES:
            row=a[group,pattern]
            assert row["edges"]==s[group,"T"]["edges"]
            tables["triples"].append(dict(**base,pattern=oc.pattern(pattern),**format_row(row)))
    for k in names:
        for key in ci.DEN:
            assert fsum(hist[i,k][key] for i in range(96))==s["all",k][key]
    report=ci.paired(hist,d.branch(c,r))
    for x in report:
        tables["paired"].append(dict(code=c,rule=r,**clean(x)))
    chosen=s["all","T"]["edits"]
    triple_edits=[a["all",k]["edits"] for k in m.TRIPLES]
    decision=ci.verdict(report,d.branch(c,r))
    decision.update(rank_low=1+sum(v>chosen for v in triple_edits),rank_high=sum(v>=chosen for v in triple_edits),
             best=max(triple_edits),worst=min(triple_edits),mean=digits(fsum(triple_edits)/56),selected=chosen)
    return dict(code=c,rule=r,**decision)

def run(tag,write):
    d.design()
    data,crop,checks=read.read(tag)
    bank=d.bank()
    print("Read",tag,"H96 inputs",checks["verified"],"identities",checks["identities"],flush=True)
    assert checks["identities"]==768
    tables={k:[] for k in TABLES}
    tables["unique"]=checks["duplicate_free"]
    examples={}
    decisions=[]
    for c,r in product(d.CODES,d.RULES):
        decisions.append(aggregate(bank,data,crop,c,r,tables,examples))
        print(tag,c,r,"aggregate and intervals complete",flush=True)
    assert len(tables["triples"])==56*4*5 and len(tables["trace_counts"])==30
    assert len(tables["histories"])==192*(4*len(m.BASE)+len(m.DIAG))
    assert len(tables["summary"])==len(tables["responsiveness"])==5*(4*len(m.BASE)+len(m.DIAG))
    assert len(tables["transitions"])==4*len(tables["summary"])
    review=dict(verification=checks,condition=decisions,
        design=dict(primary=tag=="g2",primary_condition="ab/1",seed=ci.SEED,repetitions=ci.REPS,
                    cluster="history within each bank",sensitivity="consecutive triples within each bank"))
    artifacts={k+".csv":p.csv_bytes(v) for k,v in tables.items()}
    artifacts.update({"check.json":p.json_bytes(review),"examples.json":p.json_bytes(examples)})
    for k,body in artifacts.items():
        dst=p.OUT/("orbit_"+tag+"_"+k)
        if write and dst.exists() and dst.read_bytes()!=body:
            raise ValueError("Existing H96 table differs "+dst.name)
    for k,body in artifacts.items():
        p.export(p.OUT/("orbit_"+tag+"_"+k),body,write)
    print(tag,"H96 verified",decisions[0],{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",required=True,choices=d.TAGS)
    ap.add_argument("--write",action="store_true")
    opts=ap.parse_args()
    run(opts.tag,opts.write)
