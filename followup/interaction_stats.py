"""Exact N-based combined interventions, separate from the original R48V tests."""
import argparse
from collections import Counter,defaultdict
from itertools import product

import interaction_data as d
import interaction_read as fetch
import panel as p
import shift
import transfer_order as ar
from transfer_rows import one,rows


PAIR=("correct","edits")
DIV=dict(correct="questions",edits="edges",switch="unrelated",lost="questions")
POINTS=d.c.POINTS
MODES=("base","subtract","control","center","joint")
PREFIX=("B","N_mask_X","perm_join_X","Afirst_X","perm_center_X")
COST={"B":(1,0),"N_mask_X":(1,4),"perm_join_X":(4,16),
      "Afirst_X":(1,4),"perm_center_X":(4,16)}
ARMS=[("N" if k=="base" else k)+"_"+m for k in (*MODES,"sham") for m in ("U","X")]
for method in ARMS:
    a,b=method.rsplit("_",1)
    COST[method]=(1,1 if a in ("N","control","subtract") and b=="U" else 4)


def references(tag):
    bank={}
    for kind in ("cross","allocation2"):
        for r in rows(kind+".predictions",tag,code="ab",rule=1):
            ident="V96",int(r["index"]),r["domain"],int(r["order"])
            acc=bank.setdefault(ident,{})
            for name in ("B","gold","N_U","N_X","N_mask_X","perm_join_X"):
                if name in r:
                    assert acc.setdefault(name,r[name])==r[name]
    for r in rows("repeat.predictions",tag,vocab="new"):
        ident=r["mode"],int(r["index"]),r["domain"],int(r["order"])
        assert ident not in bank
        bank[ident]=r
    assert len(bank)==768
    return bank


def decode(full,dots,lookup,modes):
    ans={k:{} for k in ARMS if not k.startswith("sham_") or "sham" in modes}
    ties=Counter()
    memo={}
    sites=[]
    for (q,x),site in zip(POINTS,d.picks(dots),strict=True):
        sites.append(site)
        record=full[q][x]
        b=d.bit(record,site)
        key=q,site,b
        literal=d.t.quartet(record,site)
        # Require matching literal quartets in natural order including suffix and options.
        assert literal==d.oriented(d.canonical(full[q][0],site),b)
        if key not in memo:
            memo[key]={}
            for operator in modes:
                block=lookup[q,site][operator]
                scores=d.oriented(block,b)
                data={"U":scores[0],"X":d.t.difference(scores)}
                for form,row in data.items():
                    method=("N" if operator=="base" else operator)+"_"+form
                    memo[key][method]=(d.t.best(row),row.count(max(row))>1)
        assert ans.keys()==memo[key].keys()
        for method,(index,tie) in memo[key].items():
            ans[method][q,x]=index
            ties[method]+=int(tie)
    return ans,ties,sites


def count(answer,gold,base,native):
    stats=shift.totals(answer,gold,base)
    edits=lambda v: {x*16+y for x,y,_ in shift.EDGES if
          all(v[q,w]==gold[q,w] for q in d.Q for w in (x,y))}
    won,lost=edits(answer),edits(native)
    stats["gain_edits"]=len(won-lost)
    stats["loss_edits"]=len(lost-won)
    stats["gain_answers"]=sum(a==gold[k]!=native[k] for k,a in answer.items())
    stats["loss_answers"]=sum(a!=gold[k]==native[k] for k,a in answer.items())
    assert len(won)==stats["edits"]
    assert stats["correct"]-sum(native[k]==v for k,v in gold.items())==stats["gain_answers"]-stats["loss_answers"]
    return stats


def bounds(tag,domain,summary):
    for operator,mode in product(MODES,"UX"):
        ref=one("fact.composition",tag,domain=domain,operator=operator,mode=mode)
        name=("N" if operator=="base" else operator)+"_"+mode
        vals=summary["V96",domain,name]
        for metric in PAIR:
            assert int(ref["lo_"+metric])<=vals[metric]<=int(ref["hi_"+metric])
        assert int(ref["observed"])==vals["hits"]


def intervals(hist,scope,dom):
    comparisons=[("joint_X",k) for k in ("N_X","center_X","joint_U","subtract_X",
                    "Afirst_X","N_mask_X","perm_join_X")]
    if scope!="V96":
        comparisons+=[("joint_X","sham_X"),("joint_X","perm_center_X")]
    comparisons+=[("subtract_U","N_U"),("subtract_U","control_U"),("subtract_X","N_X")]
    count=96 if scope=="V96" else 48
    for left,right in comparisons:
        for metric,total in DIV.items():
            def get(i,k):
                return hist[i,scope,dom,k]
            seq=[get(i,left)[metric]-get(i,right)[metric] for i in range(count)]
            denom=sum(get(i,left)[total] for i in range(count))
            stats=ar.diff(seq,denom)
            yield dict(scope=scope,domain=dom,left=left,right=right,metric=metric,
                    histories=count,den=denom,delta=sum(seq),**stats)


def decision(scope,dom,rows,summary):
    def passes(test):
        pool=[r for r in rows if (r["scope"],r["domain"],r["left"],r["right"])==
              (scope,dom,"joint_X",test) and r["metric"] in PAIR]
        assert len(pool)==2
        return int(all(r["change"]>0 and r["low"]>0 for r in pool))
    base,main=map(lambda k:summary[scope,dom,k],("N_X","joint_X"))
    ok=passes("N_X")
    return dict(scope=scope,domain=dom,versus_X=ok,
         versus_control=passes("sham_X") if scope!="V96" else "",
         sites_supported=ok*passes("sham_X") if scope!="V96" else "",
         versus_center=passes("center_X"),versus_Afirst=passes("Afirst_X"),
         extra_lost=main["lost"]-base["lost"],extra_switch=main["switch"]-base["switch"])


def build(tag):
    seen=references(tag)
    summary,hist,ordered=(defaultdict(Counter) for _ in range(3))
    guesses=[]
    audit={}
    totals=Counter()
    for key,full,dots,lookup in fetch.read(tag,audit):
        scope,i,dom,o=key
        ref=seen[key]
        modes=MODES if scope=="V96" else d.FRESH
        pred,ties,sites=decode(full,dots,lookup,modes)
        fields=dict(scope=scope,index=i,domain=dom,order=o)
        fields["sites"]=p.digits(sites)
        gold={(q,x):int(ar.label(full[q][x])) for q,x in POINTS}
        fields["gold"]=p.digits(gold.values())
        canon=seen[scope,i,dom,0]
        assert fields["gold"]==ref["gold"]==canon["gold"]
        correct={k:a==d.t.literal_site(full[k[0]][k[1]]) for k,a in zip(POINTS,sites,strict=True)}
        for name in PREFIX:
            if scope=="V96" and name=="perm_center_X":
                continue
            digits=canon["N_X"] if name=="Afirst_X" else ref[name]
            pred[name]=dict(zip(POINTS,map(int,digits),strict=True))
        for name,answer in pred.items():
            fields[name]=p.digits(answer[k] for k in POINTS)
            if name in ("N_U","N_X"):
                assert ref[name]==fields[name]
            stats=count(answer,gold,pred["B"],pred["N_X"])
            direct=name not in PREFIX
            if direct:
                stats.update(hits=sum(correct.values()),ties=ties[name],
                    wrong_on_row=sum(correct[k] and v!=gold[k] for k,v in answer.items()),
                    wrong_off_row=sum(not correct[k] and v!=gold[k] for k,v in answer.items()))
                assert stats["wrong_on_row"]+stats["wrong_off_row"]==64-stats["correct"]
            summary[scope,dom,name].update(stats)
            hist[i,scope,dom,name].update(stats)
            ordered[scope,dom,o,name].update(stats)
        totals[scope]+=sum(len(v) for v in pred.values())
        for name in (*ARMS,*PREFIX):
            fields.setdefault(name,"")
        guesses.append(fields)
    assert len(guesses)==len({(r["scope"],r["index"],r["domain"],r["order"]) for r in guesses})==768
    audit["answers"]=dict(totals)
    records=[]
    for (scope,dom,name),info in summary.items():
        n=96 if scope=="V96" else 48
        assert (info["questions"],info["edges"],info["unrelated"])==(128*n,64*n,192*n)
        full,crop=COST[name]
        fields=dict(scope=scope,domain=dom,method=name,full=full,short=crop,**info)
        for key in ("hits","ties","wrong_on_row","wrong_off_row"):
            fields.setdefault(key,"")
        records.append(fields)
    for dom in d.c.bd.DOMAINS:
        bounds(tag,dom,summary)
    scopes=list(product(d.SCOPE,d.c.bd.DOMAINS))
    estimates=[rec for g,dom in scopes for rec in intervals(hist,g,dom)]
    tests=[decision(g,dom,estimates,summary) for g,dom in scopes]
    assert len(records)==96 and len(estimates)==272
    return dict(summary=records,histories=shift.emit(hist,("index","scope","domain","method")),
        order=shift.emit(ordered,("scope","domain","order","method")),
        predictions=guesses,intervals=estimates,decisions=tests),audit


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.c.bd.TAGS)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    result,source=build(a.tag)
    for kind,rows0 in result.items():
        p.export(p.OUT/f"interaction_{a.tag}_{kind}.csv",p.csv_bytes(rows0),a.write)
        print(kind,len(rows0))
    p.export(p.OUT/f"interaction_{a.tag}_audit.json",p.json_bytes(source),a.write)
    print(source)
