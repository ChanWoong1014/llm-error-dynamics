"""Post hoc P48 analysis. No tokenizer or device access; see cancellation_plan.md."""
import argparse
import math
from collections import Counter,defaultdict
from itertools import product

import panel as p
import pathway_data as pd
import pathway_stats as ps
import cancellation_core as cc


def key(i,c,o,q,v):
    return f"{c}/{i}/{o}/{q}/{v}"


def check_totals(z):
    assert sum(z["path"+format(k,"03b")] for k in range(8))==z["pairs"]
    assert z["path011"]+z["path001"]==z["born"]
    assert z["path100"]+z["path110"]==z["removed"]
    assert z["fix_n"]-z["lose_n"]==z["m_right"]-z["b_right"]
    assert sum(v for k,v in z.items() if k.startswith("to_"))==2*z["pairs"]
    for prefix in ("","rival_","own_"):
        assert abs(z[prefix+"cross"]+z[prefix+"v2"]+z[prefix+"residual"]-z[prefix+"change"])<1e-6
    assert z["min_delta"]<=z["born"]-z["removed"]<=z["max_delta"]


def fields(z):
    check_totals(z)
    n=z["pairs"]
    return {k:v if isinstance(v,int) else ps.fmt(v/n) for k,v in z.items()}


def diagnostics(data,bank=None):
    overall=defaultdict(Counter)
    history=defaultdict(Counter)
    signs=defaultdict(Counter)
    changes=[]
    examples={}
    for c in pd.CODES:
        for i,h in enumerate(pd.bank() if bank is None else bank):
            j=int(h["order"][0])
            first=tuple(map(int,h["colors"][2*j:2*j+2]))
            for o,q,x in product((0,1),range(4),range(16)):
                if q==j or x&(8>>j):
                    continue
                y=pd.paired(h,x)
                assert pd.gold(h,q,x)==pd.gold(h,q,y)
                gold=pd.gold(h,q,x)
                new,old=map(int,h["colors"][2*q:2*q+2][::-1])
                other=old if gold==new else new
                scores=[data[i,c,o,q,v][0] for v in (x,y)]
                z,(Y,V,R),tops,detail=cc.diagnose(scores,gold,other,first)
                z.update({"signed_"+k:t[new]-t[old] for k,t in
                          (("Y",Y),("V",V),("R",R),("M",cc.diff(scores[1]["mid_"],scores[0]["mid_"])))})
                assert abs(z["signed_M"]-z["signed_Y"]+z["signed_V"]-z["signed_R"])<1e-8
                u,v=z["signed_V"],z["signed_Y"]
                sign="zero" if u*v==0 else ("neg_" if u<0 else "pos_")+("neg" if v<0 else "pos")
                signs[c,sign].update(z)
                for order in ("both",str(o)):
                    overall[c,order].update(z)
                    history[c,order,i].update(z)
                idx=key(i,c,o,q,x)
                ex=dict(id=idx,code=c,history=i,order=o,q=q,state0=x,state1=y,group=sign,gold=gold,
                        other=other,first_old=first[0],first_new=first[1],V=u,Y=v,R=z["signed_R"],
                        Mp=z["signed_M"],**{k+"_"+str(j):a for k,l in tops.items() for j,a in enumerate(l)})
                for d in detail:
                    changes.append({k:ps.fmt(a) if isinstance(a,float) else a for k,a in {**ex,**d}.items()})
                    if sign=="neg_pos" and z["b_both"] and z["m_right"]==1 and d["type"]=="lose":
                        examples.setdefault(c+"_loss",changes[-1])
                    if sign=="neg_neg" and z["b_right"]==1 and z["m_both"] and d["type"]=="fix":
                        examples.setdefault(c+"_gain",changes[-1])
    total=[]
    histories=[]
    by_sign=[]
    for c,o in product(pd.CODES,("both","0","1")):
        z=overall[c,o]
        assert z["pairs"]==2304//(1 if o=="both" else 2)
        total.append(dict(code=c,order=o,**fields(z)))
        for i in range(48):
            part=history[c,o,i]
            assert 48*part["pairs"]==z["pairs"]
            histories.append(dict(code=c,order=o,index=i,**fields(part)))
        if o=="both":
            for label in ("neg_pos","neg_neg","pos_pos","pos_neg","zero"):
                if signs[c,label]["pairs"]:
                    by_sign.append(dict(code=c,group=label,**fields(signs[c,label])))
    assert len(changes)==sum(r["lose_n"]+r["fix_n"] for r in total if r["order"]=="both")
    return dict(terms=total,terms_histories=histories,by_sign=by_sign,changes=changes),examples


def development(data):
    counts=defaultdict(Counter)
    method_names=None
    profiles=[]
    for c,i,o in product(pd.CODES,range(48),range(2)):
        h=pd.bank()[i]
        predictions=defaultdict(dict)
        ties=Counter()
        gold={}
        for site in range(4):
            q=int(h["order"][site])
            records={cc.physical(h,v):data[i,c,o,q,v] for v in range(16)}
            for u in range(16):
                choices=cc.developer(records,site,u)
                if method_names is None:
                    method_names=tuple(choices)
                assert tuple(choices)==method_names
                gold[site,u]=pd.gold(h,q,cc.internal(h,u))
                for method,z in choices.items():
                    assert len(z)==8 and all(map(math.isfinite,z))
                    predictions[method][site,u]=cc.top(z)
                    ties[method]+=int(z.count(max(z))>1)
        for method,answers in predictions.items():
            z=cc.measure(answers,gold,predictions["B"])
            z["ties"]=ties[method]
            if method.endswith("_known_all") or any(method.endswith("_known_"+s) for s in ("agree","disagree","extremes")):
                assert z["switch"]==0
            if method.endswith("_known_first"):
                assert z["first_switch"]==0
            for label in ("both",str(o)):
                counts[c,label,method].update(z)
            profiles.append(dict(code=c,order=o,method=method,index=i,**z))
    total=[dict(code=c,order=o,method=k,**counts[c,o,k])
           for c,o,k in product(pd.CODES,("both","0","1"),method_names)]
    return dict(policies=total,policy_histories=profiles)


def crosscheck(tables):
    refs=list(p.read_csv(p.OUT/"pathway_g2_actions.csv"))
    for r in tables["policies"]:
        k=dict(B_known_first="LP").get(r["method"],r["method"])
        if k not in ("MP","B","F","C","LP"):
            continue
        row,=[a for a in refs if a["code"]==r["code"] and a["order"]==r["order"] and a["method"]==k]
        assert all(r[key]==int(row[key]) for key in r.keys()&row.keys()-{"code","order","method"})
    for r in tables["terms"]:
        for method,col in (("B","b"),("L1","l"),("MP","m")):
            act,=[a for a in tables["policies"] if a["code"]==r["code"] and a["order"]==r["order"] and a["method"]==method]
            assert act["first_switch"]==r[col+"_switch"]
            if method=="MP":
                assert act["fixed"]==r["fix_n"] and act["lost"]==r["lose_n"]
        for k in ("V","Y"):
            source,=[a for a in p.read_csv(p.OUT/"pathway_g2_summary.csv") if
                  (a["code"],a["order"],a["site"],a["metric"],a["term"])==(r["code"],r["order"],"peer","margin",k)]
            assert abs(float(source["mean"])-r["signed_"+k])<1e-8
    for r in tables["by_sign"]:
        group=dict(pos_pos="positive",neg_neg="negative").get(r["group"],r["group"])
        row,=[a for a in p.read_csv(p.OUT/"pathway_g2_signs.csv") if
              (a["code"],a["site"],a["kind"])==(r["code"],"peer",group)]
        for field,col in zip(("pairs","b_switch","m_switch","b_both","m_both","fix_n","lose_n"),
                             ("pairs","base_flip","mid_flip","base_both","mid_both","fixed","lost")):
            assert r[field]==int(row[col])


def test():
    def score(x):
        return (0.,x,-9.,-9.,-9.,-9.,-9.,-9.)
    def endpoints(b,s,m):
        return [dict(h0_=score(i),h1_=score(j),mid_=score(k)) for i,j,k in zip(b,s,m)]
    z,(y,v,r),_,detail=cc.diagnose(endpoints((1.,2.),(-3.,6.),(-1.,4.)),1,0,(2,3))
    assert z["path011"]==z["lose_n"]==z["lose_same"]==1 and z["born_clean"]==1
    assert (y[1],v[1],r[1])==(1.,-4.,0.) and z["cross"]>0 and z["residual"]==0
    assert detail[0]["gap_before"]==1. and detail[0]["gap_linear"]==-1.
    z,_,_,_=cc.diagnose(endpoints((-1.,4.),(4.,-1.),(1.5,1.5)),1,0,(2,3))
    assert z["path100"]==z["fix_n"]==z["removed_clean"]==1 and z["cross"]<0
    z,_,_,_=cc.diagnose(endpoints((1.,1.),(1.,1.),(1.,-1.)),1,0,(2,3))
    assert z["path001"]==z["lose_n"]==1 and z["residual"]>0 and not z["lose_linear"]
    assert cc.bounds(score(.02),score(-.03))==(0,1)
    assert cc.bounds(score(-.2),score(.2))==(1,1)
    assert cc.bounds(score(.2),score(.2))==(0,0)
    for h in pd.bank():
        assert all(cc.internal(h,cc.physical(h,u))==u for u in range(16))
    for site,u in product(range(4),range(16)):
        rows={v:score(1 if v&cc.BITS[site] else -1) for v in range(16)}
        assert all(a==rows[u] for a in cc.prompt_controls(rows,site,u).values())
    gold={(q,v):int(bool(v&cc.BITS[q])) for q,v in product(range(4),range(16))}
    z=cc.measure(gold,gold,gold)
    assert z["correct"]==64 and z["edits"]==32 and z["own_both"]==32 and z["switch"]==0
    bad=dict(gold)
    bad[1,0]=1
    z=cc.measure(bad,gold,gold)
    assert z["edits"]==28 and z["first_switch"]==1 and z["switch"]==3 and z["lost"]==1
    print("Synthetic additive, cancellation, residual, ties and full edit graph checks passed")


def run(write):
    data,checks=ps.read()
    tables,examples=diagnostics(data)
    tables.update(development(data))
    crosscheck(tables)
    for k,rows in tables.items():
        p.export(p.OUT/("cancel_"+k+".csv"),p.csv_bytes(rows),write)
    p.export(p.OUT/"cancel_examples.json",p.json_bytes(examples),write)
    print("P48 retrospective checks",checks["questions"],{k:len(v) for k,v in tables.items()},
          {k:v["id"] for k,v in examples.items()})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test:
        test()
    else:
        run(args.write)
