"""Same-case analysis of later-position terms and matched alternative routes."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
import math

import cancellation_core as cc
import orbit_data as d
import orbit_ci as ci
import orbit_metrics as met
import orbit_read as orig
from orbit_stats import clean,SLICES
import later_data as ld
import panel as p

TABLES=("summary","histories","paired","profiles","pairs","endpoints","sites","energy")
SWITCH=("B","Z1","K","M")
ARMED=ld.ARMS+("Z1","K","F","T","Last","TLast","Equal","TEqual")
MATCH=("B","C","F","M","T","TC")
PAIRS=("all","born","born_clean","removed","removed_clean")
STRATA=("00","01","10","11")


def audit(tag):
    stem="later_"+tag
    meta=json.loads((p.OUT/(stem+".json")).read_bytes())
    cfg=meta["config"]
    prior=orig.meta(tag)
    assert p.fingerprint(cfg)==meta["stamp"]
    assert cfg["prior"]==p.filehash(p.OUT/("orbit_"+tag+".json"))
    assert cfg["bank"]==p.fingerprint(d.bank()) and cfg["grid"]==p.fingerprint(ld.JOBS)
    assert cfg["code"]=="ab" and cfg["rule"]==1 and cfg["batch"]==16
    for k in ("tag","model","revision","sites","dtype","torch","transformers","chat_date","manifest"):
        assert cfg[k]==prior["config"][k]
    assert set(ld.SOURCES)<=cfg["sources"].keys()
    for rel,sha in cfg["sources"].items():
        src=(p.ROOT/rel).resolve()
        assert src.is_relative_to(p.ROOT) and p.filehash(src)==sha,rel
    assert meta["sha"]==p.filehash(p.OUT/(stem+".csv"))
    ref=[x for x in prior["checks"] if d.branch(x["code"],x["rule"])]
    bank=d.bank()
    for job,item,old in zip(ld.JOBS,meta["checks"],ref,strict=True):
        assert tuple(item[k] for k in ld.KEYS)==tuple(old[k] for k in ld.KEYS)==job
        i,o,q=job
        assert item["identity"]==d.sampled(bank[i],q)
        assert item["positions"]==old["positions"]
        for k,lim in (("pre",.0001),("post",.0015),("residual",.000002)):
            assert 0<=item[k]<lim
        assert 0<=item["relative"]<=.012
    return {k:max(a[k] for a in meta["checks"]) for k in ("pre","post","relative","residual")}


def data(tag):
    src=iter(p.read_csv(p.OUT/("later_"+tag+".csv")))
    common=(r for r in p.read_csv(p.OUT/("orbit_"+tag+".csv")) if r["code"]=="ab" and r["rule"]=="1")
    traces=iter(p.read_csv(p.OUT/("orbit_"+tag+"_trace.csv")))
    for i,h in enumerate(d.bank()):
        for o in (0,1):
            rows={}
            for q,s in product(range(4),range(16)):
                a,b,t=next(src),next(common),next(traces)
                assert tuple(int(a[k]) for k in ld.KEYS)==(i,o,q)
                assert orig.key(b)==orig.key(t)==(i,"ab",1,o,q)
                assert a["state"]==b["state"]==t["state"]==str(s)
                bits=d.flags(h,s)
                assert a["bits"]==b["bits"]==bits and a["sha"]==b["sha"]==t["sha"]
                site=h["order"].index(str(q))
                early=orig.vec(a,"early",4)
                assert early==orig.vec(b,"early",4)
                mark=cc.top(early)
                scores={k:orig.vec(a,k) for k in ld.ARMS+ld.ROUTES}
                for k in ("B","C","F"):
                    assert scores[k]==orig.vec(b,k)
                if site:
                    assert scores["M"]==orig.vec(t,"M")
                else:
                    assert all(scores[k]==scores["B"] for k in ld.ARMS)
                for k in ("Z1","K"):
                    scores[k]=orig.vec(t,k) if site else scores["B"]
                first=bits.index(bits[mark])
                last=bits.rindex(bits[mark])
                for k,j in (("C",mark),("F",first),("Last",last)):
                    if j==0:
                        assert scores[k]==scores[k+"0"]==scores["Head"]
                if first==last:
                    assert scores["C"]==scores["F"]==scores["Last"]==scores["Equal"]
                    assert scores["C0"]==scores["F0"]==scores["Last0"]
                if mark==first:
                    assert scores["C"]==scores["F"] and scores["C0"]==scores["F0"]
                if mark==last:
                    assert scores["C"]==scores["Last"] and scores["C0"]==scores["Last0"]
                gram=orig.vec(a,"gram",4)
                u,v,w,z=gram
                assert min(u,v,z)>=0 and abs(z-u-v-2*w)<.0001*(1+u+v)
                assert w*w<=u*v+.0001*(1+u*v)
                assert all(math.isfinite(x) for g in [*scores.values(),gram,early] for x in g)
                rows[site,int(bits,2)]=(scores,mark,gram,d.target(h,q,s,1))
            assert set(rows)==set(met.POINTS)
            yield i,o,rows
    assert all(next(it,None) is None for it in (src,common,traces))


def score(rows):
    result={k:{} for k in ld.ALL+("Z1","K")}
    for (j,x),(scores,where,gram,g) in rows.items():
        for k,a in scores.items():
            result[k][j,x]=a
        # Independently enumerate the three balanced states in document order.
        three=[s for s in range(16) if s.bit_count()==2 and not ((x^s)&cc.BITS[where])]
        assert len(three)==3 and set(three)==set(met.same_design(where,x,met.SELECT))
        for k,method in ld.TRIPLE.items():
            result[method][j,x]=cc.mean(*(rows[j,t][0][k] for t in three))
    return result


def evaluate(rows):
    z=score(rows)
    pred={k:{pos:cc.top(v) for pos,v in vals.items()} for k,vals in z.items()}
    gold={pos:r[3] for pos,r in rows.items()}
    stats={}
    for k in ld.ALL:
        s=cc.measure(pred[k],gold,pred["B"])
        s["ties"]=sum(v.count(max(v))>1 for v in z[k].values())
        stats[k]=s
    return stats,pred,gold


def new_detail():
    return dict(profiles=Counter({f"{i:04b}":0 for i in range(16)}),
        pairs={(a,k):Counter(n=0,both=0,wrong=0,split=0) for a,k in product(PAIRS,ARMED)},
        endpoints={(a,k):Counter(n=0,right=0) for a,k in product(STRATA,ARMED)},
        sites={(a,k):Counter(n=0,correct=0) for a,k in product(("same","different"),ld.ROUTES)},
        gram=[])


def detail(acc,rows,pred,gold):
    for (j,x),(_,mark,_,g) in rows.items():
        bits=f"{x:04b}"
        part="same" if bits.index(bits[mark])==mark else "different"
        for k in ld.ROUTES:
            acc["sites"][part,k].update(n=1,correct=int(pred[k][j,x]==g))
    for j,x in product(range(1,4),range(8)):
        a,b=(j,x),(j,x+8)
        assert rows[a][2]==rows[b][2]
        acc["gram"].append(rows[a][2])
        g=gold[a]
        assert gold[b]==g
        code="".join(str(int(pred[k][a]!=pred[k][b])) for k in SWITCH)
        acc["profiles"][code]+=1
        types=["all"]
        if code[0]=="0" and code[3]=="1":
            types.append("born")
            if pred["B"][a]==g:
                types.append("born_clean")
        if code[0]=="1" and code[3]=="0":
            types.append("removed")
            if pred["M"][a]==g:
                types.append("removed_clean")
        for k in ARMED:
            u,v=pred[k][a],pred[k][b]
            for part in types:
                acc["pairs"][part,k].update(n=1,both=int(u==v==g),wrong=int(u==v!=g),split=int(u!=v))
            for pos,val in ((a,u),(b,v)):
                part="".join(str(int(pred[name][pos]==g)) for name in ("B","M"))
                acc["endpoints"][part,k].update(n=1,right=int(val==g))


def summarize(acc,group,tables):
    g=acc["gram"]
    total=4608 if group=="all" else 2304
    assert len(g)==total==sum(acc["profiles"].values())
    row={k:math.fsum(z[i] for z in g)/total for i,k in enumerate(ld.NORMS)}
    tables["energy"].append(clean(dict(group=group,n=total,**row)))
    for code,n in acc["profiles"].items():
        tables["profiles"].append(dict(group=group,b_z_k_m=code,n=n))
    for stem in ("pairs","endpoints","sites"):
        for (part,k),z in acc[stem].items():
            assert all(0<=v<=z["n"] for v in z.values())
            if stem=="pairs":
                assert z["both"]+z["wrong"]+z["split"]==z["n"]
            tables[stem].append(dict(group=group,part=part,method=k,**z))
    for k in ARMED:
        assert acc["pairs"]["all",k]["n"]==total
        assert sum(acc["endpoints"][a,k]["n"] for a in STRATA)==total*2
    for k,pos in zip(SWITCH,range(4),strict=True):
        assert acc["pairs"]["all",k]["split"]==sum(n for x,n in acc["profiles"].items() if x[pos]=="1")
    for k in ld.ROUTES:
        assert sum(acc["sites"][a,k]["n"] for a in ("same","different"))*3==total*8

def specs():
    for prefix in ("M",""):
        b,u,v,d0=(prefix or "B",prefix+"P",prefix+"W",prefix+"D")
        for a,k in ((d0,b),(u,b),(d0,v),(v,b),(d0,u),(u,v)):
            yield a+"-"+k,{a:1,k:-1}
        yield u+"_avg",{u:.5,b:-.5,d0:.5,v:-.5}
        yield v+"_avg",{v:.5,b:-.5,d0:.5,u:-.5}
        yield d0+"_interaction",{d0:1,u:-1,v:-1,b:1}
    yield "MD-D-M+B",dict(MD=1,D=-1,M=-1,B=1)
    for f in (lambda x:x,ld.TRIPLE.get):
        for a,k in (("F","C"),("F","Last"),("F","Equal"),("F","Head"),
                    ("F0","F"),("C0","C"),("Last0","Last"),("F0","Last0"),("F0","C0")):
            yield f(a)+"-"+f(k),{f(a):1,f(k):-1}
        for k in ("Last","C"):
            yield f("F")+"-"+f(k)+"_reduction",{f("F"):1,f(k):-1,f("F0"):-1,f(k+"0"):1}


def intervals(history):
    result=[]
    for name,coeff in specs():
        assert math.fsum(coeff.values())==0
        for metric in ("first_switch","edits","correct","switch"):
            den=sum(history[i,"B"][ci.DEN[metric]] for i in range(96))
            values=tuple(math.fsum(w*history[i,k][metric] for k,w in coeff.items()) for i in range(96))
            result.append(clean(dict(contrast=name,metric=metric,**ci.effect(values,den,True))))
    for metric in ("first_switch","edits","correct","switch"):
        r={a["contrast"]:a["pp"] for a in result if a["metric"]==metric}
        for prefix in ("M",""):
            a,b=prefix+"P",prefix+"W"
            total=r[prefix+"D-"+(prefix or "B")]
            x,y=r[a+"_avg"],r[b+"_avg"]
            assert abs(x+y-total)<1e-7 and abs(x-y-r[a+"-"+b])<1e-7
    return result


def decisions(paired):
    lookup={(r["contrast"],r["metric"]):r for r in paired}
    def first(k):
        return lookup[k,"first_switch"]
    def win(k):
        return lookup[k,"edits"]["low"]>0
    diff=first("MP-MW")
    out=dict(after_M=first("MD-M")["high"]<0,
             larger_decrease="P" if diff["high"]<0 else "W" if diff["low"]>0 else "uncertain")
    for arm,sub in (("F",""),("T","T")):
        out[arm+"_all_controls"]=all(win(arm+"-"+sub+k) for k in ("Last","Equal","Head"))
        name=arm+"-"+sub+"Last"
        out[arm+"_prefix_reduction"]=win(name) and win(name+"_reduction")
    return out


def aggregate(stream):
    tables={k:[] for k in TABLES}
    hist=defaultdict(Counter)
    total=defaultdict(Counter)
    acc={s:new_detail() for s in SLICES}
    for (i,o),(a,b,rows) in zip(product(range(96),range(2)),stream,strict=True):
        assert (i,o)==(a,b)
        stats,pred,gold=evaluate(rows)
        for k,z in stats.items():
            hist[i,k].update(z)
            tables["histories"].append(dict(index=i,order=o,method=k,**z))
        for s in ("all","order"+str(o),"bank"+str(i//48)):
            detail(acc[s],rows,pred,gold)
            for k,z in stats.items():
                total[s,k].update(z)
    for s in SLICES:
        summarize(acc[s],s,tables)
        for k in ld.ALL:
            r=total[s,k]
            assert r["questions"]==(12288 if s=="all" else 6144)
            if k in ARMED:
                assert r["first_switch"]==acc[s]["pairs"]["all",k]["split"]
            if k in ld.ROUTES:
                assert r["correct"]==sum(acc[s]["sites"][w,k]["correct"] for w in ("same","different"))
            tables["summary"].append(dict(group=s,method=k,**r))
    tables["paired"]=intervals(hist)
    return tables


def validate(tag,tables):
    for stem,keys in (("summary",["group","method"]),("histories",["index","order","method"])):
        expected={tuple(r[k] for k in keys):r for r in p.read_csv(p.OUT/f"orbit_{tag}_{stem}.csv")
             if r["code"]=="ab" and r["rule"]=="1" and r["method"] in MATCH}
        count=0
        for r in tables[stem]:
            if r["method"] in MATCH:
                b=expected[tuple(str(r[k]) for k in keys)]
                for k in ("questions","peers","edges","unrelated","edits","correct","fixed","lost","first_switch","switch","ties"):
                    assert float(b[k])==r[k],(k,b[k],r[k])
                count+=1
        assert len(expected)==count==(5 if stem=="summary" else 192)*len(MATCH)


def run(tag,write):
    checks=audit(tag)
    tables=aggregate(data(tag))
    validate(tag,tables)
    stats=decisions(tables["paired"])
    outputs={k+".csv":p.csv_bytes(v) for k,v in tables.items()}
    outputs["check.json"]=p.json_bytes(dict(maximum=checks,decisions=stats,
           source="H96 ab/1",matched=list(MATCH),seed=ci.SEED,draws=ci.REPS))
    for k,v in outputs.items():
        dst=p.OUT/("later_"+tag+"_"+k)
        if write and dst.exists() and dst.read_bytes()!=v:
            raise ValueError("Existing later table differs "+dst.name)
    for k,v in outputs.items():
        p.export(p.OUT/("later_"+tag+"_"+k),v,write)
    print(tag,"Later H96 verified",stats,{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",required=True,choices=d.TAGS)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    run(args.tag,args.write)
