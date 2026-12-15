"""Test conditional selection from two auxiliary prompts on saved factual rows.

Development and untouched inputs are kept in separate exports. No model code.
Z chooses between the actual B and C. It does not move attention to an
auxiliary position. This distinction is important for cost and interpretation.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import json
import math
import random

import panel as p
import gate_stats as gs
import confirm_stats as cs
import confirm_data as cd
import offset_stats as oscore
import offset_data as od
import transitions as tr

SEED=587331
REPS=20000
MODES={"G":"C","GF":"F","A":"C","D95":"C","U95":"C","M95":"C",
       "Y":"C","Z":"C","ZF":"F"}
PAIRS=("Z-G","Z-B","Z-C","Z-A","Z-Y","ZF-GF","ZF-Z")
DEN={"kept_flip":96,"kept_ok":96,"edits":32,"update_ok":32,"lost":64}


def best(vector):
    j=vector.index(max(vector))
    return j,1/math.fsum(math.exp(x-vector[j]) for x in vector)>.95


def choose(early,bits,down,up):
    """No gold, object identity, answer scores or true row are available."""
    j,high=best(early)
    a,ha=best(down)
    b,hb=best(up)
    c,hc=best([(x+y)/2 for x,y in zip(down,up,strict=True)])
    yes=bits[j]=="1"
    agree=a==b and bits[a]=="1"
    return dict(G=yes and high,GF=yes and high,A=yes,D95=ha and bits[a]=="1",
                U95=hb and bits[b]=="1",M95=hc and bits[c]=="1",
                Y=bits[b]=="1",Z=agree,ZF=agree)


def assemble(key):
    """Read the same four locations, eight colors and current B/C/F answers."""
    if key=="confirm_fixed":
        for h,rows in zip(cd.bank(),cs.evidence("fixed"),strict=True):
            ix={}
            for r in rows:
                e=[float(r[f"e0_{j}"]) for j in range(4)]
                ids={m:cs.result(r,m,False) for m in ("B","C","F")}
                ix[r["b"],r["query"]]=(r["bits"],e,ids,int(r["G_use"]),cs.result(r,"G",False))
            yield h,ix
        return
    tag=key.split("_")[1]
    if key.startswith("gate_"):
        assert key==f"gate_{tag}_ar"
        gs.read_panel(tag,"ar")
        bank=p.histories()
        groups=defaultdict(dict)
        for row in p.read_csv(p.OUT/(key+".csv")):
            i,s,q=[int(row[k]) for k in ("index","state","q")]
            e=od.scores(row)
            decoded=gs.decode(row)
            ids={m:decoded["pred"][m] for m in ("B","C","F")}
            groups[i][s,q]=(row["bits"],e,ids,None,None)
        for i,h in enumerate(bank):
            yield h,groups[i]
    else:
        assert key==f"offset_{tag}"
        for h,rows in zip(od.bank(),oscore.evidence(tag,od.freeze(tag)),strict=True):
            result={}
            for ref,r in rows.items():
                e=od.scores(r)
                j=best(e)[0]
                f=r["bits"].index(r["bits"][j])
                ids={m:oscore.answer(r,k)[0] for m,k in (("B","B"),("C",f"R{j}"),("F",f"R{f}"))}
                result[ref]=(r["bits"],e,ids,None,None)
            yield h,result


def story(h,records):
    a,f={},{}
    check=Counter()
    for q in range(4):
        assert records[0,q][0]=="0000" and records[15,q][0]=="1111"
        d,u=[records[s,q][1] for s in (0,15)]
        first,last=best(d)[0],best(u)[0]
        owner=h["order"].index(str(q))
        check["agree"]+=first==last
        check["wrong"]+=first==last and first!=owner
        check["down_hit"]+=first==owner
        check["up_hit"]+=last==owner
        for state in range(16):
            bits,early,pred,actual,old=records[state,q]
            ix=state,q
            assert bits=="".join(format(state,"04b")[int(i)] for i in h["order"])
            use=choose(early,bits,d,u)
            assert list(use)==list(MODES)
            a[ix]=dict(pred)
            f[ix]=use
            for name,arm in MODES.items():
                a[ix][name]=pred[arm if use[name] else "B"]
            check["reference_n"]+=actual is not None
            check["different_use"]+=actual is not None and int(use["G"])!=actual
            check["different_choice"]+=old is not None and a[ix]["G"]!=old
    counters,_=tr.tally(h,a,f,MODES)
    for name,c in counters.items():
        for ix,out in a.items():
            gold=tr.gold(h,*ix)
            changed=out[name]!=out["B"]
            c["applied"]+=f[ix][name] if name in MODES else name!="B"
            c["top_changed"]+=changed
            c["correct"]+=out[name]==gold
            c["fixed"]+=changed and out[name]==gold
            c["lost"]+=changed and out["B"]==gold
            c["loss0"]+=changed and out["B"]==gold and (ix[0]&(8>>ix[1]))==0
        assert c["applied"]>=c["top_changed"]>=c["fixed"]+c["lost"]
        assert c["correct"]==counters["B"]["correct"]+c["fixed"]-c["lost"]
    for name in ("Z","ZF"):
        assert counters[name]["applied"]==8*check["agree"]
        assert counters[name]["switch"]==8*check["wrong"]
    assert counters["Y"]["applied"]==32
    return counters,check


@lru_cache(None)
def draws(n):
    assert n in (48,96)
    rng=random.Random(SEED)
    return [bytes(x+j for j in range(0,n,48) for x in rng.choices(range(48),k=48))
            for _ in range(REPS)]


@lru_cache(None)
def bounds(values):
    if not any(x!=values[0] for x in values):
        return sum(values),sum(values)
    sims=sorted(sum(map(values.__getitem__,ix)) for ix in draws(len(values)))
    return sims[math.ceil(.025*REPS)-1],sims[math.ceil(.975*REPS)-1]


def groups(tag,bank,stories):
    n=len(stories)
    data=[v[0] for v in stories]
    checks=Counter()
    for _,part in stories:
        checks.update(part)
    names=list(data[0])
    table=[]
    for name in names:
        row=Counter()
        for item in data:
            row.update(item[name])
        table.append(dict(tag=tag,bank=bank,n=n,method=name,**{k:row.get(k,"")
                     for k in sorted(data[0]["Z"])}))
    pairs=[]
    for pair in PAIRS:
        x,y=pair.split("-")
        for metric,den in DEN.items():
            # Express the unwanted flip reduction as G minus Z.
            a,b=(y,x) if metric=="kept_flip" else (x,y)
            values=tuple(v[a][metric]-v[b][metric] for v in data)
            lo,hi=bounds(values)
            unit=n*den
            def pp(x):
                return round(x*100/unit,6)
            pairs.append(dict(tag=tag,bank=bank,contrast=a+"-"+b,metric=metric,delta=sum(values),
                         denominator=unit,pp=pp(sum(values)),low=pp(lo),high=pp(hi)))
    comp={(v["contrast"],v["metric"]):v["low"] for v in pairs}
    reduced=comp["G-Z","kept_flip"]>0
    def maintained(margin):
        return all(comp["Z-G",k]>-margin for k in ("update_ok","edits"))
    details=dict(tag=tag,bank=bank,primary=tag=="g2" and bank=="both",n=n,targets=n*4,
                 **dict(checks),reduced=reduced,preserve_3=maintained(3),joint=reduced and maintained(3),
                 joint_2=reduced and maintained(2),joint_0=reduced and maintained(0))
    return table,pairs,details


def check_sources():
    cfg=[json.loads((p.OUT/(key+".json")).read_bytes())["config"] for key in
         ("gate_g2_ar","confirm_fixed","offset_g2")]
    for name in ("tag","revision","model","dtype","chat_date","batch","sites","torch","transformers"):
        assert cfg[0][name]==cfg[1][name]==cfg[2][name],name
    vocab=[set(x.split()) for x in (od.NOUNS,cd.NOUNS,*(w for _,w in p.BANKS))]
    assert len(set.union(*vocab))==48
    # The two input factories agree on the entire user prompt and prefix.
    for h in od.bank()+cd.bank():
        for q in range(4):
            assert cd.records(h,q,"fixed")==p.prompts(h,q,od.WORDS)


def load(key):
    saved={(int(r["index"]),r["method"]):r for r in p.read_csv(p.OUT/(key+"_histories.csv"))}
    data=[]
    for i,(h,records) in enumerate(assemble(key)):
        values,check=story(h,records)
        for mode in ("B","C","F","G"):
            if (i,mode) not in saved:
                assert key.startswith("offset_") and mode=="F"
                continue
            if key=="confirm_fixed" and mode=="G" and check["different_choice"]:
                continue
            assert all(values[mode][metric]==int(saved[i,mode][metric]) for metric in ("correct","edits"))
        data.append((values,check))
    assert len(data)==(96 if key.startswith("gate") else 48)
    return data


def run(stage,write):
    summaries,paired,checks,allrows=[],[],[],[]
    def append(tag,label,rows):
        table,pairs,record=groups(tag,label,rows)
        summaries.extend(table)
        paired.extend(pairs)
        checks.append(record)
        if label!="both":
            for i,(data,check) in enumerate(rows):
                for m,item in data.items():
                    allrows.append(dict(tag=tag,bank=label,index=i,method=m,**dict(check),
                                  **{k:item.get(k,"") for k in sorted(data["Z"])}))
        print(tag,label,"agreed / wrong",record["agree"],record["wrong"],
              "| edits / flips",[(r["method"],r["edits"],r["kept_flip"])
                   for r in table if r["method"] in ("G","Z","ZF")],flush=True)
    if stage=="dev":
        for tag in p.HEADS:
            append(tag,"dev",load(f"gate_{tag}_ar"))
        primary=[r for r in summaries if r["tag"]=="g2" and r["method"] in ("G","D95","U95","M95","Z","Y")]
        expected=dict(G=(2732,2097,445,26),D95=(2544,1942,468,2),U95=(2648,2056,441,0),
                      M95=(2640,2035,440,0),Z=(2912,2140,396,0),Y=(3072,2140,409,0))
        for row in primary:
            assert tuple(row[k] for k in ("applied","edits","kept_flip","mix_only"))==expected[row["method"]]
    else:
        check_sources()
        fixed=load("confirm_fixed")
        distinct=load("offset_g2")
        append("g2","fixed",fixed)
        append("g2","forced",distinct)
        append("g2","both",fixed+distinct)
        for tag in ("k21","q15","s17"):
            append(tag,"forced",load("offset_"+tag))
    for suffix,rows in (("summary",summaries),("paired",paired),("checks",checks),("histories",allrows)):
        p.export(p.OUT/f"anchor_{stage}_{suffix}.csv",p.csv_bytes(rows),write)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set",choices=("dev","held"),required=True)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(args.set,args.write)
