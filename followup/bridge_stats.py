"""24 matched histories. Readout, attention mass, controlled effects and J components."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from math import fsum,isfinite
from operator import itemgetter
import random

import bridge_data as d
import bridge_read as br
import cross_read as cr
import cross_text as ct
import panel as p
from shift import totals

SEED=984913
ARMS=(*d.MODES,*d.MIXTURES)
DEN=dict(margin=64,object_gap=64,correct=.64,edits=.32,switch=.96,lost=.64,
         unequal_margin=32,unequal_object=32,unequal_correct=.32,selected=.64)
GAPS=("margin","object_gap","correct","edits","unequal_margin","unequal_object","unequal_correct")


def means(vals):
    return tuple(fsum(u)/len(u) for u in zip(*vals,strict=True))


def augmentation(h,obs,tables):
    logits,_,features,_=obs
    values={k:list(v) for k,v in logits.items()}
    for name in d.MIXTURES:
        values[name]=[]
    for q,x in d.c.POINTS:
        idx=q*16+x
        bits=d.c.d.flags(h,x)
        r=ct.best(features["R"][idx][:4])
        n=ct.best(features["N"][idx][:4])
        old=cr.short(tables,1,0,q,r,int(bits[r]))[0]
        group=cr.short(tables,1,0,q,n,int(bits[n]))
        for k in ("F","NF","NC"):
            values[k+"_N"].append(means([logits[k][idx],group[0]]))
        for k in ("F","NF"):
            values[k+"_R"].append(means([logits[k][idx],old]))
        values["N_U"].append(group[0])
        values["N_X"].append(ct.difference(group))
    assert set(values)==set(ARMS) and all(len(v)==64 for v in values.values())
    return values


def score(h,values):
    truth={(q,x):d.c.d.target(h,q,x,1) for q,x in d.c.POINTS}
    answers={name:{point:ct.best(vec) for point,vec in zip(d.c.POINTS,table,strict=True)}
                    for name,table in values.items()}
    base=answers["B"]
    result={k:totals(z,truth,base) for k,z in answers.items()}
    for q,x in d.c.POINTS:
        row=h["order"].index(str(q))
        bits=d.c.d.flags(h,x)
        flip=bits[row]!=bits[(row+1)%4]
        gold=truth[q,x]
        other=truth[q,x^(8>>q)]
        idx=16*q+x
        for name,vec in values.items():
            a=vec[idx]
            chosen=answers[name][q,x]
            margin=a[gold]-a[other]
            gap=(a[gold]+a[other])/2-fsum(u for j,u in enumerate(a) if j not in (gold,other))/6
            changed=chosen!=base[q,x]
            result[name].update(dict(margin=margin,object_gap=gap,
                    changed=int(changed),off_pair=int(chosen not in (gold,other)),unequal=int(flip),
                    unequal_margin=margin*flip,unequal_object=gap*flip,
                    unequal_correct=int(flip and chosen==gold)))
    assert all(z["unequal"]==32 for z in result.values())
    return answers,result


def reader_counts(h,obs,center):
    _,movement,features,_=obs
    read=defaultdict(Counter)
    changes=defaultdict(Counter)
    for q,x in d.c.POINTS:
        idx=q*16+x
        j=h["order"].index(str(q))
        for site in d.HEADS:
            z=features[site][idx]
            base=ct.best(z[:4])
            read[site].update(dict(n=1,selected=int(base==j),ties=int(z[:4].count(max(z[:4]))>1),
                       first=int(base==0),mass=fsum(z[4:8]),own=z[4+j],l2=z[9]))
            if site in ("R","R0"):
                alt=center[site,idx]
                new=ct.best(alt)
                read[site+"_center"].update(dict(n=1,selected=int(new==j),
                   ties=int(alt.count(max(alt))>1),first=int(new==0),mass=fsum(z[4:8]),
                   own=fsum(z[4:8])*br.softmax(alt)[j],l2=z[9]))
        for key,site in d.EDIT.items():
            moved,want,actual,_,_=movement[key][idx]
            changes[key].update(dict(n=1,moved=moved,requested=want,actual=actual,
                    unchanged=int(actual==0.),mass=fsum(features[site][idx][4:8])))
    return read,changes


@lru_cache(maxsize=2)
def draws(n):
    assert n in (4,12)
    rng=random.Random(SEED)
    return tuple(itemgetter(*(rng.choices(range(n),k=n)+rng.choices(range(n,2*n),k=n)))
                 for _ in range(20000))


@lru_cache(maxsize=1800)
def interval(a):
    if min(a)==max(a):
        return a[0],a[0]
    values=sorted(fsum(g(a)) for g in draws(len(a)//2))
    return values[500]/len(a),values[19500]/len(a)


def effect(a):
    assert len(a)==24 and all(isfinite(x) for x in a)
    cycles=tuple(fsum(a[j:j+3])/3 for j in range(0,24,3))
    x=fsum(a)/24
    assert abs(fsum(cycles)/8-x)<1.e-8
    lo,hi=interval(a)
    cl,ch=interval(cycles)
    return dict(change=x,low=lo,high=hi,cycle_low=cl,cycle_high=ch,
         bank0=fsum(a[:12])/12,bank1=fsum(a[12:])/12,
         positive=sum(v>0 for v in a),negative=sum(v<0 for v in a))


def contrasts():
    for site in ("N","R"):
        other=site+"0"
        for s in (site,other):
            yield "B-"+s+"_flat",{"B":1,s+"_flat":-1},GAPS
            yield s+"_own-"+s+"_next",{s+"_own":1,s+"_next":-1},GAPS
        yield site+"_flat_control",{other+"_flat":1,site+"_flat":-1},GAPS
        yield site+"_destination_control",{site+"_own":1,site+"_next":-1,
                       other+"_own":-1,other+"_next":1},GAPS
    for name in ("R_center","R0_center"):
        yield name+"-raw",{name:1,name.split("_")[0]:-1},("selected",)
    for left,right in (("R_center","B"),("R0_center","B"),("R_route","B"),("R_route","R_center"),
                       ("R_center","R0_center"),("NF","F"),("NF","B"),("NC","NF"),
                       ("NF_R","F_R"),("NF_N","F_N"),("F_N","F_R"),("NF_N","NF_R"),
                       ("NF_N","F_R"),("NC_N","NF_N"),("N_X","NF_N"),("N_X","N_U")):
        metrics=("correct","edits","switch","lost")
        if left in d.MODES and right in d.MODES:
            metrics+=("margin","object_gap")
        yield left+"-"+right,{left:1,right:-1},metrics
    yield "fusion_interaction",{"NF_N":1,"F_N":-1,"NF_R":-1,"F_R":1},("correct","edits")


def tidy(row):
    return {k:round(v,10) if isinstance(v,float) else v for k,v in row.items()}


def summarized(v):
    return {k:(z/v["n"] if k in ("mass","own","moved","requested","actual","l2") else z)
                 for k,z in v.items()}


def reported(v):
    return {k:(z/v["questions"] if k in ("margin","object_gap") else
            z/v["unequal"] if k in ("unequal_margin","unequal_object") else z) for k,z in v.items()}


def intervals(data,selection):
    result=[]
    for dom in d.c.bd.DOMAINS:
        for name,weights,metrics in contrasts():
            for metric in metrics:
                raw=selection if metric=="selected" else data
                a=tuple(fsum(q*raw[i,dom,k][metric] for k,q in weights.items())/DEN[metric] for i in d.HIST)
                result.append(tidy(dict(domain=dom,contrast=name,metric=metric,**effect(a))))
    return result


def compute(tag):
    bank=d.c.bank()
    history={}
    selection={}
    overview=defaultdict(Counter)
    readers=defaultdict(Counter)
    moves=defaultdict(Counter)
    report={}
    refs={(int(row["index"]),row["domain"]):row for row in p.read_csv(p.OUT/f"cross_{tag}_predictions.csv")
          if row["code"]=="ab" and row["rule"]=="1" and row["order"]=="0"}
    for (i,dom),obs,center,tables in br.read(tag,report):
        h=bank[i]
        values=augmentation(h,obs,tables)
        answers,results=score(h,values)
        reads,changes=reader_counts(h,obs,center)
        for key in ("B","F","F_R","F_N","N_U","N_X"):
            expected=refs[i,dom][{"F_R":"J","F_N":"N_J"}.get(key,key)]
            assert p.digits(answers[key][a] for a in d.c.POINTS)==expected
        for key,row in results.items():
            history[i,dom,key]=row
            overview[dom,key].update(row)
        for key,row in reads.items():
            selection[i,dom,key]=row
            readers[dom,key].update(row)
        for key,row in changes.items():
            moves[dom,key].update(row)
    assert len(history)==48*len(ARMS)
    assert all((z["questions"],z["edges"],z["unrelated"],z["unequal"])==(1536,768,2304,768)
               for z in overview.values())
    per=[tidy(dict(index=i,domain=dom,method=k,**reported(v))) for (i,dom,k),v in history.items()]
    return dict(summary=[tidy(dict(domain=dom,method=k,**reported(v))) for (dom,k),v in overview.items()],
          readers=[tidy(dict(domain=dom,site=k,**summarized(v))) for (dom,k),v in readers.items()],
          movement=[tidy(dict(domain=dom,method=k,head=d.EDIT[k],**summarized(v))) for (dom,k),v in moves.items()],
          histories=per,intervals=intervals(history,selection)),report


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.c.bd.TAGS)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    out,audit=compute(args.tag)
    for key,rows in out.items():
        p.export(p.OUT/f"bridge_{args.tag}_{key}.csv",p.csv_bytes(rows),args.write)
    p.export(p.OUT/f"bridge_{args.tag}_audit.json",p.json_bytes(audit),args.write)
    print(args.tag,"bridge",audit["answers"],"answers",audit["edits"],"interventions verified")
