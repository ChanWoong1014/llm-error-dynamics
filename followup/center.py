"""Additional cross-history calibration controls with fixed V96 routing. Offline."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import exp,fsum

import panel as p
import blend_data as bd
import blend_read
import cross_data as c
import cross_read as cr
import cross_stats as cs
import cross_text as ct
from cross_ci import rounded
from orbit_ci import effect
from shift import emit,totals

SHORT={"U":1,"dev_word":1,"batch_word":1,"dev_role":1,"dev_main":1,
       "mask_role":1,"mask_main":1,"local_mean":4,"prob_X":4,"X":4}
ROLES=("original","proposed")
DEN={"edits":6144,"correct":12288}
BASE=("U","X")


def average(rows):
    return tuple(fsum(values)/len(values) for values in zip(*rows,strict=True))


def subtract(v,z):
    return tuple(a-b for a,b in zip(v,z,strict=True))


def probability(v):
    z=max(v)
    weights=[exp(a-z) for a in v]
    scale=fsum(weights)
    return tuple(a/scale for a in weights)


def decomposition(values):
    # Entries indexed by (rule direction, label bit).
    means={k:fsum(v)/len(v) for k,v in values.items()}
    assert set(means)==set(product(range(2),repeat=2))
    assert len({len(v) for v in values.values()})==1
    a=fsum(means.values())/4
    main={}
    for r,b in means:
        main[r,b]=(means[r,b]+means[r,1-b])/2+(means[r,b]+means[1-r,b])/2-a
        assert abs(main[r,b]-(a+(means[r,b]-means[1-r,1-b])/2))<1.e-9
    assert abs(main[1,1]-main[1,0]-main[0,1]+main[0,0])<1.e-9
    return a,main


def development(tag):
    report={}
    records=defaultdict(list)
    gaps=defaultdict(lambda:defaultdict(list))
    bank=bd.bank()
    for (i,dom,code,r),_,crop in blend_read.unpack(tag,report):
        h=bank[i]
        rev=int(h["frame"][1])
        for o,j,b in product(range(2),range(4),range(2)):
            k=int(h["order"][j])
            before,after=map(int,h["colors"][2*k:2*k+2])
            score=crop[o,j,j,b]["unit"]
            records[dom,code,r,o].append(score)
            gaps[dom,code,o,rev][r,b].append(score[after]-score[before])
    assert report["verified"]==98304 and len(records)==len(gaps)==16
    assert all(len(x)==768 for x in records.values())
    assert all(len(u)==192 for v in gaps.values() for u in v.values())
    return {k:average(v) for k,v in records.items()},{k:decomposition(v) for k,v in gaps.items()}


def role_values(record,j):
    _,text,_,words=bd.compact(record,j)
    rows=text.splitlines()[2:4]
    roles=[row.split()[1] for row in rows]
    assert set(roles)==set(ROLES)
    return tuple(words.index(rows[roles.index(k)][:-1].rsplit(" ",1)[1]) for k in ROLES)+(roles.index("original"),)


def adjust(z,old,new,gap):
    v=list(z)
    v[old]+=gap*.5
    v[new]-=gap*.5
    assert abs((v[new]-v[old])-(z[new]-z[old]-gap))<1.e-8
    return v


def read(records,table,r,o,dom,code,words,coeff,jobs,keys):
    """Do not pass gold labels or the target object to the scoring routines."""
    z=table[r,o]
    single={}
    for q,j,b in c.UNIT:
        item=records[q][0]
        old,new,rev=role_values(item,j)
        group=cr.short(table,r,o,q,j,b)
        u=group[0]
        grand=average(group)
        x=ct.difference(group)
        equivalent=subtract(average([u,group[-1]]),grand)
        for v,w in zip(x,equivalent,strict=True):
            assert abs(v-w)<1.e-10
        assert ct.best(equivalent)==ct.best(x)
        shared,main=coeff[dom,code,o,rev]
        d1=adjust(u,old,new,shared)
        d2=adjust(u,old,new,main[r,b])
        answer=dict(U=ct.best(u),dev_word=ct.best(subtract(u,words[dom,code,r,o])),
             dev_role=ct.best(d1),dev_main=ct.best(d2),
             mask_role=ct.mask(item,j,d1),mask_main=ct.mask(item,j,d2),
             local_mean=ct.best(subtract(u,grand)),
             prob_X=ct.best(ct.difference([probability(v) for v in group])),
             X=ct.best(x))
        single[q,j,b]=answer,u
    for q,x in c.POINTS:
        j=ct.best(z["N_noun_colon"][q*16+x])
        bit=int(ct.ROW.fullmatch(records[q][x][1].splitlines()[10+j])[2]==keys[0])
        answer,u=single[q,j,bit]
        jobs[q,x]=dict(answer),u
    assert len(jobs)==64


def compare(tag):
    words,coeff=development(tag)
    bank=c.bank()
    audit={}
    selected={}
    batches=defaultdict(list)
    for (i,dom,code),table in cr.load(tag,audit):
        for r,o in product(range(2),repeat=2):
            group=c.prompts(bank[i],dom,code,r,o)
            labels=ct.labels(group[0][0])
            assert labels==tuple(bd.rd.WORDS[code][::1 if o==0 else -1])
            # 'bit' is the lexicon's first label, not the first line in the key.
            values={}
            read(group,table,r,o,dom,code,words,coeff,values,bd.rd.WORDS[code])
            selected[i,dom,code,r,o]=values
            batches[dom,code,r,o].extend(u for _,u in values.values())
    assert cs.audit_metadata(audit)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())
    assert len(selected)==1536 and len(batches)==16 and all(len(a)==6144 for a in batches.values())
    centers={k:average(v) for k,v in batches.items()}
    overview=defaultdict(Counter)
    detail=defaultdict(Counter)
    used=set()
    for row in p.read_csv(p.OUT/f"cross_{tag}_predictions.csv"):
        i,dom,code,r,o=int(row["index"]),row["domain"],row["code"],int(row["rule"]),int(row["order"])
        key=(i,dom,code,r,o)
        assert key not in used
        used.add(key)
        batch=centers[dom,code,r,o]
        gold={(q,x):c.d.target(bank[i],q,x,r) for q,x in c.POINTS}
        assert row["gold"]==p.digits(gold[k] for k in c.POINTS)
        base={key:int(ch) for key,ch in zip(c.POINTS,row["B"],strict=True)}
        answers={k:{} for k in SHORT}
        for point,(a,u) in selected[key].items():
            a["batch_word"]=ct.best(subtract(u,batch))
            assert set(a)==set(SHORT)
            for k,v in a.items():
                answers[k][point]=v
        for k,choice in answers.items():
            if k in BASE:
                assert row["N_"+k]==p.digits(choice[j] for j in c.POINTS)
            score=totals(choice,gold,base)
            overview[dom,code,r,k].update(score)
            detail[i,dom,code,r,k].update(score)
    assert used==set(selected)
    assert all(v["questions"]==12288 and v["edges"]==6144 for v in overview.values())
    columns=("domain","code","rule","method")
    tables=emit(overview,columns)
    for row in tables:
        dom=row["domain"]
        assert 0<=row["correct"]<=row["questions"]
        k=row["method"]
        row["full"]=1
        row["short"]=SHORT[k]
        size=audit["sizes"][dom]
        row["tokens"]=size["full"]+size["short"]*SHORT[k]
    parameters=[]
    for (dom,code,r,o),prior in words.items():
        assert len(prior)==8
        for rev in range(2):
            common,main=coeff[dom,code,o,rev]
            parameters.append(dict(domain=dom,code=code,rule=r,order=o,proposal_first=rev,
                common=common,main0=main[r,0],main1=main[r,1],
                **{"dev"+str(k):v for k,v in enumerate(prior)},
                **{"batch"+str(k):v for k,v in enumerate(centers[dom,code,r,o])}))
    intervals=[]
    for dom in bd.DOMAINS:
        def paired(left,right):
            for metric,den in DEN.items():
                seq=[detail[i,dom,"ab",1,left][metric]-detail[i,dom,"ab",1,right][metric] for i in range(96)]
                item=effect(seq,den,True)
                assert item["delta"]==overview[dom,"ab",1,left][metric]-overview[dom,"ab",1,right][metric]
                intervals.append(dict(domain=dom,code="ab",rule=1,method=left,against=right,metric=metric,
                                      **rounded(item)))
        for k,short in SHORT.items():
            if k not in BASE:
                paired("X",k)
                if short==1:
                    paired(k,"U")
    return dict(summary=tables,parameters=parameters,histories=emit(detail,("index",*columns)),
                intervals=intervals)


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    for key,rows in compare(a.tag).items():
        p.export(p.OUT/f"center_{a.tag}_{key}.csv",p.csv_bytes(rows),a.write)
        print(a.tag,"center",key,len(rows))
