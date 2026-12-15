"""R48 exploratory four-cell check. See donor_patterns.md. No model imports."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import math

import carrier_data as cd
import carrier_stats as cs
import panel as p
import rule_data as d
import rule_stats as rs
import value_pairs as vp

FIRST=("word","rule","mapping")
KINDS=(*FIRST,"constant","mixed")
POWER=(*FIRST,"word2","rule2","mapping2","total","mapping2_word2","mapping2_rule2")
TERMS=(*KINDS,*(k+"_"+v for k in FIRST for v in ("direct","reverse","other")))


def shape(top,old,new):
    a,b,c,e=top
    if a==b==c==e:
        return "constant",None
    if a==c and b==e:
        kind,positive="word",b
    elif a==b and c==e:
        kind,positive="rule",c
    elif a==e and b==c:
        kind,positive="mapping",b
    else:
        return "mixed",None
    orientation="direct" if (a,positive)==(old,new) else "reverse" if (a,positive)==(new,old) else "other"
    return kind,orientation


def parts(scores):
    a,b,c,e=scores
    word=(b+e-a-c)/4
    rule=(c+e-a-b)/4
    mapping=(b+c-a-e)/4
    mean=math.fsum(scores)/4
    total=math.fsum((v-mean)**2 for v in scores)/4
    assert math.isclose(total,word**2+rule**2+mapping**2,abs_tol=1e-10)
    for (s,t),score in zip(product(range(2),repeat=2),scores,strict=True):
        value=mean+(2*t-1)*word+(2*s-1)*rule+(2*(s^t)-1)*mapping
        assert math.isclose(value,score,abs_tol=1e-10)
    return dict(word=word,rule=rule,mapping=mapping,word2=word**2,rule2=rule**2,mapping2=mapping**2,
                total=total,mapping2_word2=mapping**2-word**2,mapping2_rule2=mapping**2-rule**2)


def ordered(r,bit,arms):
    return [arms[cd.method(r,bit,s,t)] for s,t in product((0,1),repeat=2)]


def selftest():
    counts=Counter()
    patterns=((0,1,0,1),(0,0,1,1),(0,1,1,0))
    for seq in product(range(8),repeat=4):
        k,orientation=shape(seq,0,1)
        counts[k]+=1
        if k in FIRST:
            masks=patterns[FIRST.index(k)]
            assert len(set(seq))==2 and orientation in ("direct","reverse","other")
            assert all((left==right)==(seq[i]==seq[j])
                       for i,left in enumerate(masks) for j,right in enumerate(masks))
        if k=="constant":
            assert len(set(seq))==1
        if k=="mixed":
            assert sorted(Counter(seq).values())!=[2,2]
    assert counts==dict(word=56,rule=56,mapping=56,constant=8,mixed=3920)
    for k,seq in zip(FIRST,patterns,strict=True):
        assert shape(seq,0,1)==(k,"direct") and shape(seq,1,0)==(k,"reverse")
        assert shape(seq,7,5)==(k,"other")
        score=[7*x-3 for x in seq]
        out=parts(score)
        assert out[k]==3.5 and out[k+"2"]==out["total"]==12.25
        for r,b in product((0,1),repeat=2):
            idx=2*r+b
            row={a:score[idx^j] for j,a in enumerate(cd.ALTS)}
            assert ordered(r,b,row)==score
    for seq in product((-4.5,1.,3.2),repeat=4):
        parts(seq)


def skills(bank):
    # Pass only if isolated answers match all 2 words x 2 orders x 2 directions.
    checks=defaultdict(dict)
    for z in p.read_csv(p.OUT/"rule_g2_single.csv"):
        i,c,q,b=map(int,[z[k] for k in ("index","condition","q","bit")])
        code,timing,o=d.GRID[c]
        if timing!="before":
            continue
        cell=checks[code,i,q]
        for r in (0,1):
            assert (o,b,r) not in cell
            cell[o,b,r]=rs.predicted(z,"b"+str(r))[0]==d.truth(bank[i],q,b,r)
    assert len(checks)==384 and all(len(z)==8 for z in checks.values())
    for row in p.read_csv(p.OUT/"rule_g2_order_paired.csv"):
        if row["timing"]=="before" and row["task"]=="single":
            n=sum(all(z[o,b,r] for o,r in product((0,1),repeat=2))
                  for (code,i,q),z in checks.items() if code==row["code"] for b in (0,1))
            assert n==int(row["both"])
    return {k:int(all(v.values())) for k,v in checks.items()}


def records(control):
    if control:
        rs.verify("g2")
        for (i,c,q,v,r),(_,raw,_) in cd.reference().items():
            logits=list(map(float,raw))
            yield (i,c,q,v,r),dict.fromkeys(cd.ALTS,logits)
        return
    cs.verify()
    source=cd.reference()
    for row in p.read_csv(p.OUT/"carrier_g2.csv"):
        key=tuple(int(row[k]) for k in ("index","condition","q","state","r"))
        sha,expected,_=source.pop(key)
        assert row["sha"]==sha and expected==[row["B"+str(j)] for j in range(8)]
        yield key,{arm:[float(row[arm+str(j)]) for j in range(8)] for arm in cd.ALTS}
    assert not source


def classify(control,bank):
    hist=defaultdict(Counter)
    pairs=defaultdict(dict)
    for (i,c,q,v,r),arms in records(control):
        h=bank[i]
        first=int(h["order"][0])
        if first==q:
            continue
        code,timing,o=d.GRID[c]
        assert timing=="before"
        mask=8>>first
        bit=int(bool(v&mask))
        assert cd.bits(h,v)[0]==str(bit)
        old,new=map(int,h["colors"][2*q:2*q+2])
        assert all(math.isfinite(x) for z in arms.values() for x in z)
        tops={k:z.index(max(z)) for k,z in arms.items()}
        margins={k:z[new]-z[old] for k,z in arms.items()}
        cell=hist[code,i]
        cell["receivers"]+=1
        k,sign=shape(ordered(r,bit,tops),old,new)
        cell[k]+=1
        if sign:
            cell[k+"_"+sign]+=1
        cell.update({"score_"+name:value for name,value in parts(ordered(r,bit,margins)).items()})
        group=pairs[code,r,i,o,q,v&~mask]
        assert bit not in group
        group[bit]=(tops["B"],tops["W"])
    assert len(hist)==96 and len(pairs)==9216
    for t in hist.values():
        assert t["receivers"]==sum(t[k] for k in KINDS)==192
        for k in FIRST:
            assert t[k]==sum(t[k+"_"+x] for x in ("direct","reverse","other"))
    return hist,pairs


def subgroups(pairs,bank,control):
    passed=skills(bank)
    strata=defaultdict(Counter)
    units=defaultdict(set)
    for (code,r,i,o,q,v),values in pairs.items():
        h=bank[i]
        f=int(h["order"][0])
        assert f!=q
        key=code,r,passed[code,i,q],passed[code,i,f]
        units[key].add((i,q))
        x,y=values[0],values[1]
        gold=d.truth(h,q,int(format(v,"04b")[q]),r)
        assert gold==d.truth(h,q,int(format(v|(8>>f),"04b")[q]),r)
        ans=vp.one((x[0],y[0]),(x[1],y[1]),gold)
        strata[key].update(ans)
    subset=[]
    columns=("pairs","flip","full","one","neither","single_ok","both_correct","new_loss")
    for code,r,target,peer in product(d.WORDS,(0,1),(0,1),(0,1)):
        key=code,r,target,peer
        t=strata[key]
        assert t["pairs"]==16*len(units[key])
        subset.append(dict(code=code,r=r,target=target,peer=peer,histories=len({i for i,q in units[key]}),
                           units=len(units[key]),**{k:t[k] for k in columns}))
    for code,r in product(d.WORDS,(0,1)):
        rows=[z for z in subset if (z["code"],z["r"])==(code,r)]
        assert len(rows)==4 and sum(z["units"] for z in rows)==144
        if not control:
            old,=[z for z in p.read_csv(p.OUT/"carrier_g2_exchange.csv")
                  if (z["code"],int(z["r"]))==(code,r)]
            for k in columns:
                assert sum(z[k] for z in rows)==int(old[k])
    return subset


def tables(control=False):
    bank=d.bank()
    hist,pairs=classify(control,bank)
    sliced=subgroups(pairs,bank,control)
    per=[]
    patterns=[]
    scores=[]
    for code in d.WORDS:
        rows=[hist[code,i] for i in range(48)]
        for i,x in enumerate(rows):
            per.append(dict(code=code,index=i,receivers=x["receivers"],
                            **{k:x[k] for k in TERMS},**{"score_"+k:round(x["score_"+k]/192,12) for k in POWER}))
        total=Counter()
        for x in rows:
            total.update(x)
        assert total["receivers"]==9216
        patterns.append(dict(code=code,histories=48,receivers=9216,**{k:total[k] for k in TERMS}))
        if control:
            assert total["constant"]==9216 and not total["score_total"]
        else:
            donor,=[z for z in p.read_csv(p.OUT/"carrier_g2_summary.csv") if z["code"]==code
                    and z["place"]=="peer" and z["outcome"]=="margin" and z["term"]=="donor"]
            assert abs(float(donor["mean"])-2*total["score_mapping"]/9216)<1e-8
        for term in POWER:
            mean=math.fsum(x["score_"+term] for x in rows)/9216
            share=lo=hi=""
            if term in ("word2","rule2","mapping2") and total["score_total"]>0:
                share=round(100*total["score_"+term]/total["score_total"],7)
            if term.startswith("mapping2_"):
                est,l,u=cs.interval(tuple(x["score_"+term]/192 for x in rows))
                assert math.isclose(est,mean,abs_tol=1.e-10)
                lo,hi=round(l,10),round(u,10)
            scores.append(dict(code=code,term=term,histories=48,receivers=9216,
                               mean=round(mean,10),share=share,low=lo,high=hi))
        if total["score_total"]>0:
            assert abs(100-sum(x["share"] for x in scores if x["code"]==code and x["share"]!=""))<1e-5
    return dict(patterns=patterns,power=scores,pattern_histories=per,isolated=sliced)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--identity",action="store_true")
    group.add_argument("--self-test",action="store_true")
    group.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    selftest()
    if args.self_test:
        print("Checked all 4096 top-color patterns, orientation and reconstruction")
        return
    data=tables(args.identity)
    if args.identity:
        print("Original scores in all four cells, all 18432 receivers invariant and zero variance")
        print([(z["code"],z["target"],z["peer"],z["units"]) for z in data["isolated"] if not z["r"]])
        return
    for name,rows in data.items():
        p.export(p.OUT/("carrier_g2_"+name+".csv"),p.csv_bytes(rows),args.write)
    print("Four cells, per-history means, isolated-rule controls",[(k,len(v)) for k,v in data.items()])


if __name__=="__main__":
    main()
