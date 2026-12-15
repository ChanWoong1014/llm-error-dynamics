"""Paired label changes in R48. Read propagation_plan.md for orientation and scope."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import math

import panel as p
import rule_data as d
import rule_stats as r


# Prefix of the saved scores by (input direction, direction for the four relative weights).
ARMS={"00":"b0","01":"z0","10":"z1","11":"b1"}
PLACES=("self","peer")


def contrast(a,b,c,e):
    # a,b,c,e correspond to 00,01,10,11. Q is the column effect, R the row effect.
    values=dict(y00=a,y01=b,y10=c,y11=e,stable=(a+e)/2,mapping=(a-e)/2,
                query=(a-b+c-e)/4,receiver=(a+b-c-e)/4,interaction=(a-b-c+e)/4)
    assert abs(values["mapping"]-values["query"]-values["receiver"])<1e-9
    return values


def response(row,prefix,original,proposed):
    x=[float(row[prefix+"_"+str(j)]) for j in range(8)]
    assert all(map(math.isfinite,x))
    top=x.index(max(x))
    return top,int(top==proposed)-int(top==original),x[proposed]-x[original]


def compare(values,q,original,proposed,direction):
    """All unordered cube edges, oriented from label 0 to label 1."""
    assert len(values)==16 and original!=proposed
    out={k:Counter() for k in PLACES}
    gold=[(original,proposed)[int(format(v,"04b")[q])^direction] for v in range(16)]
    for j in range(4):
        part=Counter()
        mask=1<<(3-j)
        for start in range(16):
            if start&mask:
                continue
            end=start|mask
            a,t,u=values[start]
            b,s,v=values[end]
            assert (gold[start]!=gold[end])==(j==q)
            lo=a==gold[start]
            hi=b==gold[end]
            part.update(dict(pairs=1,flip=int(a!=b),to_proposed=int(t==-1 and s==1),
                             to_original=int(t==1 and s==-1),left_ok=int(lo),right_ok=int(hi),
                             both_ok=int(lo and hi),other0=int(t==0),other1=int(s==0),
                             choice=s-t,margin=v-u))
        # Orthogonal sign check independent of enumerating pairs.
        for field,k in (("choice",1),("margin",2)):
            direct=math.fsum((1 if format(v,"04b")[j]=="1" else -1)*values[v][k] for v in range(16))
            assert abs(part[field]-direct)<1.e-7
        assert part["pairs"]==8 and part["flip"]>=part["to_proposed"]+part["to_original"]
        if j!=q:
            assert part["left_ok"]+part["right_ok"]-2*part["both_ok"]<=part["flip"]
        else:
            assert part["both_ok"]==(part["to_original"] if direction else part["to_proposed"])
        # Counter addition drops negative counts, update does not.
        out["self" if j==q else "peer"].update(part)
    return out


def aggregate(tag):
    bank=d.bank()
    inputs=defaultdict(dict)
    for row in p.read_csv(p.OUT/f"rule_{tag}_multi.csv"):
        i,c,q,v=[int(row[k]) for k in ("index","condition","q","state")]
        assert v not in inputs[i,c,q] and 0<=v<16
        inputs[i,c,q][v]=row
    assert len(inputs)==48*8*4
    hist=defaultdict(Counter)
    for i,c,q in product(range(48),range(8),range(4)):
        code,timing,_=d.GRID[c]
        rows=inputs[i,c,q]
        old,new=[d.truth(bank[i],q,bit,0) for bit in (0,1)]
        for arm,prefix in ARMS.items():
            values=[response(rows[v],prefix,old,new) for v in range(16)]
            for place,col in compare(values,q,old,new,int(arm[0])).items():
                assert col["pairs"]==(8 if place=="self" else 24)
                hist[code,timing,place,arm,i].update(col)
    return hist


def interval(vals):
    if min(vals)==max(vals):
        return vals[0],vals[0],vals[0]
    return r.interval(vals)


def tables(tag,hist):
    counts,estimates=[],[]
    for code,timing,place in product(d.WORDS,("before","after"),PLACES):
        note=dict(tag=tag,code=code,timing=timing,place=place)
        cells={}
        for arm,prefix in ARMS.items():
            items=[hist[code,timing,place,arm,i] for i in range(48)]
            total=Counter()
            for item in items:
                assert item["pairs"]==(64 if place=="self" else 192)
                total.update(item)
            cells[arm]=items
            plain={k:v for k,v in total.items() if k not in ("choice","margin")}
            counts.append(dict(**note,arm=prefix,r=int(arm[0]),s=int(arm[1]),**plain,
                               choice_sum=total["choice"],margin_sum=round(total["margin"],8)))
        for field in ("choice","margin"):
            by_term=defaultdict(list)
            for i in range(48):
                items=[cells[x][i] for x in ARMS]
                means=[z[field]/z["pairs"] for z in items]
                for term,value in contrast(*means).items():
                    by_term[term].append(value)
            for term,values in by_term.items():
                mean,lo,hi=interval(values)
                estimates.append(dict(**note,outcome=field,term=term,histories=48,
                                 mean=round(mean,9),lo=round(lo,9),hi=round(hi,9),
                                 positive=sum(v>0 for v in values),negative=sum(v<0 for v in values)))
    return counts,estimates


def report(tag,write=False):
    r.verify(tag)
    counts,estimates=tables(tag,aggregate(tag))
    assert len(counts)==32 and len(estimates)==144
    check={(t["code"],t["timing"],t["term"]):int(t["count"]) for t in
           p.read_csv(p.OUT/f"rule_{tag}_summary.csv") if t["task"]=="multi" and t["count"]}
    for row in counts:
        stem={"b0":"normal","b1":"reverse","z0":"patch0","z1":"patch1"}[row["arm"]]
        n=check[row["code"],row["timing"],stem]
        assert row["left_ok"]+row["right_ok"]==n*(1 if row["place"]=="self" else 3)
    for name,data in (("edges",counts),("propagation",estimates)):
        p.export(p.OUT/f"rule_{tag}_{name}.csv",p.csv_bytes(data),write)
    print(tag,"oriented changes verified",len(counts),len(estimates))


def self_test():
    # Identity, reversal, a constant third color, and one irrelevant-bit shortcut.
    for q in range(4):
        for src in range(4):
            for direction in (0,1):
                outcomes=[]
                for v in range(16):
                    bit=int(format(v,"04b")[src])^direction
                    outcomes.append(((3,2)[bit],2*bit-1,(2*bit-1)*2.5))
                result=compare(outcomes,q,3,2,direction)
                for place in PLACES:
                    col=result[place]
                    n=8 if (place=="self")==bool(q==src) else 0
                    assert col["flip"]==n
                    assert col["to_original"]==n*direction
                    assert col["to_proposed"]==n*(1-direction)
                    assert col["choice"]==n*(2-4*direction)
                    assert col["margin"]==n*(5-10*direction)
                    if q==src:
                        assert col["both_ok"]==col["pairs"]
                    if q!=src:
                        assert col["both_ok"]==(0 if place=="self" else 8)
    third=compare([(1,0,-3.5)]*16,3,0,2,1)
    assert all(x["flip"]==x["choice"]==x["margin"]==x["both_ok"]==0 for x in third.values())
    row={f"x_{j}":-1 for j in range(8)}
    row["x_3"]=row["x_5"]=1
    assert response(row,"x",5,3)==(3,1,0)
    for raw,expected in (((2,2,2,2),(2,0,0)),((1,-1,1,-1),(0,1,0)),
                         ((2,2,-2,-2),(0,0,2)),((1,-1,-1,1),(1,0,0))):
        v=contrast(*raw)
        assert (v["stable"],v["query"],v["receiver"])==expected
    assert contrast(1,-1,-1,1)["interaction"]==1
    assert r.SEED==162187 and r.ITER==20000
    print("Rule edge choices, ties, sign and source directions checked")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    opts=cli.add_mutually_exclusive_group(required=True)
    opts.add_argument("--tag",choices=d.TAGS)
    opts.add_argument("--self-test",action="store_true")
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    if args.self_test:
        self_test()
    else:
        report(args.tag,args.write)
