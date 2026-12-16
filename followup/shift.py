"""Development only: separate row choice, response to a label, and score fusion in J96."""
import argparse
from collections import Counter, defaultdict
from itertools import permutations, product
from math import fsum

import blend_data as bd
import blend_read
import panel as p
from cancellation_core import top, mean

RANGE=range(4)
PERMS=tuple(permutations(RANGE))
POINTS=tuple(product(RANGE,range(16)))
EDGES=tuple((x,x^(8>>k),k) for x,k in product(range(16),RANGE) if not x&(8>>k))
OPS=("U","flip","rule","double","interaction")
SELECT=("raw","center","assign","true")
assert len(EDGES)==32


def where(matrix,order):
    """order is row order in the facts, for deterministic tie handling only."""
    assert sorted(order)==list(RANGE)
    raw=[top(r) for r in matrix]
    col=[fsum(x)/4 for x in zip(*matrix,strict=True)]
    center=[tuple(x-y for x,y in zip(r,col)) for r in matrix]
    aff=[top(r) for r in center]
    assert all(aff[i]==top([x-fsum(v)/4 for x in v]) for i,v in enumerate(center))
    ranked=[fsum(matrix[j][a] for j,a in zip(order,perm)) for perm in PERMS]
    best=PERMS[top(ranked)]
    mapping=dict(zip(order,best))
    perm=[mapping[j] for j in RANGE]
    assert sorted(perm)==list(RANGE)
    return {"raw":raw,"center":aff,"assign":perm,"true":list(RANGE)},ranked.count(max(ranked))>1


def transform(table,r,b):
    a,z,y,h=[table[t,s] for t,s in ((r,b),(r,1-b),(1-r,b),(1-r,1-b))]
    return dict(U=a,flip=tuple((x-w)/2 for x,w in zip(a,z)),
                rule=tuple((x-v)/2 for x,v in zip(a,y)),double=mean(a,h),
                interaction=tuple(((x-w)+(u-v))/4 for x,w,v,u in zip(a,z,y,h)))


def parts(values):
    """y-axis is positive when A/accepted selects the proposal (rule 0)."""
    t=[(1-2*r,2*b-1,values[r,b]) for r,b in product(range(2),repeat=2)]
    terms=[fsum(v*m for v,m in col)/4 for col in (
        [(v,1) for y,x,v in t],[(v,x) for y,x,v in t],
        [(v,y) for y,x,v in t],[(v,x*y) for y,x,v in t])]
    a,c,d,e=terms
    assert all(abs(a+c*x+d*y+e*x*y-v)<1.e-7 for y,x,v in t)
    return terms


def scan_unit(crops,h,order):
    n=Counter()
    for j in RANGE:
        i=int(h["order"][j])
        before,after=map(int,h["colors"][2*i:2*i+2])
        scores={(r,b):crops[r][order,j,j,b]["unit"] for r,b in product(range(2),repeat=2)}
        gaps={k:v[after]-v[before] for k,v in scores.items()}
        a,c,d,e=parts(gaps)
        peak=max(map(abs,(a,c,d,e)))
        chief=list(map(abs,(a,c,d,e))).index(peak)
        n.update(dict(items=1,constant_abs=abs(a),label_abs=abs(c),mapping_abs=abs(d),
                      interaction_abs=abs(e),sign_correct=int(e>0),zero=int(e==0),
                      interaction=e,both_mappings=int(all((v>0 if r^b else v<0) for (r,b),v in gaps.items())),
                      same_all=int(len(set(top(v) for v in scores.values()))==1)))
        for i,k in enumerate(("constant","label","mapping","interaction")):
            n["largest_"+k]+=int(chief==i)
        for r in (1,0):
            x,y=[top(scores[r,b]) for b in range(2)]
            n["pair_"+str(r)]+=int([x,y]==([after,before] if r else [before,after]))
            n["fixed_"+str(r)]+=int(x==y)
            n["reversed_"+str(r)]+=int([x,y]==([before,after] if r else [after,before]))
            n["other_"+str(r)]+=int(x not in (before,after) or y not in (before,after))
            n["proposed_"+str(r)]+=int(x==y==after)
            n["original_"+str(r)]+=int(x==y==before)
            z=[transform(scores,r,b)["interaction"] for b in range(2)]
            assert all(abs(u+v)<1.e-7 for u,v in zip(*z))
            n["both_four_"+str(r)]+=int([top(v) for v in z]==([after,before] if r else [before,after]))
    return n


def totals(ans,gold,base):
    right={(j,x):ans[j,x]==gold[j,x] for j,x in POINTS}
    hits=sum(right.values())
    won=sum(all(right[i,u] for i in RANGE for u in (x,y)) for x,y,k in EDGES)
    fixed=sum(right[j,x] and base[j,x]!=gold[j,x] for j,x in POINTS)
    lost=sum(not right[j,x] and base[j,x]==gold[j,x] for j,x in POINTS)
    assert hits==sum(base[k]==y for k,y in gold.items())+fixed-lost
    return Counter(questions=64,edges=32,unrelated=96,correct=hits,edits=won,lost=lost,fixed=fixed,
        own_both=sum(right[j,x] and right[j,y] for x,y,j in EDGES),
        switch=sum(ans[j,x]!=ans[j,y] for x,y,k in EDGES for j in RANGE if j!=k))


def scan(rows,crops,h,o,r):
    own={int(n):j for j,n in enumerate(h["order"])}
    inp=[own[i] for i in RANGE]
    score={k:rows[(o,*k)] for k in POINTS}
    gold={k:s[2] for k,s in score.items()}
    pred=defaultdict(dict)
    modes=defaultdict(Counter)
    detail=Counter()
    table={}
    for j,a in product(RANGE,repeat=2):
        u={(t,b):crops[t][o,j,a,b]["unit"] for t,b in product(range(2),repeat=2)}
        for bit in (0,1):
            table[j,a,bit]=transform(u,r,bit)
    for x in range(16):
        bits=f"{x:04b}"
        matrix=[score[j,x][1] for j in RANGE]
        choice,tied=where(matrix,inp)
        for method,indices in choice.items():
            v=modes[method]
            v.update(dict(questions=4,scenes=1,hits=sum(i==j for j,i in enumerate(indices)),
                        unique=len(set(indices)),all_right=int(indices==list(RANGE)),
                        all_same=int(len(set(indices))==1),assignment_ties=int(tied)))
            for j,a in enumerate(indices):
                v["actual"+str(j)]+=int(a==j)
                v["choice"+str(j)]+=indices.count(j)
                v["same_code"]+=int(bits[a]==bits[j])
                v["choose_one"]+=int(bits[a]=="1")
                raw,_,g=score[j,x]
                u=table[j,a,int(bits[a])]
                for name,z in u.items():
                    pred[method+"_"+name][j,x]=top(z)
                z=mean(raw["F"],u["U"])
                pred[method+"_J"][j,x]=top(z)
                if method!="raw":
                    continue
                assert u["U"]==raw["Unit"]
                for key in ("B","C","F"):
                    pred[key][j,x]=top(raw[key])
                t=table[j,j,int(bits[j])]["U"]
                f,got,known=top(raw["F"]),top(z),top(mean(raw["F"],t))
                if a==j:
                    assert t==u["U"] and known==got
                k="hit_" if a==j else "miss_"
                values={int(n) for n in h["colors"][2*int(h["order"][a]):2*int(h["order"][a])+2]}
                captured=got in values
                f_lost=f==g!=got
                detail.update({k+key:int(v0) for key,v0 in dict(
                    n=1,F=f==g,U=top(u["U"])==g,J=got==g,JK=known==g,
                    F_lost=f_lost,F_fixed=f!=g==got,
                    F_lost_to_selected=f_lost and captured,F_lost_recovered=f_lost and known==g,
                    J_fixed=got!=g==known,J_lost=got==g!=known,
                    selected_wrong=got!=g and captured).items()})
                if f_lost:
                    # An incorrect rival overcomes F's nonnegative margin in the mean.
                    margin=raw["F"][g]-raw["F"][got]
                    deficit=u["U"][got]-u["U"][g]
                    assert deficit>=margin>=0
                    detail[k+"F_margin"]+=margin
                    detail[k+"U_deficit"]+=deficit
    return {n:totals(v,gold,pred["B"]) for n,v in pred.items()},modes,detail


def emit(counter,keys):
    cols=list(dict.fromkeys(k for v in counter.values() for k in v))
    rows=[]
    for label,c in counter.items():
        row=dict(zip(keys,label,strict=True))
        for k in cols:
            val=c[k]
            row[k]=round(val,8) if isinstance(val,float) else val
        rows.append(row)
    return rows


def build(tag):
    raw=defaultdict(Counter)
    groups=defaultdict(Counter)
    decomposition=defaultdict(Counter)
    loss=defaultdict(Counter)
    per=defaultdict(Counter)
    info={}
    it=iter(blend_read.unpack(tag,info))
    bank=bd.bank()
    for i,h in enumerate(bank):
        for dom,code in product(bd.DOMAINS,("ab","ar")):
            entries=[next(it),next(it)]
            assert [x[0] for x in entries]==[(i,dom,code,r) for r in (1,0)]
            halves={k[-1]:v for k,_,v in entries}
            for o in range(2):
                decomposition[dom,code].update(scan_unit(halves,h,o))
                for key,rows,_ in entries:
                    r=key[-1]
                    ref=(dom,code,r)
                    scores,modes,detail=scan(rows,halves,h,o,r)
                    for n,v in scores.items():
                        groups[(*ref,n)].update(v)
                        per[(i,*ref,n)].update(v)
                    for n,v in modes.items():
                        raw[(*ref,n)].update(v)
                    loss[ref].update(detail)
        if (i+1)%32==0:
            print(tag,i+1,"J96 histories rescored",flush=True)
    assert next(it,None) is None and info["verified"]==98304
    originals={"F":"F","B":"B","C":"C","Unit":"raw_U","UnitKnown":"true_U","J":"raw_J","JKnown":"true_J"}
    checks=0
    for rec in p.read_csv(p.OUT/("blend_"+tag+"_summary.csv")):
        if rec["group"]=="all" and rec["method"] in originals:
            vals=groups[(rec["domain"],rec["code"],int(rec["rule"]),originals[rec["method"]])]
            assert len(vals)==9 and all(x==int(rec[k]) for k,x in vals.items())
            checks+=1
    assert checks==56
    for v in loss.values():
        assert v["hit_n"]+v["miss_n"]==12288
        for k in ("hit_","miss_"):
            assert v[k+"J"]-v[k+"F"]==v[k+"F_fixed"]-v[k+"F_lost"]
            assert v[k+"JK"]-v[k+"J"]==v[k+"J_fixed"]-v[k+"J_lost"]
    keys=("domain","code","rule")
    return dict(summary=emit(groups,(*keys,"method")),routing=emit(raw,(*keys,"selector")),
                unit=emit(decomposition,("domain","code")),damage=emit(loss,keys),
                histories=emit(per,("index",*keys,"method")))


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    out=build(a.tag)
    for key,rows in out.items():
        p.export(p.OUT/("shift_"+a.tag+"_"+key+".csv"),p.csv_bytes(rows),a.write)
    print(a.tag,"Shift verified", {k:len(v) for k,v in out.items()})


if __name__=="__main__":
    main()
