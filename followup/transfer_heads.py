"""Post hoc contrasts within the existing V96 row readers. CPU and saved scores only."""
from collections import Counter
from itertools import product
from math import fsum,isclose
import argparse
import json

import cross_data as c
import cross_read as cr
import cross_stats
import orbit_ci
import panel as p
import transfer_order
import transfer_rows


IDS=range(4)
POINTS=tuple(product(IDS,range(16)))
ROUTES=dict(R="R_last_label",L="L_last_label",N="N_noun_colon")
BASE={v:k for k,v in ROUTES.items()}
WHICH=tuple(cr.READERS)
EXTRA=("R_center","N_center")
SIZES=dict(hits=12288,mix_correct=12288,x_edits=6144)
assert len(WHICH)==12 and cr.ROUTES==ROUTES and len(POINTS)==64


def best(seq):
    return max(range(len(seq)),key=seq.__getitem__)


def geometry(matrix):
    """Each question is a row. Four column offsets leave zero row mean."""
    assert len(matrix)==4 and all(len(v)==4 for v in matrix)
    pat=[[x-fsum(row)/4 for x in row] for row in matrix]
    vec=[fsum(col)/4 for col in zip(*pat,strict=True)]
    energy=fsum(v*v for row in pat for v in row)
    shared=4*fsum(x*x for x in vec)
    centered=[[x-b for x,b in zip(row,vec,strict=True)] for row in pat]
    residual=fsum(x*x for row in centered for x in row)
    assert isclose(energy,shared+residual,abs_tol=1e-8,rel_tol=1.e-12)
    assert all(abs(fsum(col))<1e-10 for col in zip(*centered,strict=True))
    return pat,vec,energy,shared


def inspect(matrix,correct):
    pat,b,total,common=geometry(matrix)
    picks=[best(a) for a in matrix]
    assert picks==[best(a) for a in pat]
    z=Counter(n=4,groups=1,hits=0,same=int(len(set(picks))==1),complete=int(picks==correct),
              first=picks.count(0),ties=sum(a.count(max(a))>1 for a in matrix),
              total=total,common=common)
    for q,a in enumerate(picks):
        z["hits"]+=a==correct[q]
        z["first_wrong"]+=a==0 and correct[q]!=0
    for shift in IDS:
        use=[b[(j-shift)%4] for j in IDS]
        diff=[[u-v for u,v in zip(a,use,strict=True)] for a in pat]
        corrected=[best(a) for a in diff]
        if shift:
            z[f"rot{shift}"]=sum(a==t for a,t in zip(corrected,correct,strict=True))
            continue
        center=corrected
        z["center_ties"]=sum(a.count(max(a))>1 for a in diff)
        for t,a,corr in zip(correct,picks,center,strict=True):
            z["center_hits"]+=corr==t
            z["fixed"]+=a!=t and corr==t
            z["lost"]+=a==t and corr!=t
            z["center_first_wrong"]+=corr==0 and corr!=t
            z["first_fixed"]+=a==0 and corr==t and t!=0
        assert z["center_hits"]==z["hits"]+z["fixed"]-z["lost"]
    return z,picks,center


def replay(h,tables,o,ref):
    """Retrieve each chosen object's actual saved quartet without rerunning a model."""
    tab=tables[1,o]
    plan=list(map(int,h["order"]))
    truth=[plan.index(q) for q in IDS]
    status=lambda q,x:(x>>(3-q))&1
    gold="".join(str(h["colors"][2*q+1-status(q,x)]) for q,x in POINTS)
    assert gold==ref["gold"]
    # The row readout, prediction rule and test labels are kept separate.
    routes={}
    stats={name:Counter() for name in WHICH+EXTRA}
    for name in WHICH:
        idx=BASE.get(name)
        locations=[]
        aligned=[]
        for x in range(16):
            grp,raw,center=inspect([tab[name][16*q+x] for q in IDS],truth)
            stats[name].update(grp)
            if idx=="N":
                for q,j in enumerate(raw):
                    if j!=truth[q]:
                        stats[name][f"miss_q{q}_row{j}"]+=1
            locations.append(raw)
            aligned.append(center)
        routes[name]=locations
        if idx in ("R","N"):
            routes[idx+"_center"]=aligned
            stats[idx+"_center"]["hits"]=stats[name]["center_hits"]
    for name,selection in routes.items():
        raw=[]
        cross=[]
        fusion=[]
        for q,x in POINTS:
            slot=selection[x][q]
            b=status(plan[slot],x)
            j=2*(4*q+slot)
            v,w,y,z=[tables[r,o]["U"][j+k] for r,k in ((1,b),(1,1-b),(0,b),(0,1-b))]
            raw.append(str(best(v)))
            fusion.append(str(best([a+t for a,t in zip(v,tab["F"][16*q+x],strict=True)])))
            cross.append(str(best([(a-b)+(d-c) for a,b,c,d in zip(v,w,y,z,strict=True)])))
        for key,answers in (("u",raw),("mix",fusion),("x",cross)):
            s="".join(answers)
            if name in BASE:
                prefix=BASE[name]
                actual=dict(u=prefix+"_U",mix="J" if prefix=="R" else prefix+"_J",x=prefix+"_X")[key]
                assert s==ref[actual],(name,key)
            measure=transfer_order.measure(s,gold)
            stats[name].update({key+"_"+k:v for k,v in measure.items()})
    return stats


def contrasts():
    for h in "RLN":
        last=h+"_last_label"
        noun=h+"_noun_label"
        colon=h+"_last_colon"
        both=h+"_noun_colon"
        yield h+"_query",[(1,noun),(-1,last)]
        yield h+"_key",[(1,both),(-1,noun)]
        yield h+"_interaction",[(1,both),(-1,noun),(-1,colon),(1,last)]
    for slot in ("last_label","last_colon","noun_label","noun_colon"):
        yield "N-R_"+slot,[(1,"N_"+slot),(-1,"R_"+slot)]
    for h in "RN":
        yield h+"_remove",[(1,h+"_center"),(-1,ROUTES[h])]


def describe(orders,tag,dom):
    scope=dict(domain=dom,code="ab",rule=1)
    tables={}
    by_history={}
    bank=c.bank()
    mistakes=[]
    assert len(orders)==192
    for name in WHICH+EXTRA:
        z=Counter()
        seq=[]
        for i in range(96):
            t=Counter()
            for o in (0,1):
                t.update(orders[i,o][name])
            seq.append(t)
            z.update(t)
        by_history[name]=seq
        z["miss_histories"]=sum(t["hits"]!=128 for t in seq)
        if name==ROUTES["N"]:
            for i,h in enumerate(bank):
                names=h["names"]
                order=list(map(int,h["order"]))
                for q,j in product(IDS,repeat=2):
                    k=f"miss_q{q}_row{j}"
                    if seq[i][k]:
                        assert order[j]!=q
                        a,b=[orders[i,o][name][k] for o in (0,1)]
                        assert a+b==seq[i][k]
                        mistakes.append(dict(index=i,query=names[q],chosen=names[order[j]],
                            target=order.index(q),read=j,ab=a,ba=b))
                    z.pop(k,None)
            assert sum(err["ab"]+err["ba"] for err in mistakes)==12288-z["hits"]
            assert z["miss_histories"]==len({err["index"] for err in mistakes})
        if name in WHICH:
            official=transfer_rows.one("cross.selection",tag,reader=name,**scope)
            for k in ("n","groups","hits","same","complete","first","ties"):
                assert z[k]==int(official[k]),(name,k)
            assert z["total"]>0 and z["common"]<=z["total"]+1e-7
            z["common_pct"]=100*z["common"]/z["total"]
            assert z["center_hits"]==z["hits"]+z["fixed"]-z["lost"]
            assert z["first_fixed"]<=min(z["first_wrong"],z["fixed"])
        tables[name]=dict(z)
    effects={}
    for label,parts in contrasts():
        assert not sum(t for t,_ in parts)
        effects[label]={}
        for k,denominator in SIZES.items():
            series=tuple(sum(w*by_history[method][i][k] for w,method in parts) for i in range(96))
            assert sum(series)==sum(w*tables[m][k] for w,m in parts)
            effects[label][k]=orbit_ci.effect(series,denominator,True)
    return dict(readers=tables,effects=effects,n_errors=mistakes)


def build(tag):
    audit={}
    groups={dom:{} for dom in ("color","location")}
    ref={(x["domain"],int(x["index"]),int(x["order"])):x
         for x in transfer_rows.rows("cross.predictions",tag,code="ab",rule=1)}
    assert len(ref)==384
    bank=c.bank()
    for (i,dom,code),tables in cr.load(tag,audit):
        if code!="ab":
            continue
        for o in (0,1):
            assert (i,o) not in groups[dom]
            groups[dom][i,o]=replay(bank[i],tables,o,ref[dom,i,o])
    assert cross_stats.audit_metadata(audit)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())
    return {dom:describe(data,tag,dom) for dom,data in groups.items()}


def test():
    from itertools import permutations
    import random
    gen=random.Random(9384)
    for target in permutations(IDS):
        truth=list(target)
        for first in IDS:
            constant=[gen.randint(-8,8) for _ in IDS]
            mat=[[int(j==truth[q])+10*int(j==first)+constant[q] for j in IDS] for q in IDS]
            z,r,n=inspect(mat,truth)
            assert r==[first]*4 and n==truth and z["hits"]==1
            assert z["fixed"]==3 and z["lost"]==0 and z["same"]==1
            assert z["first_wrong"]==z["first_fixed"]==3*int(first==0)
            assert all(z[f"rot{j}"]==1 for j in (1,2,3))
            assert isclose(z["common"],300) and isclose(z["total"],303)
        mat=[[int(j==truth[q]) for j in IDS] for q in IDS]
        z,r,n=inspect(mat,truth)
        assert r==n==truth and not z["common"] and z["complete"]==1
        assert z["ties"]==z["center_ties"]==0
        # Exact ties, including the all-constant case.
        z,r,n=inspect([[2]*4]*4,truth)
        assert z["ties"]==z["center_ties"]==4 and r==n==[0]*4 and z["hits"]==1
    samples=dict(contrasts())
    assert len(samples)==15
    assert all(name in WHICH+EXTRA for v in samples.values() for w,name in v)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",nargs="?",choices=("g2","q15"))
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--json",action="store_true")
    args=parser.parse_args()
    if args.test:
        test()
        print("Verified query offsets, correct and rotated columns, tie cases and 15 paired comparisons")
    elif args.tag is None:
        parser.error("Specify the model tag or --test")
    else:
        table=build(args.tag)
        if args.json:
            print(json.dumps(table,indent=2))
        else:
            for dom,result in table.items():
                print(args.tag,dom,"reader / hits / U correct / mixed correct / X correct / X edits")
                for name,line in result["readers"].items():
                    print(name,*[line[k] for k in ("hits","u_correct","mix_correct","x_correct","x_edits")])
