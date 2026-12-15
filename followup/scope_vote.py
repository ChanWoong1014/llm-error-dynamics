"""Exploratory disagreement analysis. See scope_vote.md, D546 scores only."""
import argparse
from collections import Counter
from itertools import product

import panel as p
import scope_metrics as sm
import scope_select as sc

METHODS=("C","V","B","M","J","A","H")
NAMES=("all","zero","one","partial2","both2")


def vote(matrix):
    # This function never sees service names, pair IDs, neighboring dialogues or labels.
    past=sm.choose(matrix)
    masks={m:past[m] for m in METHODS[:4]}
    masks["J"]="".join("1" if c+v>0 else "0" for c,k,v,_ in matrix)
    for new,judge in (("A","B"),("H","M")):
        masks[new]="".join(x if x==y else z for x,y,z in
                           zip(masks["C"],masks["V"],masks[judge],strict=True))
    for c,v,b,m,j,a,h in zip(*[masks[name] for name in METHODS],strict=True):
        assert h<=a and m<=b
        assert (a!=h)==(c!=v and b!=m)
        assert a==str(int((c,v,b).count("1")>=2))
        assert h==str(int((c,v,m).count("1")>=2))
        if c==v:
            assert c==j==a==h
    return masks


def difference(masks,truth):
    out=Counter()
    for c,v,a,h,t in zip(*(masks[k] for k in ("C","V","A","H")),truth,strict=True):
        out["fields"]+=1
        out["disagree"]+=c!=v
        out["removed"]+=a!=h
        out["saved"]+=a!=h and h==t
        out["missed"]+=a!=h and a==t
    out["dialogs"]=1
    out["different"]=int(masks["H"]!=masks["A"])
    out["h_only"]=int(out["different"] and truth==masks["H"])
    out["a_only"]=int(out["different"] and truth==masks["A"])
    out["neither"]=out["different"]-out["h_only"]-out["a_only"]
    assert out["neither"]>=0 and out["removed"]==out["saved"]+out["missed"]
    assert out["different"]<=out["removed"]<=out["disagree"]
    return out


def selftest():
    cases=list(product((-1,0,1),repeat=3))
    n=0
    for one,two in product(cases,repeat=2):
        data=[(*one,0),(*two,0)]
        pred=vote(data)
        rev=vote(data[::-1])
        assert all(pred[m]==rev[m][::-1] for m in METHODS)
        assert pred==vote([(*one,1e3),(*two,-1e3)])
        n+=1
    # Equal positive b, disagreement on the first field. A changes both,
    # H does not change the first. The very same decisions can help or hurt.
    a=vote([(1,-1,-1,0),(1,-1,1,0)])
    assert (a["A"],a["H"],a["M"],a["J"])==("11","01","00","01")
    assert difference(a,"01")["saved"]==difference(a,"01")["h_only"]==1
    assert difference(a,"11")["missed"]==difference(a,"11")["a_only"]==1
    assert difference(a,"00")["neither"]==1
    assert vote([(1,1,1,0)]*2)["H"]=="11"
    assert not any("1" in r for r in vote([(0,0,0,0)]*2).values())
    assert n==729


def run(tag,write):
    sample=sm.validate()
    values,_=sm.load(tag,sample)
    stem="scope_"+tag+"_"
    earlier=list(p.read_csv(p.OUT/(stem+"cases.csv")))
    masks=[]
    strata={k:[] for k in NAMES}
    counts={k:Counter() for k in NAMES}
    for i,(item,ref) in enumerate(zip(sample,earlier,strict=True)):
        width=int(item["size"])
        points=[[values[i,j,q] for q in sc.QUESTIONS] for j in range(width)]
        pred=vote(points)
        assert all(pred[m]==ref[m] for m in METHODS[:4])
        assert str(i)==ref["index"] and item["truth"]==ref["truth"]
        assert all(t[::-1]==pred[m] for m,t in vote(points[::-1]).items())
        group={"0":"zero","1":"one","2":"both2" if width==2 else "partial2"}[item["edits"]]
        diff=difference(pred,item["truth"])
        for k in (group,"all"):
            strata[k].append(i)
            counts[k].update(diff)
        masks.append(dict(tag=tag,index=i,pair=i//2,group=group,truth=item["truth"],**pred))
    assert [len(v) for v in strata.values()]==[546,273,179,66,28]
    assert counts["all"]==sum((counts[k] for k in NAMES[1:]),Counter())
    fields=[dict(tag=tag,group=k,**dict(counts[k])) for k in NAMES]
    assert fields[0]["fields"]==2408 and fields[0]["dialogs"]==546
    summary=[]
    success={}
    pairs={}
    refs={r["method"]:r for r in p.read_csv(p.OUT/(stem+"overview.csv"))}
    for m in METHODS:
        d=[sm.detail(r["truth"],r[m]) for r in masks]
        success[m]=[r["exact"] for r in d]
        pairs[m]=[x*y for x,y in zip(success[m][::2],success[m][1::2],strict=True)]
        data=dict(tag=tag,method=m,dialogs=len(d),pairs=len(pairs[m]),both=sum(pairs[m]),
                  **{k:sum(success[m][i] for i in ids) for k,ids in strata.items()},
                  **{k:sum(v[k] for v in d) for k in ("false_change","missed","selected")})
        if m in refs:
            assert int(refs[m]["exact"])==data["all"] and int(refs[m]["pair_success"])==data["both"]
        assert data["all"]==sum(data[k] for k in NAMES[1:])
        summary.append(data)
    by={r["method"]:r for r in summary}
    assert by["H"]["all"]-by["A"]["all"]==fields[0]["h_only"]-fields[0]["a_only"]
    assert by["A"]["false_change"]-by["H"]["false_change"]==fields[0]["saved"]
    assert by["H"]["missed"]-by["A"]["missed"]==fields[0]["missed"]
    contrasts=[]
    for m in ("A","C","V","J","M","B"):
        a,b=success["H"],success[m]
        win=sum(x>y for x,y in zip(a,b,strict=True))
        loss=sum(x<y for x,y in zip(a,b,strict=True))
        diff=[a[i]+a[i+1]-b[i]-b[i+1] for i in range(0,546,2)]
        row=dict(tag=tag,contrast="H-"+m,**sm.interval(diff,2),win=win,loss=loss)
        assert row["delta"]==win-loss and row["denominator"]==546 and row["pairs"]==273
        if m=="A":
            assert (win,loss)==(fields[0]["h_only"],fields[0]["a_only"])
        contrasts.append(row)
    for suffix,rows in (("votes",summary),("vote_fields",fields),
                        ("vote_pairs",contrasts),("vote_masks",masks)):
        p.export(p.OUT/(stem+suffix+".csv"),p.csv_bytes(rows),write)
    print(tag,"Exploratory, compared with A and C",
          [(r["contrast"],r["delta"],r["low"],r["high"]) for r in contrasts[:2]])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=p.HEADS)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__ or (args.write and not args.tag):
        ap.error("Enable assertions and name a model for exports")
    selftest()
    if args.tag:
        run(args.tag,args.write)
    else:
        print("729 disagreement controls and hand-calculated checks passed")
