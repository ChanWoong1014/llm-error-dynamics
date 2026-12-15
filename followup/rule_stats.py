"""Offline reanalysis of the rule direction and query exchange study."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
import random

import panel as p
import rule_data as d

SEED=162187
ITER=20000


def verify(tag):
    contents=json.loads((p.OUT/f"rule_{tag}.json").read_bytes())
    cfg=contents["config"]
    meta,stamp=p.manifest(tag)
    assert p.fingerprint(cfg)==contents["stamp"] and cfg["tag"]==tag
    assert cfg["sites"]==p.sites(tag) and cfg["manifest"]==stamp and cfg["revision"]==meta["rev"]
    assert cfg["bank"]==d.bank() and cfg["grid"]==d.index_grid() and cfg["batch"]==16
    assert cfg["words"]=={k:list(v) for k,v in d.WORDS.items()}
    for rel,sha in cfg["sources"].items():
        assert (p.ROOT/rel).resolve().is_relative_to(p.ROOT)
        assert p.filehash(p.ROOT/rel)==sha,rel
    missing={(i,c,q,l) for i in range(48) for c in range(8) for q in range(4) for l in (0,8)}
    for check in contents["checks"]:
        i,c,q,l=[check[key] for key in ("index","condition","q","start")]
        missing.remove((i,c,q,l))
        assert check["identity"]==(q==i%4 and not l)
        assert check["relative"]<=.012 and check["base_share"]<2e-6
        assert len(set(check["slots"]))==4 and max(check["slots"])<check["length"]-1
        if d.GRID[c][1]=="after":
            assert check["key"]==check["value"]==0
    assert not missing and set(contents["rows"])=={"multi","single"}
    for variant,sha in contents["rows"].items():
        assert p.filehash(p.OUT/f"rule_{tag}_{variant}.csv")==sha
    return contents


def terms(dots):
    a,b,c,dot=dots
    l=(a+dot)/2
    m=(a-dot)/2
    q=(a+b-c-dot)/4
    k=(a+c-b-dot)/4
    assert math.isclose(m,q+k,abs_tol=1.e-10)
    return dict(d00=a,d01=b,d10=c,d11=dot,lex=l,rule=m,query=q,key=k)


def predicted(row,stem):
    x=[float(row[stem+"_"+str(i)]) for i in range(8)]
    assert all(map(math.isfinite,x))
    return x.index(max(x)),max(x)-sorted(x)[-2]


def decisions(row,h,q,bit,multi):
    expected=[d.truth(h,q,bit,r) for r in range(2)]
    assert len(set(expected))==2
    b0,g0=predicted(row,"b0")
    b1,g1=predicted(row,"b1")
    out=dict(normal=int(b0==expected[0]),reverse=int(b1==expected[1]),switch=int(b0!=b1),
             both=int([b0,b1]==expected),wrong_both=int([b1,b0]==expected),tie=int(g0==0 or g1==0),
             both_safe=int([b0,b1]==expected and min(g0,g1)>.1))
    if multi:
        for r,b in enumerate((b0,b1)):
            z,g=predicted(row,f"z{r}")
            out[f"changed{r}"]=int(z!=b)
            out[f"fixed{r}"]=int(b!=expected[r] and z==expected[r])
            out[f"lost{r}"]=int(b==expected[r] and z!=b)
            out[f"reversed{r}"]=int(b==expected[r] and z==expected[1-r])
            out[f"patch{r}"]=int(z==expected[r])
            out[f"ztie{r}"]=int(g==0)
            assert out[f"patch{r}"]==int(b==expected[r])+out[f"fixed{r}"]-out[f"lost{r}"]
    return out


def weight_change(row):
    changes=[]
    for a in ("0","1"):
        w,t=[[float(row[stem+a+"_"+str(j)]) for j in range(4)] for stem in ("w","t")]
        assert all(v>=0 for v in w+t) and 0<sum(w)<1.000001
        assert abs(sum(w)-sum(t))<2.1e-6
        changes.append(sum(abs(x-y) for x,y in zip(w,t))/sum(w)/2)
    return sum(changes)/2


def groups(tag,kind):
    which=kind=="multi"
    seen=set()
    bank=d.bank()
    agg=defaultdict(lambda: defaultdict(float))
    marks=set()
    for row in p.read_csv(p.OUT/f"rule_{tag}_{kind}.csv"):
        i,c,q,v=[int(row[k]) for k in ("index","condition","q","state" if which else "bit")]
        assert 0<=i<48 and 0<=c<8 and 0<=q<4 and 0<=v<(16 if which else 2)
        assert (i,c,q,v) not in seen
        seen.add((i,c,q,v))
        for key in ("sha0","sha1"):
            assert len(row[key])==64 and (not which or row[key] not in marks)
            marks.add(row[key])
        code,timing,rev=d.GRID[c]
        h=bank[i]
        t=int(format(v,"04b")[q]) if which else v
        vals=decisions(row,h,q,t,which)
        if which:
            vals["attention_tv"]=weight_change(row)
            order=h["order"]
            for place in ("peer","self"):
                slots=[k for k in range(4) if (int(order[k])==q)==(place=="self")]
                cross=[sum(float(row[f"d{4*u+j}"]) for j in slots)/len(slots) for u in range(4)]
                assert all(map(math.isfinite,cross))
                if timing=="after":
                    assert cross[0]==cross[1] and cross[2]==cross[3]
                for term,x in terms(cross).items():
                    vals[place+"_"+term]=x
        a=agg[code,timing,i]
        a["n"]+=1
        for k,x in vals.items():
            a[k]+=x
    assert len(agg)==192 and len(seen)==(24576 if which else 3072)
    assert len(marks)==(49152 if which else 5600)
    out=[]
    for (code,timing,i),row in sorted(agg.items()):
        n=int(row.pop("n"))
        assert n==(128 if which else 16)
        out.append(dict(tag=tag,task=kind,code=code,timing=timing,index=i,n=n,
                        **{k:row[k]/n for k in row}))
    return out


@lru_cache(maxsize=1)
def samples():
    rng=random.Random(SEED)
    return [bytes(rng.choices(range(48),k=48)) for _ in range(ITER)]


def interval(vals):
    assert len(vals)==48 and all(map(math.isfinite,vals))
    mean=sum(vals)/48
    if min(vals)==max(vals):
        return mean,mean,mean
    dist=sorted(sum(map(vals.__getitem__,ids)) for ids in samples())
    return mean,dist[math.ceil(.025*ITER)-1]/48,dist[math.ceil(.975*ITER)-1]/48


def lines(rows):
    for code in d.WORDS:
        for timing in ("before","after"):
            section=[x for x in rows if x["code"]==code and x["timing"]==timing]
            assert len(section)==48
            first=section[0]
            info={k:first[k] for k in ["tag","task","code","timing"]}
            size=sum(r["n"] for r in section)
            for term in list(first)[6:]:
                vals=[x[term] for x in section]
                discrete=not term.startswith(("self_","peer_","attention_"))
                keep=(term in ("both","reverse","normal","both_safe","changed0","changed1","lost0","lost1")
                      or term.startswith("peer_") or term in ("self_d00","self_d11","attention_tv"))
                mean,low,high=interval(vals) if keep else (sum(vals)/48,None,None)
                def show(x):
                    return round(x,9) if x is not None else ""
                yield dict(**info,term=term,n_pairs=size,count=int(round(mean*size)) if discrete else "",
                           mean=show(mean),lo=show(low),hi=show(high),positive=sum(v>1.e-10 for v in vals),
                           negative=sum(v< -1.e-10 for v in vals))


def unique_single(tag):
    bank=d.bank()
    per_input=defaultdict(lambda:defaultdict(list))
    for row in p.read_csv(p.OUT/f"rule_{tag}_single.csv"):
        i,c,q,v=[int(row[k]) for k in ("index","condition","q","bit")]
        code,timing,_=d.GRID[c]
        per_input[code,timing][row["sha0"],row["sha1"]].append(decisions(row,bank[i],q,v,False)["both"])
    for (code,timing),groups in sorted(per_input.items()):
        assert len(groups)==700 and sum(map(len,groups.values()))==768
        yield dict(tag=tag,code=code,timing=timing,unique=len(groups),
                   first=sum(x[0] for x in groups.values()),all_hits=sum(all(x) for x in groups.values()),
                   any_hit=sum(any(x) for x in groups.values()),repeated=sum(len(x)>1 for x in groups.values()))


def report(tag,write):
    info=verify(tag)
    table=[]
    for name in ("single","multi"):
        rows=groups(tag,name)
        table.extend(lines(rows))
        p.export(p.OUT/f"rule_{tag}_{name}_histories.csv",p.csv_bytes(rows),write)
    p.export(p.OUT/f"rule_{tag}_summary.csv",p.csv_bytes(table),write)
    p.export(p.OUT/f"rule_{tag}_unique.csv",p.csv_bytes(list(unique_single(tag))),write)
    primary={(r["task"],r["term"]):r for r in table if r["code"]=="ar" and r["timing"]=="after"}
    first=primary["multi","peer_d00"]
    second=primary["multi","peer_d11"]
    single=primary["single","both"]
    multi=primary["multi","both"]
    direction="uncertain"
    if first["lo"]>0 and second["lo"]>0:
        direction="same_positive"
    elif first["lo"]>0 and second["hi"]<0:
        direction="reversed"
    desc=dict(tag=tag,primary=tag=="g2",direction=direction,single_clear=single["lo"]>.5,
              seed=SEED,resamples=ITER,post_verified_batches=sum(
                 d.GRID[r["condition"]][1]=="after" for r in info["checks"]))
    p.export(p.OUT/f"rule_{tag}_decision.json",p.json_bytes(desc),write)
    print(tag,direction,"D00",first["mean"],"D11",second["mean"],
          "both directions single",single["mean"],"multi",multi["mean"],flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=d.TAGS)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    for tag in ([a.tag] if a.tag else d.TAGS):
        report(tag,a.write)
