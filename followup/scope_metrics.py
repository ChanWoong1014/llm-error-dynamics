"""No-weight audit and pre-specified matched comparisons. See scope_plan.md."""
import argparse
from array import array
from collections import Counter
from functools import lru_cache
import json
import math
import random
import re

import dialogue_data as d
import panel as p
from records import verify_model, verify_record
import scope_select as sc

SEED=941351
REPS=20000
METHODS="B C K V F M T VM FM".split()
CONTRASTS=("M-B","M-C","M-V","M-T","V-C","V-B","F-B","VM-V","FM-F")


def validate():
    rows=list(p.read_csv(sc.SAMPLE))
    stats=json.loads(sc.POOL.read_bytes())
    verify_record(d.SOURCE.relative_to(p.ROOT).as_posix(),stats["source"])
    assert stats["prior"]==[p.filehash(f) for f in (d.PREVIOUS,d.SAMPLE)]
    assert (stats["test"],stats["excluded"],stats["pairs"],stats["questions"])==(4201,333,273,9632)
    assert stats["eligible"]=={"0":1694,"1":179,"2":94}
    assert stats["selected"]==dict(Counter(r["edits"] for r in rows))=={"0":273,"1":179,"2":94}
    assert len({r["service"] for r in rows})==stats["services"]==16
    ids={r["uid"] for r in rows}
    assert len(ids)==len(rows)==len({r["source_sha"] for r in rows})==546
    assert not ids.intersection(sc.excluded())
    assert sum(int(r["size"]) for r in rows)==2408
    assert sum(r["spoken"]=="1" for r in rows)==310
    assert sum(r["size"]==r["edits"]=="2" for r in rows)==28
    for i,r in enumerate(rows):
        k=int(r["size"])
        names=r["fields"].split("|")
        assert names==sorted(set(names)) and len(names)==len(r["truth"])==k and 2<=k<=7
        assert set(r["truth"])<={"0","1"} and r["truth"].count("1")==int(r["edits"])
        assert re.fullmatch(r"[0-9a-f]{64}",r["source_sha"])
        assert int(r["pair"])==i//2 and (r["edits"]=="0")== (i%2==0)
        if i%2:
            assert all(rows[i-1][f]==r[f] for f in ("service","fields","size","pair"))
    return rows


def load(tag,sample):
    info=json.loads((p.OUT/f"scope_{tag}.json").read_bytes())
    path=p.OUT/f"scope_{tag}.csv"
    cfg=info["config"]
    assert info["stamp"]==p.fingerprint(cfg) and info["rows"]==p.filehash(path)
    assert cfg["pool"]==p.filehash(sc.POOL) and cfg["sample"]==p.filehash(sc.SAMPLE)
    assert cfg["mode"]=="candidate_only" and cfg["batch"]==16 and len(set(cfg["answer_tokens"]))==2
    assert cfg["prefix"]=="The answer is" and cfg["dtype"]=="float16"
    verify_model(tag,cfg)
    for name,digest in cfg["sources"].items():
        f=(p.ROOT/name).resolve()
        assert f.is_relative_to(p.ROOT) and p.filehash(f)==digest,name
    assert {"followup/scope_infer.py","followup/scope_select.py","followup/scope_plan.md"}<=set(cfg["sources"])
    raw=list(p.read_csv(path))
    keys=[(i,j,q) for i,r in enumerate(sample) for j in range(int(r["size"])) for q in sc.QUESTIONS]
    assert len(raw)==len(keys)==9632
    values={}
    for k,r in zip(keys,raw,strict=True):
        assert k==(int(r["index"]),int(r["slot"]),r["query"])
        assert re.fullmatch(r"[0-9a-f]{64}",r["sha"]) and int(r["length"])>0
        assert r["top"] in ("0","1","2") and k not in values
        values[k]=float(r["yes"])-float(r["no"])
        assert math.isfinite(values[k])
    return values,raw


def choose(matrix):
    # The entire inference rule takes a matrix of scores. No IDs or labels.
    c,k,v,r=zip(*matrix,strict=True)
    b=[(x-y)/2 for x,y in zip(c,k)]
    f=[(x-y)/2 for x,y in zip(v,r)]
    def mask(vec,level=0.):
        return "".join("1" if x>level else "0" for x in vec)
    def center(vec):
        return mask(vec,max(0.,math.fsum(vec)/len(vec)))
    top=max(b)
    out=dict(B=mask(b),C=mask(c),K=mask([-x for x in k]),V=mask(v),F=mask(f),M=center(b),
             T="".join("1" if top>0 and x==top and b.count(top)==1 else "0" for x in b),
             VM=center(v),FM=center(f))
    for method,base in (("M","B"),("VM","V"),("FM","F"),("T","B")):
        assert all(x<=y for x,y in zip(out[method],out[base]))
        assert "0" in out[method]
    assert out["T"].count("1")<=1
    return out


def detail(truth,pred):
    n=len(truth)
    yes=truth.count("1")
    tp=sum(a==b=="1" for a,b in zip(truth,pred,strict=True))
    got=pred.count("1")
    return dict(exact=int(truth==pred),fields=n,changed=yes,stable=n-yes,found=tp,
                missed=yes-tp,false_change=got-tp,selected=got,
                pick0=int(not got),pick1=int(got==1),pick2=int(got==2),pick_more=int(got>2))


@lru_cache(maxsize=4)
def draws(n):
    rng=random.Random(SEED)
    return [array("H",rng.choices(range(n),k=n)) for _ in range(REPS)]


def interval(seq,scale):
    n=len(seq)
    def rate(v):
        return round(100*v/(scale*n),6)
    total=sum(seq)
    if len(set(seq))==1:
        lo=hi=total
    else:
        dist=sorted(sum(map(seq.__getitem__,idx)) for idx in draws(n))
        lo=dist[math.ceil(.025*REPS)-1]
        hi=dist[math.ceil(.975*REPS)-1]
    return dict(pairs=n,denominator=scale*n,delta=total,pp=rate(total),low=rate(lo),high=rate(hi),
                pos=sum(v>0 for v in seq),neg=sum(v<0 for v in seq),tied=seq.count(0))


def differences(seq,ids,metric):
    if metric=="exact":
        return [seq[2*i]+seq[2*i+1] for i in ids],2
    if metric=="both":
        return [seq[2*i]*seq[2*i+1] for i in ids],1
    return [seq[2*i+int(metric!="zero")] for i in ids],1


def paired(tag,correct,one,two):
    rows=[]
    allidx=sorted(one+two)
    for contrast in CONTRASTS:
        first,last=contrast.split("-")
        for metric,ids in [("exact",allidx),("both",allidx),("zero",allidx),("one",one),("two",two)]:
            a,scale=differences(correct[first],ids,metric)
            b,_=differences(correct[last],ids,metric)
            rows.append(dict(tag=tag,contrast=contrast,metric=metric,
                             **interval([x-y for x,y in zip(a,b)],scale)))
    return rows


def run(tag,write):
    sample=validate()
    values,raw=load(tag,sample)
    cases=[]
    counts={k:[] for k in METHODS}
    allidx=list(range(len(sample)))
    groups=dict(all=allidx,zero=allidx[::2],positive=allidx[1::2])
    for scope in ("one","two","partial2","both2","spoken",*[f"width{x}" for x in range(2,8)]):
        groups[scope]=[]
    for i,r in enumerate(sample):
        width=int(r["size"])
        matrix=[[values[i,j,q] for q in sc.QUESTIONS] for j in range(width)]
        masks=choose(matrix)
        cases.append(dict(tag=tag,index=i,pair=r["pair"],truth=r["truth"],**masks))
        for method,pred in masks.items():
            counts[method].append(detail(r["truth"],pred))
        groups[f"width{width}"].append(i)
        if r["edits"]=="1":
            groups["one"].append(i)
        if r["edits"]=="2":
            groups["two"].append(i)
            groups["partial2" if width>2 else "both2"].append(i)
        if r["spoken"]=="1":
            groups["spoken"].append(i)
    summary=[]
    overview=[]
    exact={m:[r["exact"] for r in counts[m]] for m in METHODS}
    contrasts=paired(tag,exact,*[[i//2 for i in groups[group]] for group in ("one","two")])
    for m in METHODS:
        rates={}
        for group,ids in groups.items():
            sums={key:sum(counts[m][i][key] for i in ids) for key in counts[m][0]}
            n=len(ids)
            rates[group]=sums["exact"]/n
            summary.append(dict(tag=tag,method=m,group=group,n=n,**sums,rate=round(100*rates[group],6)))
            assert sums["fields"]==sums["changed"]+sums["stable"]
            assert sums["selected"]==sums["found"]+sums["false_change"]
            assert sum(sums[x] for x in ("pick0","pick1","pick2","pick_more"))==n
        if m in ("M","T","VM","FM"):
            assert not rates["both2"]
        if m=="T":
            assert not rates["two"]
        both,_=differences(exact[m],range(273),"both")
        overview.append(dict(tag=tag,method=m,pair_success=sum(both),
                             exact=sum(exact[m]),macro=round(100*sum(rates[g] for g in ("zero","one","two"))/3,6)))
    coverage=[]
    for q in sc.QUESTIONS:
        hits=[r for r in raw if r["query"]==q]
        truth=[int(sample[int(r["index"])]["truth"][int(r["slot"])]) for r in hits]
        outside=sum(r["top"]=="2" for r in hits)
        target=[1-v if q in ("keep","retain") else v for v in truth]
        coverage.append(dict(tag=tag,query=q,n=len(hits),other=outside,
            top_correct=sum(int(r["top"])==v for r,v in zip(hits,target)),
            ties=sum(float(r["yes"])==float(r["no"]) for r in hits)))
    for key,data in [("cases",cases),("summary",summary),("paired",contrasts),("overview",overview),
                     ("coverage",coverage)]:
        p.export(p.OUT/f"scope_{tag}_{key}.csv",p.csv_bytes(data),write)
    primary=[r for r in contrasts if r["contrast"] in ("M-B","M-C") and r["metric"]=="exact"]
    assert len(primary)==2
    decision=dict(tag=tag,primary=tag=="g2",both_lower_positive=all(r["low"]>0 for r in primary),
                  unit="matched dialogue pair",results=primary)
    p.export(p.OUT/f"scope_{tag}_decision.json",p.json_bytes(decision),write)
    print(tag,"matched pairs",273,"M-B and M-C pp with paired limits",
          [(r["pp"],r["low"],r["high"]) for r in primary],decision["both_lower_positive"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=p.HEADS)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__ or (args.write and not args.tag):
        ap.error("Allow assertions and name a model when generating results")
    if args.tag:
        run(args.tag,args.write)
    else:
        print("Checked",len(validate()),"distinct IDs, matched service and schema, 9632 questions per model")
