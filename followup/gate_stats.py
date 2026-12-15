"""Verify signed panel rows and estimate paired history-level uncertainty.

Python 3.10+ standard library. No calls to model code. Default read-only.
"""
import argparse
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from functools import lru_cache
from operator import itemgetter

import panel as p

EDGES=[(i,i^(1<<j)) for i in range(16) for j in range(4) if not (i>>j)&1]
PERMS=list(itertools.permutations(range(4)))
NBOOT=20000
EPS=.1
SEED=735931
RULES=p.DIRECT+["G","A","H","R","GF","Top"]
FIELDS="applied correct fixed lost correct1 correct0 fix1 loss1 fix0 loss0 states edits edit_fix edit_loss near ties".split()


def read_panel(tag,style):
    key=f"gate_{tag}_{style}"
    raw=p.OUT/(key+".csv")
    info=json.loads((p.OUT/(key+".json")).read_bytes())
    conf=info["config"]
    assert p.filehash(raw)==info["rows"] and p.fingerprint(conf)==info["stamp"]
    assert conf["tag"]==tag and conf["style"]==style
    assert conf["dtype"]=="float16" and conf["batch"]==16 and conf["methods"]==p.DIRECT
    assert conf["words"]==list(p.WORDS[style]) and conf["sites"]==p.sites(tag)
    assert conf["chat_date"]==(14 if tag=="g2" else None)
    meta,stamp=p.manifest(tag)
    assert conf["manifest"]==stamp and conf["revision"]==meta["rev"]
    for source,sha in conf["sources"].items():
        assert (p.ROOT/source).resolve().is_relative_to(p.ROOT)
        assert p.filehash(p.ROOT/source)==sha, source
    bank=p.histories()
    assert conf["banks"]==bank and len(bank)==96
    expected={(i,q) for i in range(96) for q in range(4)}
    for check in info["checks"]:
        i,q=check["index"],check["q"]
        expected.remove((i,q))
        assert check["identity"]==(i%4==q)
        assert check["rel"]<=.012 and check["residual"]<2e-6
        assert len(set(check["at"]))==4 and max(check["at"])<check["length"]-1
        assert len(set(check["labels"]))==2
    assert not expected
    buckets=defaultdict(dict)
    seen=set()
    for r in p.read_csv(raw):
        i,q,b=(int(r[k]) for k in ("index","q","state"))
        assert 0<=i<96 and 0<=q<4 and 0<=b<16 and (b,q) not in buckets[i]
        assert r["input_sha"] not in seen and len(r["input_sha"])==64
        seen.add(r["input_sha"])
        bits=format(b,"04b")
        assert r["bits"]=="".join(bits[int(j)] for j in bank[i]["order"])
        assert 0<float(r["emass"])<1.000001 and 0<float(r["lmass"])<1.000001
        item=decode(r)
        own=int(bits[q])
        item.update(own=own,gold=int(bank[i]["colors"][2*q+own]),
                    owner=bank[i]["order"].index(str(q)))
        buckets[i][b,q]=item
    assert len(seen)==6144 and len(buckets)==96
    for check in info["checks"]:
        i,q=check["index"],check["q"]
        assert check["matches"]==sum(buckets[i][b,q]["first"]==buckets[i][b,q]["eidx"] for b in range(16))
    return [buckets[i] for i in range(96)]


def decode(r):
    def seq(stem,n):
        values=[float(r[f"{stem}{i}"]) for i in range(n)]
        assert all(map(math.isfinite,values))
        return values
    e,l,d=[seq(stem,4) for stem in ["e","l","d"]]
    j=e.index(max(e))
    conf=1/sum(math.exp(v-e[j]) for v in e)
    a=r["bits"][j]=="1"
    h=conf>.95
    flags=dict(G=h and a,A=a,H=h,R=h and not a,GF=h and a)
    pred={}
    gap={}
    first=r["bits"].index(r["bits"][j])
    for method in p.DIRECT:
        z=seq(method,8)
        pred[method]=z.index(max(z))
        gap[method]=max(z)-sorted(z)[-2]
        if method=="F" and first==j:
            assert z==seq("C",8)
    return dict(eidx=j,first=first,conf=conf,a=a,flags=flags,pred=pred,gap=gap,late=l,delta=d,
                labels=r["bits"],etie=e.count(e[j])>1)


def choose(row,rule):
    if rule in p.DIRECT:
        return rule
    if not row["flags"][rule]:
        return "B"
    return "F" if rule=="GF" else "C"


def edits(valid):
    return [valid[i] and valid[j] for i,j in EDGES]


def states(mask):
    return [all(mask[4*i:4*i+4]) for i in range(16)]


def score(rows,rule,base,base_edges):
    choices=[choose(r,rule) for r in rows]
    hits=[r["pred"][k]==r["gold"] for r,k in zip(rows,choices)]
    near=[r["gap"][k] for r,k in zip(rows,choices)]
    y=states(hits)
    z=edits(y)
    out=dict(applied=sum(k!="B" for k in choices),correct=sum(hits),states=sum(y),edits=sum(z),
             fixed=sum(a and not b for a,b in zip(hits,base)),lost=sum(b and not a for a,b in zip(hits,base)),
             edit_fix=sum(a and not b for a,b in zip(z,base_edges)),
             edit_loss=sum(b and not a for a,b in zip(z,base_edges)),
             near=sum(v<=EPS for v in near),ties=near.count(0.))
    for own in (0,1):
        which=[i for i,r in enumerate(rows) if r["own"]==own]
        assert len(which)==32
        out[f"correct{own}"]=sum(hits[i] for i in which)
        out[f"fix{own}"]=sum(hits[i] and not base[i] for i in which)
        out[f"loss{own}"]=sum(base[i] and not hits[i] for i in which)
    assert out["correct"]==sum(base)+out["fixed"]-out["lost"]
    assert out["edits"]==sum(base_edges)+out["edit_fix"]-out["edit_loss"]
    return {k:out[k] for k in FIELDS}


def permuted(rows):
    # Preserve each state's selection count. The same permutation is used in
    # all states and only the application flags are permuted across queries.
    by_rule={}
    base=[r["pred"]["B"]==r["gold"] for r in rows]
    carried=[r["pred"]["C"]==r["gold"] for r in rows]
    allowed=[r["flags"]["G"] for r in rows]
    for perm in PERMS:
        flags=[allowed[b*4+perm[q]] for b in range(16) for q in range(4)]
        assert sum(flags)==sum(allowed)
        hits=[a if use else b for a,b,use in zip(carried,base,flags)]
        by_rule[perm]=sum(edits(states(hits)))
    return sum(by_rule.values()),by_rule[(0,1,2,3)]


def uncertain(row,k):
    hit=row["pred"][k]==row["gold"]
    return (False,True) if row["gap"][k]<=EPS else (hit,hit)


def edge_extrema(common,unique_b,unique_c):
    # A gate-shared C result is one variable across all incident edits.
    # For fixed shared states, maximize (minimize) each nonshared side
    # independently by monotonicity, then enumerate remaining shared states.
    assert len(common)==len(unique_b)==len(unique_c)==16
    vary=[i for i,x in enumerate(common) if x[0]!=x[1]]
    mask=[bool(x[0]) for x in common]
    low,high=33,-33
    differences=[]
    for extreme in (0,1):
        differences.append([int(unique_b[i][extreme] and unique_b[j][extreme])
                            -int(unique_c[i][1-extreme] and unique_c[j][1-extreme])
                            for i,j in EDGES])
    for flags in itertools.product([False,True],repeat=len(vary)):
        for i,flag in zip(vary,flags):
            mask[i]=flag
        active=edits(mask)
        low=min(low,sum(d for d,v in zip(differences[0],active) if v))
        high=max(high,sum(d for d,v in zip(differences[1],active) if v))
    return low,high


def bounds(rows):
    harm=[0,0]
    parts=[[],[],[]]
    for state in range(16):
        allowed=[[],[],[]]
        for row in rows[state*4:state*4+4]:
            b=uncertain(row,"B")
            c=uncertain(row,"C")
            if row["flags"]["G"]:
                allowed[0].append(c)
            else:
                allowed[1].append(b)
                allowed[2].append(c)
                if not row["own"]:
                    harm[0]+=int(b[0] and not c[1])
                    harm[1]+=int(b[1] and not c[0])
        for part,vals in zip(parts,allowed):
            part.append(tuple(all(v[i] for v in vals) for i in [0,1]))
    lower,upper=edge_extrema(*parts)
    return dict(loss_low=harm[0],loss_high=harm[1],edge_low=lower,edge_high=upper)


def summarize(bucket):
    assert len(bucket)==64
    rows=[bucket[b,q] for b in range(16) for q in range(4)]
    # Tie-break by state, question. Never sort on labels or outcome scores.
    n=sum(r["flags"]["G"] for r in rows)
    ids=sorted((i for i,r in enumerate(rows) if r["flags"]["H"]),key=lambda i:-rows[i]["conf"])
    kept=set(ids[:n])
    assert len(kept)==n
    for i,r in enumerate(rows):
        r["flags"]["Top"]=i in kept
    base=[r["pred"]["B"]==r["gold"] for r in rows]
    edges=edits(states(base))
    counts={rule:score(rows,rule,base,edges) for rule in RULES}
    total,identity=permuted(rows)
    assert counts["G"]["edits"]==identity and counts["G"]["applied"]==counts["Top"]["applied"]
    limits=bounds(rows)
    dx=counts["C"]["loss0"]-counts["G"]["loss0"]
    dy=counts["G"]["edits"]-counts["C"]["edits"]
    assert limits["loss_low"]<=dx<=limits["loss_high"]
    assert limits["edge_low"]<=dy<=limits["edge_high"]
    quality=dict(early_owner=sum(r["owner"]==r["eidx"] for r in rows),
                 polarity=sum(r["own"]==r["a"] for r in rows),
                 high_wrong=sum(r["flags"]["G"] and not r["own"] for r in rows),
                 etie=sum(r["etie"] for r in rows),perm24=total,**limits)
    return counts,quality

@lru_cache(maxsize=2)
def samples(n):
    assert n in (48,96)
    rng=random.Random(SEED)
    return [bytes(i+j for j in range(0,n,48) for i in rng.choices(range(48),k=48))
            for _ in range(NBOOT)]


def bootstrap(values,denominator,unit):
    n=len(values)
    obs=sum(values)
    if min(values)==max(values):
        low=high=obs
    else:
        sims=sorted(sum(map(values.__getitem__,seq)) for seq in samples(n))
        low=sims[math.ceil(.025*NBOOT)-1]
        high=sims[math.ceil(.975*NBOOT)-1]
    def fmt(x):
        return round(100*x/(denominator*n),6)
    return dict(delta=obs,divisor=denominator*n,pp=fmt(obs),low=fmt(low),high=fmt(high),
                positive=sum(x>0 for x in values),zero=values.count(0),negative=sum(x<0 for x in values),
                unit=unit)


def aggregate(tag,style,summaries):
    models=[]
    pairs=[]
    hist=[]
    flags=[]
    for i,(out,extra) in enumerate(summaries):
        info=dict(tag=tag,style=style,index=i)
        flags.append(dict(**info,**extra))
        for method,r in out.items():
            hist.append(dict(**info,method=method,**r))
    for group,inds in [("all",range(96)),("bank0",range(48)),("bank1",range(48,96))]:
        n=len(inds)
        meta=dict(tag=tag,style=style,group=group,histories=n)
        for method in RULES:
            metrics={k:sum(summaries[i][0][method][k] for i in inds) for k in FIELDS}
            models.append(dict(**meta,method=method,questions=n*64,edges=n*32,**metrics))
        def add(name,seq,den=32,unit="edges"):
            vals=list(seq)
            row=bootstrap(vals,den,unit)
            pairs.append(dict(**meta,comparison=name,**row))
            return row
        def diff(k,a,b):
            return [summaries[i][0][a][k]-summaries[i][0][b][k] for i in inds]
        add("C-G_loss0",diff("loss0","C","G"),32,"rejected")
        add("G-C_edits",diff("edits","G","C"))
        add("G-C_fix1",diff("fix1","G","C"),32,"accepted")
        add("G-C_correct",diff("correct","G","C"),64,"questions")
        add("C-G_lost",diff("lost","C","G"),64,"questions")
        for m in ("B","U","A","H","F","R","Top","GF"):
            add("G-"+m+"_edits",diff("edits","G",m))
        add("G-perm_edits",(24*summaries[i][0]["G"]["edits"]-summaries[i][1]["perm24"]
                            for i in inds),32*24,"edge_permutations")
        add("H-G_loss0",diff("loss0","H","G"),32,"rejected")
        add("Top-G_loss0",diff("loss0","Top","G"),32,"rejected")
        for m in ("B","P","X"):
            add("D-"+m+"_edits",diff("edits","D",m))
        for col in ("loss_low","loss_high","edge_low","edge_high"):
            add("bound_"+col,(summaries[i][1][col] for i in inds),32,
                "edges" if col.startswith("edge") else "rejected")
    return dict(summary=models,paired=pairs,histories=hist,diagnostics=flags)


def report(tag,style,write):
    rows=read_panel(tag,style)
    summaries=[summarize(bucket) for bucket in rows]
    tables=aggregate(tag,style,summaries)
    counts={r["method"]:r for r in tables["summary"] if r["group"]=="all"}
    terms={r["comparison"]:r for r in tables["paired"] if r["group"]=="all"}
    g=counts["G"]
    half=g["applied"]*2<=g["questions"]
    lost=terms["C-G_loss0"]
    success=terms["G-C_edits"]
    passes=[m for m in (0,1,2,3) if success["low"] > -m]
    verdict=dict(tag=tag,style=style,primary=tag=="g2" and style=="ar",
                 within_half=half,loss_reduced=lost["low"]>0,
                 margins_passed=passes,meets_joint=half and lost["low"]>0 and 3 in passes,
                 seed=SEED,replicates=NBOOT,near_gap=EPS)
    for key,table in tables.items():
        p.export(p.OUT/f"gate_{tag}_{style}_{key}.csv",p.csv_bytes(table),write)
    p.export(p.OUT/f"gate_{tag}_{style}_decision.json",p.json_bytes(verdict),write)
    print(tag,style,"G applications",g["applied"],"out of",g["questions"],
          "| C-G loss0 count and interval pp",lost["delta"],lost["low"],lost["high"],
          "| G-C edits count and interval pp",success["delta"],success["low"],success["high"],
          "| joint",verdict["meets_joint"],flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true",help="Write derived tables only")
    ap.add_argument("--panel",nargs=2,metavar=("TAG","STYLE"))
    args=ap.parse_args()
    panels=p.PANELS if not args.panel else [tuple(args.panel)]
    for tag,style in panels:
        if (tag,style) not in p.PANELS:
            raise ValueError("Unknown panel")
        report(tag,style,args.write)


if __name__=="__main__":
    main()
