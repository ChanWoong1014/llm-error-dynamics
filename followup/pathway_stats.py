"""P48 analyses. Deterministic Python 3.10+ standard library, no inference."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product,permutations
import json
import math
import random
from struct import pack,unpack

import panel as p
import pathway_data as pd
from records import verify_model

SEED=891113
REPS=20000
BITS={"P":1,"S":2,"A":4,"X":8}
PERMS=["".join(q) for q in permutations(BITS)]
METHODS=("B","M","MP","LP","C","F","G","GM")
COMPARE=[m+"-B" for m in METHODS[1:]]+["MP-M","MP-LP","MP-F"]
SIGNS=dict(correct=1,edits=1,first_switch=-1,switch=-1,self_pair=1)
DENOM=dict(correct="questions",edits="edges",first_switch="peers",switch="unrelated",self_pair="selves")
SITES=("peer","self")
GROUPS=("both","0","1")
QUANTITIES=("margin","choice")
ARMS=pd.ARMS
EDGES=[(v,v|(8>>q),q) for v,q in product(range(16),range(4)) if not v&(8>>q)]
assert len(EDGES)==32
EPS=1.e-8


def verify():
    info=json.loads((p.OUT/"pathway_g2.json").read_bytes())
    cfg=info["config"]
    assert info["sha"]==p.filehash(p.OUT/"pathway_g2.csv") and info["stamp"]==p.fingerprint(cfg)
    verify_model("g2",cfg)
    assert cfg["prior"]==p.filehash(p.OUT/"carrier_g2.json")
    prior=json.loads((p.OUT/"carrier_g2.json").read_bytes())["config"]
    for k in ("tag","revision","model","sites","dtype","torch","transformers","chat_date"):
        assert cfg[k]==prior[k]
    assert cfg["sites"]==p.sites("g2") and cfg["batch"]==16
    assert cfg["bank"]==pd.bank() and cfg["codes"]==list(pd.CODES)
    assert cfg["reverse"] is True and cfg["arms"]==list(ARMS)
    assert set(pd.SOURCES).issubset(cfg["sources"])
    for rel,sha in cfg["sources"].items():
        safe=(p.ROOT/rel).resolve()
        assert safe.is_relative_to(p.ROOT) and p.filehash(safe)==sha,rel
    for c,job in zip(info["checks"],pd.JOBS,strict=True):
        assert tuple(c[k] for k in pd.TAGS)==job
        i,code,order,q=job
        assert c["identity"]==(int(cfg["bank"][i]["order"][0])==q)
        assert c["first_token_only"] and c["unchanged_prefix"] and c["exact_endpoints"]
        assert 0<=c["source_check"]<.0015 and 0<=c["relative"]<=.012 and 0<=c["residual"]<2e-6
        assert c["positions"]==sorted(set(c["positions"])) and len(c["positions"])==4
        assert 0<c["positions"][0]<c["positions"][-1]<c["length"]-1 and c["length"]==227
    return info


def f32(s):
    # Round-trip the nine significant digits emitted by the GPU runner.
    v,=unpack("<f",pack("<f",float(s)))
    assert math.isfinite(v) and format(v,".9g")==s
    return v


def read():
    info=verify()
    rows=iter(p.read_csv(p.OUT/"pathway_g2.csv"))
    data={}
    hashes=[]
    ties=Counter()
    for job,control in zip(pd.JOBS,info["checks"],strict=True):
        idx,code,order,q=job
        h=info["config"]["bank"][idx]
        same=0
        for v in range(16):
            r=next(rows)
            assert [int(r["index"]),r["code"],int(r["order"]),int(r["q"]),int(r["state"])]==[*job,v]
            assert r["bits"]==pd.flags(h,v)
            hashes.append(r["sha"])
            arms={name:tuple(f32(r[name+str(j)]) for j in range(8)) for name in ARMS}
            e=[f32(r["early_"+str(j)]) for j in range(4)]
            mass=[f32(r["mass_"+str(j)]) for j in range(4)]
            assert min(mass)>=0 and 0<sum(mass)<1.00001
            peak=e.index(max(e))
            if peak==r["bits"].index(r["bits"][peak]):
                assert arms["c_"]==arms["f_"]
                same+=1
            for arm,logits in arms.items():
                ties[arm]+=int(logits.count(max(logits))>1)
            ties["early"]+=int(e.count(e[peak])>1)
            data[(*job,v)]=(arms,e)
        assert same==control["same"]
    assert next(rows,None) is None and len(data)==len(set(hashes))==12288
    assert info["input_hash"]==p.fingerprint(hashes)=="3140fdf1b5120acc777c4e1c648715904db8b10a5d795392c6f4b9dc30e7f302"
    c=info["checks"]
    return data,dict(questions=len(data),ties=dict(ties),identities=sum(x["identity"] for x in c),
              max_head_relative=max(x["relative"] for x in c),
              max_assembly_error=max(x["source_check"] for x in c),
              max_mass_error=max(x["residual"] for x in c),digest=info["input_hash"])


def top(z):
    assert len(z)==8
    return z.index(max(z))


def outcomes(z,old,new):
    pred=top(z)
    return (z[new]-z[old],int(pred==new)-int(pred==old))


def effects(z):
    """z[u] with source bits 1,2,4,8 for P,S,A,X, not swap bits."""
    assert len(z)==16 and all(map(math.isfinite,z))
    Y=z[15]-z[0]
    V=((z[1]-z[0])+(z[15]-z[14]))/2
    Z=((z[7]-z[0])+(z[15]-z[8]))/2
    local,outside=Z-V,Y-Z
    assert abs(Y-V-local-outside)<EPS
    vals=dict(Y=Y,V=V,Z=Z,local=local,outside=outside,excess=outside-local)
    sequence={}
    total=Counter()
    for perm in PERMS:
        k=0
        delta={}
        for name in perm:
            next_k=k|BITS[name]
            delta[name]=z[next_k]-z[k]
            k=next_k
        assert k==15 and abs(sum(delta.values())-Y)<EPS
        sequence[perm]=delta
        total.update(delta)
    phi={name:total[name]/24 for name in BITS}
    assert abs(sum(phi.values())-Y)<EPS
    vals.update(phi)
    vals.update(SA=phi["S"]+phi["A"],X_SA=phi["X"]-phi["S"]-phi["A"])
    return vals,sequence


def choices(h,q,v,score,sibling):
    logits,early=score
    first=int(h["order"][0])
    labels=pd.flags(h,v)
    at=early.index(max(early))
    high=1/math.fsum(math.exp(x-early[at]) for x in early)>.95
    # Mean of the two stored logit vectors in float64, before argmax.
    pooled=tuple((x+y)/2 for x,y in zip(logits["h0_"],sibling[0]["h0_"],strict=True))
    enabled=dict(B=False,M=True,MP=q!=first,LP=q!=first,C=True,F=True,
                 G=high and labels[at]=="1",GM=high and labels[at]=="0")
    scores=dict(B=logits["h0_"],M=logits["mid_"],MP=logits["mid_"],LP=pooled,
                C=logits["c_"],F=logits["f_"],G=logits["c_"],GM=logits["c_"])
    chosen={k:scores[k] if enabled[k] else scores["B"] for k in METHODS}
    answer={k:top(z) for k,z in chosen.items()}
    ties={k:int(z.count(max(z))>1) for k,z in chosen.items()}
    assert not(enabled["G"] and enabled["GM"])
    return pd.gold(h,q,v),answer,enabled,ties


def policies(h,rows):
    first=int(h["order"][0])
    original={(q,v):gold==pred["B"] for (q,v),(gold,pred,_,_) in rows.items()}
    results={}
    for method in METHODS:
        z=Counter(questions=64,edges=32,unrelated=96,selves=8,peers=24,
                  first_switch=0,self_pair=0,switch=0)
        valid={}
        for key,(gold,pred,on,ties) in rows.items():
            valid[key]=int(gold==pred[method])
            z.update(dict(applied=int(on[method]),correct=valid[key],
                     fixed=int(not original[key] and valid[key]),lost=int(original[key] and not valid[key]),
                     ties=ties[method]))
        for left,right,j in EDGES:
            z["edits"]+=int(all(valid[q,v] for q in range(4) for v in (left,right)))
            for q in range(4):
                assert (rows[q,left][0]!=rows[q,right][0])==(q==j)
                flip=int(rows[q,left][1][method]!=rows[q,right][1][method])
                if q!=j:
                    z["switch"]+=flip
                    if j==first:
                        z["first_switch"]+=flip
                elif first==j:
                    z["self_pair"]+=valid[q,left]*valid[q,right]
        assert z["fixed"]+z["lost"]<=z["applied"]
        assert z["correct"]==sum(original.values())+z["fixed"]-z["lost"]
        assert 0<=z["first_switch"]<=z["switch"]<=96
        results[method]=z
    assert results["LP"]["first_switch"]==0
    for method in ("MP","LP"):
        assert results[method]["applied"]==48
        assert results[method]["self_pair"]==results["B"]["self_pair"]
    assert results["MP"]["first_switch"]==results["M"]["first_switch"]
    return results


def collect(data):
    info=defaultdict(Counter)
    flows=defaultdict(Counter)
    actions=defaultdict(Counter)
    bank=pd.bank()
    for i,code,order in product(range(48),pd.CODES,(0,1)):
        h=bank[i]
        rows={}
        for q,v in product(range(4),range(16)):
            alt=pd.paired(h,v)
            x=data[i,code,order,q,v]
            y=data[i,code,order,q,alt]
            rows[q,v]=choices(h,q,v,x,y)
            if v>alt:
                continue
            assert pd.flags(h,v)[0]=="0" and pd.flags(h,alt)[0]=="1"
            old,new=map(int,h["colors"][2*q:2*q+2])
            site="self" if q==int(h["order"][0]) else "peer"
            vectors=[[outcomes(r[0][f"h{k}_"],old,new) for k in range(8)] for r in (x,y)]
            cube=[vectors[b][k] for b,k in map(pd.source,range(16))]
            for metric,column in zip(QUANTITIES,zip(*cube,strict=True),strict=True):
                vals,trajectory=effects(column)
                for group in ("both",str(order)):
                    key=(code,site,group,metric)
                    info[key+(i,)].update(dict(pairs=1,**vals))
                    for path,delta in trajectory.items():
                        flows[key+(path,)].update(delta)
        for method,z in policies(h,rows).items():
            for group in ("both",str(order)):
                actions[code,group,method,i].update(z)
    assert len(info)==1152 and len(flows)==576 and len(actions)==2304
    return info,flows,actions


@lru_cache(maxsize=1)
def samples():
    from operator import itemgetter
    rng=random.Random(SEED)
    return tuple(itemgetter(*rng.choices(range(48),k=48)) for _ in range(REPS))


@lru_cache(maxsize=1000)
def interval(seq):
    assert len(seq)==48
    mid=math.fsum(seq)/48
    if min(seq)==max(seq):
        return mid,mid,mid
    totals=sorted(math.fsum(draw(seq)) for draw in samples())
    return mid,totals[500]/48,totals[19500]/48


def fmt(x):
    return round(float(x),9) or 0.


def effects_tables(info,flows):
    summary=[]
    profiles=[]
    trajectories=[]
    for key in product(pd.CODES,SITES,GROUPS,QUANTITIES):
        code,site,order,metric=key
        base=dict(code=code,site=site,order=order,metric=metric)
        size=(24 if site=="peer" else 8)*(2 if order=="both" else 1)
        entries=[info[key+(i,)] for i in range(48)]
        terms=[k for k in entries[0] if k!="pairs"]
        assert len(terms)==12 and all(v["pairs"]==size for v in entries)
        for i,t in enumerate(entries):
            profiles.append(dict(**base,index=i,pairs=size,**{k:fmt(t[k]/size) for k in terms}))
        paths={}
        for path in PERMS:
            scores=flows[key+(path,)]
            steps={k:scores[k]/(size*48) for k in BITS}
            steps.update(SA=steps["S"]+steps["A"],X_SA=steps["X"]-steps["S"]-steps["A"])
            paths[path]=steps
            trajectories.append(dict(**base,sequence=path,**{k:fmt(v) for k,v in steps.items()}))
        for name in terms:
            seq=tuple(t[name]/size for t in entries)
            mean,lo,hi=interval(seq)
            by_path=[r[name] for r in paths.values() if name in r]
            if by_path:
                assert abs(math.fsum(by_path)/24-mean)<EPS
            summary.append(dict(**base,term=name,histories=48,pairs=size*48,
                        mean=fmt(mean),low=fmt(lo),high=fmt(hi),
                        positive=sum(v>0 for v in seq),negative=sum(v<0 for v in seq),
                        order_min=fmt(min(by_path)) if by_path else "",
                        order_max=fmt(max(by_path)) if by_path else ""))
    assert len(summary)==288
    return dict(summary=summary,histories=profiles,orders=trajectories)


def action_tables(actions):
    output=[]
    profiles=[]
    paired=[]
    for code,order in product(pd.CODES,GROUPS):
        base=dict(code=code,order=order)
        n=2 if order=="both" else 1
        for method in METHODS:
            total=Counter()
            for i in range(48):
                z=actions[code,order,method,i]
                assert z["questions"]==64*n and z["edges"]==32*n
                assert 0<=z["first_switch"]<=24*n and 0<=z["self_pair"]<=8*n
                assert 0<=z["switch"]<=96*n and 0<=z["edits"]<=32*n
                profiles.append(dict(**base,method=method,index=i,**z))
                total.update(z)
            output.append(dict(**base,method=method,histories=48,**total))
        for pair in COMPARE:
            a,b=pair.split("-")
            for metric,sign in SIGNS.items():
                values=[]
                den=DENOM[metric]
                for i in range(48):
                    first,second=[actions[code,order,m,i] for m in (a,b)]
                    assert first[den]==second[den]==total[den]//48
                    values.append((first[metric]-second[metric])*sign)
                mean,lower,upper=interval(tuple(values))
                scale=4800/total[den]
                assert abs(mean*48-sum(values))<EPS
                paired.append(dict(**base,contrast=pair,metric=metric,sign=sign,
                            histories=48,denominator=total[den],delta=sum(values),
                            pp=fmt(mean*scale),low=fmt(lower*scale),high=fmt(upper*scale),
                            positive=sum(x>0 for x in values),negative=sum(x<0 for x in values)))
    assert len(paired)==300 and len(output)==48
    return dict(actions=output,action_histories=profiles,paired=paired)


def decision(tables):
    def effect(code,site="peer",metric="margin"):
        return {x["term"]:x for x in tables["summary"] if
                (x["code"],x["site"],x["metric"],x["order"])==(code,site,metric,"both")}
    def positive(z,term):
        return z[term]["low"]>0
    def negative(z,term):
        return z[term]["high"]<0
    flags={}
    for code in pd.CODES:
        z=effect(code)
        wins={(r["contrast"],r["metric"]):r["low"]>0 for r in tables["paired"]
              if r["code"]==code and r["order"]=="both"}
        locus="unresolved"
        if positive(z,"outside") and positive(z,"excess"):
            locus="outside"
        elif positive(z,"local") and negative(z,"excess"):
            locus="local"
        order_locus="unresolved"
        if positive(z,"X") and positive(z,"X_SA"):
            order_locus="outside"
        elif positive(z,"SA") and negative(z,"X_SA"):
            order_locus="local"
        gains=wins["MP-B","first_switch"] and wins["MP-B","edits"]
        flags[code]=dict(opposite=negative(z,"V") and positive(z,"Y"),residual_locus=locus,
                permutation_locus=order_locus,
                sign_varies=[k for k in (*BITS,"SA","X_SA") if z[k]["order_min"]<0<z[k]["order_max"]],
                mp_improves_both=gains,
                mp_beats_controls=gains and wins["MP-F","edits"] and wins["MP-LP","edits"])
    return dict(primary_code="ab",primary_confirmed=flags["ab"]["opposite"],
                seed=SEED,reps=REPS,results=flags)


def analyze(data):
    info,flows,actions=collect(data)
    return dict(**effects_tables(info,flows),**action_tables(actions))


def run(write):
    data,checks=read()
    tables=analyze(data)
    result=dict(**checks,**decision(tables))
    assert result["identities"]==192
    for name,values in tables.items():
        p.export(p.OUT/f"pathway_g2_{name}.csv",p.csv_bytes(values),write)
    p.export(p.OUT/"pathway_g2_check.json",p.json_bytes(result),write)
    print("P48",result)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",choices=["g2"],default="g2")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    run(args.write)
