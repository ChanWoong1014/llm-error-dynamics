"""Direct tests of the first-value midpoint. Standard library, read-only by default."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import permutations,product
import json
import math
import random

import balance_data as bd
import cancellation as retrospective
import cancellation_core as cc
import panel as p
from pathway_stats import f32,fmt
from records import verify_model


SEED=901213
REPS=20000
DIGEST="c3898b202c251052925fe4c5188aaee528f99920d240f9d20a2d3d157bf64794"
PAN="balance_g2"
GROUPS=("both","0","1")
METHODS=["B",*["Z"+str(k) for k in range(1,16)],"K","M","L","Swap","LP","C","F"]
CONTRASTS=("M-B","Z1-B","Z1-K","K-B","M-Z1","interaction",
           "L-B","M-L","Z15-M","Z15-B","Z15-F","Z15-LP","F-B","C-B","F-C","LP-B")
DENOM=dict(first_switch="peers",correct="questions",peer_both="peers",switch="unrelated",
           edits="edges",own_both="edges",self_raw="selves")
PERMS=list(permutations(bd.BITS))
OUTPUTS=("summary","histories","paired","sources","contributions","paths","decomposition",
         "decomp_histories","signs","changes")


def verify():
    info=json.loads((p.OUT/(PAN+".json")).read_bytes())
    cfg=info["config"]
    assert info["stamp"]==p.fingerprint(cfg) and info["sha"]==p.filehash(p.OUT/(PAN+".csv"))
    assert info["input_hash"]==DIGEST
    verify_model("g2",cfg)
    assert cfg["prior"]==p.filehash(p.OUT/"pathway_g2.json")
    prior=json.loads((p.OUT/"pathway_g2.json").read_bytes())["config"]
    for k in ("tag","revision","model","sites","dtype","torch","transformers","chat_date"):
        assert cfg[k]==prior[k]
    assert cfg["sites"]==p.sites("g2") and cfg["batch"]==16
    assert cfg["bank"]==bd.bank() and cfg["codes"]==list(bd.CODES)
    assert cfg["reverse"] is True and cfg["arms"]==list(bd.ARMS)
    assert set(bd.SOURCES).issubset(cfg["sources"])
    for rel,sha in cfg["sources"].items():
        name=(p.ROOT/rel).resolve()
        assert name.is_relative_to(p.ROOT) and p.filehash(name)==sha,rel
    for r,key in zip(info["checks"],bd.JOBS,strict=True):
        i,c,o,q=key
        assert (r["index"],r["code"],r["order"],r["q"])==key
        assert r["identity"]==(q==int(cfg["bank"][i]["order"][0]))
        assert r["first_token_only"] and r["unchanged_prefix"] and r["common_center"]
        assert 0<=r["algebra"]<.0001 and 0<=r["precision"]<.0015
        assert 0<=r["relative"]<=.012 and 0<=r["residual"]<2.e-6
        assert sorted(set(r["positions"]))==r["positions"] and len(r["positions"])==4
        assert 0<r["positions"][0]<r["positions"][-1]<r["length"]-1 and r["length"]==227
    return info


def check_grams(g,h,dz):
    # V,W,D,T change sign with the endpoint. K is a shared displacement.
    keys=bd.PRODUCTS
    for k in keys:
        assert g[k]==(-h[k] if k.count("K")==1 else h[k])
        if k[0]==k[1]:
            assert g[k]>=0
        else:
            ref=g[k[0]*2]*g[k[1]*2]
            assert g[k]**2<=ref+1.e-5*(1+ref)
    d2=math.fsum(g[k]*(1 if k[0]==k[1] else 2) for k in keys if "K" not in k)
    assert dz>=0
    err=abs(d2-dz)/(1+dz)
    assert err<.0001,err
    return err


def read():
    meta=verify()
    rows=iter(p.read_csv(p.OUT/(PAN+".csv")))
    hashes=[]
    data={}
    ties=Counter()
    vecs=defaultdict(Counter)
    max_gram=0.
    for job,check in zip(bd.JOBS,meta["checks"],strict=True):
        i,c,o,q=job
        h=meta["config"]["bank"][i]
        grams=[]
        lengths=[]
        joint=0
        for v in range(16):
            row=next(rows)
            assert (int(row["index"]),row["code"],int(row["order"]),int(row["q"]),int(row["state"]))==(*job,v)
            assert row["bits"]==bd.flags(h,v)
            hashes.append(row["sha"])
            scores={a:tuple(f32(row[a+str(j)]) for j in range(8)) for a in bd.ARMS}
            e=tuple(f32(row["early_"+str(j)]) for j in range(4))
            w=tuple(f32(row["mass_"+str(j)]) for j in range(4))
            assert min(w)>=0 and sum(w)<=1.00001
            early=cc.top(e)
            if row["bits"].index(row["bits"][early])==early:
                joint+=1
                assert scores["c_"]==scores["f_"]
            for name,z in scores.items():
                ties[name]+=int(z.count(max(z))>1)
            ties["early"]+=int(e.count(max(e))>1)
            scores.update(h0_=scores["z0_"],h1_=scores["swap_"])
            data[(*job,v)]=(scores,e)
            grams.append({k:f32(row["gram_"+str(j)]) for j,k in enumerate(bd.PRODUCTS)})
            lengths.append(f32(row["dz_0"]))
        assert joint==check["same"]
        for v in range(16):
            u=bd.paired(h,v)
            if v>u:
                continue
            assert lengths[v]==lengths[u]
            max_gram=max(max_gram,check_grams(grams[v],grams[u],lengths[v]))
            site="self" if check["identity"] else "peer"
            for group in ("both",str(o)):
                vecs[c,site,group,i].update(dict(pairs=1,dz=lengths[v],**grams[v]))
    assert next(rows,None) is None and len(set(hashes))==len(data)==12288 and p.fingerprint(hashes)==DIGEST
    checks=meta["checks"]
    audit=dict(inputs=len(data),identities=sum(z["identity"] for z in checks),digest=DIGEST,
               ties=dict(ties),max_gram=max_gram,
               **{"max_"+k:max(z[k] for z in checks) for k in ("relative","residual","algebra","precision")})
    assert audit["identities"]==192
    sources=[]
    for (c,site,o,i),z in sorted(vecs.items()):
        n=z.pop("pairs")
        assert n==(24 if site=="peer" else 8)*(2 if o=="both" else 1)
        sources.append(dict(code=c,site=site,order=o,index=i,pairs=n,**{k:fmt(v/n) for k,v in z.items()}))
    return data,sources,audit


def raw_scores(a,b):
    return dict(B=a["z0_"],**{"Z"+str(k):a[f"z{k}_"] for k in range(1,16)},
                K=a["k_"],M=a["mid_"],L=cc.mean(a["z0_"],a["swap_"]),Swap=a["swap_"],
                LP=cc.mean(a["z0_"],b["z0_"]),C=a["c_"],F=a["f_"])


def assess(raw,pred,gold,base):
    answer={k:cc.top(z) for k,z in pred.items()}
    z=cc.measure(answer,gold,base)
    z.update(dict(peer_both=0,self_raw=0,min_first=0,max_first=0,peer_right=0,
                  born=0,removed=0,born_clean=0,removed_clean=0,ties=0))
    z["ties"]=sum(x.count(max(x))>1 for x in pred.values())
    for q,u in product(range(4),range(8)):
        left,right=(q,u),(q,u|8)
        if q==0:
            z["self_raw"]+=int(cc.top(raw[left])==gold[left] and cc.top(raw[right])==gold[right])
            continue
        was=base[left]!=base[right]
        after=answer[left]!=answer[right]
        before_both=base[left]==base[right]==gold[left]
        wins=answer[left]==answer[right]==gold[left]
        z["born"]+=int(after and not was)
        z["removed"]+=int(was and not after)
        z["born_clean"]+=int(after and before_both)
        z["removed_clean"]+=int(was and wins)
        z["peer_both"]+=int(wins)
        z["peer_right"]+=int(answer[left]==gold[left])+int(answer[right]==gold[right])
        lo,hi=cc.bounds(pred[left],pred[right])
        z["min_first"]+=lo
        z["max_first"]+=hi
    assert z["min_first"]<=z["first_switch"]<=z["max_first"]
    return z


def actions(data,bank):
    history=defaultdict(Counter)
    for i,c,o in product(range(48),bd.CODES,(0,1)):
        h=bank[i]
        values=defaultdict(dict)
        gold={}
        for q,v in product(range(4),range(16)):
            site=h["order"].index(str(q))
            pos=cc.physical(h,v)
            seq=raw_scores(data[i,c,o,q,v][0],data[i,c,o,q,bd.paired(h,v)][0])
            assert tuple(seq)==tuple(METHODS)
            for name,z in seq.items():
                values[name][site,pos]=z
            gold[site,pos]=bd.gold(h,q,v)
        base={k:cc.top(z) for k,z in values["B"].items()}
        for method,raw in values.items():
            # Only C and F edit the queried first item. For self_raw we
            # separately report what an unconditional intervention would do.
            pred={k:z if k[0]!=0 or method in ("C","F") else values["B"][k] for k,z in raw.items()}
            z=assess(raw,pred,gold,base)
            if method=="LP":
                assert z["first_switch"]==0
            if method not in ("C","F","B"):
                assert z["self_pair"]==history[c,str(o),"B",i]["self_pair"]
            for group in ("both",str(o)):
                history[c,group,method,i].update(z)
    return history


@lru_cache(maxsize=1)
def draws():
    from operator import itemgetter
    gen=random.Random(SEED)
    return [itemgetter(*gen.choices(range(48),k=48)) for _ in range(REPS)]


@lru_cache(maxsize=1024)
def interval(seq):
    assert len(seq)==48
    average=math.fsum(seq)/48
    if min(seq)==max(seq):
        return average,average,average
    scores=sorted(math.fsum(draw(seq)) for draw in draws())
    return average,scores[500]/48,scores[19500]/48


def mask_name(k):
    return "Z"+str(k) if k else "B"


def attribution(arm_values):
    paths={}
    for seq in PERMS:
        mask=0
        terms={}
        for name in seq:
            dest=mask|(1<<bd.BITS.index(name))
            terms[name]=arm_values[dest]-arm_values[mask]
            mask=dest
        assert mask==15 and abs(sum(terms.values())-(arm_values[15]-arm_values[0]))<1.e-8
        paths["".join(seq)]=terms
    phi={}
    for j,key in enumerate(bd.BITS):
        bit=1<<j
        values=[(arm_values[u+bit]-arm_values[u])/(4*math.comb(3,u.bit_count()))
                for u in range(16) if not u&bit]
        phi[key]=math.fsum(values)
        assert abs(math.fsum(d[key] for d in paths.values())/24-phi[key])<1.e-8
    return phi,paths


def tables(history):
    summary=[]
    profiles=[]
    paired=[]
    allocation=[]
    steps=[]
    for c,o in product(bd.CODES,GROUPS):
        base=dict(code=c,order=o)
        counts={}
        for m in METHODS:
            group=[history[c,o,m,i] for i in range(48)]
            total=Counter()
            for i,z in enumerate(group):
                assert z["questions"]==(128 if o=="both" else 64)
                assert z["first_switch"]-history[c,o,"B",i]["first_switch"]==z["born"]-z["removed"]
                profiles.append(dict(**base,method=m,index=i,**z))
                total.update(z)
            summary.append(dict(**base,method=m,histories=48,**total))
            counts[m]=group
        for metric,den in DENOM.items():
            factor=counts["B"][0][den]
            for contrast in CONTRASTS:
                a,b,extra=("M","Z1",True) if contrast=="interaction" else (*contrast.split("-"),False)
                vals=tuple(counts[a][i][metric]-counts[b][i][metric]-(counts["K"][i][metric]-counts["B"][i][metric] if extra else 0) for i in range(48))
                mid,lo,hi=[100*z/factor for z in interval(vals)]
                assert abs(mid-100*sum(vals)/(48*factor))<1.e-8
                paired.append(dict(**base,contrast=contrast,metric=metric,denominator=48*factor,delta=sum(vals),
                          pp=fmt(mid),low=fmt(lo),high=fmt(hi),positive=sum(u>0 for u in vals),negative=sum(u<0 for u in vals)))
            if metric not in ("first_switch","correct","edits","peer_both"):
                continue
            phi=[]
            order_counts=defaultdict(Counter)
            for i in range(48):
                z=[counts[mask_name(k)][i][metric] for k in range(16)]
                part,paths=attribution(z)
                phi.append(part)
                for seq,terms in paths.items():
                    order_counts[seq].update(terms)
            for seq,z in sorted(order_counts.items()):
                steps.append(dict(**base,metric=metric,sequence=seq,**{k:fmt(100*z[k]/(48*factor)) for k in bd.BITS}))
            for k in bd.BITS:
                seqs=[100*z[k]/(48*factor) for z in order_counts.values()]
                avg,lo,hi=[100*x/factor for x in interval(tuple(z[k] for z in phi))]
                assert abs(math.fsum(seqs)/24-avg)<1.e-8
                allocation.append(dict(**base,metric=metric,term=k,pp=fmt(avg),low=fmt(lo),high=fmt(hi),
                         order_min=fmt(min(seqs)),order_max=fmt(max(seqs))))
    return dict(summary=summary,histories=profiles,paired=paired,contributions=allocation,paths=steps)


def diagnose(data,bank,summary):
    raw,examples=retrospective.diagnostics(data,bank)
    for r in raw["terms"]:
        for m,key in (("B","b"),("L","l"),("M","m")):
            row,=[a for a in summary if a["code"]==r["code"] and a["order"]==r["order"] and a["method"]==m]
            assert (row["first_switch"],row["peer_both"],row["peer_right"])==tuple(r[key+"_"+v] for v in ("switch","both","right"))
            if m=="M":
                assert all(row[k]==r[k] for k in ("born","removed","born_clean","removed_clean"))
                assert (row["fixed"],row["lost"])==(r["fix_n"],r["lose_n"])
    return dict(decomposition=raw["terms"],decomp_histories=raw["terms_histories"],signs=raw["by_sign"],
                changes=raw["changes"]),examples


def verdict(outputs):
    result={}
    for c in bd.CODES:
        selected=[x for x in outputs["paired"] if x["code"]==c and x["order"]=="both" and x["metric"]=="first_switch"]
        ok={x["contrast"]:x["low"]>0 for x in selected}
        item,=[r for r in outputs["decomposition"] if r["code"]==c and r["order"]=="both"]
        result[c]=dict(midpoint_worse=ok["M-B"],difference_worse=ok["Z1-B"],
                       difference_over_shift=ok["Z1-K"],all_three=all(ok[t] for t in ("M-B","Z1-B","Z1-K")),
                       linear_among_born=fmt(item["path011"]/item["born"]) if item["born"] else None)
    return result


def run(write):
    raw,sources,checks=read()
    bank=bd.bank()
    outputs=tables(actions(raw,bank))
    aux,examples=diagnose(raw,bank,outputs["summary"])
    outputs.update(aux)
    outputs["sources"]=sources
    return_checks=dict(**checks,seed=SEED,reps=REPS,primary="ab",results=verdict(outputs),examples=examples)
    assert set(outputs)==set(OUTPUTS)
    for name,values in outputs.items():
        p.export(p.OUT/f"{PAN}_{name}.csv",p.csv_bytes(values),write)
    p.export(p.OUT/f"{PAN}_check.json",p.json_bytes(return_checks),write)
    print("N48",len(raw),"cases",len(outputs["paired"]),"paired comparisons",
           return_checks["results"],"max gram error",checks["max_gram"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=["g2"],default="g2")
    ap.add_argument("--write",action="store_true")
    run(ap.parse_args().write)
