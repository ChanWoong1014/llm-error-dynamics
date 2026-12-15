"""Offline H96 read and integrity audit. Does not import model or tokenizer."""
from collections import Counter,defaultdict
import json
import math
import panel as p
import orbit_data as d
import cancellation_core as cc
from pathway_stats import f32
from records import verify_model


def meta(tag):
    stem="orbit_"+tag
    info=json.loads((p.OUT/(stem+".json")).read_bytes())
    cfg=info["config"]
    assert info["stamp"]==p.fingerprint(cfg) and cfg["tag"]==tag
    assert info["tokens"]==d.token_info(tag)
    assert info["sha"]=={k:p.filehash(p.OUT/(stem+k)) for k in (".csv","_cropped.csv","_trace.csv")}
    verify_model(tag,cfg)
    assert cfg["sites"]==p.sites(tag)
    assert cfg["prior"]==p.filehash(p.OUT/("rule_"+tag+".json"))
    prior=json.loads((p.OUT/("rule_"+tag+".json")).read_bytes())["config"]
    for k in ("tag","model","revision","sites","dtype","torch","transformers","chat_date"):
        assert cfg[k]==prior[k]
    assert cfg["bank"]==d.bank() and cfg["batch"]==16 and cfg["reduced"]==8
    assert cfg["codes"]==list(d.CODES) and cfg["rules"]==list(d.RULES)
    assert cfg["branches"]==list(d.BRANCHES) and set(d.SOURCES)<=cfg["sources"].keys()
    assert cfg["layers"]>cfg["sites"][1][0]+1
    for rel,sha in cfg["sources"].items():
        src=(p.ROOT/rel).resolve()
        assert src.is_relative_to(p.ROOT) and p.filehash(src)==sha,rel
    expected={k:v["lengths"][0] for k,v in info["tokens"].items()}
    labels={}
    for r,job in zip(info["checks"],d.JOBS,strict=True):
        assert tuple(r[k] for k in d.KEYS)==job
        i,c,rule,order,q=job
        h=cfg["bank"][i]
        assert r["sizes"]==expected
        assert r["branches"]==d.branch(c,rule) and r["identity"]==d.sampled(h,q)
        count=2*(cfg["layers"]-cfg["sites"][1][0])-1 if r["branches"] or r["identity"] else 0
        assert r["parts"]==count
        assert 0<=r["relative"]<=.012 and 0<=r["residual"]<2.e-6
        assert 0<=r["pre"]<1.e-4 and 0<=r["post"]<.0015
        if not r["branches"]:
            assert r["pre"]==r["post"]==0.
        assert r["positions"]==sorted(set(r["positions"])) and len(r["positions"])==4
        assert 0<r["positions"][0]<r["positions"][-1]<expected["full"]-1
        assert r["labels"]==labels.setdefault(c,r["labels"])
    assert len({v for r in labels.values() for v in r})==4
    return info


def key(row):
    return tuple(row[k] if k=="code" else int(row[k]) for k in d.KEYS)


def vec(row,name,n=8):
    return tuple(f32(row[name+"_"+str(i)]) for i in range(n))


def read(tag):
    info=meta(tag)
    stem="orbit_"+tag
    bank=info["config"]["bank"]
    common=iter(p.read_csv(p.OUT/(stem+".csv")))
    smaller=iter(p.read_csv(p.OUT/(stem+"_cropped.csv")))
    traces=iter(p.read_csv(p.OUT/(stem+"_trace.csv")))
    hashes={k:[] for k in info["tokens"]}
    data={}
    crops={}
    unique=defaultdict(dict)
    ties=Counter()
    for job,check in zip(d.JOBS,info["checks"],strict=True):
        i,c,r,o,q=job
        h=bank[i]
        same=0
        for x in range(16):
            row=next(common)
            assert key(row)==job and int(row["state"])==x
            assert row["bits"]==d.flags(h,x)
            hashes["full"].append(row["sha"])
            s={m:vec(row,m) for m in ("B","C","F")}
            early=vec(row,"early",4)
            a=vec(row,"mass",4)
            assert min(a)>=0 and 0<sum(a)<=1.00001
            j=cc.top(early)
            ties["position"]+=int(early.count(early[j])>1)
            if row["bits"].index(row["bits"][j])==j:
                same+=1
                assert s["C"]==s["F"]
            if d.branch(c,r):
                trace=next(traces)
                assert key(trace)==job and trace["sha"]==row["sha"] and int(trace["state"])==x
                s.update({m:vec(trace,m) for m in d.BRANCHES})
            for m,z in s.items():
                ties[m]+=int(z.count(max(z))>1)
            data[(*job,x)]=(s,early)
        assert check["same"]==same
        for site,bit in d.REDUCED:
            row=next(smaller)
            assert (key(row),int(row["site"]),int(row["bit"]))==(job,site,bit)
            scores={}
            for k in d.MODES:
                sha=row[k+"_sha"]
                hashes[k].append(sha)
                scores[k]=v=vec(row,k)
                ties[k]+=int(v.count(max(v))>1)
                if int(h["order"][site])==q:
                    g=d.target(h,q,15*bit,r)
                    value=(g,v)
                    assert unique[c,r,k].setdefault(sha,value)==value
            crops[(*job,site,bit)]=scores
    assert all(next(it,None) is None for it in (common,smaller,traces))
    for k,h in hashes.items():
        v=info["tokens"][k]
        assert len(h)==v["count"] and len(set(h))==v["unique"] and p.fingerprint(h)==v["hash"]
    assert len(data)==49152 and len(crops)==24576
    short=[dict(code=c,rule=r,kind=k,raw=1536,distinct=len(v),
                correct=sum(int(cc.top(z)==g) for g,z in v.values()))
           for (c,r,k),v in sorted(unique.items())]
    assert len(short)==8 and all(0<v["distinct"]<=v["raw"] for v in short)
    checks=info["checks"]
    return data,crops,dict(stamp=info["stamp"],inputs=info["tokens"],csv=info["sha"],ties=dict(ties),
                           duplicate_free=short,identities=sum(r["identity"] for r in checks),
                           verified=len(data),**{"max_"+k:max(r[k] for r in checks)
                                    for k in ("relative","residual","pre","post")})
