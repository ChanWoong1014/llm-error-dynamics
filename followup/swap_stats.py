"""Verify matched attention transfers and the signed, symmetric endpoint effects."""
import argparse
from collections import Counter,defaultdict
import json
from math import fsum,isfinite

import panel as p
import swap_data as d
import cue_stats as cue
from records import verify_model
from signal_stats import inspect
from shift import emit
from paired48 import effect

SEED=991337
OUTCOMES=dict(a=1,d=1,raw=4,raw_pair=1,cross=4)
CHECKS=("reconstruction","product","mass_error")
CHANGES=("mass","moved","displacement","gap_change")
SIDES=("T","S")


def best(z):
    return max(range(len(z)),key=z.__getitem__)


def validate(tag,report):
    raw=json.loads((p.OUT/f"swap_{tag}.json").read_bytes())
    cfg=raw["config"]
    bank=d.u.c.bank()
    assert cfg["tag"]==tag and raw["stamp"]==p.fingerprint(cfg)
    verify_model(tag,cfg)
    assert cfg["jobs"]==p.fingerprint(d.JOBS) and cfg["histories"]==p.fingerprint(bank)
    assert cfg["batch"]==16 and cfg["control"]==list(d.SELF_CHECK)
    assert cfg["heads"]==d.freeze(d.sites(tag))
    assert cfg["arms"]==list(map(list,d.ARMS)) and cfg["pairs"]==d.design()
    assert set(d.sources(tag))<=cfg["sources"].keys()
    for name,digest in cfg["sources"].items():
        path=(p.ROOT/name).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==digest,name
    # Validate cue provenance, vocabulary order and raw, independently re-read g values.
    prior=json.loads((p.OUT/f"cue_{tag}.json").read_bytes())
    assert all(cfg[k]==prior["config"][k] for k in
               ("model","revision","manifest","torch","dtype","chat_date","transformers"))
    source={tuple(r["job"]):r["result"] for r in prior["entries"]}
    cue_audit={}
    for _ in cue.read(tag,cue_audit):
        pass
    assert cue_audit==json.loads((p.OUT/f"cue_{tag}_audit.json").read_bytes())
    spec=d.u.spec(tag)
    sites=sorted(q for group in d.sites(tag).values() for q in group)
    assert len(sites)==len(set(sites))==20
    entries=[]
    report.update(stamp=raw["stamp"],companion=prior["stamp"],jobs=len(d.JOBS),
                  shared_heads=0,verified_base=0,identity_answers=0,identity_changed=0,
                  identity_peak=0.,identity_max_move=0.,identity_max_gap=0.,peak={k:0. for k in CHECKS})
    for (i,o),entry in zip(d.JOBS,raw["entries"],strict=True):
        assert [i,o]==entry["job"] and entry["stamp"]==raw["stamp"]
        packet=entry["result"]
        assert p.fingerprint(packet)==entry["sha"]
        entries.append(entry["sha"])
        assert set(packet)=={"pairs","identity","basic"} and set(packet["pairs"])==set(d.PAIRS)
        base=[]
        for (dom,form),here in zip(d.ARMS,packet["basic"],strict=True):
            earlier=source[i,dom,o][form]
            assert here["sha"]==earlier["sha"] and here["meta"]==earlier["meta"]
            q=[tuple(z) for z in prior["config"]["heads"][dom]]
            common=[(8+3*j,8+3*sites.index(h)) for j,h in enumerate(q) if h in sites]
            assert set(map(tuple,spec[dom]["sites"]["H"]))<=set(q)&set(sites)
            before=d.u.c.unpack(earlier["log"],8+3*len(q),16)
            now=d.u.c.unpack(here["log"],8+3*len(sites),16)
            for a,b in zip(before,now,strict=True):
                assert a[:8]==b[:8]
                for m,n in common:
                    assert max(abs(a[m+j]-b[n+j]) for j in range(3))<1.e-5
                for g,weight,mass in (b[j:j+3] for j in range(8,len(b),3)):
                    assert weight*g>=-1.e-6 and abs(weight)<=mass+1.e-6 and 0<=mass<=1.00001
                report["verified_base"]+=1
                report["shared_heads"]+=len(common)
            base.append([row[:8] for row in now])

        def parse(packet):
            assert set(packet)=={"check","change","log"}
            for k,x,limit in zip(CHECKS,packet["check"],(.012,2.e-5,2.e-6),strict=True):
                assert 0<=x<limit
                report["peak"][k]=max(report["peak"][k],x)
            meta=dict(zip(CHANGES,packet["change"],strict=True))
            assert all(isfinite(x) and x>=0 for x in meta.values())
            assert meta["moved"]<=meta["mass"]+1.e-6 and meta["mass"]<=1.00001
            return d.u.c.unpack(packet["log"],8,16),meta

        self_test=packet["identity"]
        assert set(self_test)==(set(d.GROUPS) if i in d.SELF_CHECK else set())
        for g,group in self_test.items():
            for left,control in zip(base,group,strict=True):
                right,meta=parse(control)
                report["identity_max_move"]=max(report["identity_max_move"],meta["moved"])
                report["identity_max_gap"]=max(report["identity_max_gap"],meta["gap_change"])
                for a,b in zip(left,right,strict=True):
                    report["identity_answers"]+=1
                    report["identity_peak"]=max(report["identity_peak"],max(abs(u-v) for u,v in zip(a,b)))
                    report["identity_changed"]+=int(best(a)!=best(b))
        for name,idx in d.design().items():
            arm=packet["pairs"][name]
            assert set(arm)==set(d.GROUPS) and all(len(x)==2 for x in arm.values())
            for side,j in enumerate(idx):
                views={k:parse(arm[k][side]) for k in d.GROUPS}
                yield i,o,bank[i],name,SIDES[side],base[j],views
    assert report["identity_answers"]==len(d.SELF_CHECK)*2*14*16*2
    assert report["verified_base"]==96*14*16
    assert report["identity_max_move"]<.001 and report["identity_max_gap"]<.01
    report["digest"]=p.fingerprint(entries)


def evaluate(h,basic,current):
    total=Counter()
    for unit in inspect(h,None,current):
        total.update({k:unit[k] for k in ("units",*OUTCOMES)})
    changes=Counter(lost=0,fixed=0,changed=0)
    for j,(a,b) in enumerate(zip(basic,current,strict=True)):
        old,new=map(int,h["colors"][2*(j//4):2*(j//4)+2])
        truth=(new if j%4 in (1,2) else old)
        u,v=best(a),best(b)
        changes.update(lost=int(u==truth!=v),fixed=int(u!=truth==v),changed=int(u!=v))
    total.update(changes)
    assert total["units"]==4 and total["raw"]==sum(best(z)==int(h["colors"][
            2*(j//4)+int(j%4 in (1,2))]) for j,z in enumerate(current))
    return total


def decompose(t,s,from_s,from_t):
    raw=t-s
    cross=from_s-from_t
    forward=t-from_s
    reverse=from_t-s
    moved=(raw-cross)/2
    residual=(raw+cross)/2
    assert abs((forward+reverse)/2-moved)<1.e-9 and abs(moved+residual-raw)<1.e-9
    return dict(delta=raw,swapped=cross,forward=forward,reverse=reverse,moved=moved,residual=residual)


def per_history(hist,i,name,metric):
    den=8*OUTCOMES[metric]
    def at(group,side):
        row=hist[i,name,side,group]
        assert row["units"]==8
        return row[metric]*(1 if metric in ("a","d") else 100)/den
    t,s=(at("base",x) for x in SIDES)
    left,right=(decompose(t,s,at(group,"T"),at(group,"S")) for group in d.GROUPS)
    assert left["delta"]==right["delta"]
    x={"delta":left["delta"]}
    for group,item in zip(d.GROUPS,(left,right),strict=True):
        for k,v in item.items():
            if k!="delta":
                x[group+"_"+k]=v
    x["versus_control"]=left["moved"]-right["moved"]
    return x


def analyze(tag,hist):
    details=defaultdict(dict)
    summaries=[]
    intervals=[]
    for i in d.u.HIST:
        for metric in OUTCOMES:
            for name in d.PAIRS:
                details[name,metric][i]=per_history(hist,i,name,metric)
            for dom in d.u.bd.DOMAINS:
                x=details["was_is_"+dom,metric][i]
                y=details["is_was_"+dom,metric][i]
                details["match_"+dom,metric][i]={k:(x[k]-y[k])/2 for k in x}
    lookup={}
    for (pair,metric),group in details.items():
        fields=next(iter(group.values()))
        assert len(group)==48
        unit="logit" if metric in ("a","d") else "pp"
        header=dict(pair=pair,metric=metric,unit=unit)
        mean={k:round(fsum(row[k] for row in group.values())/48,10) for k in fields}
        summaries.append(dict(**header,**mean))
        for measure in ("delta","H_moved","control_moved","versus_control","H_forward","H_reverse","H_residual"):
            v=effect(SEED,tuple(group[i][measure] for i in d.u.HIST))
            assert abs(v["change"]-mean[measure])<1.e-8
            intervals.append(dict(**header,measure=measure,**v))
            lookup[pair,metric,measure]=v
    decision=[]
    matches={r["domain"]:r["meets"] for r in p.read_csv(p.OUT/f"cue_{tag}_decisions.csv")
             if r["style"]=="native"}
    for pair in (*d.PAIRS,"match_color","match_location"):
        seq=[lookup[pair,"a",k] for k in ("delta","H_moved","versus_control")]
        allowed=int(matches[pair[6:]]) if pair.startswith("match_") else 1
        decision.append(dict(pair=pair,primary=int(pair=="native"),direction_allowed=allowed,
            gap_positive=int(seq[0]["low"]>0),H_positive=int(seq[1]["low"]>0),
            above_control=int(seq[2]["low"]>0),meets=allowed*int(all(v["low"]>0 for v in seq)),
            cycle=allowed*int(all(v["cycle_low"]>0 for v in seq)),
            both_banks=allowed*int(all(min(v["bank0"],v["bank1"])>0 for v in seq))))
    return summaries,intervals,decision


def aggregate(rows):
    hist=defaultdict(Counter)
    total=defaultdict(Counter)
    for i,o,h,pair,side,basic,views in rows:
        base=evaluate(h,basic,basic)
        for group,(z,meta) in dict(base=(basic,dict.fromkeys(CHANGES,0.)),**views).items():
            val=base.copy() if group=="base" else evaluate(h,basic,z)
            assert base["raw"]+val["fixed"]-val["lost"]==val["raw"]
            val.update({k:v*4 for k,v in meta.items()})
            hist[i,pair,side,group].update(val)
            total[pair,side,group].update(val)
    assert len(total)==72 and all(x["units"]==384 for x in total.values())
    assert len(hist)==3456 and all(x["units"]==8 for x in hist.values())
    for table in (hist,total):
        for row in table.values():
            for key in CHANGES:
                row[key]/=row["units"]
    return hist,total


def build(tag):
    audit={}
    hist,total=aggregate(validate(tag,audit))
    earlier={(r["domain"],r["variant"]):r for r in p.read_csv(p.OUT/f"cue_{tag}_summary.csv")}
    for pair,keys in d.PAIRS.items():
        for side,key in zip(SIDES,keys,strict=True):
            x=total[pair,side,"base"]
            assert all(abs(x[k]-float(earlier[key][k]))<1.e-6 for k in OUTCOMES)
    effects,intervals,decisions=analyze(tag,hist)
    names=("pair","side","arm")
    return dict(summary=emit(total,names),histories=emit(hist,("index",*names)),effects=effects,
                intervals=intervals,decisions=decisions),audit


if __name__=="__main__":
    assert __debug__
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("tag",choices=d.u.bd.TAGS)
    args.add_argument("--write",action="store_true")
    a=args.parse_args()
    result,report=build(a.tag)
    for k,v in result.items():
        p.export(p.OUT/f"swap_{a.tag}_{k}.csv",p.csv_bytes(v),a.write)
    p.export(p.OUT/f"swap_{a.tag}_audit.json",p.json_bytes(report),a.write)
    print(a.tag,"swap",result["decisions"][0],report)
