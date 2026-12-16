"""Verify the J96 mechanism screen without weights, torch or tokenizers."""
import argparse
from collections import Counter,defaultdict
from itertools import product
from math import fsum,isfinite
import json

import blend_data as bd
from cancellation_core import top
import panel as p
from records import verify_model
from shift import parts,transform,emit
import signal_data as d


def previous(tag):
    info=json.loads((p.OUT/f"blend_{tag}.json").read_bytes())
    path=p.OUT/f"blend_{tag}_cropped.csv"
    assert p.filehash(path)==info["sha"]["_cropped.csv"]
    hist=bd.bank()
    orig={}
    for r in p.read_csv(path):
        i,q=int(r["index"]),int(r["q"])
        if i in d.HIST and r["code"]=="ab" and int(r["site"])==hist[i]["order"].index(str(q)):
            k=(i,r["domain"],int(r["order"]),q,int(r["rule"]),int(r["bit"]))
            assert k not in orig
            orig[k]=(r["unit_sha"],[float(r[f"unit_{j}"]) for j in range(8)])
    assert len(orig)==16*len(d.JOBS)
    return info["config"],orig


def checked(tag):
    data=json.loads((p.OUT/f"signal_{tag}.json").read_bytes())
    cfg=data["config"]
    stamp=data["stamp"]
    assert stamp==p.fingerprint(cfg) and cfg["tag"]==tag
    verify_model(tag,cfg)
    assert cfg["histories"]==p.fingerprint(bd.bank()) and cfg["jobs"]==p.fingerprint(d.JOBS)
    assert cfg["batch"]==16 and cfg["prior"]==p.filehash(p.OUT/f"blend_{tag}.json")
    assert set(d.SOURCES)<=cfg["sources"].keys()
    for rel,digest in cfg["sources"].items():
        q=(p.ROOT/rel).resolve()
        assert q.is_relative_to(p.ROOT) and p.filehash(q)==digest
    base,old=previous(tag)
    assert all(cfg[k]==base[k] for k in ("tag","dtype","model","revision","sites","torch","chat_date","transformers"))
    layers={"g2":40,"q15":28}[tag]
    cuts=d.cuts(layers)
    assert cfg["depths"]==list(cuts)
    token=json.loads((p.OUT/"signal_tokens.json").read_bytes())[tag]
    peak=peak_lens=0.
    hashes=[]
    log={}
    for key,entry,record in zip(d.JOBS,data["entries"],token,strict=True):
        assert tuple(entry["job"])==key and entry["job"]==record["job"] and entry["stamp"]==stamp
        row=entry["result"]
        assert entry["sha"]==p.fingerprint(row)
        hashes.append(entry["sha"])
        trials=row["base"]
        assert set(trials)==set(d.VAR)
        assert p.fingerprint({k:dict(sha=v["sha"],length=v["length"]) for k,v in trials.items()})==record["identity"]
        assert len(row["curve"])==layers*2+1
        native=trials["was_is"]
        for j,s in enumerate(d.GRID):
            sha,z=old[(*key,*s)]
            u=native["z"][j]
            assert native["sha"][j]==sha and top(u)==top(z)
            peak=max(peak,max(abs(a-b) for a,b in zip(u,z)))
            peak_lens=max(peak_lens,max(abs(a-b) for a,b in zip(u,row["curve"][-1][j])))
        assert set(row["edits"])=={f"{i}_{v}" for i,v in product(cuts,d.PATCH)}
        for name,item in row["edits"].items():
            op=name.split("_",1)[1]
            assert len(item["norm"])==4
            for before,ideal,actual,after in item["norm"]:
                assert all(isfinite(x) and x>=0 for x in (before,ideal,actual,after))
                assert abs(ideal-(1 if op=="erase" else 2)*before)<=1.e-5*max(before,1)
                if before>0:
                    assert actual>0
        log[key]=row
    assert peak<1.e-4 and peak_lens<1.e-4
    report=dict(jobs=len(log),same=len(old),peak_delta=peak,peak_lens=peak_lens,
                stamp=stamp,entries=p.fingerprint(hashes))
    return log,report


def analyze_one(table,original,proposed):
    assert set(table)==set(product(range(2),repeat=2))
    assert all(len(v)==8 and all(isfinite(x) for x in v) for v in table.values())
    delta={k:v[proposed]-v[original] for k,v in table.items()}
    a,u,v,e=parts(delta)
    raw=cross=decoy=paid=hold=0
    hit=[0,0]
    ties=0
    span=[]
    flip=0
    for (r,b),z in table.items():
        answer=proposed if r^b else original
        pred=top(z)
        raw+=int(pred==answer)
        decoy+=int(pred not in (original,proposed))
        hit[r]+=int(pred==answer)
        obs=transform(table,r,b)
        x=obs["interaction"]
        cross+=int(top(x)==answer)
        ties+=int(x.count(max(x))>1)
        span.append(x[answer]-max(y for k,y in enumerate(x) if k!=answer))
        flip+=int(top(obs["flip"])==answer)
        if b==0:
            other=top(table[r,1])
            paid+=int(pred==proposed==other)
            hold+=int(pred==other)
    return dict(units=1,raw=raw,raw_pair=int(hit[1]==2),raw_both=int(raw==4),
                raw_reverse=int(hit[0]==2),fixed=hold,proposed=paid,off_pair=decoy,
                a=a,abs_a=abs(a),abs_b=abs(u),abs_c=abs(v),abs_d=abs(e),d=e,positive=int(e>0),
                dominates=int(abs(a)>abs(e)),flip=flip,cross=cross,cross_all=int(cross==4),
                cross_ties=ties,min_margin=min(span))


def inspect(h,variant,z):
    assert len(z)==16
    for q in range(4):
        quart={(r,b):v for (j,r,b),v in zip(d.GRID,z,strict=True) if j==q}
        yield analyze_one(quart,*d.ids(h,q,variant))


def build(tag):
    data,report=checked(tag)
    summaries=defaultdict(Counter)
    effect=defaultdict(Counter)
    samples=[]
    curve=defaultdict(Counter)
    norm=defaultdict(Counter)
    hist=bd.bank()
    for (i,dom,o),row in data.items():
        h=hist[i]
        values={}
        for variant in d.VAR:
            units=list(inspect(h,variant,row["base"][variant]["z"]))
            values[variant]=units
            for q,v in enumerate(units):
                summaries[dom,variant].update(v)
                samples.append(dict(index=i,domain=dom,order=o,q=q,arm=variant,**v))
        for j,scores in enumerate(row["curve"]):
            label=0 if not j else (j+1)//2
            part="input" if not j else "end" if j%2==0 else "attention"
            for v in inspect(h,None,scores):
                curve[dom,label,part].update(v)
        # Compare both fact orders within the same quartet.
        for q in range(4):
            for name in d.TIMES:
                stay=values[name][q]
                turn=values[name+"_turn"][q]
                original_first=h["frame"][1]=="0"
                for order,x in (("original_first",stay if original_first else turn),
                                ("proposed_first",turn if original_first else stay)):
                    effect[dom,name,order].update(x)
        for name,item in row["edits"].items():
            k,action=name.split("_",1)
            for q,v in enumerate(inspect(h,None,item["z"])):
                before,ideal,actual,after=item["norm"][q]
                prev=values["was_is"][q]
                summary=norm[dom,int(k),action]
                summary.update(v)
                summary.update(dict(start=before,requested=ideal,measured=actual,remaining=after,
                    drop_d=prev["d"]-v["d"],drop_raw=prev["raw"]-v["raw"],
                    drop_cross=prev["cross"]-v["cross"],lower=int(prev["d"]>v["d"])))
                samples.append(dict(index=i,domain=dom,order=o,q=q,arm=name,**v))
    for table in (summaries,effect,curve,norm):
        assert all(v["units"]==192 for v in table.values())
    assert len(samples)==len(d.JOBS)*4*(len(d.VAR)+16)
    return dict(summary=emit(summaries,("domain","variant")),
                sentence=emit(effect,("domain","tense","order")),
                residual=emit(norm,("domain","depth","edit")),
                profile=emit(curve,("domain","depth","stage")),units=samples),report


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    tables,report=build(a.tag)
    for key,rows in tables.items():
        p.export(p.OUT/("signal_"+a.tag+"_"+key+".csv"),p.csv_bytes(rows),a.write)
    p.export(p.OUT/f"signal_{a.tag}_audit.json",p.json_bytes(report),a.write)
    print(a.tag,"verified",report)
