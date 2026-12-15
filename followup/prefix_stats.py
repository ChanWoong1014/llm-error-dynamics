"""Audit the matched first-token controls. CPU-only, no model dependencies."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
import random

import confirm_data as d
import confirm_stats as c
import panel as p
from records import verify_model

MODES="B C F G GF".split()
FORMS=("fixed","free")
TASKS=[f"{f}_{z}" for f in FORMS for z in ("space","bare","either","vocab")]+["free_lead","free_strict"]
PATH=["fixed_space","free_space","free_either","free_vocab","free_lead"]
SEED=921679
REPS=20000


def candidates(scores):
    assert len(scores)==16 and all(map(math.isfinite,scores))
    def best(vals):
        return vals.index(max(vals))%8
    return dict(space=best(scores[:8]),bare=best(scores[8:]),either=best(scores))


def load():
    src=p.OUT/"prefix_g2.csv"
    info=json.loads(src.with_suffix(".json").read_bytes())
    cfg=info["config"]
    verify_model("g2",cfg)
    assert info["rows"]==p.filehash(src) and p.fingerprint(cfg)==info["stamp"]
    assert 0<=info["relative"]<.012 and cfg["panels"]==d.bank() and cfg["batch"]==16
    assert cfg["methods"]==MODES and cfg["locators"]==d.sites()[0]
    assert set(cfg["references"])==set(FORMS)
    for f in FORMS:
        assert p.filehash(p.OUT/f"confirm_{f}.csv")==cfg["references"][f]
    for name,digest in cfg["sources"].items():
        path=(p.ROOT/name).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==digest
    assert {"followup/prefix_plan.md","followup/prefix_tokens.py","followup/prefix_run.py"}<=set(cfg["sources"])
    colors=cfg["single_colors"]
    ids=cfg["candidate_ids"]
    assert len(set(ids))==len(ids)==16
    assert all(colors[str(x)]==i%8 for i,x in enumerate(ids))
    assert set(colors.values())==set(range(8))
    items={}
    for r in p.read_csv(src):
        key=(r["form"],int(r["index"]),int(r["state"]),int(r["q"]))
        assert key not in items
        items[key]=r
    assert len(items)==6144
    return items,colors


def outcome(y,gold,own,base,applied):
    ok=[a==b for a,b in zip(y,gold,strict=True)]
    before=[a==b for a,b in zip(base,gold,strict=True)]
    states=[all(ok[i:i+4]) for i in range(0,64,4)]
    return dict(applied=applied,correct=sum(ok),invalid=y.count(-1),states=sum(states),
                edits=sum(states[i] and states[j] for i,j in c.EDGES),
                fixed=sum(a and not b for a,b in zip(ok,before)),
                lost=sum(b and not a for a,b in zip(ok,before)),
                loss0=sum(b and not a and not z for a,b,z in zip(ok,before,own)))


def score_histories(items,colors):
    refs={f:c.evidence(f) for f in FORMS}
    checks=Counter()
    history=[]
    for i in range(48):
        pred={k:{m:[] for m in MODES} for k in TASKS}
        count=Counter()
        gold=[]
        own=[]
        for j in range(64):
            a,b=[refs[f][i][j] for f in FORMS]
            assert all(a[k]==b[k] for k in ("index","state","q","bits","gold","own"))
            gold.append(a["gold"])
            own.append(a["own"])
            checks["gate_changed"]+=int(a["G_use"]!=b["G_use"])
            checks["row_changed"]+=int(a["picks"][0]!=b["picks"][0])
            checks["gate_only_fixed"]+=int(a["G_use"]=="1" and b["G_use"]=="0")
            checks["gate_only_free"]+=int(a["G_use"]=="0" and b["G_use"]=="1")
            lens=[]
            for form,ref in zip(FORMS,(a,b)):
                r=items[form,i,j//4,j%4]
                assert r["bits"]==ref["bits"] and r["input_sha"]==ref["input_sha"]
                lens.append(int(r["length"]))
                checks[form+"_different_gate"]+=int(r["gate"]!=ref["G_use"])
                checks[form+"_different_picks"]+=int(r["picks"]!=ref["picks"])
                peak=max(abs(float(r[f"e{k}"])-float(ref[f"e0_{k}"])) for k in range(4))
                checks[form+"_max_early_error"]=max(peak,checks[form+"_max_early_error"])
                for m in MODES:
                    assert r[m+"_use"]==("0" if m=="B" else r["gate"] if m in ("G","GF") else "1")
                    to=int(r["picks"][0])
                    expected=r["bits"].index(r["bits"][to]) if m in ("F","GF") else to
                    assert int(r[m+"_to"])==expected
                    count[form,m]+=int(r[m+"_use"])
                    raw=[float(r[f"{m}_{q}"]) for q in range(16)]
                    assert int(r[m+"_top"])>=0
                    result=dict(**candidates(raw),vocab=colors.get(r[m+"_top"],-1))
                    if form=="fixed":
                        diff=max(abs(raw[q]-float(ref[f"{m}_{q}"])) for q in range(8))
                        checks["fixed_max_score_error"]=max(checks["fixed_max_score_error"],diff)
                        checks["fixed_different_scores"]+=int(diff>0)
                        checks["fixed_different_choices"]+=int(result["space"]!=c.result(ref,m,False))
                    else:
                        result.update(lead=c.result(ref,m,True),strict=c.result(ref,m,True,True))
                        checks["free_different_first_tokens"]+=int(r[m+"_top"]!=ref[m+"_ids"].split()[0])
                    for name,z in result.items():
                        pred[form+"_"+name][m].append(z)
            assert lens[0]-lens[1]==4
        history.append({k:{m:outcome(y,gold,own,pred[k]["B"],count[k.split("_")[0],m])
                           for m,y in modes.items()} for k,modes in pred.items()})
    assert checks["gate_changed"]==checks["gate_only_fixed"]+checks["gate_only_free"]
    return history,dict(checks)


@lru_cache(maxsize=1)
def samples():
    rng=random.Random(SEED)
    return [bytes(rng.choices(range(48),k=48)) for _ in range(REPS)]


@lru_cache(maxsize=512)
def interval(seq,scale):
    assert len(seq)==48
    total=sum(seq)
    if len(set(seq))==1:
        lo=hi=total
    else:
        dist=sorted(sum(map(seq.__getitem__,ids)) for ids in samples())
        lo=dist[math.ceil(.025*REPS)-1]
        hi=dist[math.ceil(.975*REPS)-1]
    def rate(v):
        return round(100*v/(48*scale),6)
    return dict(delta=total,pp=rate(total),low=rate(lo),high=rate(hi),n=48*scale,
                pos=sum(x>0 for x in seq),neg=sum(x<0 for x in seq))


def tables(history):
    counts=[]
    paired=[]
    for task in TASKS:
        for method in MODES:
            totals={k:sum(h[task][method][k] for h in history) for k in history[0][task][method]}
            counts.append(dict(task=task,method=method,questions=3072,edges=1536,**totals))
        for first,last in (("G","B"),("GF","B"),("C","B"),("F","C"),("GF","G")):
            for metric,scale in (("correct",64),("edits",32)):
                seq=tuple(h[task][first][metric]-h[task][last][metric] for h in history)
                paired.append(dict(task=task,contrast=first+"-"+last,metric=metric,**interval(seq,scale)))
    walk=[]
    for metric,scale in (("correct",64),("edits",32)):
        def value(h,task,m):
            if m=="G-B":
                return h[task]["G"][metric]-h[task]["B"][metric]
            return h[task][m][metric]
        for m in [*MODES,"G-B"]:
            pairs=list(zip(PATH,PATH[1:]))+[(PATH[0],PATH[-1]),("free_space","free_bare")]
            terms=[]
            for start,end in pairs:
                seq=tuple(value(h,end,m)-value(h,start,m) for h in history)
                terms.append(seq)
                walk.append(dict(method=m,metric=metric,start=start,end=end,**interval(seq,scale)))
            assert all(sum(z[i] for z in terms[:4])==terms[4][i] for i in range(48))
    return counts,paired,walk


def run(write):
    history,checks=score_histories(*load())
    counts,paired,walk=tables(history)
    audits=[]
    for form,task in [("fixed","fixed_space"),("free","free_lead"),("free","free_strict")]:
        scoring=task.split("_")[1] if form=="free" else "fixed"
        ref={r["method"]:r for r in p.read_csv(p.OUT/f"confirm_{form}_summary.csv") if r["scoring"]==scoring}
        for r in counts:
            if r["task"]==task:
                refrow=ref[r["method"]]
                for k in ("correct","invalid","states","edits","applied","fixed","lost","loss0"):
                    if r[k]!=int(refrow[k]):
                        audits.append([task,r["method"],k,r[k],int(refrow[k])])
    for key,values in [("summary",counts),("paired",paired),("path",walk)]:
        p.export(p.OUT/f"prefix_g2_{key}.csv",p.csv_bytes(values),write)
    report=dict(inputs=6144,by_method_inputs=3072*len(MODES),seed=SEED,
                replicates=REPS,aggregate_mismatches=audits,**checks)
    p.export(p.OUT/"prefix_g2_check.json",p.json_bytes(report),write)
    print("prefix_g2",report)
    if audits or any(x for k,x in checks.items() if "different" in k or "max_" in k):
        raise ValueError("Input checks differ. Inspect the diagnostics before interpreting the crossed comparison.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(ap.parse_args().write)
