"""Verify every forced row, replay the locked calibration and compute paired intervals."""
import argparse
import json
import math
import random
from functools import lru_cache
from collections import Counter,defaultdict

import panel as p
import offset_data as d

SEED=844733
NREP=20000
EDGES=[(i,j) for i in range(16) for j in range(i+1,16) if (i^j).bit_count()==1]
assert len(EDGES)==32
REAL=(*d.ACTIONS,"O")
UPPER=("US","U4","UB")
PAIRS=("T-C","T-P","T-N","T-X","T-B","C-B","G-B","J-K","J-B","J-T",
       "O-T","O-B","US-O","U4-US","UB-U4","UB-B")


def evidence(tag,table):
    path=p.OUT/f"offset_{tag}.csv"
    info=json.loads(path.with_suffix(".json").read_bytes())
    cfg=info["config"]
    assert p.filehash(path)==info["sha"] and p.fingerprint(cfg)==info["stamp"]
    assert cfg["lookup"]==p.fingerprint(table) and cfg["tag"]==tag
    assert cfg["bank"]==d.bank() and cfg["batch"]==16 and cfg["dtype"]=="float16"
    assert cfg["words"]==list(d.WORDS) and cfg["scores"]==list(d.SCORES)
    assert cfg["sites"]==p.sites(tag) and cfg["chat_date"]==(14 if tag=="g2" else None)
    model,sha=p.manifest(tag)
    assert cfg["manifest"]==sha and cfg["revision"]==model["rev"] and cfg["model"]==model["repo"]
    for name,sha in cfg["sources"].items():
        assert (p.ROOT/name).resolve().is_relative_to(p.ROOT)
        assert p.filehash(p.ROOT/name)==sha,name
    assert {"followup/offset_data.py","followup/offset_run.py","followup/offset_plan.md",
            "followup/native.py","followup/panel.py"}.issubset(cfg["sources"])
    left={(i,q) for i in range(48) for q in range(4)}
    for x in info["checks"]:
        i,q=x["index"],x["q"]
        left.remove((i,q))
        assert x["control"]==(i%4==q)
        assert 0<=x["rel"]<=.012 and 0<=x["residual"]<2e-6
        assert sorted(set(x["at"]))==x["at"] and len(x["at"])==4
        assert 0<x["at"][0] and x["at"][-1]<x["length"]-1 and len(set(x["tokens"]))==2
    assert not left
    seen=set()
    old={r["input_sha"] for r in p.read_csv(p.OUT/table["source"])}
    data=defaultdict(dict)
    for r in p.read_csv(path):
        i,q,s=(int(r[k]) for k in ("index","q","state"))
        assert 0<=i<48 and 0<=s<16 and 0<=q<4 and (s,q) not in data[i]
        assert r["bits"]=="".join(format(s,"04b")[int(j)] for j in cfg["bank"][i]["order"])
        token_hash=r["input_sha"]
        assert len(token_hash)==64 and token_hash not in seen and token_hash not in old
        seen.add(token_hash)
        assert 0<float(r["lmass"])<1.000001
        data[i][s,q]=r
    assert len(seen)==3072
    return [data[i] for i in range(48)]


def answer(r,name):
    logits=[float(r[f"{name}_{k}"]) for k in range(8)]
    assert all(map(math.isfinite,logits))
    return logits.index(max(logits)),int(logits.count(max(logits))>1)


def choice(r,owner,gold,mu):
    """Apply the selector before looking at owner, gold or outcomes."""
    bits=r["bits"]
    actions=d.select(bits,d.scores(r),mu)
    actions["O"]=owner
    outcomes={k:answer(r,k) for k in d.SCORES}
    base=outcomes["B"][0]
    success={m:outcomes["B" if j is None else f"R{j}"][0]==gold for m,j in actions.items()}
    can=[j for j in range(4) if outcomes[f"R{j}"][0]==gold]
    success.update(US=any(bits[j]==bits[owner] for j in can),U4=bool(can),UB=bool(can) or base==gold)
    assert success["O"]<=success["US"]<=success["U4"]<=success["UB"]
    assert all(success[k]<=success["UB"] for k in REAL)
    return actions,outcomes,success


def history(h,data,mu):
    cnt={m:Counter() for m in REAL+UPPER}
    flags={m:{} for m in cnt}
    diagnostics=defaultdict(Counter)
    for (s,q),r in sorted(data.items()):
        bit=int(format(s,"04b")[q])
        owner=h["order"].index(str(q))
        bits=r["bits"]
        assert str(bit)==bits[owner]
        gold=int(h["colors"][2*q+bit])
        actions,outcomes,success=choice(r,owner,gold,mu)
        for m,ok in success.items():
            c=cnt[m]
            c["correct"]+=ok
            c["fixed"]+=ok and not success["B"]
            c["lost"]+=success["B"] and not ok
            c["loss0"]+=success["B"] and not ok and bit==0
            c["loss1"]+=success["B"] and not ok and bit==1
            if m in REAL:
                j=actions[m]
                c["applied"]+=j is not None
                c["owner"]+=j==owner
                c["label"]+=j is not None and bits[j]==bits[owner]
                pred,tie=outcomes["B" if j is None else f"R{j}"]
                c["ties"]+=tie
                c["top_changed"]+=pred!=outcomes["B"][0]
            flags[m][s,q]=ok
        c,t=actions["C"],actions["T"]
        kind="same_row" if c==t else "same_word" if bits[c]==bits[t] else "new_word"
        diag=diagnostics[kind,bit]
        diag["n"]+=1
        diag["C_owner"]+=c==owner
        diag["T_owner"]+=t==owner
        diag["corrected_owner"]+=c!=owner and t==owner
        diag["broke_owner"]+=c==owner and t!=owner
        diag["T_win"]+=success["T"] and not success["C"]
        diag["C_win"]+=success["C"] and not success["T"]
        diag["O_miss"]+=not success["O"]
        diag["O_miss_US_hit"]+=success["US"] and not success["O"]
        diag["only_opposite"]+=success["U4"] and not success["US"]
        diag["only_B"]+=success["UB"] and not success["U4"]
        diag["none"]+=not success["UB"]
        if kind=="same_row":
            assert diag["T_win"]==diag["C_win"]==0
    assert sum(c["n"] for c in diagnostics.values())==64
    for m,c in cnt.items():
        assert c["correct"]==cnt["B"]["correct"]+c["fixed"]-c["lost"]
        assert c["loss0"]+c["loss1"]==c["lost"]
        if m in REAL:
            assert c["owner"]<=c["label"]<=c["applied"]<=64
            assert c["fixed"]+c["lost"]<=c["top_changed"]<=c["applied"]
        states={s for s in range(16) if all(flags[m][s,q] for q in range(4))}
        c["states"]=len(states)
        c["edits"]=sum(i in states and j in states for i,j in EDGES)
    assert cnt["O"]["owner"]==64
    assert all(c["edits"]<=cnt["UB"]["edits"] for c in cnt.values())
    return cnt,diagnostics


@lru_cache(None)
def draws():
    rng=random.Random(SEED)
    return [bytes(rng.randrange(48) for _ in range(48)) for _ in range(NREP)]


@lru_cache(None)
def interval(values):
    assert len(values)==48
    if len(set(values))==1:
        return sum(values),sum(values)
    sims=sorted(sum(map(values.__getitem__,ids)) for ids in draws())
    return sims[math.ceil(.025*NREP)-1],sims[math.ceil(.975*NREP)-1]


def summarize(tag,counters,diagnostics):
    rows,tracks,intervals=[],[],[]
    metrics="correct fixed lost loss0 loss1 states edits".split()
    for m in REAL+UPPER:
        actual=m in REAL
        def entry(c):
            result={k:c[k] for k in metrics}
            for k in "applied top_changed ties owner label".split():
                result[k]=c[k] if actual else ""
            return dict(method=m,mode="bound" if not actual else "oracle" if m=="O" else "select",**result)
        whole=Counter()
        for i,h in enumerate(counters):
            whole.update(h[m])
            tracks.append(dict(index=i,**entry(h[m])))
        rows.append(dict(tag=tag,questions=3072,edges=1536,**entry(whole)))
    checks={}
    for pair in PAIRS:
        a,b=pair.split("-")
        keys=["correct","edits"]
        if a in REAL and b in REAL and "B" not in (a,b) and a not in ("J","G"):
            keys+=["owner","label"]
        if a in REAL and b in REAL:
            keys+=["lost","fixed"]
        for key in keys:
            diff=tuple(h[a][key]-h[b][key] for h in counters)
            den=48*(32 if key=="edits" else 64)
            low,high=interval(diff)
            if pair=="T-C" and key in ("owner","edits"):
                checks[key]=low>0
            def pp(x):
                return round(x*100/den,6)
            intervals.append(dict(tag=tag,contrast=pair,metric=key,denominator=den,delta=sum(diff),
                 pp=pp(sum(diff)),low=pp(low),high=pp(high),pos=sum(x>0 for x in diff),neg=sum(x<0 for x in diff)))
    assert set(checks)=={"owner","edits"}
    details=[dict(tag=tag,change=j,own=b,**d) for (j,b),d in sorted(diagnostics.items())]
    decision=dict(tag=tag,primary=tag=="k21",n=48,seed=SEED,reps=NREP,positive_T_C=checks,
                  both=all(checks.values()))
    return dict(histories=tracks,summary=rows,paired=intervals,changes=details),decision


def run(tag,write,prepare):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    lookup=d.freeze(tag)
    prefix=f"offset_{tag}_"
    p.export(p.OUT/(prefix+"lookup.json"),p.json_bytes(lookup),write and prepare)
    if prepare:
        print(tag,"calibration",lookup["observed_second_half"],p.fingerprint(lookup))
        return
    items=evidence(tag,lookup)
    counts=[]
    changes=defaultdict(Counter)
    for h,obs in zip(d.bank(),items,strict=True):
        scores,diag=history(h,obs,lookup["table"])
        counts.append(scores)
        for k,v in diag.items():
            changes[k].update(v)
    data,decision=summarize(tag,counts,changes)
    for name,rows in data.items():
        p.export(p.OUT/(prefix+name+".csv"),p.csv_bytes(rows),write)
    p.export(p.OUT/(prefix+"decision.json"),p.json_bytes(decision),write)
    print(tag,[(r["method"],r["edits"]) for r in data["summary"]],"both",decision["both"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=p.HEADS,required=True)
    ap.add_argument("--prepare",action="store_true",help="calibration only, no test results")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    run(args.tag,args.write,args.prepare)
