"""A fixed J96 role correction vs the strongest unit-specific scalar and X. Offline."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json

import cross_text as txt
import panel as p
import repeat_data as r
import shift
import transfer_fact_roles as roles
import transfer_offset_limit as geom
import transfer_offset_check as exact
from transfer_order import diff
from transfer_rows import rows,one


def parameters(tag):
    # Only the development columns from the original estimate. Never read a fitted test correction.
    out={}
    for row in rows("center.parameters",tag,code="ab"):
        key=(row["domain"],int(row["order"]),int(row["proposal_first"]))
        params=out.setdefault(key,{})
        assert params.setdefault("role",float(row["common"]))==float(row["common"])
        for b in (0,1):
            params[2*int(row["rule"])+b]=float(row["main"+str(b)])
    assert len(out)==8 and all(len(x)==5 for x in out.values())
    return out


def reference(tag):
    data=json.loads((p.OUT/f"fact_{tag}.json").read_bytes())
    bank=r.c.bank()
    for entry in data["entries"]:
        i,dom,o=entry["job"]
        inputs=geom.fs.d.prompts(bank[i],dom,o)
        vals=entry["result"]["rows"]["base"]["z"]
        for q in range(4):
            yield ("V96","single",dom,i,o,q),inputs[q*4:q*4+4],vals[q*4:q*4+4]


def challenge(tag):
    raw=json.loads((p.OUT/f"repeat_{tag}.json").read_bytes())
    bank=r.bank()
    for job,entry in zip(r.JOBS,raw["entries"],strict=True):
        assert tuple(entry["job"])==job and entry["sha"]==p.fingerprint(entry["result"])
        i,dom,vocab,mode,o=job
        grid=r.prompts(bank[i],dom,vocab,mode,o)
        rows0=r.c.unpack(entry["result"]["U"],8,64)
        for q in range(4):
            original=grid[q][0]
            site=txt.literal_site(original)
            cells=txt.quartet(original,site)
            assert cells[0][1].splitlines()[4].endswith(": B.")
            start=4*(4*q+site)
            ix=(2,3,0,1)
            yield (vocab,mode,dom,i,o,q),[cells[j] for j in ix],[rows0[start+j] for j in ix]


def ids(inputs):
    roles.read_roles(inputs*4)
    _,x,_,words=inputs[0]
    lines=x.splitlines()
    owner=lines[-1].split("?")[0].split()[-1]
    assert lines[4].split()[3]==owner+":"
    assert all(line.split()[5]==owner for line in lines[2:4])
    vals={line.split()[1]:words.index(line.split()[-1][:-1]) for line in lines[2:4]}
    assert len(set(vals.values()))==2
    return vals["original"],vals["proposed"],int(lines[2].split()[1]=="proposed")


def unit(z,a,b,params):
    truth=a,b,b,a
    changes=dict(U=[0.]*4,role=[params["role"]]*4,main=[params[k] for k in range(4)])
    slope=tuple(int(j==a)-int(j==b) for j in range(8))
    counts=Counter(units=1)
    for name,t in changes.items():
        pred=[max(range(8),key=lambda j:score[j]+slope[j]*delta/2)
            for score,delta in zip(z,t,strict=True)]
        correct=tuple(y==k for y,k in zip(pred,truth,strict=True))
        counts[name+"_two"]=int(all(correct[2:]))
        counts[name+"_four"]=int(all(correct))
    shape=geom.decompose(z,a,b)
    counts.update({k:shape[k] for k in ("positive","label_dominant","rule_dominant","outside")})
    x=txt.difference(z)
    result=[txt.best(x),txt.best(tuple(-v for v in x))]
    counts["X_two"]=counts["X_four"]=shape["cross"]
    counts["X_correct"]=int(result[0]==a)+int(result[1]==b)
    assert (result==[a,b])==bool(shape["cross"])
    raw=[list(map(exact.fixed,v)) for v in z]
    for which,indices,name in (("main",(2,3),"two"),("both",range(4),"four")):
        low,high=exact.solve(raw,truth,indices,range(8),slope)
        valid=int(low<=high)
        assert valid==int(geom.interval(z,a,b,which,8) is not None)
        counts["max_"+name]=valid
        assert max(counts["U_"+name],counts["role_"+name])<=valid
    counts["beyond"]=int(counts["X_four"] and not counts["max_four"])
    counts["missed"]=int(counts["max_four"] and not counts["X_four"])
    assert counts["beyond"]-counts["missed"]==counts["X_four"]-counts["max_four"]
    assert counts["max_four"]==counts["positive"]-counts["label_dominant"]-counts["rule_dominant"]-counts["outside"]
    return counts


def comparison(key,seq,left,right):
    n=len(seq)
    assert n in (48,96)
    ci=diff(seq,8*n)
    return dict(zip(("vocab","mode","domain"),key,strict=True),left=left,right=right,
        units=8*n,delta=sum(seq),**ci,passes=int(ci["low"]>0 and ci["change"]>0))


def build(tag,use_new):
    source=challenge if use_new else reference
    coeff=parameters(tag)
    counts=defaultdict(Counter)
    hist=defaultdict(Counter)
    seen=set()
    for key,prompts,z in source(tag):
        assert key not in seen
        seen.add(key)
        vocab,mode,dom,i,o,q=key
        a,b,first=ids(prompts)
        u=unit(z,a,b,coeff[dom,o,first])
        scope=key[:3]
        counts[scope].update(u)
        hist[(*scope,i)].update(u)
    n=48 if use_new else 96
    assert len(counts)==(8 if use_new else 2) and len(hist)==len(counts)*n
    assert len(seen)==len(hist)*8 and all(v["units"]==8 for v in hist.values())
    paired=[]
    for group,info in counts.items():
        vocab,mode,dom=group
        if use_new:
            prior=one("repeat.summary",tag,domain=dom,vocab=vocab,mode=mode,method="W_X")
            assert info["X_correct"]*8==int(prior["correct"])
        else:
            prior=one("fact.offset",tag,domain=dom,operator="base")
            for metric,ref in (("U_two","main_8_zero"),("U_four","both_8_zero"),("X_four","cross"),
                ("max_two","main_8_unit"),("max_four","both_8_unit")):
                assert info[metric]==int(prior[ref])
            assert info["role_four"]<=int(prior["both_8_order"])
        for side in ("two","four"):
            for left,right in (("X","max"),("X","role"),("X","main"),("role","U"),("main","role")):
                seq=[hist[(*group,i)][left+"_"+side]-hist[(*group,i)][right+"_"+side] for i in range(n)]
                paired.append(comparison(group,seq,left+"_"+side,right+"_"+side))
    fields=("vocab","mode","domain")
    return dict(calibrated=shift.emit(counts,fields),calibration_histories=shift.emit(hist,(*fields,"index")),
                calibration_intervals=paired)


def compare(use_new):
    name="repeat" if use_new else "fact"
    table=name+".calibration_histories"
    indexes=defaultdict(dict)
    for tag in ("q15","g2"):
        for rec in rows(table,tag):
            group=rec["vocab"],rec["mode"],rec["domain"]
            i=int(rec["index"])
            assert (tag,i) not in indexes[group]
            indexes[group][tag,i]=int(rec["X_four"])-int(rec["max_four"])
    assert len(indexes)==(8 if use_new else 2)
    n=48 if use_new else 96
    for group,matched in indexes.items():
        seq=[matched["q15",j]-matched["g2",j] for j in range(n)]
        rec=comparison(group,seq,"Qwen","Granite")
        print(group,rec["delta"],*(round(rec[k],3) for k in ("change","low","high","cycle_low","cycle_high")))


def main(use_new=False):
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("g2","q15","compare"))
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if args.tag=="compare":
        if args.write:
            ap.error("No new files for compare")
        compare(use_new)
        return
    name="repeat" if use_new else "fact"
    result=build(args.tag,use_new)
    for kind,items in result.items():
        p.export(p.OUT/f"{name}_{args.tag}_{kind}.csv",p.csv_bytes(items),args.write)
    for r0 in result["calibrated"]:
        print(args.tag,r0["vocab"],r0["mode"],r0["domain"],*(r0[k] for k in (
            "U_two","role_two","main_two","max_two","U_four","role_four","main_four","max_four","X_four")))


if __name__=="__main__":
    main()
