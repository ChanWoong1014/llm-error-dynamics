"""Score the fixed J96 comparisons per task without pooling repeated units."""
import argparse
from collections import Counter,defaultdict
from itertools import product
from math import fsum
import panel as p
import blend_data as bd
import blend_read
import combine_core as mix
import cancellation_core as cc
import orbit_data as d
import orbit_core as oc
import orbit_metrics as om
import orbit_ci as ci
from orbit_stats import clean,SLICES

METHODS=mix.METHODS+("J2","J3")
ROBUST=("Unit","F","BU","CU")
CHECKS=("B","F","T","Unit","BU","CU","J")
TABLES=("summary","histories","paired","near","agreement","motions")
LABELS=tuple(product(bd.DOMAINS,d.CODES,d.RULES))


def predict(rows,crops,o):
    out={k:{} for k in METHODS}
    early={}
    for j,x in om.POINTS:
        k=j,x
        raw,logits,g=rows[o,j,x]
        where=early[k]=cc.top(logits)
        shift=int(bool(x&cc.BITS[where]))
        for name in ("B","C","F","Unit"):
            out[name][k]=raw[name]
        short=crops[o,j,where,shift]
        assert raw["Unit"]==short["unit"]
        out["One"][k]=short["only"]
        variants=om.same_design(where,x,om.SELECT)
        out["T"][k]=cc.mean(*(rows[o,j,u][0]["F"] for u in variants))
        combos=mix.combine(*(out[name][k] for name in mix.BASE),rows[1-o,j,x][0]["F"],
                  crops[1-o,j,where,shift]["unit"])
        for name,v in combos.items():
            out[name][k]=v
        out["J2"][k]=cc.mean(raw["F"],combos["Unit2"])
        out["J3"][k]=cc.mean(raw["F"],combos["Unit2"],combos["Unit2"])
        # Isolated diagnostics only, after completing model-only methods.
        known=crops[o,j,j,int(bool(x&cc.BITS[j]))]["unit"]
        out["UnitKnown"][k]=known
        out["JKnown"][k]=cc.mean(raw["F"],known)
    return out,early


def evaluate(rows,crops,o):
    out,early=predict(rows,crops,o)
    gold={k:rows[(o,*k)][2] for k in om.POINTS}
    measurements,g,_=mix.measure(out,early,gold,False,methods=METHODS)
    base=measurements["B"]
    bounds={}
    moves={}
    for name,z in measurements.items():
        assert z["questions"]==64 and z["edges"]==32 and z["unrelated"]==96
        assert z["correct"]==base["correct"]+z["fixed"]-z["lost"]
        if name in CHECKS:
            b=oc.coarse_bounds(out[name],gold)
            for key in ("correct","edits"):
                assert b[key+"_low"]<=z[key]<=b[key+"_high"]
            bounds[name]=b
            v=om.moves(out[name],early,gold,out["B"])
            assert sum(r["switch"] for r in v.values())==z["switch"]
            if name in ("T","Unit"):
                assert v["right_position"]["switch"]==v["wrong_same"]["switch"]==0
            moves[name]=v
    assert measurements["UnitKnown"]["switch"]==0
    return measurements,g,bounds,moves


def paired(hist):
    rows=[]
    for name in METHODS:
        if name=="J":
            continue
        keys=("edits","correct","switch","lost") if name in ROBUST+("T","B","Unit2") else ("edits","correct")
        for key in keys:
            def delta(i,o):
                return hist[i,o,"J"][key]-hist[i,o,name][key]
            seq=[delta(i,0)+delta(i,1) for i in range(96)]
            den=sum(hist[i,o,"J"][ci.DEN[key]] for i,o in product(range(96),(0,1)))
            effect=ci.effect(seq,den,name in ROBUST)
            order=[fsum(delta(i,o) for i in range(96))*200/den for o in (0,1)]
            assert abs((order[0]+order[1])/2-effect["pp"])<1.e-7
            rows.append(clean(dict(contrast="J-"+name,metric=key,**effect,order0=order[0],order1=order[1])))
    return rows


def verdict(report):
    lookup={(r["contrast"],r["metric"]):r for r in report}
    def up(name,key="edits"):
        return lookup["J-"+name,key]["low"]>0
    def down(name,key):
        return lookup["J-"+name,key]["high"]<0
    checks=dict(edits_over_Unit=up("Unit"),edits_over_F=up("F"),
                correct_over_Unit=up("Unit","correct"),correct_over_F=up("F","correct"),
                fewer_lost_Unit=down("Unit","lost"),fewer_switch_F=down("F","switch"))
    return dict(**checks,joint=all(checks.values()),extra_BU=up("BU"),extra_CU=up("CU"),
                extra_joint=up("BU") and up("CU"))


def aggregate(stream):
    tables={k:[] for k in TABLES}
    hist=defaultdict(dict)
    total=defaultdict(Counter)
    agreement=defaultdict(Counter)
    bounds=defaultdict(Counter)
    transitions=defaultdict(Counter)
    for expect,(key,rows,crops) in zip(product(range(96),LABELS),stream,strict=True):
        i,*rest=key
        design=tuple(rest)
        assert (i,design)==expect
        desc=dict(zip(bd.KEYS[:4],key,strict=True))
        for o in (0,1):
            info,groups,limits,moves=evaluate(rows,crops,o)
            for name,values in info.items():
                tables["histories"].append(dict(**desc,order=o,method=name,**values))
                hist[design][i,o,name]=values
                for part in ("all","order"+str(o),"bank"+str(i//48)):
                    total[design,part,name].update(values)
            for k,v in groups.items():
                agreement[design,k].update(v)
            for k,v in limits.items():
                bounds[design,k].update(v)
            for k,v in moves.items():
                for s,t in v.items():
                    transitions[design,k,s].update(t)
    results=[]
    for design in LABELS:
        desc=dict(zip(bd.KEYS[1:4],design,strict=True))
        assert len(hist[design])==192*len(METHODS)
        for part,k in product(SLICES,METHODS):
            z=total[design,part,k]
            assert z["edges"]==(6144 if part=="all" else 3072)
            tables["summary"].append(dict(**desc,group=part,method=k,**z))
        for k in CHECKS:
            tables["near"].append(dict(**desc,method=k,**bounds[design,k]))
            for part in ("right_position","wrong_same","wrong_flip","moved"):
                row=transitions[design,k,part]
                tables["motions"].append(dict(**desc,method=k,anchor=part,**row))
        for hit,label in product(("hit","miss"),("both","F_only","Unit_only","same_wrong","other_wrong")):
            a=agreement[design,(hit,label)]
            val={k:a[k] for k in ("n","correct","Fchosen","Uchosen","other")}
            tables["agreement"].append(dict(**desc,anchor=hit,part=label,**val))
        report=paired(hist[design])
        for r in report:
            tables["paired"].append(dict(**desc,**r))
        results.append(dict(**desc,**verdict(report)))
    return tables,results


def run(tag,write):
    bd.design()
    info={}
    tables,results=aggregate(blend_read.unpack(tag,info))
    decision=dict(results=results,checks=info,primary="g2/color/ab/1",seed=ci.SEED,reps=ci.REPS)
    files={k+".csv":p.csv_bytes(rows) for k,rows in tables.items()}
    files["check.json"]=p.json_bytes(decision)
    for key,body in files.items():
        target=p.OUT/("blend_"+tag+"_"+key)
        if write and target.exists() and target.read_bytes()!=body:
            raise ValueError("Distinct J96 output "+target.name)
    for key,body in files.items():
        p.export(p.OUT/("blend_"+tag+"_"+key),body,write)
    print(tag,"J96 verified",info["verified"],"questions",results[0],{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=bd.TAGS,required=True)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    run(args.tag,args.write)
