"""Same-history differences between the four V96 cells. Descriptive only."""
import argparse
from collections import Counter
from itertools import product
import json
import random

import orbit_ci
import transfer_rows as v
import transfer_order as check


CELLS=("g2_color","g2_location","q15_color","q15_location")
METRICS=("correct","edits")
METHODS=("B","F","J","W_J","N_J","N_X")
ARMS=(("F","B"),("W_J","F"),("J","W_J"),("J","B"),("J","F"),("N_J","J"),("N_X","J"),("N_X","B"))
CONTRASTS={"g2_color-location":(1,-1,0,0),"q15_color-location":(0,0,1,-1),
           "color_g2-q15":(1,0,-1,0),"location_g2-q15":(0,1,0,-1),"interaction":(1,-1,-1,1)}
DEN={"correct":12288,"edits":6144}


def load_cell(name):
    tag,domain=name.split("_")
    scope=dict(domain=domain,code="ab",rule=1)
    answers=list(v.rows("cross.predictions",tag,**scope))
    assert len(answers)==192
    gold={(int(a["index"]),int(a["order"])):a["gold"] for a in answers}
    assert set(gold)==set(product(range(96),range(2)))
    scores={}
    for k in METHODS:
        total=Counter()
        block=[Counter() for i in range(96)]
        for a in answers:
            value=check.measure(a[k],a["gold"])
            total.update(value)
            block[int(a["index"])].update(value)
        original=v.one("cross.summary",tag,method=k,**scope)
        assert all(int(original[key])==val for key,val in total.items())
        for row in v.rows("cross.histories",tag,method=k,**scope):
            assert all(int(row[key])==val for key,val in block[int(row["index"])].items())
        scores[k]=block
    return gold,scores


def subtract(raw,metric):
    arms={left+"-"+right:tuple(a[metric]-b[metric] for a,b in zip(raw[left],raw[right],strict=True))
            for left,right in ARMS}
    for i in range(96):
        assert arms["F-B"][i]+arms["W_J-F"][i]+arms["J-W_J"][i]==arms["J-B"][i]
        assert arms["W_J-F"][i]+arms["J-W_J"][i]==arms["J-F"][i]
        assert arms["N_X-J"][i]+arms["J-B"][i]==arms["N_X-B"][i]
    return arms


def matched(data,coeff):
    assert len(coeff)==len(CELLS)
    return {key:tuple(sum(w*data[name][key][i] for name,w in zip(CELLS,coeff,strict=True)) for i in range(96))
            for key in data[CELLS[0]]}


def describe(data,metric,check_existing=True):
    reports={}
    for key in (*CELLS,*CONTRASTS):
        block=data[key] if key in CELLS else matched(data,CONTRASTS[key])
        arms={k:orbit_ci.effect(seq,DEN[metric],True) for k,seq in block.items()}
        for k in ("pp","bank0","bank1","delta"):
            a,b,c,t,j=[arms[z][k] for z in ("F-B","W_J-F","J-W_J","J-B","J-F")]
            assert abs(a+b+c-t)<1.e-8 and abs(b+c-j)<1.e-8
        if check_existing and key in CELLS:
            tag,domain=key.split("_")
            for contrast in ("N_X-B","N_X-J"):
                record=v.one("cross.intervals",tag,domain=domain,code="ab",rule=1,contrast=contrast,metric=metric)
                assert all(abs(float(record[k])-arms[contrast][k])<1.e-7
                           for k in ("pp","low","high","cycle_low","cycle_high","bank0","bank1"))
        reports[key]=arms
    for a,b in (("g2_color-location","q15_color-location"),("color_g2-q15","location_g2-q15")):
        for k in reports[a]:
            assert reports[a][k]["delta"]-reports[b][k]["delta"]==reports["interaction"][k]["delta"]
    return reports


def build():
    inputs={name:load_cell(name) for name in CELLS}
    assert all(t[0]==inputs[CELLS[0]][0] for t in inputs.values())
    return {metric:describe({name:subtract(value,metric) for name,(_,value) in inputs.items()},metric)
            for metric in METRICS}


def test():
    # Permute neither the history ID nor the condition across methods. Check
    # exact cancellation of common offsets, then a nonadditive example.
    rng=random.Random(296)
    raw={}
    for name,offset in zip(CELLS,(10,5,5,0),strict=True):
        raw[name]={k:[dict(correct=offset+i%6+j,edits=offset+j) for i in range(96)]
                   for j,k in enumerate(METHODS)}
    for metric in METRICS:
        structured={k:subtract(v,metric) for k,v in raw.items()}
        z=describe(structured,metric,False)
        assert all(n["pp"]==n["low"]==n["high"]==0 for c in CONTRASTS for n in z[c].values())
        for i in range(96):
            raw["g2_color"]["J"][i][metric]+=rng.randrange(1,5)
            raw["q15_location"]["J"][i][metric]+=rng.randrange(3)
        structured={k:subtract(v,metric) for k,v in raw.items()}
        z=describe(structured,metric,False)
        effect=z["interaction"]["J-B"]
        assert effect["low"]>0 and effect["cycle_low"]>0
        assert z["interaction"]["W_J-F"]["pp"]==0
        assert z["g2_color-location"]["J-F"]["delta"]==sum(
            raw["g2_color"]["J"][i][metric]-raw["g2_location"]["J"][i][metric]-5 for i in range(96))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    arg=ap.add_mutually_exclusive_group()
    arg.add_argument("--json",action="store_true")
    arg.add_argument("--test",action="store_true")
    opts=ap.parse_args()
    if opts.test:
        test()
        print("Matched-history cancellation, decomposition and crossed comparisons verified")
    else:
        tables=build()
        if opts.json:
            print(json.dumps(tables,indent=2))
        else:
            for metric,table in tables.items():
                print(metric,"paired differences in pp, original J vs F and B")
                for k,row in table.items():
                    print(k,*[name+" "+",".join(f"{row[name][s]:.2f}" for s in ("pp","low","high"))
                              for name in ("J-F","J-B")])
