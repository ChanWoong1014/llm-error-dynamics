"""Post hoc threshold crossings for literal V96 crops before and after head edits."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json

import transfer_gap as gap
from transfer_rows import one


def component(a,b):
    """Diagnose one threshold. Synthetic mixed scalars are not model executions."""
    if a["tie"] or b["tie"]:
        return "endpoint_tie"
    if a["both"]==b["both"]:
        return "stay" if b["both"] else "failed"
    lo,hi=(a,b) if b["both"] else (b,a)
    if hi["h"]==lo["R"] or lo["h"]==hi["R"]:
        return "mixed_tie"
    return {(1,0):"h_only",(0,1):"R_only",(1,1):"either",(0,0):"both"}[
        (hi["h"]>lo["R"],lo["h"]>hi["R"])]


def tests():
    def cell(x,y):
        return dict(h=x,R=y,both=int(x>y),tie=int(x==y))
    original=cell(1,4)
    for h,r,name in ((5,2,"h_only"),(2,0,"R_only"),(6,0,"either"),(3,2,"both"),
                     (4,1,"mixed_tie"),(1,1,"endpoint_tie"),(1,3,"failed")):
        end=cell(h,r)
        assert component(original,end)==component(end,original)==name
    assert component(cell(3,2),cell(2,0))=="stay"


def summary(tag):
    values={}
    bank=gap.d.bank()
    for i,dom,o,q,arm,x in gap.intervene(tag):
        colors=bank[i]["colors"]
        key=dom,i,q,o,arm
        assert key not in values
        values[key]=gap.radius(x,int(colors[2*q]),int(colors[2*q+1]))
    stats=defaultdict(Counter)
    for (dom,i,q,o,arm),v in values.items():
        old=values[dom,i,q,o,"base"]
        k=component(old,v)
        for order in ("AB" if o==0 else "BA","all"):
            s=stats[dom,order,arm]
            s["units"]+=1
            s["old"]+=old["both"]
            s["new"]+=v["both"]
            s["hits"]+=v["hits"]
            if v["both"]!=old["both"]:
                how="gain" if v["both"] else "loss"
                s[how]+=1
                s[how+"_"+k]+=1
                s[how+"_outside"]+=min(old["outside"]+v["outside"],1)
            else:
                s[k]+=1
    result=[]
    for (dom,order,arm),s in stats.items():
        assert s["new"]-s["old"]==s["gain"]-s["loss"]
        assert s["units"]==(768 if order=="all" else 384)
        if order=="all":
            base=one("fact.summary",tag,domain=dom,method=arm)
            assert s["hits"]*2==int(base["cross"])
        result.append(dict(domain=dom,order=order,method=arm,**s))
    assert len(result)==60
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("tag",choices=("q15","g2"))
    arg.add_argument("--json",action="store_true")
    opt=arg.parse_args()
    tests()
    data=summary(opt.tag)
    if opt.json:
        print(json.dumps(data))
    else:
        for row in data:
            if row["order"]=="all" and row["method"] in ("subtract","joint","center"):
                print(row)
