"""Synthetic cases for donor, receiver and factual response effects. No model."""
from itertools import product
from unittest.mock import patch

import panel as p
import carrier_data as cd
import carrier_stats as cs
import value_pairs as vp
import rule_data as d


def group(h,kind):
    data={}
    for q,v,r in product(range(4),range(16),range(2)):
        bits=cd.bits(h,v)
        b=int(bits[0])
        gold=d.truth(h,q,int(format(v,"04b")[q]),r)
        original,proposed=map(int,h["colors"][2*q:2*q+2])
        row=dict(bits=bits)
        early=[0.,9.,0.,0.]
        for i in range(4):
            row["e"+str(i)]=early[i]
            row["a"+str(i)]=.1
        for name in cd.SCORES:
            # Independent lookup via explicit perturbation, not cd.method.
            t=b^int(name in ("W","J"))
            s=r^int(name in ("I","J"))
            bit={"donor":s^t,"receiver":r^t,"word":t,"rest":b^r}[kind]
            winner=(original,proposed)[bit]
            if name in ("C","F"):
                winner=gold
            for j in range(8):
                row[name+str(j)]=int(winner==j)
        data[q,v,r]=cs.decode(row,h,q,v,r)
    return data


def main():
    assert len(cs.EDGES)==32 and len(cd.BLOCKS)==768
    assert cd.selection([3,3,0,0],"1010",0)==(0,0,dict(B="B",U="U",C="C",F="F",G="B",GF="B",GM="B",GMF="B"))
    top,first,uses=cd.selection([0,0,0,10],"0101",0)
    assert (top,first)==(3,1) and uses["GF"]=="F" and uses["GMF"]=="B"
    for first in range(4):
        h=next(h for h in d.bank() if int(h["order"][0])==first)
        for kind in ("donor","receiver","word","rest"):
            z=group(h,kind)
            for (place,outcome),rows in cs.effects(z,first).items():
                n=8 if place=="self" else 24
                assert rows["pairs"]==n
                assert rows["donor"]==int(kind=="donor")*2*n
                assert rows["receiver"]==int(kind=="receiver")*2*n
                assert rows["constant"]==int(kind=="word")*2*n
                assert rows["rest0"]==int(kind=="rest")*2*n
                assert rows["rest1"]==-int(kind=="rest")*2*n
                assert rows["y0"]==2*n
            for r in (0,1):
                a=cs.score(z,r)
                assert a["C"]["correct"]==64 and a["C"]["edits"]==32 and a["C"]["flips"]==0
                assert a["B"]["flips"]==24 and a["B"]["edits"]==0
                assert a["G"]["applied"]==a["GM"]["applied"]==32
    # Identity response with real unmodified R48 outcomes. Exercise the
    # analysis tables and orientation checks without any new intervention data.
    table={}
    mini=[]
    vp.validate()
    if (p.OUT/"rule_g2_multi.csv").is_file():
        bank=d.bank()
        for (i,c,q,v,r),(_,logits,a) in cd.reference().items():
            row=dict(bits=cd.bits(bank[i],v))
            for k in range(4):
                row[f"e{k}"]=0
                row[f"a{k}"]=a[k]
            for name in cd.SCORES:
                for k,val in enumerate(logits):
                    row[name+str(k)]=val
            table.setdefault((i,c),{})[q,v,r]=cs.decode(row,bank[i],q,v,r)
            mini.append(dict(row,index=i,condition=c,q=q,state=v,r=r))
        totals,hist,examples=vp.summarize(vp.partitions(mini))
        assert len(totals)==4 and len(hist)==192
        assert all(r["full"]==r["new_loss"]==r["W_changed"]==0 and r["flip"]==r["neither"] for r in totals)
        assert all(r["kind"]=="neither" for r in examples)
        with patch.object(cs,"REPS",100):
            cs.samples.cache_clear()
            result=cs.tables(table)
        cs.samples.cache_clear()
        assert not cs.interpret(result["summary"])["donor_positive"]
        assert all(r["delta"]==0 for r in result["paired"])
        assert all(r["mean"]==0 for r in result["summary"] if r["term"] in ("v00","v11","donor","receiver"))
    print("First-position donor, receiver, identity, state-edge and matching controls passed")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
