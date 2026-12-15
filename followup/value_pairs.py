"""Does W actually exchange two top colors? See value_pairs.md, exploratory R48."""
import argparse
from collections import Counter,defaultdict
from itertools import product

import panel as p
import carrier_stats as cs
import carrier_data as cd
import rule_data as d


def one(base,swap,gold):
    x,y=base
    a,b=swap
    flip=x!=y
    correct=(x==gold)+(y==gold)
    exchange=(a==y)+(b==x)
    full=flip and exchange==2
    out=dict(pairs=1,flip=int(flip),full=int(full),one=int(flip and exchange==1),
             neither=int(flip and exchange==0),third=int(flip and (a not in base or b not in base)),
             both_correct=int(correct==2),new_loss=int(correct==2 and (a!=gold or b!=gold)),
             stable_wrong=int(not flip and correct==0),stable_gain=int(not flip and correct==0 and gold in swap),
             flip_both_wrong=int(flip and not correct),single_ok=int(correct==1),
             fix_and_lose=0,fix_only=0,lose_only=0,no_change_in_correctness=0,
             locked_word_zero=int(flip and x==b),locked_word_one=int(flip and a==y))
    if correct==1:
        wrong,good=(b,a) if x==gold else (a,b)
        fixed,lost=wrong==gold,good!=gold
        out.update(fix_and_lose=int(fixed and lost),fix_only=int(fixed and not lost),
                   lose_only=int(lost and not fixed),no_change_in_correctness=int(not fixed and not lost))
        assert not full or (fixed and lost)
    assert full==bool(out["locked_word_zero"] and out["locked_word_one"])
    assert out["flip"]==out["full"]+out["one"]+out["neither"]
    assert out["flip"]==out["single_ok"]+out["flip_both_wrong"]
    assert out["single_ok"]==sum(out[f] for f in ("fix_and_lose","fix_only","lose_only","no_change_in_correctness"))
    return out


def measurements(outcomes,gold):
    base=outcomes["B"]
    counts=one(base,outcomes["W"],gold)
    counts["original_correct"]=base.count(gold)
    for key in ("W","I","J"):
        pair=outcomes[key]
        diff=sum(x!=y for x,y in zip(base,pair,strict=True))
        fix=sum(x!=gold and y==gold for x,y in zip(base,pair,strict=True))
        lost=sum(x==gold and y!=gold for x,y in zip(base,pair,strict=True))
        assert diff>=fix+lost and pair.count(gold)==base.count(gold)+fix-lost
        counts.update({key+"_changed":diff,key+"_fixed":fix,key+"_lost":lost})
    return counts


def validate():
    for x,y,a,b in product(range(3),repeat=4):
        r=measurements(dict(B=(x,y),W=(a,b),I=(x,y),J=(b,a)),0)
        assert r["full"]==int(x!=y and (x,y)==(b,a))
        assert r["W_changed"]==int(x!=a)+int(y!=b)
        assert not r["I_changed"]
        assert r["flip"]+r["both_correct"]+r["stable_wrong"]==1
    assert one((1,0),(0,2),0)["fix_and_lose"]==1 and one((1,0),(0,2),0)["full"]==0
    assert one((1,0),(0,1),0)["full"]==1 and one((1,0),(0,1),0)["new_loss"]==0
    assert one((0,0),(1,0),0)["new_loss"]==1
    assert one((2,2),(0,0),0)["stable_gain"]==1


def partitions(raw):
    groups=defaultdict(dict)
    bank=d.bank()
    for r in raw:
        i,c,q,v,rev=[int(r[k]) for k in ("index","condition","q","state","r")]
        first=int(bank[i]["order"][0])
        if q==first:
            continue
        mask=8>>first
        key=(i,c,q,v&~mask,rev)
        bit=int(bool(v&mask))
        assert int(r["bits"][0])==bit and r["bits"]==cd.bits(bank[i],v)
        assert bit not in groups[key]
        groups[key][bit]={name:max(range(8),key=lambda j:float(r[name+str(j)])) for name in cd.ALTS}
    assert len(groups)==9216
    return groups


def summarize(groups):
    rows=defaultdict(Counter)
    examples={}
    bank=d.bank()
    for key in sorted(groups):
        i,c,q,start,r=key
        code,timing,order=d.GRID[c]
        first=int(bank[i]["order"][0])
        end=start|(8>>first)
        assert timing=="before" and q!=first and start!=end
        targets=[d.truth(bank[i],q,int(format(v,"04b")[q]),r) for v in (start,end)]
        assert targets[0]==targets[1]
        gold=targets[0]
        pair={k:tuple(groups[key][v][k] for v in (0,1)) for k in cd.ALTS}
        values=measurements(pair,gold)
        rows[code,r,i].update(values)
        for kind in ("full","neither","new_loss"):
            if values[kind] and (kind=="new_loss" or values["single_ok"]):
                examples.setdefault((code,r,kind),dict(code=code,r=r,kind=kind,index=i,
                    condition=c,order=order,q=q,first=first,state0=start,state1=end,gold=gold,
                    n0=pair["B"][0],n1=pair["B"][1],w0=pair["W"][0],w1=pair["W"][1]))
    totals=[]
    per_history=[]
    for code,r in product(d.WORDS,(0,1)):
        cnt=Counter()
        for i in range(48):
            data=rows[code,r,i]
            assert data["pairs"]==48
            cnt.update(data)
            per_history.append(dict(code=code,r=r,index=i,**data))
        assert cnt["pairs"]==2304 and cnt["flip"]+cnt["stable_wrong"]+cnt["both_correct"]==2304
        prevalence={k+"_histories":sum(rows[code,r,i][k]>0 for i in range(48))
                    for k in ("flip","full","single_ok","new_loss","fix_and_lose","fix_only")}
        totals.append(dict(code=code,r=r,histories=48,questions=4608,**cnt,**prevalence))
    return totals,per_history,[examples[k] for k in sorted(examples)]


def run(write):
    cs.verify()
    totals,history,cases=summarize(partitions(p.read_csv(p.OUT/"carrier_g2.csv")))
    base={(r["code"],int(r["r"])):r for r in p.read_csv(p.OUT/"carrier_g2_actions.csv") if r["method"]=="B"}
    for row in totals:
        ref=base[row["code"],row["r"]]
        # First-row peer pairs are a subset of the edges used by the action table.
        assert row["flip"]<=int(ref["flips"])<=row["flip"]+6912
        assert row["original_correct"]<=int(ref["correct"])<=row["original_correct"]+1536
    for suffix,rows in (("exchange",totals),("exchange_histories",history),("examples",cases)):
        raw=p.csv_bytes(rows) if rows else b"code,r,kind,index,condition,order,q,first,state0,state1,gold,n0,n1,w0,w1\n"
        p.export(p.OUT/("carrier_g2_"+suffix+".csv"),raw,write)
    print("Peer value exchange",[(r["code"],r["r"],r["flip"],r["full"],r["new_loss"]) for r in totals])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    op=ap.add_mutually_exclusive_group()
    op.add_argument("--self-test",action="store_true")
    op.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    validate()
    if args.self_test:
        print("All 81 three-color exchange controls passed")
    else:
        run(args.write)
