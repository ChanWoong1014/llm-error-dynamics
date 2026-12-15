"""History pairing, frozen H96 contrasts and decision rules. Offline only."""
from functools import lru_cache
from itertools import product
from operator import itemgetter
from math import fsum
import random

SEED=901223
REPS=20000
DEN=dict(edits="edges",correct="questions",switch="unrelated",first_switch="peers",
         fixed="questions",lost="questions",own_both="edges")
MAIN=("edits","correct","switch")
OTHER=("B","F","C","TB","TC","Two","Mean56","F4","Pair","Full","Opp","All",
       "Six","One","Unit","Shift","Known","OneKnown","UnitKnown")
PATHS=("M","F","T")


@lru_cache(maxsize=2)
def draws(size):
    assert size in (16,48)
    g=random.Random(SEED)
    return tuple(itemgetter(*(g.choices(range(size),k=size)+g.choices(range(size,size*2),k=size)))
                 for _ in range(REPS))


@lru_cache(maxsize=1024)
def interval(sequence):
    assert len(sequence) in (32,96)
    if min(sequence)==max(sequence):
        return (fsum(sequence),)*3
    sample=sorted(fsum(draw(sequence)) for draw in draws(len(sequence)//2))
    return fsum(sequence),sample[500],sample[19500]


def effect(seq,den,robust=False):
    assert len(seq)==96 and den>0
    value,low,high=interval(tuple(seq))
    lo=hi=""
    if robust:
        v,l,h=interval(tuple(fsum(seq[k:k+3]) for k in range(0,len(seq),3)))
        assert abs(v-value)<1.e-8
        lo,hi=l*100/den,h*100/den
    return dict(histories=len(seq),denominator=den,delta=value,pp=value*100/den,
                low=low*100/den,high=high*100/den,cycle_low=lo,cycle_high=hi,
                positive=sum(v>0 for v in seq),negative=sum(v<0 for v in seq),
                bank0=fsum(seq[:48])*200/den,bank1=fsum(seq[48:])*200/den)


def specs(branch):
    for base in OTHER:
        metrics=tuple(DEN) if base in ("B","F","TB","TC") else MAIN
        yield "T-"+base,{"T":1,base:-1},metrics,base in ("B","F")
    for x,y in (("F","B"),("C","B"),("TB","B"),("TC","C"),("F","C"),("F4","B4"),("F4","C4")):
        yield x+"-"+y,{x:1,y:-1},MAIN,False
    if branch:
        metrics=(*MAIN,"first_switch","lost","fixed")
        for x,y in (("M","B"),("Z1","B"),("Z1","K"),("K","B"),("M","Z1"),("T","M")):
            yield x+"-"+y,{x:1,y:-1},metrics,x=="M" and y=="B"
        for a in PATHS:
            z,u,v=[a+"_"+k for k in ("direct","attn","mlp")]
            baseline="TB" if a=="T" else "B"
            for first,second in ((a,z),(z,baseline),(u,z),(v,z),(a,u),(a,v)):
                yield first+"-"+second,{first:1,second:-1},metrics,first==a and second==z
            # Both introduction orders, keeping the interaction as a separate contrast.
            yield a+"_attn_avg",{u:.5,z:-.5,a:.5,v:-.5},metrics,False
            yield a+"_mlp_avg",{v:.5,z:-.5,a:.5,u:-.5},metrics,False
            yield a+"_interaction",{a:1,u:-1,v:-1,z:1},metrics,False


def paired(hist,branch):
    rows=[]
    index={}
    for name,weights,metrics,robust in specs(branch):
        assert sum(weights.values())==0
        for key in metrics:
            seq=[fsum(w*hist[i,m][key] for m,w in weights.items()) for i in range(96)]
            denom=sum(hist[i,"B"][DEN[key]] for i in range(96))
            stat=effect(seq,denom,robust)
            orders=[fsum(w*hist[i,m][key+f"_o{o}"] for i in range(96) for m,w in weights.items())*200/denom
                    for o in range(2)]
            assert abs(sum(orders)/2-stat["pp"])<1.e-9
            assert (name,key) not in index
            index[name,key]=stat["delta"]
            rows.append(dict(contrast=name,metric=key,**stat,order0=orders[0],order1=orders[1]))
    if branch:
        for a,key in product(PATHS,(*MAIN,"first_switch","lost","fixed")):
            assert index[a+"_attn_avg",key]+index[a+"_mlp_avg",key]==index[a+"-"+a+"_direct",key]
    return rows


def verdict(rows,branch):
    lookup={(r["contrast"],r["metric"]):r for r in rows}
    def up(name,metric="edits"):
        return lookup[name,metric]["low"]>0
    def down(name,metric="switch"):
        return lookup[name,metric]["high"]<0
    def joint(name):
        return up(name) and up(name,"correct") and down(name)
    result=dict(joint_F=joint("T-F"),joint_B=joint("T-B"),
                balanced_vs_mean=up("T-Mean56"),balanced_vs_symmetric=up("T-Two"),
                balanced_joint=up("T-Mean56") and up("T-Two"),
                added_to_BC=up("T-TB") and up("T-TC"))
    if branch:
        result.update(first_three=all(up(k,"first_switch") for k in ("M-B","Z1-B","Z1-K")),
                      direct_switch=up("M_direct-B","first_switch"),
                      downstream_switch=up("M-B","first_switch") and up("M-M_direct","first_switch"),
                      downstream_F=up("F-F_direct"),downstream_T=up("T-T_direct"))
    return result
