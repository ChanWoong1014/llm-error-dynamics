"""A finite 3-bit design for nuisance labels, separate from any model or gold data.

x is a 4-bit integer in displayed row order, highest bit first. The shortened
masks are also big endian, in displayed order with the anchor omitted.
"""
from itertools import combinations,product
from math import fsum,isclose
from collections import Counter
import cancellation_core as cc

BASE=tuple(cc.ARMS)
QUADS=tuple((0,)+v for v in combinations(range(1,8),3))
EVEN=(0,3,5,6)
ODD=(1,2,4,7)
PAIR=(0,7)
FULL=tuple(range(8))
FLIP=tuple(tuple(sum(bit for bit,mask in zip(cc.BITS[:i]+cc.BITS[i+1:],(4,2,1))
                     if mask&m) for m in FULL) for i in range(4))
SIGN=tuple(tuple((-1)**((k&x).bit_count()) for x in FULL) for k in FULL)
# Each cell of this map is a list of indices, never a true answer or a score.
MOVES={(i,x):tuple(x^mask for mask in FLIP[i]) for i,x in product(range(4),range(16))}


def pattern(group):
    return "".join(str(t) for t in group)


def category(group):
    assert group in QUADS
    union=group[1]|group[2]|group[3]
    if group==EVEN:
        return "even"
    if union!=7:
        return "face"
    if all(7-x in group for x in group):
        return "paired"
    return "other"


def mul(group,k):
    return sum(SIGN[k][x] for x in group)/len(group)


def properties():
    result=[]
    for g in QUADS:
        record=dict(pattern=pattern(g),family=category(g))
        for k in FULL[1:]:
            record["k"+str(k)]=mul(g,k)
        result.append(record)
    assert Counter(r["family"] for r in result)==dict(even=1,face=3,paired=3,other=28)
    return result


def level(table,where,x):
    """One query. No variation of the fixed label within this list."""
    anchor=cc.BITS[where]
    same=15 if x&anchor else 0
    other=(same^(15^anchor))
    moved=MOVES[where,x]
    return dict(pair=cc.mean(table[x],table[moved[7]]),
                even=cc.mean(*(table[moved[m]] for m in EVEN)),
                full=cc.mean(*(table[u] for u in moved)),
                agree=table[same],disagree=table[other],ends=cc.mean(table[same],table[other]))


def estimated_scores(table,where,x,quads=True):
    """Run on the original prompt and its variants. The reference row is NOT an input."""
    result={"one":table[x],**level(table,where,x)}
    if quads:
        pool=[table[u] for u in MOVES[where,x]]
        for g in QUADS:
            result[pattern(g)]=cc.mean(*(pool[j] for j in g))
        assert result[pattern(EVEN)]==result["even"]
    advanced=MOVES[(where+1)%4,x]
    result["shift"]=cc.mean(*(table[advanced[m]] for m in EVEN))
    return result


def coeff(values,k):
    return tuple(fsum(a*b for a,b in zip(col,SIGN[k],strict=True))/8
                 for col in zip(*values,strict=True))


def energy(table,site,bit):
    """Decompose actual variation, conditioning on the true row and value.

    For every point the reconstructed vector, the pair, the quartet and the
    full average must agree with direct means. These are score identities.
    """
    root=cc.BITS[site]*bit
    grid=MOVES[site,root]
    values=[cc.center(table[u]) for u in grid]
    coef=[coeff(values,k) for k in FULL]
    effects=[cc.dot(v,v) for v in coef]
    sums=[sum(effects[k] for k in FULL if k.bit_count()==r) for r in range(4)]
    grand=cc.mean(*values)
    truth=fsum(cc.dot(d,d) for d in (cc.diff(v,grand) for v in values))/8
    close=lambda a,b:isclose(a,b,rel_tol=1.e-9,abs_tol=1.e-9)
    assert close(truth,sum(sums[1:]))
    filters=((0,),PAIR,EVEN,FULL)
    for group,orders in zip(filters,((0,1,2,3),(0,2),(0,3),(0,))):
        assert all(mul(group,k)==int(k.bit_count() in orders) for k in FULL)
        for x in FULL:
            direct=cc.mean(*(values[x^m] for m in group))
            keep=[k for k in FULL if k.bit_count() in orders]
            expected=tuple(fsum(SIGN[k][x]*coef[k][c] for k in keep) for c in range(8))
            assert all(close(a,b) for a,b in zip(direct,expected,strict=True))
    return dict(groups=1,total=truth,degree1=sums[1],degree2=sums[2],degree3=sums[3],
                **{"k"+str(k):effects[k] for k in FULL[1:]})


def material(data,h,i,c,o):
    """Convert the natural object and status indices to physical locations."""
    positions=range(4)
    states=range(16)
    rows={(site,cc.physical(h,v)):data[i,c,o,int(h["order"][site]),v]
          for site,v in product(positions,states)}
    early={key:cc.top(e) for key,(_,e) in rows.items()}
    stacks={(m,site):tuple(rows[site,x][0][k] for x in states)
            for m,k in cc.ARMS.items() for site in positions}
    return stacks,early


def predictions(stacks,early,quads=True):
    """Apply each mask with the SAME rule across all states and questions."""
    from collections import defaultdict
    out=defaultdict(dict)
    for (m,site),table in stacks.items():
        for x in range(16):
            where=early[site,x]
            for suffix,z in estimated_scores(table,where,x,quads).items():
                out[m if suffix=="one" else m+"_"+suffix][site,x]=z
    return out


def labels(stacks,early):
    """Oracle anchor comparison, separate from the estimated policies."""
    from collections import defaultdict
    out=defaultdict(dict)
    for (m,site),table in stacks.items():
        for x in range(16):
            for key,z in level(table,site,x).items():
                out[m+"_known_"+key][site,x]=z
    return out


def effect_summary(stacks,early):
    z={}
    for m in BASE:
        total=Counter()
        for site in range(4):
            table=stacks[m,site]
            for bit in (0,1):
                total.update(energy(table,site,bit))
        z[m]=total
    return z


def coarse_bounds(scores,gold,tol=.1):
    """Conservative bounds for answers and 8-answer edits if any top-tol color is allowed."""
    lo={}
    hi={}
    for key,z in scores.items():
        a=gold[key]
        rival=max(t for j,t in enumerate(z) if j!=a)
        lo[key]=int(z[a]-rival>tol)
        hi[key]=int(max(z)-z[a]<=tol)
    r={}
    for name,ok in (("low",lo),("high",hi)):
        solved={x:all(ok[site,x] for site in range(4)) for x in range(16)}
        r["edits_"+name]=sum(solved[x] and solved[y] for x,y,_ in cc.EDGES)
        r["correct_"+name]=sum(ok.values())
    return r


def counts(out,early,gold,strict):
    """Separate a true reduction of errors from a constant but wrong prediction."""
    pred={m:{k:cc.top(z) for k,z in values.items()} for m,values in out.items()}
    hit={k:early[k]==k[0] for k in early}
    base,ref=pred["B"],pred["F"]
    rows={}
    for name,a in pred.items():
        z=cc.measure(a,gold,base)
        z["ties"]=sum(v.count(max(v))>1 for v in out[name].values())
        z["hits"]=sum(hit.values())
        z["right_hit"]=sum(hit[k] and a[k]==g for k,g in gold.items())
        z["right_miss"]=z["correct"]-z["right_hit"]
        z["vs_F_fix"]=sum(a[k]==g!=ref[k] for k,g in gold.items())
        z["vs_F_lose"]=sum(a[k]!=g==ref[k] for k,g in gold.items())
        z["vs_F_loss_miss"]=sum(not hit[k] and a[k]!=g==ref[k] for k,g in gold.items())
        assert z["correct"]==sum(ref[k]==g for k,g in gold.items())+z["vs_F_fix"]-z["vs_F_lose"]
        if name.endswith(("_known_full","_known_agree","_known_disagree","_known_ends")):
            assert z["switch"]==0
        if strict:
            z.update(coarse_bounds(out[name],gold))
            for key in ("edits","correct"):
                assert z[key+"_low"]<=z[key]<=z[key+"_high"]
        rows[name]=z
    return rows
