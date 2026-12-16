"""V96 descriptive boundaries, failed fusions and structural stability."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json

import panel as p
import cross_data as c
import cross_read as cr
import cross_stats as cs
import cross_text as ct
from shift import emit,EDGES

K=("domain","code","rule")
S=("code","rule")
FATES=("both","reversed","same_old","same_new")


def threshold(old,new,a,b):
    """Read the same question under labels requiring old (a) and new (b)."""
    d0=a[new]-a[old]
    d1=b[new]-b[old]
    mid=(d0+d1)/2
    gain=(d1-d0)/2
    pair=lambda z:max(sorted((old,new)),key=z.__getitem__)
    fates={(old,new):"both",(new,old):"reversed",(old,old):"same_old",(new,new):"same_new"}
    name=fates[pair(a),pair(b)]
    if gain!=abs(mid):
        assert (name=="both")==(gain>abs(mid))
    if gain>0 and mid>gain:
        assert name=="same_new"
    if gain>0 and -mid>gain:
        assert name=="same_old"
    strict=int((ct.best(a),ct.best(b))==(old,new))
    assert not strict or name=="both"
    row=Counter(n=1,mid=mid,abs_mid=abs(mid),gain=gain,margin=gain-abs(mid),
                nonpositive=int(gain<=0),boundary=int(gain==abs(mid)),
                tied=int(d0==0 or d1==0),above=int(gain>abs(mid)),
                positive_new=int(gain>0 and mid>gain),positive_old=int(gain>0 and -mid>gain),
                strict=strict,pair_out=int(not strict and name=="both"))
    row.update({f:int(f==name) for f in FATES})
    return row


def units(h,table,r,o,q):
    old,new=map(int,h["colors"][2*q:2*q+2])
    site=h["order"].index(str(q))
    # Under the first-mark-keeps rule, a 1 bit keeps the original. Reverse for r=0.
    assert c.d.target(h,q,r*15,r)==old and c.d.target(h,q,(1-r)*15,r)==new
    a,b,y,z=cr.short(table,r,o,q,site,r)
    v=threshold(old,new,a,b)
    delta=ct.difference((a,b,y,z))
    rev=ct.difference((b,a,z,y))
    assert all(x==-w for x,w in zip(delta,rev))
    m=threshold(old,new,delta,rev)
    assert m["abs_mid"]==0
    for k in ("strict","both","gain","reversed","tied","pair_out","nonpositive"):
        v["X_"+k]=m[k]
    return v


def joint(color,room):
    z=Counter(n=1,only_color=int(color["strict"] and not room["strict"]),
            only_location=int(room["strict"] and not color["strict"]),
            both=int(room["strict"] and color["strict"]),
            none=int(not room["strict"] and not color["strict"]))
    for mg,gg,k in ((color,color,"color"),(room,room,"location"),
                    (color,room,"color_m_room_g"),(room,color,"room_m_color_g")):
        z[k]=int(gg["gain"]>mg["abs_mid"])
        z[k+"_boundary"]=int(gg["gain"]==mg["abs_mid"])
    return z


def scan(h,tab,r,o,record):
    counters=Counter()
    stable=Counter()
    def stored(k,q,x):
        return int(record[k][16*q+x])
    picked={}
    for q,x in c.POINTS:
        best=ct.best
        idx=q*16+x
        old=best(tab["R_last_label"][idx])
        new=best(tab["N_noun_colon"][idx])
        truth=h["order"].index(str(q))
        flags=c.d.flags(h,x)
        gold=c.d.target(h,q,x,r)
        f=tab["F"][idx]
        def merge(j):
            u=tab["U"][(4*q+j)*2+int(flags[j])]
            return best([s+t for s,t in zip(u,f,strict=True)])
        j,n,w=map(merge,(old,new,truth))
        assert all(stored(k,q,x)==v for k,v in
            (("J",j),("N_J",n),("W_J",w),("F",best(f)),("gold",gold)))
        pick=int(h["order"][old])
        options=list(map(int,h["colors"][2*pick:2*pick+2]))
        assert (pick==q)==(gold in options)
        hitF=best(f)==gold
        loss=hitF and j!=gold
        miss=old!=truth
        counters.update(dict(n=1,R_right=int(not miss),N_right=int(new==truth),
            F=int(hitF),J=int(j==gold),N_J=int(n==gold),W_J=int(w==gold),
            J_gain=int(not hitF and j==gold),J_loss=int(loss),
            wrong_R_gain=int(miss and not hitF and j==gold),
            wrong_R_loss=int(miss and loss),
            wrong_R_own=int(miss and loss and j in options),
            wrong_R_N_rescue=int(miss and loss and n==gold),
            wrong_R_W_rescue=int(miss and loss and w==gold),
            right_R_gain=int(not miss and not hitF and j==gold),
            right_R_loss=int(not miss and loss),
            N_J_gain=int(j!=gold and n==gold),N_J_loss=int(j==gold and n!=gold)))
        picked[q,x]=new
    for x,y,changed in EDGES:
        for q in range(4):
            if q==changed:
                continue
            same=picked[q,x]==picked[q,y]
            frozen=same and int(h["order"][picked[q,x]])!=changed
            ux=stored("N_U",q,x)!=stored("N_U",q,y)
            xx=stored("N_X",q,x)!=stored("N_X",q,y)
            assert not frozen or not (ux or xx)
            stable.update(dict(n=1,frozen=int(frozen),route_changed=int(not same),
                fixed_wrong_edited=int(same and not frozen),U_switch=int(ux),X_switch=int(xx),
                X_route=int(xx and not same),X_edited=int(xx and same)))
    assert (counters["n"],stable["n"])==(64,96)
    assert counters["J"]==counters["F"]+counters["J_gain"]-counters["J_loss"]
    assert counters["N_J"]==counters["J"]+counters["N_J_gain"]-counters["N_J_loss"]
    return counters,stable


def normalize(rows):
    for z in rows:
        for k in ("mid","abs_mid","gain","margin","X_gain"):
            z[k]=round(z[k]/z["n"],7)
    return rows


def compute(tag):
    pred={(int(row["index"]),row["domain"],row["code"],int(row["rule"]),int(row["order"])):row
          for row in p.read_csv(p.OUT/f"cross_{tag}_predictions.csv")}
    assert len(pred)==1536
    audit={}
    bank=c.bank()
    numbers=defaultdict(Counter)
    damage=defaultdict(Counter)
    checks=defaultdict(Counter)
    paired=defaultdict(Counter)
    detail={}
    for (i,dom,code),tables in cr.load(tag,audit):
        h=bank[i]
        for (r,o),tab in tables.items():
            key=dom,code,r
            rows,edge=scan(h,tab,r,o,pred.pop((i,dom,code,r,o)))
            damage[key].update(rows)
            checks[key].update(edge)
            for q in range(4):
                v=units(h,tables,r,o,q)
                detail[i,dom,code,r,o,q]=v
                numbers[key].update(v)
    assert cs.audit_metadata(audit)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes()) and not pred
    for i,(code,r),o,q in product(range(96),product(("ab","ar"),(1,0)),range(2),range(4)):
        v=joint(*(detail[i,dom,code,r,o,q] for dom in c.bd.DOMAINS))
        paired[code,r].update(v)
    for dom,code,r in c.SCOPES:
        z=numbers[dom,code,r]
        assert z["n"]==sum(z[q] for q in FATES)==768
        assert z["both"]==z["strict"]+z["pair_out"]
        f=paired[code,r]
        assert f["both"]+f["only_"+dom]==z["strict"]
        assert f["both"]+f["only_location"]+f["only_color"]+f["none"]==f["n"]==768
        assert z["above"]==f[dom]
        a=checks[dom,code,r]
        assert a["n"]==a["frozen"]+a["route_changed"]+a["fixed_wrong_edited"]==18432
    for row in p.read_csv(p.OUT/f"cross_{tag}_summary.csv"):
        key=row["domain"],row["code"],int(row["rule"])
        method=row["method"]
        if method in ("J","F","N_J","W_J"):
            assert damage[key][method]==int(row["correct"])
        if method in ("N_X","N_U"):
            assert checks[key][method[-1]+"_switch"]==int(row["switch"])
    return dict(boundary=normalize(emit(numbers,K)),joint=emit(paired,S),loss=emit(damage,K),
                edges=emit(checks,K),units=emit(detail,("index",*K,"order","q")))


def test():
    for u,v in product(range(-3,4),repeat=2):
        for a,b in ((0,1),(1,0)):
            s=[0,0]
            s[b]=u
            t=[0,0]
            t[b]=v
            z=threshold(a,b,s,t)
            assert z["both"]==int((u<0 or (u==0 and a<b)) and (v>0 or (v==0 and b<a)))
            w=threshold(a,b,[*s,5],[*t,5])
            assert w["strict"]==0 and w["pair_out"]==z["both"]


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=c.bd.TAGS)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    test()
    for key,rows in compute(a.tag).items():
        p.export(p.OUT/f"limits_{a.tag}_{key}.csv",p.csv_bytes(rows),a.write)
    print(a.tag,"role boundary and fusion accounting verified")
