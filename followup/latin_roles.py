"""Post hoc movement of the two diagonals under a wording change (V3-48).

The input unit is a distinct, exact-object short prompt. Mixed scores do
not represent activations of a new model or intervened forward pass.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product
from math import fsum,isfinite,sqrt

import latin
import panel as p
import three_data as d
import three_stats as s
import three_text as t
from paired48 import effect
from shift import emit


SCALES=("raw","unit")
NAMES=("f00","f01","f10","f11")
CONTRASTS=("drop","p","q","p_minus_q")


def split(values):
    """Transform the 3 x 3 grid independently of the canned predictions."""
    out=latin.identity(values)
    for j,z in enumerate(zip(*values,strict=True)):
        a=fsum(z[3*u+v] for u,v in product(range(3),repeat=2) if (u+v)%3==0)
        b=fsum(z[3*u+v] for u,v in product(range(3),repeat=2) if (u-v)%3==0)
        assert isfinite(a) and isfinite(b)
        assert abs(3*a-fsum(z)-out["P"][j])<1e-9
        assert abs(3*b-fsum(z)-out["Q"][j])<1e-9
    mu=fsum(out["I"])/9
    out["length"]=sqrt(fsum((v-mu)**2 for v in out["I"]))
    return out


def answer(z,w,scale):
    """Mix the P scores of z and Q scores of w. No answers or roles supplied."""
    assert scale in SCALES
    def norm(r):
        return (r["length"] or 1.0) if scale=="unit" else 1.0
    a,b=norm(z),norm(w)
    v=[x/a+y/b for x,y in zip(z["P"],w["Q"],strict=True)]
    assert len(v)==9 and all(isfinite(x) for x in v)
    j=t.best(v)
    if z is w:
        assert j==t.best(z["I"])
    return j,int(v.count(v[j])>1)


def exact(h,dom,form,tabs,refs):
    """Use one prompt per target, rule and target label, check all 9 copies."""
    full={pi:d.build(h,dom,form,pi) for pi in tabs}
    lookup=s.indexed(full,tabs)
    result={}
    distinct=set()
    for pi,q,b in product(tabs,d.XYZ,d.XYZ):
        copies=[x for x,state in enumerate(d.STATES) if state[q]==b]
        assert len(copies)==9
        records=[full[pi][q*27+x] for x in copies]
        text,={t.cut(r,t.literal(r))[1] for r in records}
        assert text not in distinct
        distinct.add(text)
        base=records[0]
        group=[r[1] for r in t.grid(base,t.literal(base))]
        assert group[0]==text and len(set(group))==9
        z=split([lookup[k] for k in group])
        ref=refs[pi]
        role=d.PERMS[pi][b]
        actual=h["values"][3*q+role]
        assert latin.category(text)[1]==d.ROLES[role]
        assert all(int(ref["W_I"][q*27+x])==t.best(z["I"]) and
                   int(ref["gold"][q*27+x])==actual for x in copies)
        result[pi,q,b]=(text,z)
    assert len(result)==54
    return result


def loss(row):
    a,b,c,d0=(row[n] for n in NAMES)
    # Symmetrize the two paths; dp + dq = drop, dp - dq = f01 - f10.
    dp=(a-c+b-d0)/2
    dq=(a-b+c-d0)/2
    assert dp+dq==a-d0 and dp-dq==b-c
    return dict(drop=a-d0,p=dp,q=dq,p_minus_q=b-c)


def wording(text):
    lines=text.splitlines()
    mapping=dict(zip(d.ROLES,d.ALIAS,strict=True))
    for i in (2,3,4):
        words=lines[i].split(" ")
        words[1]=mapping[words[1]]
        lines[i]=" ".join(words)
    return chr(10).join(lines)


def classify(hist,byrole,h,dom,i,pair):
    a,b=pair["same"],pair["alias"]
    assert set(a)==set(b)
    for (pi,q,label),(txt,shared) in a.items():
        new,alias=b[pi,q,label]
        assert new==wording(txt)
        role=d.PERMS[pi][label]
        options=h["values"][q*3:q*3+3]
        target=options[role]
        for scale in SCALES:
            row=hist[i,dom,scale]
            row["n"]+=1
            row["zero"]+=int(shared["length"]==0)+int(alias["length"]==0)
            picks=[]
            for name,(x,y) in zip(NAMES,product((shared,alias),repeat=2),strict=True):
                k,tie=answer(x,y,scale)
                row[name]+=int(k==target)
                row[name+"_ties"]+=tie
                picks.append(k)
            if scale=="raw":
                r=byrole[dom,d.ROLES[role]]
                old,now=picks[0],picks[-1]
                r.update(n=1,before=int(old==target),after=int(now==target),
                         fixed=int(old!=target==now),lost=int(old==target!=now))
                for prefix,u in (("old",old),("new",now)):
                    cat=d.ROLES[options.index(u)] if u in options else "other"
                    r[prefix+"_"+cat]+=1


def build(tag):
    bank=d.bank()
    audit={}
    pending={}
    hist=defaultdict(Counter)
    byrole=defaultdict(Counter)
    refs={(int(v["index"]),v["domain"],v["form"],int(v["mapping"])):v
          for v in p.read_csv(p.OUT/f"three_{tag}_predictions.csv")}
    assert len(refs)==len(d.JOBS)
    for (i,dom,form),tabs in s.read(tag,audit):
        block={pi:refs.pop((i,dom,form,pi)) for pi in tabs}
        pending[form]=exact(bank[i],dom,form,tabs,block)
        if form=="alias":
            classify(hist,byrole,bank[i],dom,i,pending)
            pending={}
    assert not refs and not pending and len(hist)==192 and len(byrole)==6
    for (dom,role),r in byrole.items():
        assert r["n"]==864 and r["after"]==r["before"]+r["fixed"]-r["lost"]
        for prefix,key in (("old","before"),("new","after")):
            for name in (*d.ROLES,"other"):
                r.setdefault(prefix+"_"+name,0)
            assert r[prefix+"_"+role]==r[key]
            assert sum(r[prefix+"_"+name] for name in (*d.ROLES,"other"))==r["n"]
    total=defaultdict(Counter)
    for (i,dom,scale),r in hist.items():
        assert r["n"]==54
        assert all(r[k]==hist[i,dom,"raw"][k] for k in ("f00","f11"))
        total[dom,scale].update(r)
    reference={(v["domain"],v["form"]):int(v["correct"]) for v in
               p.read_csv(p.OUT/f"three_{tag}_summary.csv") if v["method"]=="W_I"}
    intervals=[]
    for (dom,scale),r in total.items():
        assert r["n"]==2592
        assert 9*r["f00"]==reference[dom,"same"] and 9*r["f11"]==reference[dom,"alias"]
        assert all(sum(v[f] for (k,_),v in byrole.items() if k==dom)==r[m]
                   for f,m in (("before","f00"),("after","f11")))
        checks=[]
        for metric in CONTRASTS:
            x=effect(s.SEED,[100*loss(hist[i,dom,scale])[metric]/54 for i in range(48)])
            assert abs(x["change"]-100*loss(r)[metric]/2592)<1e-8
            if metric!="q":
                checks.append(x["low"]>0)
            intervals.append(dict(domain=dom,scale=scale,metric=metric,**x))
        r["meets"]=int(all(checks))
    return dict(mix=emit(total,("domain","scale")),roles=emit(byrole,("domain","role")),
                mix_intervals=intervals,mix_histories=emit(hist,("index","domain","scale")))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    for name,rows in build(a.tag).items():
        p.export(p.OUT/f"latin_{a.tag}_{name}.csv",p.csv_bytes(rows),a.write)
    print(a.tag,"verified paired V3-48 wording decomposition and exact-object reference predictions")
