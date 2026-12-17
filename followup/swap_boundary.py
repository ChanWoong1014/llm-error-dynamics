"""Compare matched within-rule decision boundaries after value-position swaps.

This is descriptive. It reuses the native arm of the experiment and does not
combine the two rules or tasks as independent observations.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import ldexp
import re

import panel as p
import swap_stats as experiment
from transfer_rows import one


ARMS=("base","H","control")
DOM={"T":"location","S":"color"}
AVERAGES=("m","g","abs_m","u","v")


def key(record,domain):
    _,body,_,words=record
    intro,logic,a,b,verdict,ask=body.splitlines()
    names={}
    which={}
    for fact in (a,b):
        kind,noun,value=re.fullmatch(
            r"The (original|proposed) "+domain+r" of the (\w+) (?:was|is) (?:the )?(\w+)\.",fact).groups()
        names[kind]=noun
        which[kind]=words.index(value)
    assert len(names)==2 and len(set(names.values()))==1 and len(set(which.values()))==2
    question=re.match(r"What is the final "+domain+r" of the (\w+)\?",ask)[1]
    target,letter=re.fullmatch(r"Change for the (\w+): ([AB])\.",verdict).groups()
    assert target==question==names["original"] and len(words)==8
    roles=dict(re.findall(r"The label ([AB]) selects the (original|proposed) "+domain+r"\.",logic))
    assert set(roles)=={"A","B"} and set(roles.values())==set(names)
    return question,int(roles["A"]=="original"),roles[letter],which["original"],which["proposed"]


def unit(old,new,z0,z1):
    """Rows decoded from the request for the original and the requested proposal."""
    assert len(z0)==len(z1)==8 and old!=new
    a,b=([int(ldexp(x,149)) for x in z] for z in (z0,z1))
    x,y=a[new]-a[old],b[new]-b[old]
    # m,g,abs_m and u below are twice their values on the common 2^-149 scale.
    m,g=x+y,y-x
    u=g-abs(m)
    assert u==2*min(-x,y)
    rest=[i for i in range(8) if i not in (old,new)]
    gaps=[a[old]-max(a[i] for i in rest),b[new]-max(b[i] for i in rest)]
    v=2*min(gaps)
    pair=(a[old],-old)>(a[new],-new) and (b[new],-new)>(b[old],-old)
    outside=all(all((z[gold],-gold)>(z[k],-k) for k in rest)
                for z,gold in ((a,old),(b,new)))
    correct=(z0.index(max(z0)),z1.index(max(z1)))
    success=correct==(old,new)
    assert success==(pair and outside)
    assert u==0 or pair==(u>0)
    assert v==0 or outside==(v>0)
    assert min(u,v)==0 or success==(min(u,v)>0)
    return dict(m=m,g=g,abs_m=abs(m),u=u,v=v,pair=int(pair),blocked=int(pair and not outside),
                both=int(success),two_new=int(correct==(new,new)),two_old=int(correct==(old,old)),
                old=int(correct[0]==old),new=int(correct[1]==new),
                pair_tie=int(u==0),outer_tie=int(v==0))


def movements(old,new):
    plus=old["u"]<new["u"]
    minus=old["u"]>new["u"]
    return dict(n=1,**new,m_lower=int(new["m"]<old["m"]),abs_lower=int(new["abs_m"]<old["abs_m"]),
                u_up=int(plus),u_down=int(minus),
                short=int(plus and not new["pair"]),other=int(plus and new["blocked"]),
                enough=int(plus and new["both"]),worse_still_ok=int(minus and old["both"] and new["both"]),
                worse_lost=int(minus and old["both"] and not new["both"]),
                worse_was_ok=int(minus and old["both"]),
                fixed=int(not old["both"] and new["both"]),lost=int(old["both"] and not new["both"]),
                old_fixed=int(not old["old"] and new["old"]),new_fixed=int(not old["new"] and new["new"]),
                old_lost=int(old["old"] and not new["old"]),new_lost=int(old["new"] and not new["new"]))


def scores(h,domain,o,side,basic,views):
    # No inference runs here. Every vector is indexed by the text of its question.
    desc=experiment.d.inputs(h,o)[experiment.d.design()["native"][experiment.SIDES.index(side)]]
    order=defaultdict(dict)
    for j,prompt in enumerate(desc):
        name,rule,role,old,new=key(prompt,domain)
        assert name==h["names"][j//4] and [old,new]==list(map(int,h["colors"][2*(j//4):2*(j//4)+2]))
        batch=order[name,rule,old,new]
        assert role not in batch
        batch[role]=j
    assert len(order)==8
    for (name,rule,old,new),idx in order.items():
        before=None
        for arm in ARMS:
            vv=basic if arm=="base" else views[arm][0]
            now=unit(old,new,vv[idx["original"]],vv[idx["proposed"]])
            if before is None:
                before=now
            yield name,rule,arm,movements(before,now)


def build(tag):
    audit={}
    output=defaultdict(Counter)
    seen=set()
    for i,o,h,pair,side,basic,views in experiment.validate(tag,audit):
        if pair!="native":
            continue
        domain=DOM[side]
        for name,rule,arm,z in scores(h,domain,o,side,basic,views):
            event=(i,o,domain,name,rule,arm)
            assert event not in seen
            seen.add(event)
            output[side,arm,rule].update(z)
    assert len(seen)==384*2*3*2
    assert audit==json.loads((p.OUT/f"swap_{tag}_audit.json").read_bytes())
    records=[]
    for side,arm in product(DOM,ARMS):
        prev=one("swap.summary",tag,pair="native",side=side,arm=arm)
        totals=Counter()
        for r in (1,0):
            row=output[side,arm,r]
            src=output[side,"base",r]
            assert row["n"]==384
            assert row["both"]==row["pair"]-row["blocked"]==src["both"]+row["fixed"]-row["lost"]
            assert row["short"]+row["other"]+row["enough"]==row["u_up"]
            assert row["worse_still_ok"]+row["worse_lost"]==row["worse_was_ok"]
            for role in ("old","new"):
                assert src[role]+row[role+"_fixed"]-row[role+"_lost"]==row[role]
            if r==1:
                assert int(prev["raw_pair"])==row["both"]
            totals.update(row)
            body={k:(round(ldexp(x,-150)/384,10) if k in AVERAGES else x) for k,x in row.items()}
            records.append(dict(domain=DOM[side],arm=arm,rule=r,**body))
        for key0,target in (("m","a"),("g","d")):
            # The primary summary stores sums of a,d over objects. Average
            # just the two rule directions here, without dividing by 384 again.
            assert int(prev["units"])==384
            assert abs(ldexp(totals[key0],-151)-float(prev[target]))<1.e-7
        assert totals["old"]+totals["new"]==int(prev["raw"])
        assert totals["old_lost"]+totals["new_lost"]==int(prev["lost"])
        assert totals["old_fixed"]+totals["new_fixed"]==int(prev["fixed"])
    return records


def examples(tag):
    """Read three cases selected for illustration after inspecting Qwen."""
    wanted={(0,0,"calculator"):"short",(0,1,"passport"):"lost",(11,1,"jet"):"fixed"}
    shown=[]
    for i,o,h,pair,side,basic,views in experiment.validate(tag,{}):
        if (pair,side)!=("native","T"):
            continue
        for name,rule,arm,r in scores(h,"location",o,side,basic,views):
            key0=i,o,name
            if key0 not in wanted or not rule or arm=="control":
                continue
            if tag=="q15" and arm=="H":
                assert r[wanted[key0]]==1
            text=experiment.d.inputs(h,o)[experiment.d.design()["native"][0]]
            question=[x for x in text if key(x,"location")[:3]==(name,1,"original")]
            assert len(question)==1
            body=question[0][1]
            _,_,_,old,new=key(question[0],"location")
            words=question[0][3]
            shown.append(dict(index=i,order=o,object=name,old=words[old],new=words[new],
                         rule=body.splitlines()[1],arm=arm,old_hit=r["old"],new_hit=r["new"],
                         **{k:round(ldexp(r[k],-150),6) for k in AVERAGES}))
    assert len(shown)==6
    return shown


def test():
    for old,new in product(range(8),repeat=2):
        if old==new:
            continue
        for x,y in product(range(-2,3),repeat=2):
            a=[-9]*8
            b=[-9]*8
            a[old]=b[old]=0
            a[new]=x
            b[new]=y
            before=unit(old,new,a,b)
            yes=(x<0 or (x==0 and old<new)) and (y>0 or (y==0 and new<old))
            assert before["both"]==int(yes)
            a[(set(range(8))-{old,new}).pop()]=8
            blocked=unit(old,new,a,b)
            assert blocked["both"]==0 and blocked["pair"]==int(yes)
            assert movements(before,blocked)["lost"]==int(yes)
    h=experiment.d.u.c.bank()[0]
    for o in (0,1):
        for j,domain in zip(experiment.d.design()["native"],DOM.values(),strict=True):
            actual=[key(x,domain)[1:3] for x in experiment.d.inputs(h,o)[j]]
            assert actual==[(0,"original"),(0,"proposed"),(1,"proposed"),(1,"original")]*4


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("g2","q15","test"))
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--write",action="store_true")
    group.add_argument("--examples",action="store_true")
    args=ap.parse_args()
    test()
    if args.examples and args.tag=="test":
        ap.error("Select a model to inspect examples")
    if args.examples:
        print(json.dumps(examples(args.tag),ensure_ascii=False,indent=2))
    elif args.tag!="test":
        tables=build(args.tag)
        p.export(p.OUT/f"swap_{args.tag}_boundary.csv",p.csv_bytes(tables),args.write)
        print(args.tag,"verified both rule directions for",len(tables),"sets of 384 matched questions")
