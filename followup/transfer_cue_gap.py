"""Why can an answer prefix harm X even when the intended two words stay ordered?

Post hoc on the same V96 cue trials. All 21 variants are retained. No model execution.
"""
import argparse
from collections import Counter,defaultdict
import json
from math import fsum

import cue_stats as cs
import transfer_fact_roles as roles
from transfer_gap import radius
from transfer_rescue import component
from transfer_rows import one
import panel as p


SHIFT=("h_only","R_only","either","both","mixed_tie","endpoint_tie")


def score(matrix,a,b):
    # The role order must be read from the prompts first, including when facts use colons.
    x=[fsum((v,w,-u,-y))*.25 for u,v,w,y in zip(*matrix,strict=True)]
    r=radius(x,a,b)
    rival=tuple(max(range(8),key=lambda j:sign*x[j]) for sign in (-1,1))
    two=tuple(max(sorted((a,b)),key=lambda j:sign*x[j]) for sign in (-1,1))
    # Re-evaluate all four neighbours from the candidate's own perspective.
    for cell,gold in enumerate((a,b,b,a)):
        def key(j):
            return fsum(matrix[cell^k][j]*s for k,s in enumerate((1,-1,-1,1)))
        assert max(range(8),key=key)==rival[gold==b]
        assert max(sorted((a,b)),key=key)==two[gold==b]
    assert r["hits"]==sum(x==y for x,y in zip(rival,(a,b),strict=True))
    assert int(two==(a,b))==int(r["h"]>0)
    return r,rival,two


def read(tag):
    audit={}
    for (i,dom,o),h,matrices,_ in cs.read(tag,audit):
        arms=cs.u.trials(h,dom,o)
        for name,(z,_) in matrices.items():
            prompts=arms[name]
            roles.read_roles(prompts)
            for q in range(4):
                a,b=map(int,h["colors"][2*q:2*q+2])
                for _,body,_,words in prompts[4*q:4*q+4]:
                    cells={line.split()[1]:words.index(line.split()[-1][:-1]) for line in body.splitlines()[2:4]}
                    assert cells==dict(original=a,proposed=b)
                data=score(z[q*4:q*4+4],a,b)
                yield (dom,i,o,q),name,(a,b,tuple(words)),data
    assert audit==json.loads((p.OUT/f"cue_{tag}_audit.json").read_bytes())


def part(group,variant):
    total=Counter()
    outside=defaultdict(Counter)
    hist=defaultdict(Counter)
    for (i,o,q),(ids,arms) in group.items():
        a,b,palette=ids
        old,orig,_=arms[cs.u.BASE]
        new,choice,two=arms[variant]
        total.update(units=1,h=new["h"],R=new["R"],gap=new["gap"],
             both=new["both"],positive=int(new["h"]>0),hits=new["hits"],tie=new["tie"])
        for k in ("h","R","gap","both","hits"):
            hist[i][k]+=new[k]-old[k]
        if new["both"]!=old["both"]:
            kind="gain" if new["both"] else "loss"
            total[kind]+=1
            total[kind+"_"+component(old,new)]+=1
        total["A" if o==0 else "B"]+=new["both"]
        for word in range(8):
            if word not in (a,b):
                outside[palette[word]]["opportunities"]+=4
        for idx,(role,ans) in enumerate((("old",a),("new",b))):
            winner=choice[idx]
            total["masked"]+=2*int(two[idx]==ans)
            total["correct"]+=2*int(winner==ans)
            total["fixed"]+=2*int(winner==ans and orig[idx]!=ans)
            total["lost"]+=2*int(winner!=ans and orig[idx]==ans)
            if winner not in (a,b):
                total["outside"]+=2
                outside[palette[winner]][role]+=2
                outside[palette[winner]]["A" if o==0 else "B"]+=2
                outside[palette[winner]]["total"]+=2
            elif winner!=ans:
                total["opposite"]+=2
    assert total["units"]==384 and total["both"]==total["A"]+total["B"]
    assert total["hits"]*2==total["correct"]==1536-total["opposite"]-total["outside"]
    assert total["correct"]<=total["masked"]<=1536
    assert len(outside)==8 and sum(z["total"] for z in outside.values())==total["outside"]
    assert len(hist)==48 and all(z["opportunities"]==1152 for z in outside.values())
    assert all(z["total"]==z["old"]+z["new"]==z["A"]+z["B"] for z in outside.values())
    for kind in ("gain","loss"):
        assert total[kind]==sum(total[kind+"_"+v] for v in SHIFT)
    return total,outside,hist


def build(tag):
    data=defaultdict(dict)
    for (dom,i,o,q),variant,ids,value in read(tag):
        earlier,arms=data[dom].setdefault((i,o,q),(ids,{}))
        assert earlier==ids and variant not in arms
        arms[variant]=value
    summary,words,diffs=[],[],[]
    for dom,group in data.items():
        assert len(group)==384 and all(set(arms)==set(cs.NAMES) for _,arms in group.values())
        reference=part(group,cs.u.BASE)[0]
        for v in cs.NAMES:
            total,competitors,hist=part(group,v)
            saved=one("cue.summary",tag,domain=dom,variant=v)
            assert int(saved["cross"])==total["correct"] and int(saved["cross_mask"])==total["masked"]
            assert int(saved["positive"])==total["positive"] and abs(float(saved["d"])-2*total["h"])<1.e-6
            assert total["fixed"]-total["lost"]==total["correct"]-reference["correct"]
            assert total["gain"]-total["loss"]==total["both"]-reference["both"]
            keys=dict(domain=dom,variant=v)
            counts="units both A B positive tie correct masked opposite outside fixed lost gain loss".split()
            counts+=[kind+"_"+name for kind in ("gain","loss") for name in SHIFT]
            summary.append(dict(keys,**{k:total[k] for k in counts},
                         **{k:total[k]/384 for k in ("h","R","gap")}))
            for word,z in sorted(competitors.items()):
                words.append(dict(keys,word=word,**{k:z[k] for k in ("opportunities","old","new","A","B","total")}))
            if v not in (cs.u.BASE,"native.was_is.answer","colon.none.answer","native.was_is.was",
                         "plain.was_is.is","article.was_is.is"):
                continue
            for metric in ("h","R","gap","both","hits"):
                scale={"both":100/8,"hits":100/16}.get(metric,1/8)
                change=cs.effect(cs.SEED,[scale*hist[j][metric] for j in cs.u.HIST])
                den={"both":3.84,"hits":7.68}.get(metric,384)
                assert abs(change["change"]-(total[metric]-reference[metric])/den)<1.e-7
                key={"native.was_is.answer":"answer","colon.none.answer":"colon"}.get(v)
                if key and metric=="hits":
                    rec=one("cue.intervals",tag,domain=dom,test=key+"_minus_native",measure="cross")
                    assert all(abs(float(rec[k])-x)<1.e-8 for k,x in change.items())
                diffs.append(dict(keys,metric=metric,**change))
    assert (len(summary),len(words),len(diffs))==(42,336,60)
    return dict(gap=summary,rivals=words,gap_intervals=diffs)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("g2","q15"))
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    tables=build(args.tag)
    for name,rows in tables.items():
        p.export(p.OUT/f"cue_{args.tag}_{name}.csv",p.csv_bytes(rows),args.write)
    print("Verified",args.tag,"four-vote X and two-word restriction for",42*1536,"answers")
    for r in tables["gap"]:
        if r["variant"] in (cs.u.BASE,"native.was_is.answer","colon.none.answer"):
            print(r["domain"],r["variant"],*(r[k] for k in ("both","correct","masked","outside","fixed","lost")))
