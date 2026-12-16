"""Audit role-specific gains and losses from the saved V96 value interventions.

Read-only secondary analysis. The original tests in fact_stats are unchanged.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
import re
from math import fsum,isfinite

import fact_stats as fs
from orbit_ci import effect
from transfer_rows import one

CONDITIONS=("both","proposed","original","opposite","outside")
MODES=fs.d.MODES
DOMAINS=("color","location")
PAIRS=(("subtract","base"),("subtract","control"),("subtract","add"),
       ("A","A_control"),("D","D_control"))
ROLES=("old","new")


def classify(pred,old,new):
    return {(old,new):"both",(new,new):"proposed",
            (old,old):"original",(new,old):"opposite"}.get(pred,"outside")


def read_roles(records):
    """Confirm both label identities and intended roles from the actual prompt text."""
    labels=[]
    for _,text,_,_ in records:
        lines=text.splitlines()
        definitions=dict(re.findall(r"The label ([AB]) selects the (original|proposed) ",lines[1]))
        assert set(definitions)=={"A","B"} and set(definitions.values())=={"original","proposed"}
        key=re.fullmatch(r"Change for the .+: ([AB])\.",lines[4])[1]
        labels.append((key,definitions[key]))
    assert labels==[("B","original"),("A","proposed"),("B","proposed"),("A","original")]*4


def score(z,old,new,base):
    """Within each rule bit=0 is B. Inputs 00,01,10,11 request old,new,new,old."""
    assert 0<=old<8 and 0<=new<8 and old!=new and len(z)==len(base)==4
    assert all(len(v)==8 and all(isfinite(x) for x in v) for v in list(z)+list(base))
    choose=lambda vs:tuple(v.index(max(v)) for v in vs)
    now,ref=choose(z),choose(base)
    source=classify((ref[3],ref[2]),old,new)
    dest=classify((now[3],now[2]),old,new)
    tally=Counter(units=1,pair=int(dest=="both"),reverse=int(now[:2]==(old,new)),
                  complete=int(now==(old,new,new,old)))
    margins=[]
    for j,(label,solution) in enumerate((("old",old),("new",new),("new",new),("old",old))):
        correct=now[j]==solution
        was=ref[j]==solution
        tally[label]+=int(correct)
        tally[label+"_fixed"]+=int(correct and not was)
        tally[label+"_lost"]+=int(was and not correct)
        tally[label+"_outside"]+=int(now[j] not in (new,old))
        tally[label+"_tie"]+=int(z[j].count(max(z[j]))>1)
        margins.append(z[j][new]-z[j][old])
    tally["old_margin"] = -(margins[0]+margins[3])/2
    tally["new_margin"] = (margins[1]+margins[2])/2
    tally["a"]=fsum(margins)/4
    tally["d"]=fsum((-margins[0],margins[1],margins[2],-margins[3]))/4
    for field,sign in (("old_margin",-1),("new_margin",1)):
        assert abs(tally[field]-tally["d"]-sign*tally["a"])<1.e-9
    return tally,(source,dest)


def validate(t,table,n):
    assert t["units"]==n
    assert t["old"]+t["new"]==int(table["raw"])
    assert t["old_outside"]+t["new_outside"]==int(table["off_pair"])
    for k,col in (("pair","raw_pair"),("reverse","raw_reverse"),("complete","raw_both")):
        assert t[k]==int(table[col])
    for k in ("a","d"):
        assert abs(t[k]-float(table[k]))<1.e-6


def contrasts(per):
    names=(*DOMAINS,"location-color")
    for dom,(arm,control) in product(names,PAIRS):
        record=dict(domain=dom,left=arm,right=control)
        for col in ("old","new","pair","complete","old_margin","new_margin"):
            def diff(i,d):
                return per[i,d,arm][col]-per[i,d,control][col]
            seq=[diff(i,dom) if dom in DOMAINS else diff(i,"location")-diff(i,"color") for i in range(96)]
            count=1536 if col in ROLES else 768
            scale=100 if col.endswith("_margin") else 1
            result=effect(seq,count,True)
            record[col]={k:result[k]/scale for k in ("pp","low","high","cycle_low","cycle_high","bank0","bank1")}
            record[col]["change"]=record[col].pop("pp")
            record[col]["unit"]="logit" if scale==100 else "pp"
        yield record


def report(tag):
    audit={}
    total=defaultdict(Counter)
    per=defaultdict(Counter)
    matrix=defaultdict(Counter)
    for (i,dom,order),history,packet in fs.check(tag,audit):
        assert order in (0,1)
        read_roles(fs.d.prompts(history,dom,order))
        for q in range(4):
            old,new=map(int,history["colors"][2*q:2*q+2])
            subset=slice(4*q,4*q+4)
            for name in MODES:
                t,cell=score(packet[name]["z"][subset],old,new,packet["base"]["z"][subset])
                total[dom,name].update(t)
                per[i,dom,name].update(t)
                matrix[dom,name][cell]+=1
    assert audit==json.loads((fs.p.OUT/("fact_"+tag+"_audit.json")).read_bytes())
    assert len(total)==20 and len(per)==1920
    results=[]
    for dom,name in product(DOMAINS,MODES):
        t=total[dom,name]
        validate(t,one("fact.summary",tag,domain=dom,method=name),768)
        for i in range(96):
            validate(per[i,dom,name],one("fact.histories",tag,index=i,domain=dom,method=name),8)
        mat=matrix[dom,name]
        assert sum(mat.values())==768
        assert sum(mat["both",v] for v in CONDITIONS)==total[dom,"base"]["pair"]
        assert sum(mat[v,"both"] for v in CONDITIONS)==t["pair"]
        for k in ROLES:
            assert t[k]==total[dom,"base"][k]+t[k+"_fixed"]-t[k+"_lost"]
            assert t[k]+t[k+"_outside"]<=1536
        results.append(dict(domain=dom,method=name,**t,
            transitions=[[mat[u,v] for v in CONDITIONS] for u in CONDITIONS]))
    tests=list(contrasts(per))
    for r in tests:
        if r["domain"] not in DOMAINS:
            continue
        keys={k:r[k] for k in ("domain","left","right")}
        for key,csv in (("pair","raw_pair"),("raw","raw"),("d","d"),("a","a")):
            rec=one("fact.intervals",tag,**keys,measure=csv)
            for col in ("change","bank0","bank1"):
                if key=="pair":
                    value=r["pair"][col]
                elif key=="raw":
                    value=(r["old"][col]+r["new"][col])/2
                else:
                    sign=1 if key=="d" else -1
                    value=(r["new_margin"][col]+sign*r["old_margin"][col])/2
                assert abs(value-float(rec[col]))<1.e-6
            if key=="pair":
                for col in ("low","high","cycle_low","cycle_high"):
                    assert abs(r["pair"][col]-float(rec[col]))<1.e-6
    return dict(tag=tag,states=CONDITIONS,results=results,tests=tests)


def test():
    for dom,order in product(DOMAINS,range(2)):
        read_roles(fs.d.prompts(fs.c.bank()[0],dom,order))
    old,new,outsider=5,2,3
    vectors=lambda ids:[[8*int(j==n) for j in range(8)] for n in ids]
    source=vectors([new]*4)
    for pair,state in zip(((old,new),(new,new),(old,old),(new,old),(outsider,new)),CONDITIONS,strict=True):
        z=vectors((old,new,pair[1],pair[0]))
        q,cell=score(z,old,new,source)
        assert cell==("proposed",state) and q["reverse"]==1
        assert q["pair"]==q["complete"]==int(state=="both")
        assert q["old_fixed"]==1+int(pair[0]==old)
        assert q["new_lost"]==int(pair[1]!=new)
        assert q["old_outside"]==int(state=="outside")
        if state=="both":
            assert q["old_margin"]==q["new_margin"]==q["d"]==8 and q["a"]==0
    t,cell=score([[0]*8]*4,0,new,source)
    assert cell==("proposed","original") and t["old_tie"]==t["new_tie"]==2
    assert t["old_fixed"]==2 and t["new_lost"]==2
    assert t["a"]==t["d"]==0
    t,cell=score(source,old,new,source)
    assert cell==("proposed","proposed") and t["a"]==8 and t["d"]==0
    assert t["old_margin"]==-8 and t["new_margin"]==8


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Active assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=fs.bd.TAGS,nargs="?")
    ap.add_argument("--test",action="store_true")
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()
    test()
    if args.test:
        print("Role margins, ties, harms and five response transitions checked")
    elif not args.tag:
        ap.error("Specify a model or --test")
    else:
        data=report(args.tag)
        if args.json:
            print(json.dumps(data,indent=2))
        else:
            print(args.tag,"correct, fixed, lost (old/new), both main, both reverse, all four")
            for r in data["results"]:
                print(r["domain"],r["method"],*[r[k] for k in ("old","old_fixed","old_lost",
                       "new","new_fixed","new_lost","pair","reverse","complete")])
