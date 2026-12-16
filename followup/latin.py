"""Three-role score geometry. P and Q are scaled by 9, P18 by 18."""
import argparse
from collections import Counter,defaultdict
from itertools import product
from math import fsum

import panel as p
import three_data as d
import three_stats as s
import three_text as t
from paired48 import effect
from shift import emit

NAMES=("I","P","Q","P18","mask_P","literal_Q")
SCOPE=("domain","form")


def identity(table):
    """P+Q equals the interaction. Q pools three different rule roles."""
    values=t.scores(table)
    a=values["same_center"]
    b=[3*fsum(col[j] for j in (0,4,8))-fsum(col) for col in zip(*table,strict=True)]
    for i,x,y in zip(values["I"],a,b,strict=True):
        assert abs(i-x-y)<1.e-9
    return {"I":values["I"],"P":a,"Q":b}


def category(brief):
    lines=brief.splitlines()
    selected=t.ROW.fullmatch(lines[5])
    word=selected[2]
    mapping={k[2]:k[4] for k in t.RULE.finditer(lines[1])}
    assert len(mapping)==3 and len(set(mapping.values()))==3
    key=(lines[0],*lines[2:5],selected[1],lines[6])
    return key,mapping[word]


def pooled(lookup):
    sums=defaultdict(lambda:defaultdict(list))
    for brief,value in lookup.items():
        key,role=category(brief)
        sums[key][role].append(value)
    assert len(sums)==9
    result={}
    for key,groups in sums.items():
        assert len(groups)==3 and all(len(v)==6 for v in groups.values())
        all_rows=[w for items in groups.values() for w in items]
        grand=[fsum(z) for z in zip(*all_rows,strict=True)]
        for role,items in groups.items():
            result[key,role]=[3*fsum(v)-mu for v,mu in zip(zip(*items,strict=True),grand,strict=True)]
    return result


def residual_energy(rows):
    """Remove score shifts common to all candidate words before measuring length."""
    assert len(rows)==54
    z={k:[(u-fsum(row[k])/9)/9 for row in rows for u in row[k]] for k in ("I","P","Q")}
    val={k:fsum(x*x for x in v) for k,v in z.items()}
    dot=fsum(x*y for x,y in zip(z["P"],z["Q"],strict=True))
    assert abs(dot)<1.e-9*(1+val["I"])
    assert abs(val["I"]-val["P"]-val["Q"])<1.e-9*(1+val["I"])
    return Counter(questions=54,I_sq=val["I"],P_sq=val["P"],Q_sq=val["Q"],dot=dot)


def calculate(h,dom,form,tables):
    full={pi:d.build(h,dom,form,pi) for pi in tables}
    lookup=s.indexed(full,tables)
    all_roles=pooled(lookup)
    outputs={}
    def scores(record,site):
        brief=t.cut(record,site)[1]
        if brief not in outputs:
            group=[item[1] for item in t.grid(record,site)]
            values=[lookup[k] for k in group]
            out=identity(values)
            key,role=category(brief)
            # Check the label-role partition from the rendered text itself.
            roles=[category(k) for k in group]
            assert {i for i,v in enumerate(roles) if v==(key,role)}=={0,5,7}
            assert len({roles[i][1] for i in (0,4,8)})==3
            out["P18"]=all_roles[key,role]
            outputs[brief]=out
        return outputs[brief]
    truthful={}
    decisions={}
    detail=Counter()
    for pi,tab in tables.items():
        chosen={name:{} for name in NAMES}
        for idx,(q,x) in enumerate(d.ASK):
            record=full[pi][idx]
            j=t.best(tab["N"][idx])
            literal=t.literal(record)
            z=scores(record,j)
            correct=scores(record,literal)
            name=t.cut(record,literal)[1]
            truthful[name]=correct
            for k,v in z.items():
                chosen[k][q,x]=t.best(v)
            chosen["literal_Q"][q,x]=t.best(correct["Q"])
            chosen["mask_P"][q,x]=t.restricted(record,j,z["P"])
            target=d.target(h,pi,q,x)
            win={k:chosen[k][q,x]==target for k in NAMES}
            detail.update(dict(n=1,wrong_row=int(j!=literal),P_wins=int(win["P"] and not win["I"]),
                I_wins=int(win["I"] and not win["P"]),same=int(chosen["I"][q,x]==chosen["P"][q,x]),
                I_tie=int(z["I"].count(max(z["I"]))>1),P_tie=int(z["P"].count(max(z["P"]))>1),
                Q_tie=int(z["Q"].count(max(z["Q"]))>1),
                P_off=int(chosen["P"][q,x]!=chosen["mask_P"][q,x]),
                P_recovered=int(not win["P"] and win["mask_P"]),
                mask_hurt=int(win["P"] and not win["mask_P"]),
                Q_literal_correct=int(win["literal_Q"])))
        decisions[pi]=chosen
    assert detail["n"]==486 and detail["Q_literal_correct"]<=162
    assert detail["mask_hurt"]==0 or detail["wrong_row"]>0
    return decisions,detail,residual_energy(list(truthful.values()))


def intervals(history):
    for dom,form in product(d.DOMAINS,d.FORMS):
        for left,right in (("I","P"),("P","Q"),("P18","P")):
            for k in ("edits","correct"):
                seq=[(history[i,dom,form,left][k]-history[i,dom,form,right][k])*4800/s.DEN[k]
                     for i in range(48)]
                yield dict(domain=dom,form=form,contrast=left+"-"+right,metric=k,
                            **effect(s.SEED,seq))


def build(tag):
    bank=d.bank()
    audit={}
    hist=defaultdict(Counter)
    tally=defaultdict(Counter)
    diagnostic=defaultdict(Counter)
    energy=defaultdict(Counter)
    refs={(int(v["index"]),v["domain"],v["form"],int(v["mapping"])):v
           for v in p.read_csv(p.OUT/f"three_{tag}_predictions.csv")}
    assert len(refs)==len(d.JOBS)
    for (i,dom,form),tabs in s.read(tag,audit):
        h=bank[i]
        decisions,detail,raw=calculate(h,dom,form,tabs)
        diagnostic[dom,form].update(detail)
        energy[dom,form].update(raw)
        for pi,pred in decisions.items():
            ref=refs.pop((i,dom,form,pi))
            truth={(q,x):d.target(h,pi,q,x) for q,x in d.ASK}
            assert p.digits(truth[k] for k in d.ASK)==ref["gold"]
            base={k:int(x) for k,x in zip(d.ASK,ref["B"],strict=True)}
            for key,answer in pred.items():
                if key in ("I","P"):
                    assert p.digits(answer[k] for k in d.ASK)==ref["I" if key=="I" else "same_center"]
                scores=s.totals(answer,truth,base)
                tally[dom,form,key].update(scores)
                hist[i,dom,form,key].update(scores)
    assert not refs and all(z["questions"]==23328 and z["edges"]==23328 for z in tally.values())
    for (dom,form),v in energy.items():
        assert v["questions"]==2592 and v["I_sq"]>0
        v["P_fraction"]=v["P_sq"]/v["I_sq"]
        assert abs(v["P_fraction"]+v["Q_sq"]/v["I_sq"]-1)<1.e-8
        z=diagnostic[dom,form]
        assert z["P_wins"]-z["I_wins"]==tally[dom,form,"P"]["correct"]-tally[dom,form,"I"]["correct"]
        assert z["Q_literal_correct"]==tally[dom,form,"literal_Q"]["correct"]<=7776
    return dict(summary=emit(tally,(*SCOPE,"method")),diagnostic=emit(diagnostic,SCOPE),
          energy=emit(energy,SCOPE),histories=emit(hist,("index",*SCOPE,"method")),
          intervals=list(intervals(hist)))


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    for name,rows in build(a.tag).items():
        p.export(p.OUT/f"latin_{a.tag}_{name}.csv",p.csv_bytes(rows),a.write)
    print(a.tag,"three-role diagonal decomposition verified")
