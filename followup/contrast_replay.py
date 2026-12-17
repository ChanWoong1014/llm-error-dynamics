"""Exploratory reanalysis of four-call instruction order policies. Offline only."""
import argparse
from collections import Counter, defaultdict
from itertools import product

import blend_data as bd
import blend_read
import contrast_order as f
import cross_text as t
import panel as p
import transfer_budget as b
from transfer_order import label, measure, diff
from transfer_rows import rows


TAGS=("g2","q15")
SCOPES=("V96","single","shared")
DEN=dict(edits=64,correct=128,lost=128,switch=192)
POLICIES=("X","R","Z","whole_A")+f.SCHEDULES
BASELINES=("X","R","A","whole_A")
EVENTS=("gain","loss")
CATEGORY=("other_row","old_opposite","old_outside","new_opposite","new_outside")


def development(tag):
    """Rank schedules by true-row performance on J96 only, before loading evaluation prompts."""
    counts=defaultdict(Counter)
    info={}
    source=iter(blend_read.unpack(tag,info))
    ref={(int(row["index"]),row["domain"]):row for row in
         rows("shift.histories",tag,code="ab",rule=1,method="true_interaction")}
    for i,h in enumerate(bd.bank()):
        for dom,code in product(bd.DOMAINS,("ab","ar")):
            pair=[next(source),next(source)]
            assert [k for k,_,_ in pair]==[(i,dom,code,r) for r in (1,0)]
            if code!="ab":
                continue
            scores=pair[0][1]
            by_rule={k[-1]:crop for k,_,crop in pair}
            # Index j enumerates verdict positions in J96, not positions in the later data.
            choices={}
            for j in range(4):
                q=int(h["order"][j])
                actual={(o,r):bd.prompt(h,dom,code,r,o,q) for o,r in product(range(2),repeat=2)}
                for bit in (0,1):
                    m=2*bit-1
                    record=actual[0,1][15*bit]
                    assert t.literal_site(record)==j and f.coordinates(record,j)==(m,1)
                    assert int(label(record))==scores[0,j,15*bit][2]
                    groups=[]
                    for o in range(2):
                        group=t.quartet(record,j,reorder=bool(o))
                        seq=[]
                        for k,(r,u) in enumerate(product((1,0),(bit,1-bit))):
                            assert group[k][1:]==bd.compact(actual[o,r][15*u],j)[1:]
                            seq.append(by_rule[r][o,j,j,u]["unit"])
                        groups.append(seq)
                    values,_=f.exact(groups,m)
                    choices[j,bit]={s:str(t.best(values[s])) for s in f.SCHEDULES}
            base=Counter()
            for order in range(2):
                gold="".join(str(scores[order,j,x][2]) for j,x in b.c.POINTS)
                for s in f.SCHEDULES:
                    pred="".join(choices[j,(x>>(3-j))&1][s] for j,x in b.c.POINTS)
                    checks=measure(pred,gold)
                    assert checks["switch"]==0
                    counts[s,dom].update(checks)
                    if s==("A","B")[order]:
                        base.update(checks)
            previous=ref.pop((i,dom))
            assert all(n==int(previous[k]) for k,n in base.items())
    assert next(source,None) is None and info["verified"]==98304 and not ref
    table=[]
    for s in f.SCHEDULES:
        c,l=[counts[s,d] for d in bd.DOMAINS]
        table.append(dict(schedule=s,color=c["edits"],location=l["edits"],
                          color_correct=c["correct"],location_correct=l["correct"],
                          worst=min(c["edits"],l["edits"]),both=c["edits"]+l["edits"],
                          total_correct=c["correct"]+l["correct"]))
    assert tuple(bd.DOMAINS)==("color","location")
    winner=max(table,key=lambda row:(row["worst"],row["both"],row["total_correct"]))
    for row in table:
        row["chosen"]=int(row["schedule"]==winner["schedule"])
    return winner["schedule"],table


def grade_answer(record,site,values,denom):
    """Audit a Z to R switch. No label or role was supplied to the contrast."""
    y=int(label(record))
    z,r=values["Z"],values["R"]
    old,new=map(t.best,(z,r))
    if old==new or y not in (old,new):
        return None
    lines=record[1].splitlines()
    name=t.ASK.match(lines[-1])[1]
    facts=[x for x in lines[2:10] if t.NAME.match(x)[1]==name]
    pair={word.split()[1]:record[3].index(word.split()[-1][:-1]) for word in facts}
    assert len(set(pair.values()))==2 and y in pair.values()
    role="old" if y==pair["original"] else "new"
    direction="gain" if new==y else "loss"
    w=old if new==y else new
    category=role+("_opposite" if w in pair.values() else "_outside")
    if t.literal_site(record)!=site:
        category="other_row"
    # Use the same two candidates before and after. Positive values follow the new winner.
    need=z[old]-z[new]
    change=(r[new]-z[new])-(r[old]-z[old])
    assert 0<=need<=change and change-need==r[new]-r[old]
    if not need:
        assert old<new
    if need==change:
        assert new<old
    return dict(event=direction,category=category,truth=record[3][y],rival=record[3][w],
                role=role,side="opposite" if w in pair.values() else "outside",
                object=name,required=need/denom,shift=change/denom,after=(change-need)/denom,
                end_tie=int(need==0 or change==need))


def inspect(groups,requested):
    scores,den=f.exact(groups,requested)
    for o in (0,1):
        baseline=b.score((groups[o],groups[o^1]))
        for k in ("X","Z","R"):
            exact=scores[("A","B")[o] if k=="X" else k]
            assert tuple(x/den for x in exact)==tuple(baseline[k])
    return scores,den


def predict(full,loc,grid):
    """Validate literal input sources. Compute all choices before classification."""
    cache={}
    for order in (0,1):
        answers={s:"" for s in ("X","Z","R")+f.SCHEDULES}
        power=[]
        for q,x in b.c.POINTS:
            record=full[order][q][x]
            site=t.best(loc[order][16*q+x])
            m,g=f.coordinates(record,site)
            assert g==1 and t.labels(record)==(("A","B"),("B","A"))[order]
            literal=tuple(t.quartet(record,site,reorder=order!=o) for o in (0,1))
            key=(q,site,m)
            if key not in cache:
                groups=[]
                for o in range(2):
                    rec=full[o][q][x]
                    texts,values=grid(o,q,site,int(m==1),rec)
                    assert all(y[1:]==u[1:] for y,u in zip(texts,literal[o],strict=True))
                    groups.append(values)
                scores,denom=inspect(groups,m)
                for s in f.SCHEDULES:
                    seq=tuple(literal[o][j] for o,j in f.selection(s,m))
                    assert seq==f.inputs(record,site,s)
                cache[key]=literal,scores,denom
            old,scores,denom=cache[key]
            assert all(y[1:]==u[1:] for j in range(2) for y,u in zip(old[j],literal[j],strict=True))
            for s in answers:
                v=scores[("A","B")[order] if s=="X" else s]
                answers[s]+=str(t.best(v))
            power.append((q,x,record,site,scores,denom))
        if order==0:
            earlier=answers["X"]
        answers["whole_A"]=earlier
        yield order,answers,power


def replay(tag,fresh,events,answers):
    name="repeat" if fresh else "cross"
    query=dict(vocab="new") if fresh else dict(code="ab",rule=1)
    def key(r):
        return int(r["index"]),r["domain"],r["mode"] if fresh else "V96"
    old={(*key(r),int(r["order"])):r for r in rows(name+".predictions",tag,**query)}
    prev={key(r):r for r in rows(name+".budget_histories",tag,vocab="new" if fresh else "old")}
    assert len(old)==384 and len(prev)==192
    for i,dom,vocab,mode,full,loc,grid in b.jobs(tag,fresh):
        if fresh and vocab!="new":
            continue
        scope=mode if fresh else "V96"
        u=(i,dom,scope)
        ref=prev.pop(u)
        totals=Counter()
        counts=Counter()
        index=dict(scope=scope,domain=dom,index=i)
        for order,pred,power in predict(full,loc,grid):
            record=old.pop((*u,order))
            gold="".join(label(z[2]) for z in power)
            if not order:
                first=gold
            assert first==gold==record["gold"] and pred["X"]==record["N_X"]
            if not fresh:
                assert pred["R"]==record["N_rule_both"]
            for s in POLICIES:
                lost=sum(v==g!=w for v,g,w in zip(record["B"],gold,pred[s],strict=True))
                m=dict(**measure(pred[s],gold),lost=lost)
                totals.update({s+"_"+k:v for k,v in m.items()})
            answers.append(dict(**index,order=order,gold=gold,original=record["B"],**pred))
            for q,x,rec,site,values,denom in power:
                counts["ties_Z"]+=int(values["Z"].count(max(values["Z"]))>1)
                counts["ties_R"]+=int(values["R"].count(max(values["R"]))>1)
                e=grade_answer(rec,site,values,denom)
                if e:
                    counts[e["event"]+"_"+e["category"]]+=1
                    events.append(dict(**index,order=order,q=q,state=x,site=site,**e))
            a=pred["Z"]
            z=pred["R"]
            counts["other_error"]+=sum(x!=y and k not in (x,y) for x,y,k in zip(a,z,gold,strict=True))
            left,right=b.hits(a,gold),b.hits(z,gold)
            counts["gain_edits"]+=sum(v and not u for u,v in zip(left,right,strict=True))
            counts["loss_edits"]+=sum(u and not v for u,v in zip(left,right,strict=True))
        for s in ("X","Z","R"):
            for k in ("correct","edits","switch"):
                assert totals[s+"_"+k]==int(ref[s+"_"+k])
        fixed=sum(counts["gain_"+k] for k in CATEGORY)
        lost=sum(counts["loss_"+k] for k in CATEGORY)
        assert fixed-lost==totals["R_correct"]-totals["Z_correct"]
        assert counts["gain_edits"]-counts["loss_edits"]==totals["R_edits"]-totals["Z_edits"]
        assert set(counts).issubset({"gain_edits","loss_edits","other_error","ties_Z","ties_R"} |
                                    {a+"_"+c for a,c in product(EVENTS,CATEGORY)})
        base={a+"_"+c:counts[a+"_"+c] for a,c in product(EVENTS,CATEGORY)}
        both={k:counts[k] for k in ("gain_edits","loss_edits","other_error","ties_Z","ties_R")}
        yield dict(**index,**totals,**base,**both)
    assert not prev and not old


def summarize(data,winner):
    main,intervals,reasons=[],[],[]
    for scope,dom in product(SCOPES,bd.DOMAINS):
        sample=sorted((v for v in data if (v["scope"],v["domain"])==(scope,dom)),key=lambda r:r["index"])
        n=len(sample)
        assert n==(96 if scope=="V96" else 48) and [r["index"] for r in sample]==list(range(n))
        identity=dict(scope=scope,domain=dom)
        def total(k):
            return sum(r[k] for r in sample)
        for s in POLICIES:
            line={k:total(s+"_"+k) for k in DEN}
            main.append(dict(**identity,method=s,chosen=int(s==winner),edges=64*n,answers=128*n,**line))
        for against,k in product(BASELINES,DEN):
            values=[r[winner+"_"+k]-r[against+"_"+k] for r in sample]
            effect=diff(values,n*DEN[k])
            intervals.append(dict(**identity,method=winner,against=against,metric=k,delta=sum(values),**effect))
        for event in EVENTS:
            counts={c:total(event+"_"+c) for c in CATEGORY}
            reasons.append(dict(**identity,event=event,edits=total(event+"_edits"),
                     questions=sum(counts.values()),**counts,
                     other_error=total("other_error"),ties_Z=total("ties_Z"),ties_R=total("ties_R")))
    return main,intervals,reasons


def build(tag):
    winner,dev=development(tag)
    print(tag,"J96 only",winner,flush=True)
    events=[]
    pred=[]
    data=[r for fresh in (False,True) for r in replay(tag,fresh,events,pred)]
    assert len(data)==384 and len(pred)==768
    summary,intervals,reasons=summarize(data,winner)
    assert len(events)==sum(r["questions"] for r in reasons)
    return dict(dev=dev,histories=data,predictions=pred,summary=summary,intervals=intervals,reasons=reasons),events


def main():
    if not __debug__:
        raise RuntimeError("Use active assertions.")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=TAGS)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    tables,events=build(args.tag)
    stem="schedule_"+args.tag
    for name,table in tables.items():
        p.export(p.OUT/(stem+"_"+name+".csv"),p.csv_bytes(table),args.write)
    p.export(p.OUT/(stem+"_events.json"),p.json_bytes(events),args.write)
    print(stem,"verified",len(events),"answers changed correctness from Z to R")


if __name__=="__main__":
    main()
