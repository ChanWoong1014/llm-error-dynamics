"""Task-name edits and conditional attention odds, evaluated on R48V new/single."""
import argparse
from collections import Counter,defaultdict
from itertools import product
from math import isclose,fsum

import framing_data as d
import framing_read as fr
from interaction_stats import count
import paired48
import panel as p
from shift import emit
from transfer_order import label,measure
from transfer_rows import one,rows
from transfer_wording import measure as literal_score

SEED=995549
Q=d.it.Q
POINTS=d.it.c.POINTS
T=d.it.t
BOTH=(*d.DOMAINS,"location_minus_color")
NEVAL={"edits":64,"correct":128,"switch":192,"lost":128}
EXACT={"a":8,"d":8,"raw":32,"raw_pair":8,"raw_both":8,"cross":32,"original":16,"proposed":16}
DIRECT=("base","intro","field","both")
TRANSFER=tuple(g+"_"+t for g in d.sw.GROUPS for t in d.REFERENCE)
METHODS=("B",*(arm+"_"+out for arm,out in product(DIRECT,"UX")))
assert DIRECT==d.ARMS


def predict(full,dots,selected):
    guesses={name:{} for name in METHODS if name!="B"}
    ties=Counter()
    used=[]
    for (q,x),a in zip(POINTS,d.it.picks(dots),strict=True):
        original=full[q][x]
        b=d.it.bit(original,a)
        assert T.quartet(original,a)==d.it.oriented(d.it.canonical(full[q][0],a),b)
        for k in DIRECT:
            group=d.it.oriented(selected[q,a][k],b)
            for suffix,values in (("U",group[0]),("X",T.difference(group))):
                key=k+"_"+suffix
                guesses[key][q,x]=T.best(values)
                ties[key]+=int(values.count(max(values))>1)
        used.append(a)
    return guesses,ties,p.digits(used)


def application(ref,key,dots,selected):
    i,dom,o=key
    full=d.full(key)
    pred,ties,sites=predict(full,dots,selected)
    old=ref[key]
    gold={(q,x):int(label(full[q][x])) for q,x in POINTS}
    b=dict(zip(POINTS,map(int,old["B"]),strict=True))
    pred["B"]=b
    strings=dict(index=i,domain=dom,order=o,sites=sites,gold=p.digits(gold.values()))
    assert strings["gold"]==old["gold"]
    details={}
    for m in METHODS:
        base="base_X" if m.endswith("_X") else "base_U"
        strings[m]=p.digits(pred[m][pt] for pt in POINTS)
        values=count(pred[m],gold,b,pred[base])
        if m!="B":
            values["ties"]=ties[m]
        direct=measure(strings[m],strings["gold"])
        assert all(values[k]==x for k,x in direct.items())
        details[m]=values
    assert strings["base_U"]==old["N_U"] and strings["base_X"]==old["N_X"]
    return strings,details


def exact(key,data,meta):
    # Literal full/cropped question agreement is checked before using the
    # reference rows for diagnostic interventions. No N prediction consumes it.
    pairs=d.reference_pairs(key)
    inputs=d.prompts(key,pairs)
    total={}
    correctness={}
    for arm in (*DIRECT,*TRANSFER):
        target=arm if arm in DIRECT else arm.split("_")[1]
        counts,flags=literal_score(inputs[target],data[arm])
        total[arm]=Counter(counts,units=4,answers=16)
        correctness[arm]=flags
    for arm in (*DIRECT,*TRANSFER):
        ref="base" if arm in DIRECT else arm.split("_")[1]
        for m in ("raw","raw_pair","cross"):
            before,after=correctness[ref][m],correctness[arm][m]
            won=sum(x<y for x,y in zip(before,after,strict=True))
            lost=sum(x>y for x,y in zip(before,after,strict=True))
            total[arm][m+"_gain"]=won
            total[arm][m+"_loss"]=lost
            assert total[arm][m]-total[ref][m]==won-lost
        if arm in TRANSFER:
            total[arm].update(meta[arm])
    return total


def decompose(z):
    b,i,f,a=[z[k] for k in DIRECT]
    intro=((i-b)+(a-f))/2
    field=((f-b)+(a-i))/2
    assert isclose(intro+field,a-b,abs_tol=1.e-8)
    assert isclose(field-intro,f-i,abs_tol=1.e-8)
    return dict(both_base=a-b,intro=intro,field=field,field_intro=f-i,
                intro_base=i-b,field_base=f-b,coupling=a-f-i+b)


def paired(z):
    out=dict(natural=z["base"]-z["both"])
    for g in d.sw.GROUPS:
        p0=z["base"]-z[g+"_base"]
        q0=z[g+"_both"]-z["both"]
        out.update({g+"_P":p0,g+"_Q":q0,g+"_M":(p0+q0)/2})
    out["selective"]=out["H_M"]-out["control_M"]
    return out


def effects(history,units):
    channels={"U":NEVAL,"X":NEVAL,"exact":EXACT}
    for channel,scales in channels.items():
        for metric,den in scales.items():
            def condition(i,dom):
                def unit(k):
                    if channel=="exact":
                        return units[i,dom,k][metric]
                    return history[i,dom,k+"_"+channel][metric]
                scores={k:unit(k) for k in DIRECT}
                gap=decompose(scores)
                if channel=="exact":
                    scores.update({k:unit(k) for k in TRANSFER})
                    gap.update(paired(scores))
                elif channel=="U":
                    gap["both_vs_X"]=scores["both"]-history[i,dom,"base_X"][metric]
                return gap
            by={dom:[condition(i,dom) for i in range(48)] for dom in d.DOMAINS}
            for dom in BOTH:
                for term in by["color"][0]:
                    def value(i):
                        if dom in by:
                            return by[dom][i][term]
                        return by["location"][i][term]-by["color"][i][term]
                    seq=[value(i) for i in range(48)]
                    logits=metric in ("a","d")
                    scale=(1 if logits else 100)/den
                    effect=paired48.effect(SEED,[x*scale for x in seq])
                    assert isclose(effect["change"],fsum(seq)*scale/48,abs_tol=1.e-8)
                    yield dict(channel=channel,domain=dom,metric=metric,term=term,
                               units="logits" if logits else "pp",den=den*48,delta=round(fsum(seq),8),**effect)


def decisions(contrasts):
    table={(r["channel"],r["domain"],r["metric"],r["term"]):r for r in contrasts}
    assert len(table)==len(contrasts)
    plans=dict(application=[("U",k,"both_base",1) for k in ("edits","correct")],
               correct_row=[("exact","a","both_base",-1),("exact","raw_pair","both_base",1)],
               transfer=[("exact","a",k,1) for k in ("natural","H_P","H_Q","selective")])
    for dom in d.DOMAINS:
        for name,checks in plans.items():
            def passes(k,rev=None):
                return int(all(sign*table[group,dom,metric,term][rev if sign<0 and rev else k]>0
                               for group,metric,term,sign in checks))
            yield dict(domain=dom,check=name,n=len(checks),positive=passes("change"),meets=passes("low","high"),
                       cycle=passes("cycle_low","cycle_high"),banks=passes("bank0")*passes("bank1"))


def build(tag):
    refs={(int(r["index"]),r["domain"],int(r["order"])):r
          for r in rows("repeat.predictions",tag,vocab="new",mode="single")}
    audit={}
    history=defaultdict(Counter)
    units=defaultdict(Counter)
    predictions=[]
    assert len(refs)==192
    for key,dots,selected,diag,movement in fr.read(tag,audit):
        i,dom,o=key
        string,detail=application(refs,key,dots,selected)
        predictions.append(string)
        for method,scores in detail.items():
            history[i,dom,method].update(scores)
        for arm,scores in exact(key,diag,movement).items():
            units[i,dom,arm].update(scores)
    assert len(predictions)==192 and len(history)==96*len(METHODS) and len(units)==96*8
    totals=defaultdict(Counter)
    diagnostics=defaultdict(Counter)
    for (i,dom,method),score in history.items():
        assert (score["questions"],score["edges"],score["unrelated"])==(128,64,192)
        totals[dom,method].update(score)
    for (i,dom,arm),score in units.items():
        assert score["units"]==8 and score["answers"]==32
        diagnostics[dom,arm].update(score)
    summary=emit(totals,("domain","method"))
    htable=emit(history,("index","domain","method"))
    for rec in summary+htable:
        if rec["method"]=="B":
            rec["ties"]=""
    for rec in summary:
        m=rec["method"]
        rec["short"]=0 if m=="B" else 1 if m.endswith("_U") else 4
        if m in ("base_U","base_X","B"):
            old=one("repeat.summary",tag,vocab="new",mode="single",domain=rec["domain"],
                    method=m.replace("base","N"))
            for k in ("correct","edits","lost","fixed","switch","unrelated"):
                assert rec[k]==int(old[k]),(tag,rec['domain'],m,k,rec[k],old[k])
    diagnostic=emit(diagnostics,("domain","arm"))
    unit_rows=emit(units,("index","domain","arm"))
    for rec in diagnostic+unit_rows:
        for name in ("a","d"):
            rec[name]=round(rec[name]/rec["units"],10)
        for m in fr.MEAS:
            rec[m]=round(rec[m]*4/rec["units"],10) if rec["arm"] in TRANSFER else ""
    result=list(effects(history,units))
    assert len(result)==(7+8)*3*8+(7+8)*3*4
    verdicts=list(decisions(result))
    assert len(verdicts)==6
    return dict(summary=summary,histories=htable,predictions=predictions,
                diagnostic=diagnostic,units=unit_rows,effects=result,decisions=verdicts),audit


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Active assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("q15","g2"))
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    tables,audit=build(args.tag)
    for key,out in tables.items():
        p.export(p.OUT/f"framing_{args.tag}_{key}.csv",p.csv_bytes(out),args.write)
    p.export(p.OUT/f"framing_{args.tag}_audit.json",p.json_bytes(audit),args.write)
    print(args.tag,"matched framing",audit)
    for row in tables["decisions"]:
        print(row)
