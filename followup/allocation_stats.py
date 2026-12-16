"""Apply the same assignment code and paired estimands to two- and three-role trials."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json

import allocation as a
import orbit_ci
import paired48
import panel as p
from shift import emit


def lexical(short,k):
    _,text,_,palette=short
    values=[line[:-1].rsplit(" ",1)[1] for line in text.splitlines()[2:2+k]]
    cols=tuple(j for j,word in enumerate(palette) if word in values)
    assert len(cols)==k and len(set(values))==k
    return cols


def judge(k,tables,truth,base,ref,checks,totals,slots):
    primary="X" if k==2 else "I"
    ordered=tuple(truth)
    assert p.digits(truth[key] for key in ordered)==ref["gold"]
    assert p.digits(base[key] for key in ordered)==ref["B"]
    original={key:tables["ind_open_"+primary][key][2] for key in ordered}
    for name,items in tables.items():
        assert items.keys()==truth.keys()
        answer={x:items[x][2] for x in ordered}
        if name in checks:
            assert p.digits(answer[key] for key in ordered)==ref[checks[name]]
        metrics=totals(answer,truth,base)
        for key,gold in truth.items():
            chosen,allowed,ans=items[key]
            target,expected=slots[key]
            assert gold in expected and ans in allowed and len(expected)==k
            metrics["row_hit"]+=int(chosen==target)
            metrics["exact_set"]+=int(allowed==expected)
            metrics["overlap"]+=len(set(expected).intersection(allowed))
            metrics["contains"]+=int(gold in allowed)
            metrics["correct_inexact"]+=int(ans==gold and allowed!=expected)
            metrics["recovered"]+=int(ans==gold!=original[key])
            metrics["damaged"]+=int(ans!=gold==original[key])
            # Disjoint partition of errors, in a fixed order.
            metrics["miss_removed"]+=int(gold not in allowed)
            metrics["miss_other"]+=int(gold in allowed and ans not in expected)
            metrics["miss_order"]+=int(gold in allowed and ans in expected and ans!=gold)
        assert metrics["correct"]==sum(original[x]==truth[x] for x in ordered)+metrics["recovered"]-metrics["damaged"]
        assert metrics["questions"]==sum(metrics[v] for v in ("correct","miss_removed","miss_other","miss_order"))
        assert metrics["correct"]<=metrics["contains"]
        assert metrics["exact_set"]<=metrics["contains"]
        yield name,metrics,p.digits(answer[key] for key in ordered)


def evaluate(k,locators,read,literal,words):
    """Use all n questions for a single state x. Score truth after decoding."""
    tables=defaultdict(dict)
    slots={}
    ties=Counter()
    for x,matrix in enumerate(locators):
        value=lambda q,site:read(q,x,site)
        preds,flags=a.predict(matrix,k,value)
        targets=tuple(literal(q,x) for q in range(len(matrix)))
        assert sorted(targets)==list(range(len(matrix)))
        structural=lambda q,site:words(q,x,site)
        preds.update(a.controls(matrix,value,targets,structural))
        for q,site in enumerate(targets):
            slots[q,x]=(site,structural(q,site))
        assert sorted(j for q in range(len(matrix)) for j in slots[q,x][1])==list(range(k*len(matrix)))
        for name,(choice,allowed,answers) in preds.items():
            for q,row in enumerate(zip(choice,allowed,answers,strict=True)):
                tables[name][q,x]=row
        ties.update(flags)
        ties["states"]+=1
    return tables,slots,ties


def intervals(k,history,summary):
    primary="X" if k==2 else "I"
    n=96 if k==2 else 48
    for scope in dict.fromkeys(key[:-1] for key in summary):
        if k==2:
            dom,code,r=scope
            identity=dict(domain=dom,code=code,rule=r)
        else:
            dom,form=scope
            identity=dict(domain=dom,form=form)
        right="ind_open_"+primary
        for measure,den_name in (("edits","edges"),("correct","questions")):
            den=summary[(*scope,right)][den_name]
            seq=[history[(i,*scope,"perm_join_"+primary)][measure]-
                 history[(i,*scope,right)][measure] for i in range(n)]
            assert all(history[(i,*scope,right)][den_name]*n==den for i in range(n))
            if k==2:
                info=orbit_ci.effect(seq,den,True)
                info["change"]=info.pop("pp")
            else:
                info=paired48.effect(956063,[4800*v/den for v in seq])
                info.update(denominator=den,delta=sum(seq))
            yield dict(**identity,contrast="perm_join_"+primary+"-"+right,measure=measure,**info)


def build(k,tag,source,keys,driver,totals,checks):
    prefix=f"{source}_{tag}_"
    history=defaultdict(Counter)
    summary=defaultdict(Counter)
    ties=defaultdict(Counter)
    responses=[]
    refs=iter(p.read_csv(p.OUT/(prefix+"predictions.csv")))
    audit={}
    for item,locators,read,literal,words,base,truth in driver(tag,audit):
        ref=next(refs)
        assert tuple(ref[c] for c in keys)==tuple(map(str,item))
        index,*scope,_=item
        tables,slots,counts=evaluate(k,locators,read,literal,words)
        ties[tuple(scope)].update(counts)
        scored=dict(zip(keys,item,strict=True))
        for method,metrics,packed in judge(k,tables,truth,base,ref,checks,totals,slots):
            summary[(*scope,method)].update(metrics)
            history[(index,*scope,method)].update(metrics)
            scored[method]=packed
        assert checks.keys()<=tables.keys()
        responses.append(scored)
        if len(responses)%384==0:
            print(tag,source,len(responses),"inputs checked",flush=True)
    assert next(refs,None) is None and len(responses)==(1536 if k==2 else 1152)
    assert audit==json.loads((p.OUT/(prefix+"audit.json")).read_bytes())
    scope_cols=keys[1:-1]
    rows=[]
    n=4 if k==2 else 3
    for row in emit(summary,(*scope_cols,"method")):
        assert (row["questions"],row["edges"],row["unrelated"])==((12288,6144,18432) if k==2 else (23328,23328,46656))
        dom=row["domain"]
        length=audit["sizes"][dom if k==2 else dom+"_"+row["form"]]
        full,short=a.cost(row["method"],n,k)
        row.update(full=full,short=short,tokens=full*length["full" if k==2 else "length"]+short*length["short"])
        rows.append(row)
    assert len(rows)==(160 if k==2 else 120)
    est=list(intervals(k,history,summary))
    return dict(summary=rows,histories=emit(history,("index",*scope_cols,"method")),
                predictions=responses,ties=emit(ties,scope_cols),intervals=est)


def main(k,source,keys,driver,totals,checks):
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=["q15","g2"])
    parser.add_argument("--write",action="store_true")
    opts=parser.parse_args()
    result=build(k,opts.tag,source,keys,driver,totals,checks)
    for name,rows in result.items():
        p.export(p.OUT/f"allocation{k}_{opts.tag}_{name}.csv",p.csv_bytes(rows),opts.write)
    print("allocation",k,opts.tag,len(result["predictions"]),"tables",len(result["intervals"]),"intervals")
