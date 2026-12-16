"""Equal-input rule control. See matched_cost_plan.md for timing and decision."""
import argparse
from collections import Counter
from itertools import product
from math import isclose

import cross_data as c
import cross_read as cr
import cross_text as t
import panel as p
import repeat_data as r
import repeat_stats as rs
from transfer_order import diff, label, measure, EDGES
import transfer_rows as v

METHODS=("X","Z","XV","R")
DEN={"edits":64,"correct":128,"switch":192}
TERMS=("total","order","rule")
DOMAINS=("color","location","color_minus_location")


def combine(a,b,scale=1.):
    return tuple(scale*(x+y) for x,y in zip(a,b,strict=True))


def score(grids):
    """Order 0 here means the requested order. The site never changes.
    Input: two quartets of 8 logits. No prompt values or answer key.
    """
    assert len(grids)==2 and all(len(g)==4 and all(len(x)==8 for x in g) for g in grids)
    x0,x1=map(t.difference,grids)
    ys=[]
    rules=[]
    for grid,x in zip(grids,(x0,x1),strict=True):
        y=tuple(((a-c)+(b-d))*.25 for a,b,c,d in zip(*grid,strict=True))
        rule=t.contrast(grid)["rule"]
        for i,(a,b,c0,d) in enumerate(zip(*grid,strict=True)):
            assert isclose(x[i],(a-b-c0+d)/4,rel_tol=1.e-12,abs_tol=1.e-12)
            assert isclose(rule[i],x[i]+y[i],rel_tol=1.e-12,abs_tol=1.e-12)
        ys.append(y)
        rules.append(rule)
    z=combine(x0,x1,.5)
    mean=combine(*ys,.5)
    rule=combine(*rules,.5)
    assert all(isclose(a,b,rel_tol=1.e-12,abs_tol=1.e-12)
               for a,b in zip(rule,combine(z,mean),strict=True))
    assert t.best(rule)==t.best(combine(z,mean))
    return dict(X=x0,Z=z,XV=combine(x0,mean),R=rule)


def jobs(tag,fresh):
    audit={}
    if not fresh:
        bank=c.bank()
        for (i,dom,code),table in cr.load(tag,audit):
            if code!="ab":
                continue
            full=[c.prompts(bank[i],dom,code,1,o) for o in range(2)]
            short={(u,o):c.reduced(c.prompts(bank[i],dom,code,u,o)) for u,o in product(range(2),repeat=2)}
            loc=[table[1,o]["N_noun_colon"] for o in range(2)]
            def grid(o,q,a,b,rec):
                start=2*(4*q+a)
                texts=[short[u,o][start+j] for u in (1,0) for j in (b,b^1)]
                return texts,cr.short(table,1,o,q,a,b)
            yield i,dom,"old","single",full,loc,grid
        assert audit["direct"]==1024
    else:
        bank=r.bank()
        for (i,dom,vocab,mode,o),data in rs.read(tag,audit):
            if o==0:
                key=(i,dom,vocab,mode)
                full,loc,short,crop=[],[],[],[]
            assert (i,dom,vocab,mode)==key and o==len(full)
            full.append(r.prompts(bank[i],dom,vocab,mode,o))
            loc.append(c.unpack(data["N"],4,64))
            short.append(r.short(full[o]))
            crop.append(c.unpack(data["U"],8,64))
            # rs.read needs actual direct validation, including the independent
            # assignment probes. Never replace it with a counter increment.
            if "direct" in data:
                rs.decode(full[o],data,audit)
            if o==1:
                def grid(o,q,a,b,rec):
                    start=4*(4*q+a)
                    texts=[short[o][start+(k^b)] for k in range(4)]
                    return texts,rs.unit(crop[o],q,a,rec)
                yield (*key,full,loc,grid)
        assert audit["direct"]==512


def predict(order,full,loc,grid):
    choices={method:[] for method in METHODS}
    for q,x in c.POINTS:
        a=t.best(loc[order][16*q+x])
        item=full[order][q][x]
        word=t.ROW.fullmatch(item[1].splitlines()[10+a])[2]
        assert word in ("A","B")
        b=int(word=="A")
        groups=[]
        for o in (order,1-order):
            rec=full[o][q][x]
            literal=t.quartet(item,a,reorder=o!=order)
            texts,scores=grid(o,q,a,b,rec)
            assert len(texts)==len(set(text[1] for text in texts))==4
            assert all(y[1:]==u[1:] for y,u in zip(texts,literal,strict=True))
            assert len(set(rec[3]))==8 and rec[3]==item[3]
            groups.append(scores)
        for method,values in score(groups).items():
            choices[method].append(str(t.best(values)))
    return {k:"".join(pred) for k,pred in choices.items()}


def hits(answer,gold):
    ok=[u==w for u,w in zip(answer,gold,strict=True)]
    return [all(ok[16*q+s] for s in (x,y) for q in range(4)) for x,y in EDGES]


def evaluate(answers,gold):
    """All four choices were made before comparing to the target."""
    out=Counter()
    for m in METHODS:
        counts=measure(answers[m],gold)
        for k,n in counts.items():
            out[m+"_"+k]=n
    a,b=answers["X"],answers["R"]
    out["changed"]=sum(i!=j for i,j in zip(a,b,strict=True))
    out["fixed"]=sum(i!=j==y for i,j,y in zip(a,b,gold,strict=True))
    out["lost"]=sum(i==y!=j for i,j,y in zip(a,b,gold,strict=True))
    out["both_wrong"]=sum(i!=j and y not in (i,j) for i,j,y in zip(a,b,gold,strict=True))
    x,r0=hits(a,gold),hits(b,gold)
    assert (sum(x),sum(r0))==(out["X_edits"],out["R_edits"])
    out["gained_edits"]=sum(j and not i for i,j in zip(x,r0,strict=True))
    out["lost_edits"]=sum(i and not j for i,j in zip(x,r0,strict=True))
    assert out["changed"]==out["fixed"]+out["lost"]+out["both_wrong"]
    assert out["R_correct"]-out["X_correct"]==out["fixed"]-out["lost"]
    assert out["R_edits"]-out["X_edits"]==out["gained_edits"]-out["lost_edits"]
    return out


def get_histories(tag,fresh):
    base="repeat" if fresh else "cross"
    scope={} if fresh else dict(code="ab",rule=1)
    def key(row):
        return int(row["index"]),row["domain"],row.get("vocab","old"),row.get("mode","single")
    refs={"N_X":"X"} if fresh else {"N_X":"X","N_rule_both":"R"}
    old={(*key(z),int(z["order"])):z for z in v.rows(base+".predictions",tag,**scope)}
    hist={(*key(z),z["method"]):z for z in v.rows(base+".histories",tag,**scope) if z["method"] in refs}
    n=48*8 if fresh else 96*2
    assert len(old)==2*n and len(hist)==n*len(refs)
    result={}
    for i,dom,vocab,mode,full,loc,grid in jobs(tag,fresh):
        totals=Counter()
        idx=i,dom,vocab,mode
        assert idx not in result
        for o in range(2):
            pred=predict(o,full,loc,grid)
            gold="".join(label(full[o][q][x]) for q,x in c.POINTS)
            ref=old.pop((*idx,o))
            assert gold==ref["gold"] and all(pred[v0]==ref[k] for k,v0 in refs.items())
            totals.update(evaluate(pred,gold))
        for name,m in refs.items():
            before=hist.pop((*idx,name))
            assert all(totals[m+"_"+k]==int(before[k]) for k in DEN)
        result[idx]=dict(totals)
    assert len(result)==n and not old and not hist
    return result


def parts(counts):
    x,z,xv,r0=counts
    order=.5*((z-x)+(r0-xv))
    rule=.5*((xv-x)+(r0-z))
    assert order+rule==r0-x
    return dict(total=r0-x,order=order,rule=rule)


def agreement(tag,domain,metric,seq,den):
    # Compute the *original* orientation separately: sign-reversing empirical
    # percentiles at indices 500 and 19500 can shift a rank by one.
    orig=v.one("cross.intervals",tag,domain=domain,code="ab",rule=1,metric=metric,
               contrast="N_X-N_rule_both")
    rev=diff([-x for x in seq],den)
    assert int(orig["denominator"])==den and float(orig["delta"])==-sum(seq)
    for k,x in rev.items():
        assert abs(x-float(orig["pp" if k=="change" else k]))<1.e-8


def summaries(tag,fresh,rows):
    n=48 if fresh else 96
    settings=product(r.VOCAB,r.MATCH) if fresh else [("old","single")]
    for vocab,mode in settings:
        for dom in DOMAINS:
            def record(i):
                if dom in r.DOMAINS:
                    return rows[i,dom,vocab,mode]
                a=rows[i,"color",vocab,mode]
                b=rows[i,"location",vocab,mode]
                assert set(a)==set(b)
                return {k:u-b[k] for k,u in a.items()}
            history=[record(i) for i in range(n)]
            extra={k:sum(row[k] for row in history) for k in (
                "changed","fixed","lost","both_wrong","gained_edits","lost_edits")}
            for metric,per in DEN.items():
                den=per*n
                vals=[[row[m+"_"+metric] for m in METHODS] for row in history]
                totals=dict(zip(METHODS,map(sum,zip(*vals,strict=True)),strict=True))
                estimates=parts(totals.values())
                for term in TERMS:
                    seq=[parts(z)[term] for z in vals]
                    assert sum(seq)==estimates[term]
                    if not fresh and dom in r.DOMAINS and term=="total":
                        agreement(tag,dom,metric,seq,den)
                    stats=diff(seq,den)
                    yield dict(domain=dom,vocab=vocab,mode=mode,metric=metric,term=term,
                        histories=n,den=den,**totals,**extra,delta=sum(seq),**stats)


def decision(rows):
    subset={row["domain"]:row for row in rows if row["vocab"]=="new" and row["mode"]=="single"
            and row["metric"]=="edits" and row["term"]=="total"}
    assert set(subset)==set(DOMAINS)
    return (subset["color"]["low"]>0 and subset["location"]["high"]<0 and
            subset["color_minus_location"]["low"]>0)


def main(fresh=False):
    if not __debug__:
        raise RuntimeError("Verification needs assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("q15","g2"))
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    name="repeat" if fresh else "cross"
    hist=get_histories(args.tag,fresh)
    records=[dict(index=i,domain=d,vocab=vocab,mode=mode,**row) for (i,d,vocab,mode),row in hist.items()]
    rows=list(summaries(args.tag,fresh,hist))
    assert len(rows)==(108 if fresh else 27)
    if fresh and args.tag=="q15":
        print("Held-out reversal, new/single, all 3 bounds:",decision(rows))
    for suffix,table in (("budget",rows),("budget_histories",records)):
        p.export(p.OUT/f"{name}_{args.tag}_{suffix}.csv",p.csv_bytes(table),args.write)
    for row in rows:
        if row["metric"]=="edits" and row["term"]=="total":
            print(args.tag,name,row["vocab"],row["mode"],row["domain"],
                  *(row[k] for k in METHODS),*(round(row[k],3) for k in ("change","low","high")))


if __name__=="__main__":
    main()
