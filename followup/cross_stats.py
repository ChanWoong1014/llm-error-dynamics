"""V96. Direct matched comparisons on the saved raw score table."""
import argparse
from collections import Counter,defaultdict
from itertools import product

import blend_data as bd
import cross_data as c
import cross_read as cr
import cross_text as ct
import panel as p
from shift import emit,totals

FORMS=("U","flip","rule","double","X")
NORMAL=tuple(cr.ROUTES)+("P","W")
CONTROLS=("first","next")
COST={"B":(1,0),"F":(1,0),"J":(1,1)}
for source,form in product(NORMAL,FORMS):
    COST[source+"_"+form]=(4 if source=="P" else 1,{"U":1,"X":4}.get(form,2))
for name in NORMAL[1:]:
    COST[name+"_J"]=(4 if name=="P" else 1,1)
for source in CONTROLS:
    COST[source+"_X"]=(1,4)
for name in FORMS[0:-1]:
    COST["N_"+name+"_both"]=(1,2 if name=="U" else 4)
for name in ("N_full","N_keep"):
    COST[name]=(4,0)
COST.update(N_mask_X=(1,4),N_mask_U=(1,1))
# Only a structural control. W can omit model computations on the long prompt.
for name in FORMS:
    f,s=COST["W_"+name]
    COST["W_"+name]=0,s
COST["first_X"]=(0,4)
METHODS=tuple(COST)
POINTS=c.POINTS
RANGE=range(4)


def audit_metadata(raw):
    """The scored export extends the raw-reader audit by the ordered method list."""
    assert set(raw)=={"stamp","jobs","max_relative","direct","max_direct_delta","sizes","entries"}
    return dict(raw,methods=list(METHODS))


def mean(a,b):
    return tuple((x+y)*.5 for x,y in zip(a,b,strict=True))


def literals(full):
    # Status strings are extracted only from literal verdicts. Inversion of
    # this input index does not reveal the truth of any new response.
    words=[tuple(ct.ROW.fullmatch(line)[2] for line in item[1].splitlines()[10:14])
           for item in full[0]]
    assert len(set(words))==16 and len(set(words[-1]))==1
    status=[tuple(int(w==words[-1][0]) for w in v) for v in words]
    inverse={bits:j for j,bits in enumerate(status)}
    assert len(inverse)==16
    return status,inverse


def make_quartet(tables,r,o,q,a,b):
    z=cr.short(tables,r,o,q,a,b)
    alt=cr.short(tables,r,1-o,q,a,b)
    first=ct.contrast(z)
    second=ct.contrast(alt)
    assert all(x==-y for x,y in zip(first["X"],ct.difference([z[1],z[0],z[3],z[2]])))
    return first,{k:mean(first[k],second[k]) for k in FORMS[:-1]}


def predict(full,tables,r,o):
    """Reads input and cached scores only. No history, evaluation labels or targets."""
    tab=tables[r,o]
    pred={k:{} for k in METHODS}
    status,inverse=literals(full)
    assert ct.prompts(full[0][0])[0]==[group[0] for group in full]
    compact={(q,a,b):make_quartet(tables,r,o,q,a,b) for q,a,b in c.UNIT}
    readouts={k:[] for k in cr.READERS}
    readouts.update(P=[],W=[],first=[],next=[])
    tie=0
    tied=Counter()
    for x in range(16):
        matrix=[tab[cr.ROUTES["R"]][q*16+x] for q in RANGE]
        assigned,same=ct.assign(matrix)
        tie+=int(same)
        for reader in cr.READERS:
            scores=[tab[reader][q*16+x] for q in RANGE]
            tied[reader]+=sum(v.count(max(v))>1 for v in scores)
            readouts[reader].append(tuple(map(ct.best,scores)))
        readouts["P"].append(assigned)
        readouts["W"].append(tuple(ct.literal_site(group[x]) for group in full))
        readouts["first"].append((0,0,0,0))
        readouts["next"].append(tuple((a+1)%4 for a in readouts[cr.ROUTES["N"]][x]))
        for q in RANGE:
            idx=q*16+x
            item=full[q][x]
            pred["B"][q,x]=ct.best(tab["B"][idx])
            pred["F"][q,x]=ct.best(tab["F"][idx])
            for name in (*NORMAL,*CONTROLS):
                a=readouts[cr.ROUTES.get(name,name)][x][q]
                b=status[x][a]
                z,balanced=compact[q,a,b]
                if name in CONTROLS:
                    pred[name+"_X"][q,x]=ct.best(z["X"])
                    continue
                for form in FORMS:
                    pred[name+"_"+form][q,x]=ct.best(z[form])
                fused="J" if name=="R" else name+"_J"
                pred[fused][q,x]=ct.best(mean(tab["F"][idx],z["U"]))
                if name!="N":
                    continue
                for form in FORMS[:-1]:
                    pred["N_"+form+"_both"][q,x]=ct.best(balanced[form])
                for form in ("X","U"):
                    pred["N_mask_"+form][q,x]=ct.mask(item,a,z[form])
                words=status[x]
                flip=inverse[tuple(b^(j==a) for j,b in enumerate(words))]
                assert flip!=x
                other=tables[1-r,o]["B"]
                for mode in ("full","keep"):
                    # With a reversed map, flipping all OTHER labels preserves
                    # their meanings. The affected site's two labels stay crossed.
                    third=flip^15 if mode=="keep" else x
                    fourth=x^15 if mode=="keep" else flip
                    vectors=(tab["B"][idx],tab["B"][q*16+flip],
                             other[q*16+third],other[q*16+fourth])
                    pred["N_"+mode][q,x]=ct.best(ct.difference(vectors))
    assert all(len(x)==64 for x in pred.values())
    return pred,readouts,tie,tied


def describe(h,readouts,tie,tied):
    correct=tuple(h["order"].index(str(q)) for q in RANGE)
    assert readouts["W"]==[correct]*16
    for reader,views in readouts.items():
        z=Counter(n=64,groups=16,hits=0,same=0,complete=0,first=0,
                  ties=tie if reader=="P" else tied[reader])
        for picks in views:
            z["hits"]+=sum(x==y for x,y in zip(picks,correct))
            z["same"]+=int(len(set(picks))==1)
            z["complete"]+=int(picks==correct)
            z["first"]+=picks.count(0)
        yield reader,z


def build(tag):
    meta={}
    bank=c.bank()
    overview=defaultdict(Counter)
    by_history=defaultdict(Counter)
    route=defaultdict(Counter)
    errors=defaultdict(Counter)
    summaries=[]
    recorded=[]
    for (i,dom,code),tables in cr.load(tag,meta):
        h=bank[i]
        for r,o in product(c.d.RULES,range(2)):
            scope=dom,code,r
            full=c.prompts(h,dom,code,r,o)
            pred,views,tie,tied=predict(full,tables,r,o)
            gold={(q,x):c.d.target(h,q,x,r) for q,x in POINTS}
            for reader,values in describe(h,views,tie,tied):
                route[(*scope,reader)].update(values)
            for method,answer in pred.items():
                counts=totals(answer,gold,pred["B"])
                overview[(*scope,method)].update(counts)
                by_history[(i,*scope,method)].update(counts)
            recorded.append(dict(index=i,domain=dom,code=code,rule=r,order=o,
                 gold=p.digits(gold[z] for z in POINTS),
                 **{k:p.digits(pred[k][z] for z in POINTS) for k in METHODS}))
            for q,x in POINTS:
                j=h["order"].index(str(q))
                a=views["N_noun_colon"][x][q]
                picked=pred["N_X"][q,x]
                hit=picked==gold[q,x]
                rival=pred["N_mask_X"][q,x]
                err=errors[scope]
                err.update(dict(n=1,row_error=int(j!=a),total_lost=int(not hit),
                      right_row_lost=int(j==a and not hit),wrong_row_lost=int(j!=a and not hit),
                      off_pair=int(j==a and rival!=picked),
                      ordering=int(j==a and rival!=gold[q,x]),
                      masked_fixed=int(not hit and rival==gold[q,x]),
                      masked_lost=int(hit and rival!=gold[q,x]),
                      original_correct=int(hit and pred["B"][q,x]==picked),
                      raw_rescued=int(hit and pred["N_U"][q,x]!=picked),
                      raw_damaged=int(not hit and pred["N_U"][q,x]==gold[q,x])))
        if (i+1)%24==0 and (dom,code)==("location","ar"):
            print(tag,i+1,"V96 histories",flush=True)
    for (dom,code,r,name),values in overview.items():
        assert (values["questions"],values["edges"],values["unrelated"])==(12288,6144,18432)
        assert values["correct"]==overview[dom,code,r,"B"]["correct"]+values["fixed"]-values["lost"]
        f,s=COST[name]
        # Qwen L reads the last position after the F recipient. Its intact
        # activations cannot be recovered from that same F forward.
        if tag=="q15" and name=="L_J":
            f+=1
        size=meta["sizes"][dom]
        summaries.append(dict(domain=dom,code=code,rule=r,method=name,full=f,short=s,
             tokens=f*size["full"]+s*size["short"],**values))
    assert len(overview)==len(METHODS)*8 and len(by_history)==len(overview)*96
    assert len(recorded)==1536
    for k,v in errors.items():
        assert v["total_lost"]==v["right_row_lost"]+v["wrong_row_lost"]==12288-overview[(*k,"N_X")]["correct"]
    keys=("domain","code","rule")
    meta=audit_metadata(meta)
    return dict(summary=summaries,histories=emit(by_history,("index",*keys,"method")),
           predictions=recorded,selection=emit(route,(*keys,"reader")),errors=emit(errors,keys)),meta


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    tables,report=build(a.tag)
    for key,rows in tables.items():
        p.export(p.OUT/("cross_"+a.tag+"_"+key+".csv"),p.csv_bytes(rows),a.write)
    p.export(p.OUT/f"cross_{a.tag}_audit.json",p.json_bytes(report),a.write)
    print(a.tag,"V96 verified",report["direct"],"direct trials",report["max_direct_delta"],"peak")
