"""R48V. Repeated-answer bounds, held-out candidate words and order effects."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import isfinite

import allocation as a
import cross_text as t
import paired48
import panel as p
from records import verify_model
import repeat_data as d
import repeat_decode as dc
import shift

SEED=995549
COST={"B":(1,0),"N_U":(1,1),"N_X":(1,4),"N_mask_X":(1,4),
      "W_X":(0,4),"W_mask_X":(0,4),"perm_mask_X":(4,4)}
for mode,kind in product(("open","join","top","center","low"),("U","X")):
    reads=4 if mode in ("join","center","low") else 1
    COST["perm_"+mode+"_"+kind]=(4,reads*(1 if kind=="U" and mode=="open" else 4))
SCOPES=tuple(product(d.DOMAINS,d.VOCAB,d.MATCH))
COMP=(("perm_join_X","N_X"),("perm_center_X","perm_join_X"),("perm_center_X","N_X"),
      ("perm_center_X","perm_open_X"),("perm_low_X","perm_center_X"),("N_X","B"))
DEN={"correct":6144,"edits":3072,"lost":6144,"switch":9216}


def read(tag,audit):
    source=json.loads((p.OUT/f"repeat_{tag}.json").read_bytes())
    cfg,stamp=source["config"],source["stamp"]
    assert p.fingerprint(cfg)==stamp and cfg["tag"]==tag and cfg["batch"]==16
    assert cfg["histories"]==p.fingerprint(d.bank()) and cfg["jobs"]==p.fingerprint(d.JOBS)
    verify_model(tag,cfg)
    screen=p.OUT/f"mapprobe_{tag}_screen.csv"
    assert p.filehash(screen)==cfg["screen"] and cfg["reader"]==d.c.SELECTED[tag]["N"]
    row,=[r for r in p.read_csv(screen) if r["kind"]=="all" and r["form"]=="native"]
    assert (row["query"],row["key"])==("noun","colon")
    assert cfg["reader"]==[int(row[v]) for v in ("layer","head")]
    assert set(d.SOURCES)<=cfg["sources"].keys()
    for path,digest in cfg["sources"].items():
        location=(p.ROOT/path).resolve()
        assert location.is_relative_to(p.ROOT) and p.filehash(location)==digest
    token=json.loads(d.TOKEN.read_bytes())[tag]
    hashes=[]
    audit.update(stamp=stamp,sizes=token["sizes"],jobs=0,direct=0,peak=0.)
    for j,(job,rec) in enumerate(zip(d.JOBS,source["entries"],strict=True)):
        assert tuple(rec["job"])==job and rec["stamp"]==stamp
        z=rec["result"]
        assert p.fingerprint(z)==rec["sha"] and z["sha"]==token["jobs"][j]
        assert z["meta"]==token["sizes"][job[1]] and ("direct" in z)==(job[0] in d.DIRECT)
        audit["jobs"]+=1
        hashes.append(rec["sha"])
        yield job,z
    assert audit["jobs"]==768 and audit["direct"]==512
    audit["entries"]=p.fingerprint(hashes)


def compare(v,w):
    assert t.best(v)==t.best(w) and all(isfinite(x) for x in w)
    err=max(abs(x-y) for x,y in zip(v,w,strict=True))
    assert err<.0002
    return err


def unit(grid,q,site,record):
    start=(q*4+site)*4
    bit=int(record[1].splitlines()[10+site].endswith(": A."))
    return [grid[start+(j^bit)] for j in range(4)]


def decode(groups,z,audit):
    loc=d.c.unpack(z["N"],4,64)
    full=d.c.unpack(z["B"],8,64)
    crops=d.c.unpack(z["U"],8,64)
    predictions={m:{} for m in COST}
    detail=defaultdict(Counter)
    sets=defaultdict(list)
    probes=dict(zip(d.STATES,z["direct"],strict=True)) if "direct" in z else {}
    for x in range(16):
        matrix=loc[x::16]
        routes,tie=a.routes(matrix)
        chosen=routes["perm"]
        grids=[unit(crops,q,site,groups[q][x]) for q,site in enumerate(chosen)]
        votes,support,tie2=dc.score(grids)
        if x in probes:
            obs=probes[x]
            assert tuple(obs["sites"])==chosen
            assert {name:tuple(answers) for name,answers in obs["votes"].items()}==votes
            for q in d.c.RANGE:
                delta=max(compare(full[16*q+x],obs["B"][q]),compare(matrix[q],obs["N"][q]),
                          *(compare(y,w) for y,w in zip(grids[q],obs["U"][q],strict=True)))
                audit["peak"]=max(audit["peak"],delta)
                audit["direct"]+=1
        for k,values in support.items():
            sets[k].append(values)
        for q in d.c.RANGE:
            record=groups[q][x]
            k=q,x
            predictions["B"][k]=t.best(full[q*16+x])
            for name,v in votes.items():
                predictions["perm_"+name][k]=v[q]
            for source,site in (("N",routes["ind"][q]),("perm",chosen[q])):
                grid=unit(crops,q,site,record)
                effect=t.difference(grid)
                if source=="N":
                    predictions["N_U"][k]=t.best(grid[0])
                    predictions["N_X"][k]=t.best(effect)
                else:
                    assert t.best(effect)==predictions["perm_open_X"][k]
                predictions[source+"_mask_X"][k]=t.mask(record,site,effect)
            # Oracle row control and diagnostics only.
            ref=t.literal_site(record)
            contrast=t.difference(unit(crops,q,ref,record))
            predictions["W_X"][k]=t.best(contrast)
            predictions["W_mask_X"][k]=t.mask(record,ref,contrast)
            _,short,_,words=d.c.bd.compact(record,ref)
            target=tuple(sorted(words.index(line.split()[-1][:-1]) for line in short.splitlines()[2:4]))
            assert len(set(target))==2
            for method,v in support.items():
                info=detail[method]
                info["questions"]+=1
                info["ind_hit"]+=routes["ind"][q]==ref
                info["perm_hit"]+=chosen[q]==ref
                info["exact_set"]+=v[q]==target
                info["overlap"]+=len(set(v[q])&set(target))
                info["outside"]+=predictions["perm_"+method+"_X"][k] not in target
                if q==0:
                    info["states"]+=1
                    info["row_tie"]+=tie
                    info["allocation_tie"]+=tie2
                    info["all_hit"]+=chosen==tuple(t.literal_site(g[x]) for g in groups)
    assert all(len(v)==64 for v in predictions.values())
    return predictions,sets,detail


def limits(gold,pred,sets,modes,shared):
    overlap=[x for x in range(16) if len({gold[q,x] for q in d.c.RANGE})<4]
    disallowed=sum(x in overlap or y in overlap for x,y,q in shift.EDGES)
    assert (len(overlap),disallowed)==((4,12) if shared else (0,0))
    for mode,groups in sets.items():
        val=modes[mode]
        stable=len(set(groups))==1
        val["units"]+=1
        val["unchanged"]+=stable
        val["contains"]+=sum(g in groups[x][q] for (q,x),g in gold.items())
        val["all_contain"]+=sum(all(gold[q,x] in groups[x][q] for q in d.c.RANGE) for x in range(16))
        if mode!="join":
            continue
        assert all(sorted(j for group in state for j in group)==list(range(8)) for state in groups)
        for kind in ("U","X"):
            ans=pred["perm_join_"+kind]
            actual=shift.totals(ans,gold,pred["B"])
            assert all(len({ans[q,x] for q in d.c.RANGE})==4 for x in range(16))
            assert actual["edits"]<=32-disallowed and actual["correct"]<=64-len(overlap)
            if shared and stable:
                assert actual["edits"]<=12 and actual["correct"]<=56
        val["unreachable"]+=disallowed
        val["bound"]+=12 if stable and shared else 32-disallowed


def intervals(hist,ordered):
    for dom,vocab,mode in SCOPES:
        scope=dom,vocab,mode
        for left,right in COMP:
            for metric,den in DEN.items():
                series=[(hist[(i,*scope,left)][metric]-hist[(i,*scope,right)][metric])*4800/den
                        for i in range(48)]
                yield dict(domain=dom,vocab=vocab,mode=mode,contrast=left+"-"+right,
                           metric=metric,den=den,**paired48.effect(SEED,series))
        for method in ("W_X","N_X"):
            for metric in ("edits","correct"):
                den=DEN[metric]//2
                series=[(ordered[(i,*scope,0,method)][metric]-ordered[(i,*scope,1,method)][metric])*4800/den
                        for i in range(48)]
                yield dict(domain=dom,vocab=vocab,mode=mode,contrast=method+"_Afirst-Bfirst",
                           metric=metric,den=den,**paired48.effect(SEED,series))


def decisions(estimates,summary):
    for dom in d.DOMAINS:
        for check,mode,keys in (("new_words","single",("perm_join_X-N_X",)),
            ("allow_repeats","shared",("perm_center_X-perm_join_X","perm_center_X-N_X")),
            ("order","single",("W_X_Afirst-Bfirst",))):
            rows=[r for r in estimates if (r["domain"],r["vocab"],r["mode"])==(dom,"new",mode)
                 and r["contrast"] in keys and r["metric"] in ("edits","correct")]
            assert len(rows)==2*len(keys)
            positive=lambda key:int(all(r[key]>0 for r in rows))
            unsafe=""
            if check!="order":
                pairs=[k.split("-") for k in keys]
                unsafe=int(any(summary[dom,"new",mode,left][v]>summary[dom,"new",mode,right][v]
                               for left,right in pairs for v in ("lost","switch")))
            yield dict(domain=dom,check=check,n=len(rows),positive=positive("change"),
                passes=positive("change")*positive("low"),cycle=positive("cycle_low"),
                banks=positive("bank0")*positive("bank1"),any_more_harm=unsafe)


def build(tag):
    bank=d.bank()
    audit={}
    hist=defaultdict(Counter)
    byorder=defaultdict(Counter)
    detailed=defaultdict(Counter)
    summary=defaultdict(Counter)
    ordered=defaultdict(Counter)
    responses=[]
    for job,z in read(tag,audit):
        i,dom,vocab,mode,o=job
        scope=dom,vocab,mode
        h=bank[i]
        groups=d.prompts(h,dom,vocab,mode,o)
        answers,sets,detail=decode(groups,z,audit)
        variant=d.variant(h,mode)
        gold={(q,x):d.c.d.target(variant,q,x,1) for q,x in d.c.POINTS}
        limits(gold,answers,sets,detail,mode=="shared")
        assert all((gold[q,x]!=gold[q,y])==(q==k) for x,y,k in shift.EDGES for q in d.c.RANGE)
        fields=dict(zip(d.KEYS,job))
        fields["gold"]=p.digits(gold.values())
        for method,answer in answers.items():
            fields[method]=p.digits(answer[k] for k in gold)
            stats=shift.totals(answer,gold,answers["B"])
            summary[(*scope,method)].update(stats)
            hist[(i,*scope,method)].update(stats)
            byorder[(*scope,o,method)].update(stats)
            ordered[(*job,method)]=stats
        for method,values in detail.items():
            detailed[(*scope,method)].update(values)
        responses.append(fields)
        if len(responses)%192==0:
            print(tag,"R48V",len(responses),flush=True)
    labels=d.KEYS[1:-1]
    tables=[]
    for (dom,vocab,mode,method),z in summary.items():
        assert (z["questions"],z["edges"],z["unrelated"])==(6144,3072,9216)
        f,s=COST[method]
        size=audit["sizes"][dom]
        tables.append(dict(domain=dom,vocab=vocab,mode=mode,method=method,full=f,short=s,
            tokens=f*size["full"]+s*size["short"],**z))
    cross=list(intervals(hist,ordered))
    assert len(tables)==136 and len(cross)==224 and len(hist)==len(tables)*48
    return dict(summary=tables,order=shift.emit(byorder,(*labels,"order","method")),
          support=shift.emit(detailed,(*labels,"kind")),histories=shift.emit(hist,("index",*labels,"method")),
          predictions=responses,intervals=cross,decisions=list(decisions(cross,summary))),audit


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.c.bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a0=parser.parse_args()
    result,report=build(a0.tag)
    for name,rows in result.items():
        p.export(p.OUT/f"repeat_{a0.tag}_{name}.csv",p.csv_bytes(rows),a0.write)
    p.export(p.OUT/f"repeat_{a0.tag}_audit.json",p.json_bytes(report),a0.write)
    print(a0.tag,"R48V verified",report["direct"],"direct",report["peak"])
    print(*result["decisions"],sep="\n")
