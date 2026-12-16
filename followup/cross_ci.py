"""Frozen V96 history-paired comparisons including cycle sensitivity."""
import argparse

import blend_data as bd
import cross_data as c
import cross_stats as s
from orbit_ci import effect
import panel as p

DEN=dict(edits=6144,correct=12288,lost=12288,switch=18432,own_both=6144)
MAIN=("B","J")
FACTOR=("R_X","N_U")
FOUR=("N_flip_both","N_rule_both","N_double_both")
EXTRA=("N_flip","N_rule","N_double","N_full","N_keep","L_X","W_X","P_X","N_mask_X",
       "N_mask_U","R_U","N_J","F","next_X")


def comparisons():
    for other in (*MAIN,*FACTOR,*FOUR,*EXTRA):
        full=other in (*MAIN,*FACTOR,*FOUR,"N_flip","P_X")
        yield "N_X-"+other,{"N_X":1,other:-1},tuple(DEN) if full else ("edits","correct"),full
    yield "interaction",{"N_X":1,"N_U":-1,"R_X":-1,"R_U":1},("edits","correct"),True
    for left,right in (("P_X","R_X"),("P_X","P_U"),("N_U","R_U"),("R_X","R_U"),("N_flip","N_U")):
        yield left+"-"+right,{left:1,right:-1},("edits","correct"),False


def rounded(z):
    return {k:round(v,8) if isinstance(v,float) else v for k,v in z.items()}


def build(tag):
    hist={}
    for row in p.read_csv(p.OUT/f"cross_{tag}_histories.csv"):
        key=(row["domain"],row["code"],int(row["rule"]),row["method"],int(row["index"]))
        assert key not in hist and all(int(row[k])==v for k,v in (("questions",128),("edges",64),("unrelated",192)))
        hist[key]={k:int(row[k]) for k in DEN}
    assert len(hist)==96*8*len(s.METHODS)
    ledger={}
    for row in p.read_csv(p.OUT/f"cross_{tag}_summary.csv"):
        key=row["domain"],row["code"],int(row["rule"]),row["method"]
        for metric in DEN:
            total=sum(hist[(*key,i)][metric] for i in range(96))
            assert total==int(row[metric])
            ledger[(*key,metric)]=total
    assert len(ledger)==8*len(s.METHODS)*len(DEN)
    tables=[]
    decisions=[]
    for scope in c.SCOPES:
        dom,code,r=scope
        metrics={}
        for label,weights,names,robust in comparisons():
            for name in names:
                seq=tuple(sum(q*hist[(*scope,k,i)][name] for k,q in weights.items()) for i in range(96))
                report=effect(seq,DEN[name],robust)
                assert report["delta"]==sum(q*ledger[(*scope,k,name)] for k,q in weights.items())
                metrics[label,name]=report
                tables.append(dict(domain=dom,code=code,rule=r,contrast=label,metric=name,**rounded(report)))
        def beats(other,metric,key):
            return metrics["N_X-"+other,metric][key]>0
        def both(others,key):
            return int(all(beats(other,metric,key) for other in others for metric in ("edits","correct")))
        valid=both(MAIN,"low")
        safe=int(all(metrics["N_X-J",k]["delta"]<=0 for k in ("lost","switch")))
        factors=int(all(beats(k,"edits","low") for k in FACTOR))
        equal=int(all(beats(k,"edits","low") for k in FOUR))
        decisions.append(dict(domain=dom,code=code,rule=r,primary=int(code=="ab" and r==1),against_B_J=valid,
              damage_switch=safe,meets=valid*safe,cycle=both(MAIN,"cycle_low")*safe,
              factor_edits=factors,matched_edits=equal,matched_both=both(FOUR,"low"),
              adequate_subsets=int(all(beats(k,m,v) for k in MAIN for m in ("edits","correct")
                                        for v in ("bank0","bank1")))))
        print(tag,dom,code,r,"primary-style checks",valid,safe,factors,equal,flush=True)
    return tables,decisions


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    tables,decisions=build(a.tag)
    for k,v in (("intervals",tables),("decisions",decisions)):
        p.export(p.OUT/f"cross_{a.tag}_{k}.csv",p.csv_bytes(v),a.write)
    print(a.tag,"V96 verified",len(tables),"paired effects")
