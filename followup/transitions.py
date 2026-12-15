"""Post-hoc fixed-answer audit: update, preservation and gate-created flips.

No model code. Outputs stay separate from plan-based summaries.
"""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
import math

import panel as p
import gate_stats as gate
import offset_data as od
import offset_stats as oscore
import confirm_stats as confirm
import confirm_data as cd

PANELS=[f"gate_{tag}_{code}" for tag,code in p.PANELS]+["confirm_fixed"]+[
        f"offset_{tag}" for tag in p.HEADS]
MIX={"G":"C","GF":"F","H":"C","V":"F","V2":"F","K":"C","J":"T"}
DENOM={"update_ok":32,"kept_ok":96,"kept_flip":96,"follow":96}
EDITS=[(b,b^(8>>k),k) for b,k in product(range(16),range(4)) if b&(8>>k)==0]
assert len(EDITS)==32


def unpack(key):
    """Return only candidate IDs and action flags at each state and question."""
    parts=key.split("_")
    if parts[0]=="gate":
        names=("B","C","U","F","D","G","GF","H")
        for h,group in zip(p.histories(),gate.read_panel(*parts[1:]),strict=True):
            answers,flags={},{}
            for ix,item in group.items():
                answers[ix]={m:item["pred"][gate.choose(item,m)] for m in names}
                flags[ix]={m:item["flags"][m] for m in names if m in MIX}
            yield h,answers,flags
    elif key=="confirm_fixed":
        for h,group in zip(cd.bank(),confirm.evidence("fixed"),strict=True):
            answers,flags={},{}
            for item in group:
                ix=(item["b"],item["query"])
                answers[ix]={m:confirm.result(item,m,False) for m in cd.TASKS["fixed"]}
                flags[ix]={m:bool(int(item[m+"_use"])) for m in answers[ix] if m in MIX}
            yield h,answers,flags
    else:
        assert parts[0]=="offset"
        tag=parts[1]
        lookup=od.freeze(tag)
        for h,group in zip(od.bank(),oscore.evidence(tag,lookup),strict=True):
            answers,flags={},{}
            for ix,item in group.items():
                choice=od.select(item["bits"],od.scores(item),lookup["table"])
                choice["O"]=h["order"].index(str(ix[1]))
                ids={m:oscore.answer(item,m)[0] for m in od.SCORES}
                answers[ix]={m:ids[f"R{j}" if j is not None else "B"] for m,j in choice.items()}
                flags[ix]={m:j is not None for m,j in choice.items() if m in MIX}
            yield h,answers,flags


def gold(h,b,q):
    return int(h["colors"][2*q+((b>>(3-q))&1)])


def tally(h,answers,flags,branches=MIX):
    assert set(answers)==set(flags)==set(product(range(16),range(4)))
    methods=list(answers[0,0])
    policy=[m for m in methods if m in branches]
    stats={m:Counter() for m in methods}
    examples=[]
    for ix in answers:
        assert list(answers[ix])==methods
        assert set(flags[ix])==set(policy)
        assert all(x in range(8) for x in answers[ix].values())
        for m in policy:
            expected=answers[ix][branches[m] if flags[ix][m] else "B"]
            assert answers[ix][m]==expected,("Action disagrees with a single branch",ix,m)
    for a,b,changed in EDITS:
        assert gold(h,a,changed)!=gold(h,b,changed)
        for m,c in stats.items():
            update=keep=True
            for q in range(4):
                left,right=answers[a,q],answers[b,q]
                x,y=left[m],right[m]
                ok=x==gold(h,a,q) and y==gold(h,b,q)
                if q==changed:
                    update=ok
                    c["update_ok"]+=ok
                    c["update_static"]+=x==y
                    c["update_wrong_flip"]+=x!=y and not ok
                    continue
                keep=keep and ok
                base=left["B"]==right["B"]==gold(h,a,q)
                assert gold(h,a,q)==gold(h,b,q)
                c["kept_ok"]+=ok
                c["kept_flip"]+=x!=y
                c["kept_static_wrong"]+=x==y and not ok
                c["kept_fixed"]+=ok and not base
                c["kept_lost"]+=base and not ok
                old,new=[int(h["colors"][2*q+k]) for k in (0,1)]
                c["follow"]+=(x,y)==(old,new)
                c["oppose"]+=(x,y)==(new,old)
                c["other_flip"]+=x!=y and (x not in (old,new) or y not in (old,new))
                if m in policy:
                    arm=branches[m]
                    switched=flags[a,q][m]!=flags[b,q][m]
                    pure=x!=y and left["B"]==right["B"] and left[arm]==right[arm]
                    c["switch"]+=switched
                    c["switch_flip"]+=switched and x!=y
                    c["mix_only"]+=pure
                    c["mix_from_base_ok"]+=pure and base
                    c["mix_from_arm_ok"]+=pure and left[arm]==gold(h,a,q)
                    if pure:
                        assert switched
                        examples.append(dict(method=m,state0=a,state1=b,flip=changed,q=q,
                                  gold=gold(h,a,q),base=left["B"],arm=arm,always=left[arm],
                                  use0=int(flags[a,q][m]),use1=int(flags[b,q][m]),answer0=x,answer1=y))
            c["edits"]+=update and keep
            c["update_only_failed"]+=not update and keep
            c["keep_only_failed"]+=update and not keep
            c["both_failed"]+=not update and not keep
    for m,c in stats.items():
        assert c["edits"]+c["update_only_failed"]+c["keep_only_failed"]+c["both_failed"]==32
        assert c["update_ok"]==c["edits"]+c["keep_only_failed"]
        assert c["update_ok"]+c["update_static"]+c["update_wrong_flip"]==32
        assert c["kept_ok"]+c["kept_flip"]+c["kept_static_wrong"]==96
        assert c["kept_ok"]==stats["B"]["kept_ok"]+c["kept_fixed"]-c["kept_lost"]
        assert c["kept_flip"]==c["follow"]+c["oppose"]+c["other_flip"]
        if m in policy:
            assert c["mix_only"]<=c["switch_flip"]<=c["switch"]
            assert c["mix_from_base_ok"]+c["mix_from_arm_ok"]<=c["mix_only"]
    return stats,examples


@lru_cache(maxsize=None)
def quantiles(family,values):
    if len(set(values))==1:
        return (sum(values),)*2
    if family=="gate":
        draws=gate.samples(96)
    elif family=="confirm":
        draws=confirm.draws()
    else:
        draws=oscore.draws()
    assert len(draws)==20000 and len(draws[0])==len(values)
    simulations=sorted(sum(map(values.__getitem__,ids)) for ids in draws)
    return tuple(simulations[math.ceil(x*len(draws))-1] for x in (.025,.975))


def report(key,write):
    family=key.split("_")[0]
    histories=[]
    cases=[]
    for i,(h,answers,flags) in enumerate(unpack(key)):
        cnt,examples=tally(h,answers,flags)
        histories.append(cnt)
        cases.extend(dict(index=i,**e) for e in examples)
    n=len(histories)
    assert n==(96 if family=="gate" else 48)
    # The original 8-answer metric must agree for every individual history.
    logged={(int(x["index"]),x["method"]):int(x["edits"])
            for x in p.read_csv(p.OUT/(key+"_histories.csv"))}
    table=[]
    keys=sorted(set(k for c in histories[0].values() for k in c))
    for m in histories[0]:
        assert all(logged[i,m]==h[m]["edits"] for i,h in enumerate(histories))
        row=dict(panel=key,method=m,edges=n*32,unrelated=n*96)
        for k in keys:
            if k not in histories[0][m]:
                row[k]=""
            else:
                row[k]=sum(h[m][k] for h in histories)
        table.append(row)
    pairs=[]
    for a,b in (("G","B"),("G","C"),("GF","G"),("T","C"),("T","B"),("J","T"),("J","K")):
        if a not in histories[0] or b not in histories[0]:
            continue
        for k,unit in DENOM.items():
            values=tuple(h[a][k]-h[b][k] for h in histories)
            lo,hi=quantiles(family,values)
            den=unit*n
            def pp(t):
                return round(100*t/den,6)
            pairs.append(dict(panel=key,contrast=a+"-"+b,metric=k,denominator=den,
                  delta=sum(values),pp=pp(sum(values)),low=pp(lo),high=pp(hi)))
    assert len(cases)==sum(r["mix_only"] for r in table if r["method"] in MIX)
    for suffix,rows in (("_transitions.csv",table),("_transition_pairs.csv",pairs)):
        p.export(p.OUT/(key+suffix),p.csv_bytes(rows),write)
    p.export(p.OUT/(key+"_switches.json"),p.json_bytes(cases),write)
    print(key,"validated",n,"histories and",len(cases),"mix-only cases")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel",required=True,choices=PANELS)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    report(args.panel,args.write)
