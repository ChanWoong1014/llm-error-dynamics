"""Exhaust all subsets of 16 states using the rendered short text as the sole key.

This implementation does not construct a conflict graph. Its first two readers
and the literal matcher check the graph result. The two other readers are
secondary sensitivity checks selected after seeing R and N.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import json

import cross_data as c
import cross_read as cr
import cross_stats
import panel as p
import transfer_ceiling as opt
import transfer_order as order
from transfer_rows import one

READERS={"R":"R_last_label","N":"N_noun_colon","W":None,
         "R_name":"R_noun_label","N_end":"N_last_label"}
TOTAL=2**16
FULL=(1<<TOTAL)-1


@lru_cache(None)
def all_sets():
    """Bit m records whether the m-th subset has the property in question."""
    has=[bytearray(TOTAL//8) for _ in range(16)]
    scores=[bytearray(TOTAL//8) for _ in range(33)]
    neighbors=[(x,y) for x,y in combinations(range(16),2) if bin(x^y).count("1")==1]
    assert len(neighbors)==32
    for mask in range(TOTAL):
        j,b=divmod(mask,8)
        included={x for x in range(16) if mask&(1<<x)}
        for x in included:
            has[x][j]|=1<<b
        n=sum(x in included and y in included for x,y in neighbors)
        scores[n][j]|=1<<b
    packed=lambda seq:tuple(int.from_bytes(v,"little") for v in seq)
    presence,points=packed(has),packed(scores)
    assert sum(v.bit_count() for v in points)==TOTAL
    assert points[32].bit_count()==1 and points[32]>>(TOTAL-1)==1
    return presence,points,neighbors


def exhaustive(requirements):
    has,points,neighbors=all_sets()
    valid=FULL
    correct=ambiguous=0
    edges=set(neighbors)
    for mapping in requirements.values():
        assert 1<=len(mapping)<=2
        correct+=max(len(v) for v in mapping.values())
        if len(mapping)==1:
            continue
        ambiguous+=1
        a,b=mapping.values()
        assert a.isdisjoint(b)
        def membership(states):
            yes=0
            for x in states:
                yes|=has[x]
            return yes
        # A subset satisfying both different targets for this literal is impossible.
        valid&=~(membership(a)&membership(b))
        for x in a:
            for y in b:
                edges.discard((min(x,y),max(x,y)))
    best=max(j for j,v in enumerate(points) if v&valid)
    return dict(cells=len(requirements),ambiguous=ambiguous,hi_correct=correct,local=len(edges),
                hi_edits=best,joint_loss=len(edges)-best)


def literal(full,tab,site):
    required=defaultdict(lambda:defaultdict(set))
    hits=0
    for q,questions in enumerate(full):
        for state,(meta,text,suffix,candidates) in enumerate(questions):
            lines=text.splitlines()
            query=lines[-1].partition("?")[0].split()[-1]
            labels=lines[10:14]
            if site is None:
                chosen,=[r for r in labels if r.split()[3]==query+":"]
            else:
                values=tab[site][16*q+state]
                chosen=labels[values.index(max(values))]
            picked=chosen.split()[3][:-1]
            hits+=picked==query
            facts=[r for r in lines[2:10] if r.split()[5]==picked]
            assert len(facts)==2 and len(labels)==4
            # The input text, suffix and option order are kept, not the state number.
            key=("\n".join([*lines[:2],*facts,chosen,lines[-1]]),suffix,tuple(candidates))
            gold=order.label((meta,text,suffix,candidates))
            required[key][gold].add(state)
    val=exhaustive(required)
    assert sum(len(states) for group in required.values() for states in group.values())==64
    return dict(hits=hits,**val)


def verify(tag):
    reports=opt.report(tag,False)
    totals=defaultdict(Counter)
    per=defaultdict(Counter)
    audit={}
    hist=c.bank()
    cases=[]
    for (i,dom,code),tabs in cr.load(tag,audit):
        if code!="ab":
            continue
        for o in (0,1):
            full=c.prompts(hist[i],dom,"ab",1,o)
            for key,site in READERS.items():
                val=literal(full,tabs[1,o],site)
                per[dom,i,key].update(val)
                totals[dom,key].update(val)
                cases.append(dict(index=i,domain=dom,order=o,reader=key,**val))
                assert val["hi_edits"]<=32 and val["hi_correct"]<=64
    assert cross_stats.audit_metadata(audit)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())
    assert len(cases)==2*96*2*len(READERS)
    summary=[]
    intervals=[]
    for report in reports:
        dom=report["domain"]
        for key,site in READERS.items():
            val=dict(totals[dom,key])
            if site is not None:
                actual=one("cross.selection",tag,domain=dom,code="ab",rule=1,reader=site)
                assert int(actual["hits"])==val["hits"]
            if key in opt.ROUTES:
                graph=report["readers"][key]
                assert all(val[k]==graph[k] for k in val)
            item=dict(domain=dom,reader=key,**val,forced=6144-val["hi_edits"])
            for field in ("U_edits","X_edits","U_correct","X_correct"):
                item[field]=report["readers"].get(key,{}).get(field,"")
            summary.append(item)
        for name,stats in report["tests"].items():
            contrast,measure=name.rsplit("_",1)
            intervals.append(dict(domain=dom,contrast=contrast,measure=measure,**stats))
        for left,right in (("R_name","R"),("N_end","R"),("N","N_end"),("N","R_name")):
            for field,den in (("hi_edits",6144),("hi_correct",12288)):
                delta=[per[dom,i,left][field]-per[dom,i,right][field] for i in range(96)]
                intervals.append(dict(domain=dom,contrast=left+"-"+right,
                    measure=field.removeprefix("hi_"),**order.diff(delta,den)))
        for reader in opt.ROUTES:
            obs=report["readers"][reader]
            assert obs["hi_edits"]>=max(obs["U_edits"],obs["X_edits"])
    return {"ceiling":summary,"context":cases,"ceiling_intervals":intervals}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=c.bd.TAGS)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    opt.test()
    result=verify(args.tag)
    for k,records in result.items():
        p.export(p.OUT/f"limits_{args.tag}_{k}.csv",p.csv_bytes(records),args.write)
    print(args.tag,len(result["context"]),"literal blocks checked",TOTAL,"subsets per block")
    for v in result["ceiling"]:
        print(v["domain"],v["reader"],v["hits"],v["hi_correct"],v["local"],v["hi_edits"])
