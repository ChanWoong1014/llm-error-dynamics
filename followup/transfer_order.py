"""Check exposure to instruction order using existing matched binary trials only."""
import argparse
from collections import Counter
from itertools import product
import json

import cross_data as c
import orbit_ci
import paired48
import repeat_data as r
import transfer_predict as run
import transfer_rows as v


# Position in the score strings is 16 * object + state. No edge list or
# evaluation routine from the main analysis is used below.
EDGES=[(x,x|1<<j) for x in range(16) for j in range(4) if not x>>j&1]
METHODS=("B","N_X","W_X","perm_open_X","perm_join_X")
assert len(EDGES)==32


def label(record):
    """Parse the literal question, instruction, status and candidate words for audit only."""
    _,body,_,words=record
    lines=body.splitlines()
    targets={part.split()[2]:part.split()[5] for part in lines[1].split(". ")}
    assert targets=={"A":"original","B":"proposed"}
    name=lines[-1].split("?")[0].split()[-1]
    unit,=[y[:-1].split()[-1] for y in lines[10:14] if y.split()[3]==name+":"]
    val,=[y[:-1].split()[-1] for y in lines[2:10] if y.split()[5]==name and y.split()[1]==targets[unit]]
    return str(words.index(val))


def measure(answer,gold):
    assert len(answer)==len(gold)==64 and set(answer)<=set("01234567")
    hits=[a==b for a,b in zip(answer,gold,strict=True)]
    switches=wanted=edits=0
    for x,y in EDGES:
        edits+=all(hits[16*q+s] for s in (x,y) for q in range(4))
        for q in range(4):
            i,j=16*q+x,16*q+y
            wanted+=gold[i]!=gold[j]
            switches+=gold[i]==gold[j] and answer[i]!=answer[j]
    assert wanted==32
    return dict(edits=edits,correct=sum(hits),switch=switches)


def cases(tag,study,scope):
    first=study=="cross"
    actual=dict(scope,code="ab",rule=1) if first else scope
    rows=list(v.rows(study+".predictions",tag,**actual))
    if first:
        alloc={(s["index"],s["order"]):s for s in v.rows("allocation2.predictions",tag,**actual)}
        assert len(alloc)==len(rows)
    bank=c.bank() if first else r.bank()
    assert len(rows)==len(bank)*2
    seen=set()
    for index,h in enumerate(bank):
        pair=[]
        for order in (0,1):
            z,=[item for item in rows if (int(item["index"]),int(item["order"]))==(index,order)]
            extra=alloc[z["index"],z["order"]] if first else {}
            pair.append({**z,**extra})
        a,b=pair
        assert a["gold"]==b["gold"]
        def render(o):
            return c.prompts(h,scope["domain"],"ab",1,o) if first else r.prompts(h,order=o,dom=scope["domain"],
                    vocab=scope["vocab"],mode=scope["mode"])
        canon,flipped=render(0),render(1)
        for j,(q,x) in enumerate(product(range(4),range(16))):
            original=canon[q][x]
            alt=flipped[q][x]
            assert original[1:]==run.a_first(alt)[1:]==run.a_first(original)[1:]
            assert label(original)==label(alt)==a["gold"][j]
            assert (index,q,x) not in seen
            seen.add((index,q,x))
        yield index,a,b
    assert len(seen)==64*len(bank)


def diff(seq,den):
    if len(seq)==96:
        e=orbit_ci.effect(seq,den,True)
        e["change"]=e.pop("pp")
    else:
        e=paired48.effect(995549,[4800*x/den for x in seq])
    assert abs(e["change"]-sum(seq)*100/den)<1.e-8
    return {k:e[k] for k in ("change","low","high","cycle_low","cycle_high","bank0","bank1")}


def units(tag,domain,pairs):
    """Separate 8 repeats from a distinct object mistake in V96."""
    broken=[]
    for o in (0,1):
        wrong=Counter()
        masked=0
        for i,a,b in pairs:
            row=(a,b)[o]
            for j,(y,w,n,u) in enumerate(zip(*(row[k] for k in ("gold","W_X","N_X","N_mask_X")),strict=True)):
                if y!=w:
                    wrong[i,j//16,y]+=1
                if y==u!=n:
                    masked+=1
                    assert w!=y
        assert all(t==8 for t in wrong.values())
        oracle=list(v.rows("limits.units",tag,domain=domain,order=o,rule=1,code="ab"))
        assert len(oracle)==384
        by_item={(int(row["index"]),int(row["q"])) for row in oracle if not int(row["X_strict"])}
        assert by_item=={(i,q) for i,q,y in wrong}
        broken.append(dict(order=o,any_wrong=len(by_item),affected_histories=len({i for i,q in by_item}),
            distinct_wrong=len(wrong),wrong_answers=sum(wrong.values()),N_recovered=masked,
            mean_d=sum(float(x["X_gain"]) for x in oracle)/384))
    return broken


def compare(tag,study,scope):
    first=study=="cross"
    flag=dict(scope,code="ab",rule=1) if first else scope
    data=list(cases(tag,study,scope))
    result=dict(**scope,history_count=len(data),methods={})
    if first:
        result["units"]=units(tag,scope["domain"],data)
    for method in METHODS:
        joined=method.startswith("perm")
        source="allocation2" if joined and first else study
        ref=v.one(source+".summary",tag,method=method,**flag)
        aligned=[(measure(a[method],a["gold"]),measure(b[method],b["gold"])) for _,a,b in data]
        tally={}
        for o in (0,1):
            t=Counter()
            for item in aligned:
                t.update(item[o])
            tally[o]=dict(t)
            if not first:
                check=v.one("repeat.order",tag,method=method,order=o,**flag)
                assert all(t[k]==int(check[k]) for k in t)
        assert all(tally[0][k]+tally[1][k]==int(ref[k]) for k in t)
        both=Counter()
        for _,a,b in data:
            for y,start,end in zip(a["gold"],b[method],a[method],strict=True):
                both["lost"]+=y==start!=end
                both["fixed"]+=y==end!=start
        assert tally[0]["correct"]==tally[1]["correct"]+both["fixed"]-both["lost"]
        effects={}
        # Same methods and denominators as in the two original comparison panels.
        if method in ("N_X","W_X"):
            for metric,n in (("edits",32),("correct",64)):
                stat=diff([a[metric]-b[metric] for a,b in aligned],n*len(data))
                if not first:
                    old=v.one("repeat.intervals",tag,contrast=method+"_Afirst-Bfirst",metric=metric,**flag)
                    assert all(abs(float(old[k])-z)<1.e-8 for k,z in stat.items())
                effects[metric]=stat
        result["methods"][method]=dict(A=tally[0],B=tally[1],**both,effects=effects)
    return result


def build(tag,study):
    for domain in r.DOMAINS:
        if study=="cross":
            yield compare(tag,study,dict(domain=domain))
        else:
            for vocab,mode in product(r.VOCAB,r.MATCH):
                yield compare(tag,study,dict(domain=domain,vocab=vocab,mode=mode))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=c.bd.TAGS)
    ap.add_argument("study",choices=("cross","repeat"))
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()
    result=list(build(args.tag,args.study))
    if args.json:
        print(json.dumps(result,indent=2))
    else:
        for row in result:
            print(args.tag,args.study,row["domain"],row.get("vocab",""),row.get("mode",""),
                  "A-first vs B-first in",row["history_count"],"paired histories")
            if "units" in row:
                print(*row["units"])
            for k,val in row["methods"].items():
                print(k,*[list(val[key].values()) for key in ("A","B")],
                      "edits/correct/switch, A fixed",val["fixed"],"lost",val["lost"])
