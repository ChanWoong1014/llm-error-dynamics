"""Independent count of schedule changes, including repeated input groups.

After the first Qwen summary, collapse the same eight short prompts and
the same required answer within a history. Do not use groups as iid units.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import json

import panel as p
import transfer_budget
from transfer_rows import rows

# Field B here is the "B first" schedule. The full unmodified model is original.
METHODS="X Z R A B M notM G notG MG notMG whole_A".split()
EDGES=[(u,v) for u,v in combinations(range(16),2) if (u^v).bit_count()==1]
assert len(EDGES)==32


def count(gold,raw,answer):
    good=set()
    total=lost=0
    for u in range(16):
        correct=[gold[u+q*16]==answer[u+q*16] for q in range(4)]
        total+=sum(correct)
        lost+=sum(raw[u+q*16]==gold[u+q*16] and not v for q,v in enumerate(correct))
        if all(correct):
            good.add(u)
    switched=0
    for u,v in EDGES:
        fixed=[q for q in range(4) if gold[u+q*16]==gold[v+q*16]]
        assert len(fixed)==3
        switched+=sum(answer[u+q*16]!=answer[v+q*16] for q in fixed)
    return good,Counter(correct=total,lost=lost,switch=switched,
                         edits=sum(u in good and v in good for u,v in EDGES))


def event_key(v):
    return (v["scope"],v["domain"],v["index"],v["order"],v["q"],v["state"])


def read_cube(o,q,x,full,loc,grid):
    """Re-identify a verdict, then score the R/Z comparison using exact rationals."""
    index=q*16+x
    target=max(enumerate(loc[o][index]),key=lambda z:(z[1],-z[0]))[0]
    item=full[o][q][x]
    lines=item[1].splitlines()
    chosen=lines[10+target].split()
    letter=chosen[-1][:-1]
    assert letter in ("A","B")
    owner=lines[-1].split("?")[0].split()[-1]
    facts={v.split()[1]:v[:-1].split()[-1] for v in lines[2:10] if v.split()[5]==owner}
    assert len(facts)==2 and len(set(facts.values()))==2
    valid=next(r for r in lines[10:14] if r.split()[3]==owner+":")
    y=facts["original" if valid.endswith(": A.") else "proposed"]
    data=[]
    key=[]
    for pos in (0,1):
        texts,scores=grid(pos,q,target,int(letter=="A"),full[pos][q][x])
        for j,v in enumerate(texts):
            body=v[1].splitlines()
            assert len(body)==6 and body[-1]==lines[-1]
            assert body[1].split()[2]==("B" if pos else "A")
            assert body[4].split()[3]==chosen[3]
            assert (body[4].split()[-1][:-1]==letter)==(j in (0,2))
            assert (("label A selects the original" in body[1])==(j in (0,1)))
            key.append((v[1],v[2],tuple(v[3])))
        data.extend(scores)
    assert len(set(key))==8
    z=[]
    r=[]
    for col in zip(*data,strict=True):
        a,b,c,d,e,f,g,h=map(Fraction,col)
        z.append(((a+d+e+h)-(b+c+f+g))/8)
        r.append(((a+e)-(c+g))/4)
    best=lambda seq:max(range(8),key=lambda k:(seq[k],-k))
    before,after=best(z),best(r)
    assert before!=after
    need=z[before]-z[after]
    extra=r[after]-r[before]
    assert need>=0 and extra>=0
    lookup=item[3]
    assert (lookup[before]==y)!=(lookup[after]==y)
    wrong=lookup[after] if lookup[before]==y else lookup[before]
    category="old" if y==facts["original"] else "new"
    side="opposite" if wrong in facts.values() else "outside"
    group=category+"_"+side if chosen[3]==owner+":" else "other_row"
    return (tuple(key),y),dict(site=target,object=owner,role=category,truth=y,rival=wrong,
               event="loss" if y==lookup[before] else "gain",category=group,side=side,
               required=float(need),shift=float(extra+need),after=float(extra),end_tie=int(not need or not extra))


def recount(tag):
    details=json.loads((p.OUT/f"schedule_{tag}_events.json").read_bytes())
    events={event_key(v):v for v in details}
    assert len(events)==len(details)
    samples={(r["scope"],r["domain"],int(r["index"]),int(r["order"])):r
             for r in rows("schedule.predictions",tag)}
    assert len(samples)==768
    counted=defaultdict(Counter)
    swaps=defaultdict(Counter)
    unique=defaultdict(dict)
    for fresh in (False,True):
        for i,domain,vocab,mode,full,loc,grid in transfer_budget.jobs(tag,fresh):
            if fresh and vocab!="new":
                continue
            scope=mode if fresh else "V96"
            for o in range(2):
                sample=samples.pop((scope,domain,i,o))
                gold,raw=sample["gold"],sample["original"]
                current={}
                for method in METHODS:
                    assert len(gold)==len(raw)==len(sample[method])==64
                    current[method],facts=count(gold,raw,sample[method])
                    counted[scope,domain,method].update(facts)
                for u,v in EDGES:
                    a=(u in current["Z"] and v in current["Z"])
                    b=(u in current["R"] and v in current["R"])
                    if a!=b:
                        swaps[scope,domain,"loss" if a else "gain"]["edits"]+=1
                for j,(a,b,y) in enumerate(zip(sample["Z"],sample["R"],gold,strict=True)):
                    if (a==y)==(b==y):
                        continue
                    q,x=divmod(j,16)
                    e=events.pop((scope,domain,i,o,q,x))
                    key,audit=read_cube(o,q,x,full,loc,grid)
                    assert all(e[k]==v for k,v in audit.items())
                    k=(scope,domain,e["event"])
                    swaps[k].update([e["category"],"questions"])
                    group=unique[k].setdefault((i,key),dict(**e,n=0))
                    assert all(group[r]==v for r,v in audit.items())
                    group["n"]+=1
    assert not samples and not events
    for r in rows("schedule.summary",tag):
        audit=counted.pop((r["scope"],r["domain"],r["method"]))
        assert audit and all(v==int(r[k]) for k,v in audit.items())
    assert not counted
    summary=[]
    distinct=[]
    for r in rows("schedule.reasons",tag):
        k=r["scope"],r["domain"],r["event"]
        groups=list(unique.pop(k,{}).values())
        tally=swaps.pop(k,Counter())
        fields="other_row old_outside old_opposite new_outside new_opposite".split()
        assert all(tally[v]==int(r[v]) for v in fields+["edits","questions"])
        assert sum(v["n"] for v in groups)==tally["questions"]
        flags=Counter(v["category"] for v in groups)
        sizes=Counter(v["n"] for v in groups)
        assert all(n>=1 for n in sizes)
        indices={v["index"] for v in groups}
        answer=Counter(v["rival"] for v in groups)
        profile=" ".join(w+"="+str(answer[w]) for w in sorted(answer))
        summary.append(dict(scope=k[0],domain=k[1],event=k[2],questions=tally["questions"],
            groups=len(groups),histories=len(indices),**{a:flags[a] for a in fields},
            repeats=" ".join(str(n)+"x"+str(sizes[n]) for n in sorted(sizes)),rivals=profile))
        distinct.extend(groups)
    assert not swaps and not unique and len(summary)==12
    return summary,distinct


def examples(distinct):
    """First loss of each type in the Qwen location example from the written note."""
    import repeat_data
    from transfer_rows import one
    pick=[v for v in distinct if v["scope"]=="single" and v["domain"]=="location"
          and v["event"]=="loss"]
    rows=[]
    for side in ("outside","opposite"):
        e=next(v for v in pick if v["side"]==side)
        i,q,x=(e[k] for k in ("index","q","state"))
        words=[]
        for o in range(2):
            z=one("schedule.predictions","q15",index=i,scope="single",domain="location",order=o)
            item=repeat_data.prompts(repeat_data.bank()[i],"location","new","single",o)[q][x]
            given={s:item[3][int(z[s][16*q+x])] for s in
                   ("original","gold","X","A","B","whole_A","Z","R")}
            assert given["R"]==e["rival"] and given["Z"]==given["gold"]==e["truth"]
            words.append(given)
        short=transfer_budget.t.quartet(item,e["site"],reorder=True)[0][1]
        assert words[0]==words[1] and words[0]["A"]==e["truth"]
        rows.append(dict(**e,answers=words[0],a_first_short=short.splitlines()))
    assert [(z["object"],z["truth"],z["rival"],z["n"]) for z in rows]==[
        ("meter","station","hospital",16),("wrapper","shop","hotel",16)]
    assert [tuple(round(z[k],3) for k in ("required","shift","after")) for z in rows]==[
        (.369,.431,.062),(.651,.740,.088)]
    return rows


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use active assertions.")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("q15","g2"))
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--examples",action="store_true",help="Print the two Qwen cases after verification")
    args=ap.parse_args()
    if args.examples and args.tag!="q15":
        ap.error("The two worked examples are Qwen cases.")
    summary,distinct=recount(args.tag)
    if args.tag=="q15":
        selected=examples(distinct)
        if args.examples:
            print(json.dumps(selected,indent=2))
    p.export(p.OUT/f"schedule_{args.tag}_groups.csv",p.csv_bytes(summary),args.write)
    p.export(p.OUT/f"schedule_{args.tag}_examples.json",p.json_bytes(distinct),args.write)
    print(args.tag,"12 methods and 768 groups of 64 answers per method verified.",
          "Z/R correctness changes:",sum(r["questions"] for r in summary),
          "distinct within-history prompt and target groups:",len(distinct))
