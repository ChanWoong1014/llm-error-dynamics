"""V96. Exact within-history ceilings for any deterministic single-crop response.

The tables are hindsight diagnostics. A method using the original prompt again,
an unreported selector score or another question is outside this class.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations,product
import json
from math import prod

import cross_data as c
import cross_read as cr
import cross_stats
import fact_stats
import panel as p
import transfer_fact_roles as roles
import transfer_order as order
from transfer_rows import rows,one

Q=range(4)
V=range(16)
POINTS=tuple(product(Q,V))
NEAR=tuple(sum(1<<(s^(1<<j)) for j in Q) for s in V)
EDGES=tuple((x,y) for x,y in combinations(V,2) if (x^y).bit_count()==1)
ALL=(1<<16)-1
ROUTES={"R":"R_last_label","N":"N_noun_colon","W":None}
assert len(EDGES)==32 and set(EDGES)==set(order.EDGES)


def bits(mask):
    while mask:
        val=mask&-mask
        yield val.bit_length()-1
        mask^=val


@lru_cache(None)
def edge_count(mask):
    if not mask:
        return 0
    i=(mask&-mask).bit_length()-1
    rest=mask^(1<<i)
    return edge_count(rest)+(rest&NEAR[i]).bit_count()


def value(mask):
    # More vertices only breaks ties. The objective is the number of edit edges.
    return edge_count(mask),mask.bit_count(),mask


@lru_cache(maxsize=16384)
def optimum(bad,allowed):
    """Split on an incompatibility. At most one of its endpoints may stay."""
    assert len(bad)==16 and allowed&~ALL==0

    @lru_cache(None)
    def solve(mask):
        if mask==0:
            return 0
        x=max(bits(mask),key=lambda j:(bad[j]&mask).bit_count())
        if not bad[x]&mask:
            return mask
        without_x=solve(mask^(1<<x))
        with_x=solve(mask&~bad[x])
        return max(without_x,with_x,key=value)

    result=solve(allowed)
    solve.cache_clear()
    assert all(not bad[x]&result for x in bits(result))
    return result


@lru_cache(maxsize=16384)
def enumerate_compatible(conflicts,allowed):
    """Independent check by enumerating maximal cliques in the compatibility graph."""
    neighbors={x:frozenset(y for y in bits(allowed) if x!=y and not ((conflicts[x]>>y)&1))
               for x in bits(allowed)}

    def visit(chosen,candidates,seen):
        if not candidates and not seen:
            yield sum(x in chosen and y in chosen for x,y in EDGES)
            return
        pivot=max(candidates|seen,key=lambda x:len(neighbors[x]&candidates))
        for node in sorted(candidates-neighbors[pivot]):
            yield from visit(chosen|{node},candidates&neighbors[node],seen&neighbors[node])
            candidates.remove(node)
            seen.add(node)

    return max(visit(set(),set(neighbors),set()))


def geometry(keys,gold):
    """Index 16*q+s is one question in one global decision state."""
    assert len(keys)==len(gold)==64
    needs=defaultdict(Counter)
    points=defaultdict(dict)
    for j,key in enumerate(keys):
        q,s=divmod(j,16)
        assert key[0]==q and s not in points[key]
        needs[key][gold[j]]+=1
        points[key][s]=gold[j]
    conflict=[0]*16
    for messages in points.values():
        for x,y in combinations(messages,2):
            if messages[x]!=messages[y]:
                conflict[x]|=1<<y
                conflict[y]|=1<<x
    assert all(1<=len(z)<=2 for z in needs.values())
    # Adjacent states can disagree only on the label of their changed object.
    for x,y in EDGES:
        i=3-((x^y).bit_length()-1)
        assert gold[16*i+x]!=gold[16*i+y]
        assert bool(conflict[x]&(1<<y))==(keys[16*i+x]==keys[16*i+y])
    return tuple(keys),gold,needs,tuple(conflict)


def complete_states(matches):
    assert len(matches)==64
    return sum(1<<s for s in V if all(matches[q*16+s] for q in Q))


def bounds(graph,observed=None):
    """When specified, observed conditions on known output tokens. Others stay free."""
    keys,gold,needs,bad=graph
    fixed={} if observed is None else dict(observed)
    assert fixed.keys()<=needs.keys()
    valid=[fixed.get(k,g)==g for k,g in zip(keys,gold,strict=True)]
    known=[fixed.get(k)==g for k,g in zip(keys,gold,strict=True)]
    lower,allowed=complete_states(known),complete_states(valid)
    upper=optimum(bad,allowed)
    best=edge_count(upper)
    assert best==enumerate_compatible(bad,allowed)
    local=sum(bool(allowed>>x&1 and allowed>>y&1 and not bad[x]>>y&1) for x,y in EDGES)
    assert edge_count(lower)<=best<=local<=32

    # A single response table must actually realize the edge optimum.
    witness=fixed.copy()
    for x in bits(upper):
        for q in Q:
            j=q*16+x
            assert witness.setdefault(keys[j],gold[j])==gold[j]
    miss,majority={},{}
    for k,counts in needs.items():
        miss[k]=fixed.get(k,next(v for v in "01234567" if v not in counts))
        majority[k]=fixed.get(k,max(counts,key=counts.get))
        witness.setdefault(k,majority[k])
    def check(t):
        return order.measure("".join(t[k] for k in keys),gold)
    most=sum(known)+sum(max(v.values()) for k,v in needs.items() if k not in fixed)
    low=check(miss)
    assert check(witness)["edits"]==best and check(majority)["correct"]==most
    assert low["edits"]==edge_count(lower) and low["correct"]==sum(known)
    return dict(cells=len(needs),ambiguous=sum(len(v)>1 for v in needs.values()),
        observed=sum(k in fixed for k in keys),lo_correct=low["correct"],hi_correct=most,
        lo_edits=low["edits"],hi_edits=best,local=local,
        conflicts=sum(b.bit_count() for b in bad)//2,joint_loss=local-best)


def primary(h,dom,o,tab,truth):
    """Use literal shortened prompts. Check compact keys are exactly equivalent."""
    plan=list(map(int,h["order"]))
    prompts=c.prompts(h,dom,"ab",1,o)
    assert "".join(order.label(prompts[q][x]) for q,x in POINTS)==truth
    bank,reverse={},{}
    keys={r:[] for r in ROUTES}
    for j,(q,x) in enumerate(POINTS):
        for tag,site in ROUTES.items():
            chosen=plan.index(q) if site is None else max(Q,key=tab[site][j].__getitem__)
            owner=plan[chosen]
            _,body,suffix,words=c.bd.compact(prompts[q][x],chosen)
            text=(body,suffix,tuple(words))
            b=(x>>(3-owner))&1
            key=(q,owner,b)
            assert bank.setdefault(key,text)==text and reverse.setdefault(text,key)==key
            keys[tag].append(key)
    assert len(bank)==len(reverse)
    return {name:geometry(selected,truth) for name,selected in keys.items()},bank


def bind(graph,answers):
    """Assert each short input entails just one stored response within this block."""
    keys,gold,*_=graph
    compiled={}
    for key,v in zip(keys,answers,strict=True):
        assert compiled.setdefault(key,v)==v
    return order.measure(answers,gold)


def four(packet):
    """One pair of answers per question. Index 0 is B, index 1 is A."""
    raw,contrast={},{}
    for q in Q:
        u=packet["z"][4*q:4*q+4]
        x=[(a+b-c-d)/4 for c,a,b,d in zip(*u,strict=True)]
        for b in (0,1):
            raw[q,q,b]=str(max(range(8),key=u[2+b].__getitem__))
            pred=max if b==0 else min
            contrast[q,q,b]=str(pred(range(8),key=x.__getitem__))
    return {"U":raw,"X":contrast}


def exact_literal(graph,values):
    """Every state in which all four prompts are correct contributes endpoints."""
    keys,gold,*_=graph
    assert set(values)==set(keys) and all(q==owner for q,owner,b in keys)
    answer="".join(values[k] for k in keys)
    counts=order.measure(answer,gold)
    assert counts["switch"]==0
    k=[sum(values[q,q,b]==gold[16*q+15*b] for b in (0,1)) for q in Q]
    assert counts["correct"]==8*sum(k)
    assert counts["edits"]==sum(prod(k[t] for t in Q if t!=q) for q in Q if k[q]==2)
    return answer,counts


def intervention(graphs,bank,reference,records,packet):
    """For N, condition only when the actual shortened input was in this run."""
    roles.read_roles(records)
    for q,b in product(Q,(0,1)):
        _,body,suffix,words=records[4*q+2+b]
        assert bank[q,q,b]==(body,suffix,tuple(words))
    actual=graphs["N"]
    keys,gold=actual[:2]
    known={k for k in keys if k[0]==k[1]}
    for mode,entry in packet.items():
        for rule,values in four(entry).items():
            line,out=exact_literal(graphs["W"],values)
            fixed={k:values[k] for k in known}
            if len(known)==len(set(keys)):
                assert tuple(keys)==graphs["W"][0]
                stats=dict(lo_edits=out["edits"],hi_edits=out["edits"],
                           lo_correct=out["correct"],hi_correct=out["correct"],observed=64)
            else:
                stats=bounds(actual,fixed)
            if mode=="base":
                assert line==reference["W_"+rule]
                native=reference["N_"+rule]
                assert all(k not in fixed or fixed[k]==native[i] for i,k in enumerate(keys))
                observed=order.measure(native,gold)
                for field in ("edits","correct"):
                    assert stats["lo_"+field]<=observed[field]<=stats["hi_"+field]
            both={k:v for k,v in stats.items() if k.startswith(("lo_","hi_")) or k=="observed"}
            yield mode+"_"+rule,dict(**both,W_edits=out["edits"],W_correct=out["correct"])


def check_interventions(tag):
    data={}
    audit={}
    for key,h,packet in fact_stats.check(tag,audit):
        assert key not in data
        data[key]=packet
    assert audit==json.loads((p.OUT/("fact_"+tag+"_audit.json")).read_bytes())
    return data


def groups(tag,with_fact):
    packets=check_interventions(tag) if with_fact else {}
    ref={(r["domain"],int(r["index"]),int(r["order"])):r
         for r in rows("cross.predictions",tag,code="ab",rule=1)}
    assert len(ref)==384
    histories=c.bank()
    audit={}
    for (i,dom,code),tabs in cr.load(tag,audit):
        if code!="ab":
            continue
        h=histories[i]
        for o in (0,1):
            z=ref.pop((dom,i,o))
            graphs,bank=primary(h,dom,o,tabs[1,o],z["gold"])
            record={}
            for name,graph in graphs.items():
                res=bounds(graph)
                for rule in ("U","X"):
                    v=bind(graph,z[name+"_"+rule])
                    for col in ("correct","edits"):
                        assert v[col]<=res["hi_"+col]
                        res[rule+"_"+col]=v[col]
                record[name]=dict(**res,
                    hits=sum(q==w for q,w,b in graph[0]))
            assert record["W"]["hi_correct"]==64 and record["W"]["hi_edits"]==32
            if with_fact:
                record.update(intervention(graphs,bank,z,fact_stats.d.prompts(h,dom,o),packets.pop((i,dom,o))))
            yield dom,i,o,record
    assert not ref and not packets
    assert cross_stats.audit_metadata(audit)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())


def report(tag,with_fact):
    total,per=defaultdict(Counter),defaultdict(Counter)
    count=0
    for dom,i,o,stats in groups(tag,with_fact):
        assert len(stats)==(23 if with_fact else 3)
        for k,v in stats.items():
            total[dom,k].update(v)
            per[dom,i,k].update(v)
        count+=1
    assert count==384
    out=[]
    for dom in roles.DOMAINS:
        def gap(k1,c1,k2,c2,den):
            return order.diff([per[dom,j,k1][c1]-per[dom,j,k2][c2] for j in range(96)],den)
        spec=dict(domain=dom,code="ab",rule=1)
        reader={name:dict(total[dom,name]) for name in ROUTES}
        for name,record in reader.items():
            if name!="W":
                assert record["hits"]==int(one("cross.selection",tag,**spec,reader=ROUTES[name])["hits"])
            for score in ("U","X"):
                summary=one("cross.summary",tag,**spec,method=name+"_"+score)
                for col in ("correct","edits"):
                    assert int(summary[col])==record[score+"_"+col]
        tests={}
        for col,n in (("edits",6144),("correct",12288)):
            for key,left,a,right,b in (("N_cap-R_cap","N","hi_","R","hi_"),
                    ("N_X-R_cap","N","X_","R","hi_"),("N_U-R_cap","N","U_","R","hi_"),
                    ("N_cap-N_X","N","hi_","N","X_"),("R_cap-R_X","R","hi_","R","X_")):
                tests[key+"_"+col]=gap(left,a+col,right,b+col,n)
        combinations={}
        for mode,rule in product(roles.MODES,("U","X")) if with_fact else []:
            k=mode+"_"+rule
            part=dict(total[dom,k])
            assert part["observed"]==reader["N"]["hits"]
            if rule=="X":
                row=one("fact.summary",tag,domain=dom,method=mode)
                assert part["W_correct"]==4*int(row["cross"])
            for field,n in (("edits",6144),("correct",12288)):
                assert part["hi_"+field]<=reader["N"]["hi_"+field]
                if mode in ("subtract","center","joint"):
                    for arm in ("lo_","hi_"):
                        part[arm+field+"_diff"]=gap(k,arm+field,"N",rule+"_"+field,n)
                    part["W_"+field+"_diff"]=gap(k,"W_"+field,"W",rule+"_"+field,n)
            combinations[k]=part
        out.append(dict(domain=dom,readers=reader,tests=tests,interventions=combinations))
    return out


def test():
    from random import Random
    rng=Random(19206)
    gold="".join(str(2*q+1-((s>>(3-q))&1)) for q,s in POINTS)
    def trial(keys,fixed):
        graph=geometry(keys,gold)
        score=bounds(graph,fixed)
        changed=sorted(set(keys)-set(fixed))
        best_e=best_c=-1
        for choices in product(range(2),repeat=len(changed)):
            trial={**fixed,**{key:str(2*key[0]+v) for key,v in zip(changed,choices,strict=True)}}
            ans="".join(trial[k] for k in keys)
            correct=[x==y for x,y in zip(ans,gold,strict=True)]
            ok=[all(correct[s::16]) for s in V]
            edges=sum(ok[x] and ok[y] for x,y in EDGES)
            best_e=max(best_e,edges)
            best_c=max(best_c,sum(correct))
        assert best_e==score["hi_edits"] and best_c==score["hi_correct"]
        return score

    split=[(q,(s>>(3-q))&1) for q,s in POINTS]
    full=trial(split,{})
    assert full["hi_edits"]==32 and full["hi_correct"]==64
    same=trial([(q,0) for q,s in POINTS],{})
    assert same["hi_edits"]==same["local"]==0 and same["hi_correct"]==32
    rare=trial(split,{(0,0):"7"})
    assert rare["hi_edits"]==12 and rare["hi_correct"]==56
    conflict=trial([(q,0) if q==0 else split[j] for j,(q,s) in enumerate(POINTS)],{})
    assert conflict["local"]==24 and conflict["hi_edits"]==12
    for _ in range(35):
        keys=[(q,rng.randrange(2)) for q,s in POINTS]
        fixed={k:str(rng.randrange(8)) for k in sorted(set(keys)) if rng.random()<.25}
        trial(keys,fixed)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",nargs="?",choices=c.bd.TAGS)
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--fact",action="store_true",help="Add value-intervention sensitivity bounds")
    parser.add_argument("--json",action="store_true")
    args=parser.parse_args()
    if args.test:
        test()
        print("Ceilings match direct response enumeration and two graph algorithms")
    elif not args.tag:
        parser.error("Supply a tag or --test")
    else:
        results=report(args.tag,args.fact)
        if args.json:
            print(json.dumps(results,indent=2))
        else:
            for r in results:
                print(args.tag,r["domain"],"correct ceiling / edits local, joint, actual U, actual X")
                for name,result in r["readers"].items():
                    print(name,*[result[k] for k in ("hi_correct","local","hi_edits","U_edits","X_edits")])
                if args.fact:
                    print("Mode: literal edits, N conditional edits lower upper, literal correct, N correct lower upper")
                    for name,x in r["interventions"].items():
                        print(name,*[x[k] for k in ("W_edits","lo_edits","hi_edits","W_correct","lo_correct","hi_correct")])
