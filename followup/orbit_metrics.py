"""Scoring H96. Keep selected variants, oracle controls and truth separate."""
from collections import Counter,defaultdict
from itertools import combinations,product
from math import fsum
import cancellation_core as cc
import contrast_core as ct
import orbit_core as oc
import orbit_data as d

TRIPLES=tuple(combinations(range(8),3))
SELECT=(1,2,4)
TWICE=(3,5,6)
BASE=("B","C","F","TB","TC","T","Opp","Two","All","Pair","Full","B4","C4","F4","Six",
      "Shift","Known","One","Unit","OneKnown","UnitKnown")
PATHS=("direct","attn","mlp")
DIAG=("M","Z1","K")+tuple(a+"_"+k for a,k in product(("M","F","T"),PATHS))
FIXED=("TB","TC","T","Opp","Two","All","Full","Six","One","Unit")
POINTS=tuple(product(range(4),range(16)))


def same_design(where,x,pattern):
    """Convert bits signifying equality to the anchored word into document states."""
    anchor=cc.BITS[where]
    ones=bool(x&anchor)
    high=int(ones)*anchor
    return tuple(high|oc.FLIP[where][m if ones else 7^m] for m in pattern)


def avg(t,keys):
    return cc.mean(*(t[z] for z in keys))


def index(data,crop,h,i,c,r,o):
    rows={}
    reduced={}
    for site in range(4):
        q=int(h["order"][site])
        key=i,c,r,o,q
        for x in range(16):
            state=cc.internal(h,x)
            assert format(x,"04b")==d.flags(h,state)
            rows[site,x]=data[(*key,state)]
        for j,b in d.REDUCED:
            reduced[site,j,b]=crop[(*key,j,b)]
    return rows,reduced


def match_three(table,early,pattern=SELECT):
    return {k:avg(table[k[0]],same_design(early[k],k[1],pattern)) for k in POINTS}


def predict(rows,other,small,branches):
    """Needs no gold colors. Keys index questions, not the reference passed to transformations."""
    out=defaultdict(dict)
    count=defaultdict(Counter)
    early={k:cc.top(rows[k][1]) for k in POINTS}
    for k in POINTS:
        site,x=k
        for key in ("B","C","F"):
            out[key][k]=rows[k][0][key]
            count[key][1]+=1
    stacks={m:{j:[rows[j,x][0][m] for x in range(16)] for j in range(4)} for m in ("B","C","F")}
    other_f={j:[other[j,x][0]["F"] for x in range(16)] for j in range(4)}
    if branches:
        for path in PATHS:
            name="F_"+path
            stacks[name]={j:[rows[j,x][0][name] for x in range(16)] for j in range(4)}
    for k in POINTS:
        j,x=k
        source=early[k]
        bit=int(bool(x&cc.BITS[source]))
        groups=ct.sources(source,x)
        three=same_design(source,x,SELECT)
        assert sorted(three)==sorted(groups["match1"][0])
        assert set(three)=={v for v in range(16) if not (v^x)&cc.BITS[source] and v.bit_count()==2}
        def put(name,arm,states,extra=False):
            z=avg(stacks[arm][j],states)
            if extra:
                z=cc.mean(*(t[v] for t in (stacks[arm][j],other_f[j]) for v in states))
            out[name][k]=z
            count[name][len(states)*(1+int(extra))+int(x not in states)]+=1
        for m,name in zip(("B","C","F"),("TB","TC","T")):
            put(name,m,three)
            put(m+"4",m,groups["even"][0])
        for name,g in (("Opp","match0"),("Two","match2"),("All","match3"),("Pair","pair"),("Full","full")):
            put(name,"F",groups[g][0])
        put("Six","F",three,True)
        put("Shift","F",same_design((source+1)%4,x,SELECT))
        # Reduction at the inferred row. Only these two require edited short prompts.
        for kind,name in (("only","One"),("unit","Unit")):
            out[name][k]=small[j,source,bit][kind]
            count[name][2]+=1
        if branches:
            for path in PATHS:
                out["F_"+path][k]=rows[k][0]["F_"+path]
                count["F_"+path][1]+=1
                put("T_"+path,"F_"+path,three)
    # Oracle controls. No output of these controls enters the policies above.
    for k in POINTS:
        j,x=k
        labels=int(bool(x&cc.BITS[j]))
        out["Known"][k]=avg(stacks["F"][j],same_design(j,x,SELECT))
        count["Known"][3]+=1
        for kind,name in (("only","OneKnown"),("unit","UnitKnown")):
            out[name][k]=small[j,j,labels][kind]
            count[name][1]+=1
        if branches:
            for name in ("M","Z1","K",*("M_"+path for path in PATHS)):
                out[name][k]=rows[k][0][name if j!=0 else "B"]
                count[name][2 if j!=0 else 1]+=1
    assert set(out)==set(BASE+(DIAG if branches else ()))==set(count)
    assert all(sum(z.values())==64 for z in count.values())
    return out,early,stacks["F"],count


def strict_edges(scores,gold,early):
    """Partition order failures and score transfers using the same 32 queried edits."""
    z=ct.own_edges(scores,gold,early)
    for group in ("nonpositive","biased","strict"):
        for key in ("n","right","other","tie","both_hit"):
            z[group+"_"+key]=0
    for x,y,j in cc.EDGES:
        a,b=scores[j,x],scores[j,y]
        u,v=gold[j,x],gold[j,y]
        m,n=a[u]-a[v],b[v]-b[u]
        r=(m+n)/2
        bias=abs((m-n)/2)
        # In exact arithmetic R-D=min(m,n). Comparing two rounded sums instead
        # loses the smaller margin when D and R have nearly equal magnitude.
        group="nonpositive" if r<=0 else "strict" if min(m,n)>0 else "biased"
        assert abs((r-bias)-min(m,n))<1.e-10*(1+max(abs(m),abs(n)))
        t,h=cc.top(a),cc.top(b)
        z[group+"_n"]+=1
        z[group+"_right"]+=int(t==u and h==v)
        z[group+"_other"]+=int(t not in (u,v) or h not in (u,v))
        z[group+"_tie"]+=int(m==0 or n==0)
        z[group+"_both_hit"]+=int(early[j,x]==early[j,y]==j)
    assert z["strict_n"]==z["both_strict"] and z["nonpositive_n"]==z["weak_response"]
    assert z["strict_n"]==z["strict_right"]+z["strict_other"]
    return z


def moves(scores,early,gold,base):
    """Changing inferred anchor and changing selected word are different events."""
    fields=("right_position","wrong_same","wrong_flip","moved")
    rows={name:Counter(n=0,switch=0,both=0,stable_wrong=0,born=0,removed=0) for name in fields}
    for x,y,t in cc.EDGES:
        for j in range(4):
            if j==t:
                continue
            a,b=(j,x),(j,y)
            u,v=early[a],early[b]
            label=("moved" if u!=v else "right_position" if u==j else "wrong_flip" if u==t else "wrong_same")
            p,q=cc.top(scores[a]),cc.top(scores[b])
            old=cc.top(base[a])!=cc.top(base[b])
            assert gold[a]==gold[b]
            r=rows[label]
            r["n"]+=1
            r["switch"]+=int(p!=q)
            r["both"]+=int(p==q==gold[a])
            r["stable_wrong"]+=int(p==q!=gold[a])
            r["born"]+=int(not old and p!=q)
            r["removed"]+=int(old and p==q)
    assert sum(x["n"] for x in rows.values())==96
    assert all(x["n"]==x["switch"]+x["both"]+x["stable_wrong"] for x in rows.values())
    return rows

def compare_trace(rows,out,gold):
    """First-verdict peers and mandatory self change are separate comparisons."""
    lookup=("M","M_direct","M_attn","M_mlp","K","Z1")
    results={}
    for method in lookup:
        dct=Counter(peers=0,before=0,after=0,born=0,removed=0,born_clean=0,removed_clean=0,
                 born_also_direct=0,born_clean_direct=0,lost=0,own_color=0,first_color=0,other_color=0,
                 lost_also_direct=0,fixed=0,self=0,self_good=0)
        for j,x in product(range(4),range(8)):
            a,b=(j,x),(j,x|8)
            if j==0:
                dct["self"]+=1
                dct["self_good"]+=int(all(cc.top(rows[k][0][method])==gold[k] for k in (a,b)))
                continue
            before=[cc.top(out["B"][k]) for k in (a,b)]
            after=[cc.top(out[method][k]) for k in (a,b)]
            direct=[cc.top(out["M_direct"][k]) for k in (a,b)]
            g=gold[a]
            assert g==gold[b]
            start,end,blocked=[int(u!=v) for u,v in (before,after,direct)]
            born=int(not start and end)
            clean=int(born and before[0]==g)
            dct.update(dict(peers=1,before=start,after=end,born=born,removed=int(start and not end),
                     born_clean=clean,removed_clean=int(start and after==[g,g]),
                     born_also_direct=born*blocked,born_clean_direct=clean*blocked))
            for k,u,v,w in zip((a,b),before,after,direct,strict=True):
                if u==g!=v:
                    dct["lost"]+=1
                    dct["lost_also_direct"]+=int(w!=g)
                    alt=gold[j,k[1]^cc.BITS[j]]
                    if v==alt:
                        dct["own_color"]+=1
                    elif v in (gold[0,0],gold[0,8]):
                        dct["first_color"]+=1
                    else:
                        dct["other_color"]+=1
                dct["fixed"]+=int(u!=g==v)
        assert dct["peers"]==24 and dct["self"]==8
        assert dct["after"]-dct["before"]==dct["born"]-dct["removed"]
        assert dct["lost"]==dct["own_color"]+dct["first_color"]+dct["other_color"]
        results[method]=dct
    return results


def evaluate(rows,other,small,gold,branches):
    out,early,tables,cost=predict(rows,other,small,branches)
    stats=oc.counts(out,early,gold,True)
    outcomes={}
    transitions={}
    ref=out["B"]
    for name,z in stats.items():
        scores=out[name]
        for n,freq in cost[name].items():
            assert n>0
        z["prompts"]=sum(n*q for n,q in cost[name].items())
        z["margin_sum"]=fsum(zv[gold[k]]-max(s for j,s in enumerate(zv) if j!=gold[k])
                              for k,zv in scores.items())
        edges=strict_edges(scores,gold,early)
        assert z["own_both"]==edges["both_good"]
        outcomes[name]=edges
        motion=moves(scores,early,gold,ref)
        transitions[name]=motion
        assert z["switch"]==sum(r["switch"] for r in motion.values())
        if name in FIXED or name.startswith("T_"):
            assert motion["right_position"]["switch"]==motion["wrong_same"]["switch"]==0
        if name in ("Known","OneKnown","UnitKnown"):
            assert z["switch"]==0
    trace=compare_trace(rows,out,gold) if branches else {}
    for method,entry in trace.items():
        assert entry["after"]==stats[method]["first_switch"]
        assert entry["lost"]==stats[method]["lost"] and entry["fixed"]==stats[method]["fixed"]
    triples={}
    base={k:cc.top(z) for k,z in ref.items()}
    for pattern in TRIPLES:
        logits=match_three(tables,early,pattern)
        if pattern in (SELECT,TWICE):
            assert logits==out["T" if pattern==SELECT else "Two"]
        z=cc.measure({k:cc.top(v) for k,v in logits.items()},gold,base)
        z["ties"]=sum(v.count(max(v))>1 for v in logits.values())
        z["prompts"]=192+sum(k[1] not in same_design(early[k],k[1],pattern) for k in POINTS)
        assert z["switch"]<=transitions["T"]["moved"]["n"]+transitions["T"]["wrong_flip"]["n"]
        if pattern in (SELECT,TWICE):
            assert all(stats["T" if pattern==SELECT else "Two"][k]==v for k,v in z.items())
        triples[pattern]=z
    assert len(triples)==56
    return stats,outcomes,transitions,trace,triples,out,early
