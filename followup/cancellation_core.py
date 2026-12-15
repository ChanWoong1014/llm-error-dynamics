"""Separate linear removal, residual and discrete changes in a paired intervention.

Each pair contains the same target. Scores are the eight ORIGINAL candidate
logits, in the same order for both inputs. No target identity enters a policy
except for the explicitly named known-position comparisons.
"""
from collections import Counter
from itertools import product
import math

BITS=(8,4,2,1)
LABELS=("gold","own","first","other")
ARMS={"B":"h0_","C":"c_","F":"f_"}
EDGES=[(x,x^b,t) for x in range(16) for t,b in enumerate(BITS) if not x&b]


def top(z):
    return z.index(max(z))


def mean(*zs):
    return tuple(math.fsum(k)/len(zs) for k in zip(*zs,strict=True))


def diff(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b,strict=True))/len(a)


def center(z):
    m=math.fsum(z)/len(z)
    return tuple(x-m for x in z)


def physical(history,v):
    return int("".join(format(v,"04b")[int(i)] for i in history["order"]),2)


def internal(history,x):
    return sum((8>>int(i)) for j,i in enumerate(history["order"]) if x&BITS[j])


def word_site(early):
    return top(early)


def prompt_controls(table,site,x):
    """Targets are *row positions*. table[x] is one arm's logits, x in document order."""
    bit=BITS[site]
    same=15 if x&bit else 0
    uniform=same^(15^bit)
    alt=x^(15^bit)
    first=x if site==0 else x^8
    orbit=[y for y in range(16) if not (x^y)&bit]
    assert len(orbit)==8 and {x,first,alt,same,uniform}<=set(orbit)
    return dict(first=mean(table[x],table[first]),opposite=mean(table[x],table[alt]),
                all=mean(*(table[y] for y in orbit)),agree=table[same],
                disagree=table[uniform],extremes=mean(table[same],table[uniform]))


def developer(rows,site,x):
    """Generate all development policies without any reference to colors or labels."""
    scores,early=rows[x]
    inferred=word_site(early)
    result={"MP":scores["h0_"] if site==0 else scores["mid_"]}
    for k in range(1,8):
        result["L"+str(k)]=scores["h0_"] if site==0 else mean(scores["h0_"],scores[f"h{k}_"])
    for method,key in ARMS.items():
        table={u:s[key] for u,(s,_) in rows.items()}
        result[method]=table[x]
        for prefix,where in (("known",site),("read",inferred)):
            for k,z in prompt_controls(table,where,x).items():
                result[method+"_"+prefix+"_"+k]=z
    return result


def measure(answer,gold,baseline):
    valid={k:answer[k]==v for k,v in gold.items()}
    changed=sum(answer[k]!=v for k,v in baseline.items())
    fixed=sum(valid[k] and v!=gold[k] for k,v in baseline.items())
    lost=sum(not valid[k] and v==gold[k] for k,v in baseline.items())
    right=sum(valid.values())
    assert len(answer)==len(gold)==len(baseline)==64
    assert right==sum(v==gold[k] for k,v in baseline.items())+fixed-lost
    all_ok={x:all(valid[j,x] for j in range(4)) for x in range(16)}
    z=Counter(questions=64,peers=24,unrelated=96,edges=32,selves=8,edits=0,
              correct=right,changed=changed,fixed=fixed,lost=lost,
              first_switch=0,switch=0,self_pair=0,own_both=0,states=sum(all_ok.values()))
    for left,right,j in EDGES:
        z["edits"]+=int(all_ok[left] and all_ok[right])
        for i in range(4):
            assert (gold[i,left]==gold[i,right])==(i!=j)
            if i==j:
                success=int(valid[i,left] and valid[i,right])
                z["own_both"]+=success
                if j==0:
                    z["self_pair"]+=success
            else:
                s=int(answer[i,left]!=answer[i,right])
                z["switch"]+=s
                if j==0:
                    z["first_switch"]+=s
    return z


def bounds(x,y,tolerance=.1):
    sets=[{i for i,s in enumerate(z) if max(z)-s<=tolerance} for z in (x,y)]
    lo,hi=int(not sets[0]&sets[1]),int(len(sets[0]|sets[1])>1)
    assert lo<=int(top(x)!=top(y))<=hi
    return lo,hi


def components(y,v,r):
    """Change in mean square along the line from one input to the other."""
    d=diff(y,v)
    m=tuple(a+b for a,b in zip(d,r,strict=True))
    b2,l2,m2=dot(y,y),dot(d,d),dot(m,m)
    cancel=-2*dot(y,v)
    size=dot(v,v)
    rest=2*dot(d,r)+dot(r,r)
    assert abs(b2+cancel+size-l2)<1e-8
    assert abs(l2+rest-m2)<1e-8
    return dict(b2=b2,l2=l2,m2=m2,cross=cancel,v2=size,residual=rest,change=m2-b2,
                opposed=int(dot(y,v)<0),increase=int(m2>b2))


def diagnose(pairs,gold,other,first):
    """One unrelated, first-word-only pair. Return only additive quantities."""
    assert len(pairs)==2 and len(first)==2 and not set(first)&{gold,other}
    b,s,m=[[a[t] for a in pairs] for t in ("h0_","h1_","mid_")]
    l=[mean(x,y) for x,y in zip(b,s)]
    y=diff(b[1],b[0])
    v=mean(diff(s[0],b[0]),diff(b[1],s[1]))
    r=diff(diff(m[1],l[1]),diff(m[0],l[0]))
    observed=diff(m[1],m[0])
    assert max(abs(a-d+e-f) for a,d,e,f in zip(observed,y,v,r,strict=True))<1.e-8
    common=max((i for i in range(8) if i!=gold),key=lambda i:b[0][i]+b[1][i])
    assert {gold,other,common}<=set(range(8))
    z=Counter(pairs=1)
    z.update(components(center(y),center(v),center(r)))
    for k,anchor in (("own",other),("rival",common)):
        # Orientation is towards the correct answer, irrespective of the verdict.
        yz,vz,rz=(a[gold]-a[anchor] for a in (y,v,r))
        for name,x in components((yz,),(vz,),(rz,)).items():
            z[k+"_"+name]=x
    tops={name:[top(a) for a in arms] for name,arms in (("b",b),("l",l),("m",m))}
    bv,lv,mv=tops.values()
    flips="".join(str(int(a!=d)) for a,d in (bv,lv,mv))
    for u in range(8):
        z["path"+format(u,"03b")]=int(int(flips,2)==u)
    for name,arms in (("b",b),("l",l),("m",m)):
        z[name+"_switch"]=int(tops[name][0]!=tops[name][1])
        z[name+"_right"]=sum(x==gold for x in tops[name])
        z[name+"_both"]=int(z[name+"_right"]==2)
        z[name+"_min"],z[name+"_max"]=bounds(*arms)
        z[name+"_ties"]=sum(a.count(max(a))>1 for a in arms)
    z["min_delta"]=z["m_min"]-z["b_max"]
    z["max_delta"]=z["m_max"]-z["b_min"]
    z["born"]=int(flips[0]=="0" and flips[2]=="1")
    z["removed"]=int(flips[0]=="1" and flips[2]=="0")
    z["born_clean"]=int(z["born"] and z["b_both"])
    z["removed_clean"]=int(z["removed"] and z["m_both"])
    z["lm_diff"]=sum(i!=j for i,j in zip(lv,mv))
    z["bl_diff"]=sum(i!=j for i,j in zip(bv,lv))
    z["bm_diff"]=sum(i!=j for i,j in zip(bv,mv))
    z["lm_pair_diff"]=int(lv!=mv)
    def label(i):
        return "gold" if i==gold else "own" if i==other else "first" if i in first else "other"
    z.update({"to_"+x+"_"+k:0 for x,k in product(LABELS,repeat=2)})
    z.update({prefix+"_"+k:0 for prefix in ("fix","lose")
              for k in ("n","linear","same","gap_before","gap_linear","gap_after")})
    detail=[]
    for i,(a,c,d) in enumerate(zip(bv,lv,mv)):
        z["to_"+label(a)+"_"+label(d)]+=1
        if a==d:
            continue
        before,linear,after=(u[i][a]-u[i][d] for u in (b,l,m))
        assert before>=0 and after<=0
        assert abs(linear-.5*(before+s[i][a]-s[i][d]))<1e-8
        if a==gold or d==gold:
            pref="lose" if a==gold else "fix"
            z.update({pref+"_"+k:x for k,x in dict(n=1,linear=int(linear<0),same=int(c==d),
                      gap_before=before,gap_linear=linear,gap_after=after).items()})
            detail.append(dict(endpoint=i,type=pref,from_top=a,to_top=d,linear_top=c,
                               gap_before=before,gap_linear=linear,gap_after=after))
    assert z["m_right"]-z["b_right"]==z["fix_n"]-z["lose_n"]
    assert z["m_switch"]-z["b_switch"]==z["born"]-z["removed"]
    return z,(y,v,r),tops,detail
