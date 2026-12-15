"""Pair-by-pair P48 audit and local viewer. No model or tokenizers."""
import argparse
from collections import Counter,defaultdict
from itertools import product,permutations
import json
import math
import re

import panel as p
import pathway_data as pd
import pathway_stats as ps
import rule_data as rd


KINDS=("neg_pos","pos_neg","positive","negative","zero")
GROUPS=("all",*KINDS)
BANK=pd.bank()
ROOT=p.ROOT
BITS="PSAX"
ORDERS=["".join(order) for order in permutations(BITS)]
PAGE="pathway.html"
RAW="pathway_g2.csv"
IDENTITY=r"(?:ab|ar)/(?:0|[1-9][0-9]?)/[01]/[0-3]/(?:0|[1-9]|1[0-5])"


def number(code,i,o,q,v):
    return f"{code}/{i}/{o}/{q}/{v}"


def parse(key):
    if key.startswith("#"):
        key=key[1:]
    if not re.fullmatch(IDENTITY,key):
        raise ValueError("Expected code/history/order/query/initial_state")
    code,*fields=key.split("/")
    i,o,q,v=map(int,fields)
    if i>=48 or pd.flags(BANK[i],v)[0]!="0":
        raise ValueError("Not the initial member of a P48 pair")
    return code,i,o,q,v


def kind(v,y):
    if not v or not y:
        return "zero"
    if v<0:
        return "neg_pos" if y>0 else "negative"
    return "pos_neg" if y<0 else "positive"


def marginal(m):
    """Check all 24 paths against exact subset weights on the four sources."""
    assert len(m)==16 and all(map(math.isfinite,m))
    total={k:[] for k in BITS}
    for step in ORDERS:
        mask=0
        terms=[]
        for k in step:
            new=mask+(1<<BITS.index(k))
            delta=m[new]-m[mask]
            total[k].append(delta)
            terms.append(delta)
            mask=new
        assert mask==15 and abs(math.fsum(terms)-(m[15]-m[0]))<1.e-8
    values={}
    for j,k in enumerate(BITS):
        w=1<<j
        terms=[(m[u+w]-m[u])/(4*math.comb(3,u.bit_count())) for u in range(16) if not u&w]
        values[k]=math.fsum(terms)
        assert abs(math.fsum(total[k])/24-values[k])<1.e-8
    assert abs(math.fsum(values.values())-(m[15]-m[0]))<1.e-8
    return values


def records(preview):
    if preview:
        from test_pathway import simulate
        mock=simulate()
        for j,(i,c,o,q) in enumerate(pd.JOBS):
            for v in range(16):
                yield 2+j*16+v,(i,c,o,q,v),mock[i,c,o,q,v][0],None
        return
    ps.verify()
    seen=set()
    for line,row in enumerate(p.read_csv(p.OUT/RAW),2):
        i,o,q,v=[int(row[k]) for k in ("index","order","q","state")]
        c=row["code"]
        key=(i,c,o,q,v)
        assert key not in seen and pd.flags(BANK[i],v)==row["bits"]
        seen.add(key)
        scores={k:tuple(ps.f32(row[k+str(j)]) for j in range(8)) for k in pd.ARMS[:9]}
        yield line,key,scores,row["sha"]
    assert len(seen)==12288


def pairs(preview=False,only=None):
    selected=None if only is None else parse(only)
    cache=defaultdict(dict)
    for line,(i,c,o,q,v),scores,sha in records(preview):
        h=BANK[i]
        start=v&~(8>>int(h["order"][0]))
        key=c,i,o,q,start
        if selected is not None and key!=selected:
            continue
        bit=int(v!=start)
        assert bit not in cache[key]
        cache[key][bit]=(line,v,scores,sha)
    assert len(cache)==(6144 if not selected else 1)
    for (code,i,o,q,v),pair in sorted(cache.items()):
        h=BANK[i]
        first=int(h["order"][0])
        old,new=[int(u) for u in h["colors"][2*q:2*q+2]]
        site="self" if first==q else "peer"
        left,right=pair[0],pair[1]
        assert left[1]==v and right[1]==pd.paired(h,v)
        # Absolute sources 0..7 come from the first receiver. The second
        # receiver sees the same sources in reverse relative-swap order.
        states=[left[2][f"h{k}_"] for k in range(8)]+[right[2][f"h{k}_"] for k in reversed(range(8))]
        mid=[left[2]["mid_"],right[2]["mid_"]]
        margin=lambda z:z[new]-z[old]
        top=lambda z:max(range(8),key=z.__getitem__)
        a=[margin(z) for z in states]
        y=a[-1]-a[0]
        v_first=.5*((a[1]-a[0])+(a[15]-a[14]))
        z=.5*((a[7]-a[0])+(a[15]-a[8]))
        phi=marginal(a)
        gold=[pd.gold(h,q,x[1]) for x in (left,right)]
        assert (gold[0]==gold[1])==(site=="peer")
        item=dict(id=number(code,i,o,q,v),site=site,kind=kind(v_first,y),
                  lines=[left[0],right[0]],gold=gold,m=a,t=[top(r) for r in states],
                  mid=[top(r) for r in mid],mm=[margin(r) for r in mid])
        if selected:
            strings=pd.prompt(h,code,o,q)
            item.update(source=RAW,sha256=p.filehash(p.OUT/RAW),Y=y,V=v_first,Z=z,phi=phi,
                        inputs=[dict(state=v0,line=n,prompt=strings[v0][1],prefix=strings[v0][2],
                                     sha=sha,scores=arms) for n,v0,arms,sha in (left,right)],
                        palette=p.PALETTE,order=ORDERS,question=h["names"][q],
                        changed=h["names"][first],old=old,new=new)
        yield (code,site,i),item,dict(V=v_first,Y=y,Z=z,**phi)


TERMS=("V","Y","Z",*BITS)
COUNTS=("pairs","base_flip","base_both","mid_flip","mid_both","fixed","lost",
        "V_negative","Y_positive",*KINDS)


def tally(item,terms):
    g=item["gold"]
    a=(item["t"][0],item["t"][15])
    b=item["mid"]
    good=[x==t for x,t in zip(a,g)]
    now=[x==t for x,t in zip(b,g)]
    z=Counter(dict(pairs=1,base_flip=int(a[0]!=a[1]),mid_flip=int(b[0]!=b[1]),
              base_both=int(all(good)),mid_both=int(all(now)),
              fixed=sum(y and not x for x,y in zip(good,now)),
              lost=sum(x and not y for x,y in zip(good,now)),
              V_negative=int(terms["V"]<0),Y_positive=int(terms["Y"]>0),**terms))
    z[item["kind"]]+=1
    return z


def fields(z):
    n=z["pairs"]
    assert n==sum(z[k] for k in KINDS)
    assert z["fixed"]+z["lost"]<=2*n
    return {k:z[k] for k in COUNTS}|{k:ps.fmt(z[k]/n) if n else "" for k in TERMS}


def scan(preview):
    by=defaultdict(Counter)
    indi=defaultdict(Counter)
    rows=[]
    for (code,site,i),item,terms in pairs(preview):
        z=tally(item,terms)
        by[code,site,"all"].update(z)
        by[code,site,item["kind"]].update(z)
        indi[code,site,i].update(z)
        rows.append(item)
    assert len(rows)==len({r["id"] for r in rows})==6144
    assert sorted(u for r in rows for u in r["lines"])==list(range(2,12290))
    hist=[]
    summary=[]
    for code,site in product(pd.CODES,("peer","self")):
        base=dict(code=code,site=site)
        signs=Counter()
        for i in range(48):
            z=indi[code,site,i]
            assert z["pairs"]==(48 if site=="peer" else 16)
            sign=kind(z["V"],z["Y"])
            signs[sign]+=1
            hist.append(dict(**base,index=i,mean_sign=sign,**fields(z)))
        for group in GROUPS:
            z=by[code,site,group]
            if group=="all":
                assert z["pairs"]==(2304 if site=="peer" else 768)
                for k in COUNTS:
                    assert z[k]==sum(by[code,site,g][k] for g in KINDS)
            else:
                assert z["pairs"]==z[group]
            summary.append(dict(**base,kind=group,**fields(z),
                         **{"hist_"+g:signs[g] if group=="all" else "" for g in KINDS}))
    assert len(hist)==192 and len(summary)==24
    return hist,summary,rows


def original(name):
    for r in p.read_csv(p.OUT/("pathway_g2_"+name+".csv")):
        if r["order"]=="both" and r.get("metric","margin")=="margin":
            yield r


def crosscheck(hist,summary):
    """Compare the independent extraction to primary tables, per history as well."""
    totals={(r["code"],r["site"]):r for r in summary if r["kind"]=="all"}
    ind={(r["code"],r["site"],int(r["index"])):r for r in hist}
    seen=set()
    for r in original("histories"):
        key=r["code"],r["site"],int(r["index"])
        assert key not in seen
        seen.add(key)
        assert ind[key]["pairs"]==int(r["pairs"])
        for k in TERMS:
            assert abs(ind[key][k]-float(r[k]))<1.e-8,(key,k)
    assert seen==set(ind)
    seen=set()
    for r in original("summary"):
        t=r["term"]
        if t not in TERMS:
            continue
        key=r["code"],r["site"]
        assert (*key,t) not in seen
        seen.add((*key,t))
        assert totals[key]["pairs"]==int(r["pairs"])
        assert abs(totals[key][t]-float(r["mean"]))<1.e-8,(key,t)
    assert len(seen)==4*len(TERMS)
    for file,src,n in (("actions",totals,1),("action_histories",ind,48)):
        seen=set()
        for r in original(file):
            method=r["method"]
            if method not in ("B","M","MP"):
                continue
            ext=(int(r["index"]),) if n!=1 else ()
            key=(r["code"],method,*ext)
            assert key not in seen
            seen.add(key)
            a,b=[src[(r["code"],site,*ext)] for site in ("peer","self")]
            assert int(r["first_switch"])==a["base_flip" if method=="B" else "mid_flip"]
            assert int(r["self_pair"])==b["mid_both" if method=="M" else "base_both"]
            for k in ("fixed","lost"):
                want=0 if method=="B" else a[k]+(b[k] if method=="M" else 0)
                assert int(r[k])==want
        assert len(seen)==2*3*n


def default_id(rows):
    peers=[r for r in rows if r["id"].startswith("ab/") and r["site"]=="peer"]
    return next((r["id"] for r in peers if r["kind"]=="neg_pos"),peers[0]["id"])


def render(preview,summary,rows):
    messages=[user+"\n"+suffix for i,c,o,q in pd.JOBS
              for _,user,suffix,_ in pd.prompt(BANK[i],c,o,q)]
    assert len(set(messages))==12288
    payload=dict(preview=preview,raw=None if preview else RAW,
                 message_hash=p.fingerprint(messages),
                 digest=None if preview else p.filehash(p.OUT/RAW),
                 bank=BANK,palette=p.PALETTE,summary=summary,rows=rows,
                 intro=rd.INTRO,suffix=rd.SUFFIX,words=rd.WORDS,
                 rules={c:[rd.heading(rd.WORDS[c],o,1) for o in (0,1)] for c in pd.CODES},
                 facts=[p.facts(h) for h in BANK],default=default_id(rows),orders=ORDERS)
    template=(ROOT/"followup"/"pathway_template.html").read_text(encoding="utf8")
    assert template.count("@@DATA@@")==1
    data=p.json_bytes(payload).decode("utf8").replace("<","\\u003c").rstrip()
    return template.replace("@@DATA@@",data).encode("utf8")


def tests():
    assert len(ORDERS)==len(set(ORDERS))==24
    assert marginal([2.]*16)==dict.fromkeys(BITS,0.)
    for mask in range(1,16):
        v=marginal([float(k&mask==mask) for k in range(16)])
        for i,k in enumerate(BITS):
            assert abs(v[k]-(1/mask.bit_count() if mask&(1<<i) else 0.))<1.e-10
    assert [kind(v,y) for v,y in [(-1,1),(1,-1),(1,1),(-1,-1),(0.,-1)]]==list(KINDS)
    hist,summary,rows=scan(True)
    assert all(x["pairs"]==x[x["mean_sign"]] for x in hist)
    for r in summary:
        if r["kind"]!="all":
            assert (r["V"]=="")==(r["pairs"]==0)
            continue
        if r["site"]=="self":
            assert r["zero"]==r["base_both"]==768 and r["mid_both"]==0
        elif r["code"]=="ab":
            assert r["hist_neg_pos"]==48 and r["neg_pos"]==r["base_flip"]==2304
            assert (r["V"],r["Y"],r["Z"],r["P"],r["S"],r["A"],r["X"])==(-3,2,-1,-3,1,1,3)
        else:
            assert r["hist_negative"]==48 and r["negative"]==r["base_flip"]==2304
    for r in rows:
        assert parse("#"+r["id"])==parse(r["id"])
    for v in ("ab/48/0/0/0","ab/0/0/0/15","ac/0/0/0/0","ab/0/1/0/0/PSAX"):
        try:
            parse(v)
        except ValueError:
            continue
        raise AssertionError(v)
    assert default_id(rows)==next(r["id"] for r in rows if r["site"]=="peer")
    print("Synthetic P48 only. 6144 pairs, 24 orders and 192 history summaries checked.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--list",action="store_true")
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--preview",action="store_true",help="Fixture only in runs/, no study scores")
    parser.add_argument("case_id",nargs="?")
    parser.add_argument("--json",action="store_true")
    a=parser.parse_args()
    if a.case_id and any((a.write,a.list,a.self_test,a.preview)):
        parser.error("Choose a single case or a mode")
    if a.json and not (a.case_id or a.list):
        parser.error("Use --json with --list or a case id")
    if a.self_test:
        return tests()
    if a.case_id:
        try:
            (_,r,_),=pairs(only=a.case_id)
        except ValueError as e:
            parser.error(str(e))
        if a.json:
            print(p.json_bytes(r).decode().strip())
        else:
            print(r["id"],r["site"],r["kind"],"CSV",r["lines"],"V",r["V"],"Y",r["Y"],"Z",r["Z"])
            for n,t in enumerate(r["inputs"]):
                print(t["prompt"],t["prefix"],sep="\n")
                print("Gold",p.PALETTE[r["gold"][n]],"B",p.PALETTE[r["t"][15*n]],"M",p.PALETTE[r["mid"][n]])
            print("24-order mean",r["phi"])
        return
    hist,summary,rows=scan(a.preview)
    if not a.preview:
        crosscheck(hist,summary)
    if a.list:
        if a.json:
            print(p.json_bytes(dict(default=default_id(rows),groups=summary)).decode().strip())
        else:
            print("Default",default_id(rows))
            for r in summary:
                print(*(r[k] for k in ("code","site","kind","pairs","base_flip","mid_flip","fixed","lost")))
        return
    data=render(a.preview,summary,rows)
    if a.preview:
        p.atomic(ROOT/"runs"/PAGE,data)
        print("Synthetic only. Wrote runs/"+PAGE)
        return
    for name,items in (("signs",summary),("sign_histories",hist)):
        p.export(p.OUT/("pathway_g2_"+name+".csv"),p.csv_bytes(items),a.write)
    p.export(ROOT/"output"/PAGE,data,a.write)
    print("P48","wrote" if a.write else "reproduced","6144 pairs and both sign tables. First example",default_id(rows))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
