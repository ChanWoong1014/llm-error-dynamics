"""Look up a first-row exchange by ID, or rebuild/check the private offline viewer.

A code looks like ar/0/0/0/0/0 (code, direction, history, rule order,
question, state with the first physical verdict off). No tokenizers required.
"""
import argparse
from collections import Counter
import hashlib
from itertools import product
import math
import re

import carrier_data as cd
import carrier_stats as cs
import panel as p
import rule_data as d
import value_pairs as vp
import donor_patterns as dp


ROOT=p.ROOT
BANK=d.bank()
OUT="value-exchange.html"
ARMS=("B","W","I","J")
assert cd.ALTS==ARMS


def identify(code,r,i,o,q,v):
    if not (code in d.WORDS and r in (0,1) and 0<=i<48 and o in (0,1)
            and 0<=q<4 and 0<=v<16):
        raise ValueError("Out of range for this study")
    f=int(BANK[i]["order"][0])
    if f==q or v & (8>>f):
        raise ValueError("Use a different first item and a state where its bit is zero")
    return "/".join(map(str,(code,r,i,o,q,v)))


def parse(key):
    arg=key.removeprefix("#")
    if not re.fullmatch(r"(ar|ab)/[01]/[0-9]{1,2}/[01]/[0-3]/[0-9]{1,2}",arg):
        raise ValueError("Use code/r/index/order/q/state0")
    code,*values=arg.split("/")
    record=(code,*map(int,values))
    if arg!=identify(*record):
        raise ValueError("Noncanonical integer")
    return record


def selftest():
    assert parse("#ar/0/0/0/0/0")==("ar",0,0,0,0,0)
    for key in ("ar/0/0/0/2/0","ar/0/0/0/0/2","ar/0/48/0/0/0","ab/01/0/0/0/0",
                "ar/0/0/2/0/0","ar/0/0/0/0/00","colors","ar/0/0/0/0/0/","ar/0/0/0/0/0\n"):
        try:
            parse(key)
        except ValueError:
            pass
        else:
            raise AssertionError(key)
    assert top([1.,2.,2.,1.,1.,1.,1.,1.],0,1)==[1,1.0]


def top(logits,old,new):
    assert len(logits)==8 and all(map(math.isfinite,logits))
    return [logits.index(max(logits)),round(logits[new]-logits[old],9)]


def answers(raw,practice=False):
    if practice:
        for pos,row in enumerate(p.read_csv(raw),2):
            i,c,q,v=map(int,[row[k] for k in ("index","condition","q","state")])
            if c not in cd.CONDITIONS:
                continue
            for r in (0,1):
                base=[row[f"b{r}_{k}"] for k in range(8)]
                # Preview only. No new value is substituted.
                yield (i,c,q,v,r),pos,row["sha"+str(r)],row[f"w{r}_0"],[base]*4
        return
    reference=cd.reference()
    for pos,row in enumerate(p.read_csv(raw),2):
        i,c,q,v,r=key=tuple(int(row[k]) for k in ("index","condition","q","state","r"))
        sha,base,weights=reference.pop(key)
        scores=[[row[name+str(j)] for j in range(8)] for name in ARMS]
        assert sha==row["sha"] and base==scores[0] and weights==[row["a"+str(j)] for j in range(4)]
        assert cd.bits(BANK[i],v)==row["bits"]
        yield key,pos,sha,weights[0],scores
    assert not reference


def entries(practice=False,select=None):
    raw=p.OUT/("rule_g2_multi.csv" if practice else "carrier_g2.csv")
    if practice:
        import rule_stats
        rule_stats.verify("g2")
    else:
        cs.verify()
    pairs={}
    audit={}
    src=dict(path=raw.relative_to(ROOT).as_posix(),sha256=p.filehash(raw))
    for (i,c,q,v,r),line,sha,weight,scores in answers(raw,practice):
        h=BANK[i]
        f=int(h["order"][0])
        if q==f:
            continue
        mask=8>>f
        b=int(bool(v&mask))
        code,timing,o=d.GRID[c]
        assert timing=="before"
        name=identify(code,r,i,o,q,v&~mask)
        if select and name!=select:
            continue
        old,new=map(int,h["colors"][2*q:2*q+2])
        assert 0<=float(weight)<=1
        cells=[list(map(float,arm)) for arm in scores]
        summary=[line,float(weight),*[top(z,old,new) for z in cells]]
        values=pairs.setdefault(name,[None,None])
        assert values[b] is None
        values[b]=summary
        if select:
            audit[b]=dict(line=line,input_sha256=sha,logits=dict(zip(ARMS,cells,strict=True)))
    assert len(pairs)==(1 if select else 9216)
    assert all(all(r is not None for r in x) for x in pairs.values())
    return src,pairs,audit


def truth(h,q,v,r):
    return d.truth(h,q,int(format(v,"04b")[q]),r)


def case(key):
    args=parse(key)
    code,r,i,o,q,v=args
    key=identify(*args)
    h=BANK[i]
    first=int(h["order"][0])
    mask=8>>first
    c=d.GRID.index((code,"before",o))
    src,pairs,audit=entries(False,key)
    gold=truth(h,q,v,r)
    pair=pairs[key]
    stream=d.multi(h,q,*d.GRID[c],r)
    rows=[]
    for b in (0,1):
        state=v+b*mask
        assert truth(h,q,state,r)==gold
        z=pair[b]
        pred={}
        for j,arm in enumerate(ARMS):
            # A donor may differ in its first word, its rule, or both.
            word=b^int(arm in ("W","J"))
            direction=r^int(arm in ("I","J"))
            assert cd.method(r,b,direction,word)==arm
            k,margin=z[2+j]
            pred[arm]=dict(first_word=d.WORDS[code][1-word],donor_direction=direction,
                           donor_state=v+word*mask,top=p.PALETTE[k],correct=k==gold,
                           proposed_minus_original=margin,logits=audit[b]["logits"][arm])
        old,new=map(int,h["colors"][2*q:2*q+2])
        cells=dp.ordered(r,b,pred)
        category,sense=dp.shape([p.PALETTE.index(x["top"]) for x in cells],old,new)
        scores=[x["logits"][new]-x["logits"][old] for x in cells]
        rows.append(dict(state=state,line=z[0],input_sha256=audit[b]["input_sha256"],
                         word_rule_pattern=category,orientation=sense,
                         donor_order=dp.ordered(r,b,{m:m for m in pred}),components=dp.parts(scores),
                         first_attention=z[1],verdict_bits=cd.bits(h,state),
                         user_text=stream[state][1],answer_prefix=stream[state][2],outputs=pred))
    assert len([1 for x,y in zip(*(z["user_text"].splitlines() for z in rows),strict=True) if x!=y])==1
    old,new=map(int,h["colors"][2*q:2*q+2])
    return dict(id=key,scope="Granite R48, exploratory, rule before verdicts, eight-color choice",
                source=src,index=i,condition=c,rule_direction=r,rule_order=o,first=first,
                unrelated=h["names"][first],q=q,asked=h["names"][q],original=p.PALETTE[old],
                proposed=p.PALETTE[new],gold=p.PALETTE[gold],palette=p.PALETTE,inputs=rows,
                contrast=vp.one(tuple(z[2][0] for z in pair),tuple(z[3][0] for z in pair),gold),
                note="B is unmodified. W borrows a value from the opposite first word, I from the other rule, J changes both. Only W is used for exchange counts. Colors refer to the asked item.")


def compact(practice):
    src,pairs,_=entries(practice)
    digest=hashlib.sha256()
    totals={}
    examples=[]
    patterns={code:Counter(dict.fromkeys(dp.KINDS,0)) for code in d.WORDS}
    for code,r in product(d.WORDS,(0,1)):
        stats=Counter()
        for i,h in enumerate(BANK):
            first=int(h["order"][0])
            mask=8>>first
            for order,q in product((0,1),range(4)):
                if first==q:
                    continue
                stream=d.multi(h,q,code,"before",order,r)
                for v in range(16):
                    if v&mask:
                        continue
                    key=identify(code,r,i,order,q,v)
                    endpoints=pairs[key]
                    gold=truth(h,q,v,r)
                    assert truth(h,q,v+mask,r)==gold
                    for state in (v,v+mask):
                        digest.update((stream[state][1]+"\n"+stream[state][2]+"\n").encode())
                    preds={m:tuple(z[2+j][0] for z in endpoints) for j,m in enumerate(ARMS)}
                    stats.update(vp.measurements(preds,gold))
                    old,new=map(int,h["colors"][2*q:2*q+2])
                    for b in (0,1):
                        seq=dp.ordered(r,b,{k:z[b] for k,z in preds.items()})
                        kind,sense=dp.shape(seq,old,new)
                        patterns[code][kind]+=1
        assert stats["pairs"]==2304
        if practice:
            assert not stats["full"] and stats["neither"]==stats["flip"]
        else:
            row,=[a for a in p.read_csv(p.OUT/"carrier_g2_exchange.csv")
                  if a["code"]==code and int(a["r"])==r]
            assert all(int(row[k])==v for k,v in stats.items())
        totals[code+"/"+str(r)]=dict(stats)
    for code,cnt in patterns.items():
        assert sum(cnt.values())==9216
        if practice:
            assert cnt["constant"]==9216
        else:
            ref,=[z for z in p.read_csv(p.OUT/"carrier_g2_patterns.csv") if z["code"]==code]
            assert all(int(ref[k])==n for k,n in cnt.items())
    if not practice:
        for ex in p.read_csv(p.OUT/"carrier_g2_examples.csv"):
            code=ex["code"]
            r,i,o,q,v=map(int,[ex[f] for f in ("r","index","order","q","state0")])
            key=identify(code,r,i,o,q,v)
            assert d.GRID[int(ex["condition"])]==(code,"before",o)
            h=BANK[i]
            assert ex["first"]==h["order"][0] and int(ex["state1"])==v+(8>>int(ex["first"]))
            gold=truth(h,q,v,r)
            assert gold==int(ex["gold"])
            ends=pairs[key]
            n,w=[tuple(z[j][0] for z in ends) for j in (2,3)]
            assert [*n,*w]==[int(ex[k]) for k in ("n0","n1","w0","w1")]
            z=vp.one(n,w,gold)
            assert z[ex["kind"]] and (ex["kind"]=="new_loss" or z["single_ok"])
            examples.append(dict(id=key,kind=ex["kind"]))
    return dict(preview=practice,source=src,bank=[dict(**h,facts=p.facts(h)) for h in BANK],
                colors=p.PALETTE,intro=d.INTRO,suffix=d.SUFFIX,words=d.WORDS,summary=totals,
                count=len(pairs),examples=examples,rows=pairs,sha_prompts=digest.hexdigest(),patterns=patterns)


def viewer(practice,write):
    dataset=compact(practice)
    path=ROOT/("runs" if practice else "output")/OUT
    template=(ROOT/"followup"/"value_template.html").read_text(encoding="utf8")
    assert template.count("@@DATA@@")==1 and "<script src=" not in template.lower()
    raw=template.replace("@@DATA@@",p.json_bytes(dataset).decode().replace("<","\\u003c")).encode()
    p.export(path,raw,write or practice)
    print(OUT,dataset["count"],"pairs",len(raw),"bytes",p.sha(raw))
    return dataset


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case",nargs="?")
    opts=ap.add_mutually_exclusive_group()
    for arg in ("write","preview","list","self-test"):
        opts.add_argument("--"+arg,action="store_true")
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()
    if not __debug__ or (args.case and (args.write or args.preview or args.list or args.self_test)):
        ap.error("Enable assertions and use a single mode")
    selftest()
    if args.self_test:
        print("Case grammar and tie checks passed")
        return
    if args.case:
        try:
            row=case(args.case)
        except ValueError as e:
            ap.error(str(e))
        if args.json:
            print(p.json_bytes(row).decode().strip())
        else:
            print(row["id"],row["unrelated"],"->",row["asked"],"| gold",row["gold"])
            for z in row["inputs"]:
                print("line",z["line"],"state",z["state"],"B/W/I/J",*(z["outputs"][k]["top"] for k in ARMS))
            print("See --json for exact questions, selector, scores, and hashes.")
    elif args.list:
        ids=compact(False)["examples"]
        if args.json:
            print(p.json_bytes(ids).decode().strip())
        else:
            for k in ids:
                print(k["id"],k["kind"])
    elif args.json:
        ap.error("--json requires a case ID or --list")
    else:
        viewer(args.preview,args.write)


if __name__=="__main__":
    main()
