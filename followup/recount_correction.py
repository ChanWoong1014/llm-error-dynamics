"""Independent raw-logit and prompt recount for the paper, without inference.

Does not import the primary metrics, intervention, policy or CI code. The
reference verdict and answer are parsed from literal strings. Graph edges
are pairs of strings at Hamming distance one, not XOR masks.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations,product
from math import fsum
from pathlib import Path
from struct import pack,unpack
from operator import itemgetter
import argparse
import csv
import json
import random
import re

import rule_data as source

D=Path(__file__).resolve().parents[1]/"results"/"followup"
STATES=["".join(x) for x in product("01",repeat=4)]
EDGES=[(u,v,next(j for j in range(4) if u[j]!=v[j])) for u,v in combinations(STATES,2)
        if sum(x!=y for x,y in zip(u,v))==1]
assert len(EDGES)==32


def load(filename):
    with (D/(filename+".csv")).open("r",encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def parse(record,words):
    _,text,_,colors=record
    rules=dict(re.findall(r"The label (\w+) selects the (original|proposed) color\.",text))
    owner,=re.findall(r"What is the final color of the (\w+)\?",text)
    facts={(name,kind):color for kind,name,color in re.findall(
           r"The (original|proposed) color of the (\w+) (?:was|is) (\w+)\.",text)}
    entries=re.findall(r"^Change for the (\w+): (\w+)\.$",text,flags=re.M)
    assert len(entries)==4 and len(facts)==8 and set(rules)==set(words)
    label=dict(entries)[owner]
    j=[n for n,_ in entries].index(owner)
    binary="".join(str(int(v==words[0])) for _,v in entries)
    return j,binary,colors.index(facts[owner,rules[label]])


def vector(row,prefix,n=8):
    return tuple(unpack("f",pack("f",float(row[prefix+str(i)])))[0] for i in range(n))


def winner(z):
    return max(range(len(z)),key=lambda j:z[j])


def average(lst):
    return tuple(fsum(t)/len(lst) for t in zip(*lst,strict=True))


def recount(pred,gold,base):
    right=lambda j,v:pred[j,v]==gold[j,v]
    z=Counter(questions=64,edges=32,unrelated=96,peers=24,edits=0,first_switch=0,
              switch=0,own_both=0,self_pair=0,correct=0,fixed=0,lost=0,born=0,removed=0,born_clean=0)
    for a,g in gold.items():
        z["correct"]+=int(pred[a]==g)
        z["fixed"]+=int(pred[a]==g!=base[a])
        z["lost"]+=int(pred[a]!=g==base[a])
    for u,v,j in EDGES:
        z["edits"]+=int(all(right(i,s) for s,i in product((u,v),range(4))))
        both=int(right(j,u) and right(j,v))
        z["own_both"]+=both
        if j==0:
            z["self_pair"]+=both
        for i in range(4):
            assert (gold[i,u]!=gold[i,v])==(i==j)
            if i==j:
                continue
            flip=int(pred[i,u]!=pred[i,v])
            z["switch"]+=flip
            if j==0:
                b=int(base[i,u]!=base[i,v])
                z["first_switch"]+=flip
                z["born"]+=flip*(1-b)
                z["removed"]+=b*(1-flip)
                z["born_clean"]+=int(flip and base[i,u]==base[i,v]==gold[i,u])
    return z


def decisions(table,cropped,extended,traces):
    """Rebuild scores including fixed rows without the primary policy IDs."""
    out=defaultdict(dict)
    for (site,word),row in table.items():
        key=site,word
        if not extended:
            for name,column in dict(B="z0_",M="mid_",Z1="z1_",Z2="z2_",Z3="z3_",Z4="z4_",Z8="z8_",
                         Z15="z15_",F="f_",C="c_",K="k_").items():
                if site==0 and name not in ("C","F"):
                    column="z0_"
                out[name][key]=winner(vector(row,column))
            continue
        anchor=winner(vector(row,"early_",4))
        states=[x for x in STATES if x[anchor]==word[anchor]]
        equal=[x for x in states if x.count("1")==2]
        assert len(equal)==3
        for mode in ("B","C","F"):
            column=mode+"_"
            out[mode][key]=winner(vector(row,column))
            v=[vector(table[site,x],column) for x in equal]
            out["T" if mode=="F" else "T"+mode][key]=winner(average(v))
        votes={winner(z) for z in v}
        out["S"][key]=votes.pop() if len(votes)==1 else out["F"][key]
        for name,select in (
          ("Two",[x for x in states if x.count(word[anchor])==3]),
          ("Full",states),
          ("F4",[x for x in states if sum(y!=z for y,z in zip(x,word)) in (0,2)]),
          ("Known",[x for x in STATES if x[site]==word[site] and x.count("1")==2])):
            out[name][key]=winner(average([vector(table[site,x],"F_") for x in select]))
        for name,j in (("One",anchor),("Unit",anchor),("OneKnown",site),("UnitKnown",site)):
            out[name][key]=winner(vector(cropped[site,j,int(word[j])],"only_" if name.startswith("One") else "unit_"))
        if traces:
            for arm in ("M","Z1","K","M_direct","M_attn","M_mlp"):
                out[arm][key]=winner(vector(traces[key],arm+"_")) if site else out["B"][key]
            for path in ("direct","attn","mlp"):
                out["F_"+path][key]=winner(vector(traces[key],"F_"+path+"_"))
                out["T_"+path][key]=winner(average([vector(traces[site,x],"F_"+path+"_") for x in equal]))
    return out

@lru_cache(maxsize=2)
def choices(n):
    assert n in (48,96)
    rng=random.Random(901223 if n==96 else 901213)
    # The same random fractions, reconstructed without random.choices.
    return [itemgetter(*(block*48+int(rng.random()*48) for block in range(n//48)
              for _i in range(48))) for _ in range(20000)]


def intervals(stem,label,c,r,history,n):
    short=stem.startswith("balance")
    specs={"M-B":("first_switch","edits"),"Z1-B":("first_switch",),"Z1-K":("first_switch",)}
    if not short:
        specs={"T-F":("edits","switch","correct"),"T-B":("edits","switch","correct"),
               "T-TB":("edits",),"T-TC":("edits",),"T-Two":("edits",),"T-Unit":("edits",),
               "T-T_direct":("edits",),"F-F_direct":("edits",),"M-M_direct":("first_switch",),
               **specs} if c=="ab" and r else {"T-F":("edits","switch","correct"),"T-B":("edits","switch","correct")}
    paired={(z["contrast"],z["metric"]):z for z in load(stem+"_paired")
            if z["code"]==c and z[label]==str(r)}
    denom=dict(edits=64,correct=128,switch=192,first_switch=48)
    checked=0
    for name,metrics in specs.items():
        a,b=name.split("-")
        for k in metrics:
            idx=paired[name,k]
            z=tuple(history[i,a][k]-history[i,b][k] for i in range(n))
            den=n*denom[k]
            resampled=sorted(sum(choose(z)) for choose in choices(n))
            assert int(idx["denominator"])==den and sum(z)==float(idx["delta"])
            for key,value in zip(("pp","low","high"),(sum(z),resampled[500],resampled[19500])):
                assert abs(float(idx[key])-100*value/den)<1.e-7,(stem,c,r,key,idx,value,den)
            checked+=1
    return checked


def check(stem):
    ext=stem.startswith("orbit_")
    assert ext or stem=="balance_g2"
    cfg=json.loads((D/(stem+".json")).read_bytes())["config"]
    data=cfg["bank"]
    n=96 if ext else 48
    assert len(data)==n
    label="rule" if ext else "order"
    fields=defaultdict(dict)
    for row in load(stem+"_summary"):
        if ext and row["group"]!="all" or not ext and row["order"]!="both":
            continue
        fields[row["code"],row[label]][row["method"]]=row
    if ext:
        for row in load("rescue_"+cfg["tag"]+"_summary"):
            if row["method"]=="S":
                fields[row["code"],row["rule"]]["S"]=row
    refs=list(load(stem+"_histories"))
    if ext:
        refs.extend(row for row in load("rescue_"+cfg["tag"]+"_slices") if row["method"]=="S")
    lookup={(z["code"],int(z["rule"]) if ext else 1,int(z["index"]),int(z["order"]),z["method"]):z
            for z in refs if z["order"] in ("0","1")}
    raw=iter(load(stem))
    crop=iter(load(stem+"_cropped")) if ext else iter(())
    trace=iter(load(stem+"_trace")) if ext else iter(())
    totals=defaultdict(Counter)
    histories=defaultdict(lambda:defaultdict(Counter))
    checked=0
    for i,c,r,o in product(range(n),("ab","ar"),(1,0) if ext else (1,),range(2)):
        h=data[i]
        gold={}
        table={}
        cropped={}
        traces={}
        for q in range(4):
            prompts=source.multi(h,q,c,"before",o,r)
            for x,prompt in enumerate(prompts):
                row=next(raw)
                site,bits,g=parse(prompt,source.WORDS[c])
                assert int(row["index"])==i and row["code"]==c and int(row["order"])==o
                assert int(row["q"])==q and int(row["state"])==x and row["bits"]==bits
                if ext:
                    assert int(row["rule"])==r
                table[site,bits]=row
                gold[site,bits]=g
                if ext and r and c=="ab":
                    t=next(trace)
                    assert t["sha"]==row["sha"]
                    traces[site,bits]=t
            if ext:
                for z in range(8):
                    small=next(crop)
                    assert int(small["q"])==q and int(small["index"])==i
                    cropped[site,int(small["site"]),int(small["bit"])]=small
        assert len(gold)==len(table)==64
        output=decisions(table,cropped,ext,traces)
        for name,answer in output.items():
            v=recount(answer,gold,output["B"])
            rec=lookup[c,r,i,o,name]
            assert all(int(rec[k])==v[k] for k in v if k in rec),(i,c,r,o,name)
            totals[c,str(r) if ext else "both",name].update(v)
            histories[c,r][i,name].update(v)
        checked+=64
    assert all(next(it,None) is None for it in (raw,crop,trace))
    for (c,r,name),v in totals.items():
        a=fields[c,r][name]
        for k in v:
            if k in a:
                assert int(a[k])==v[k],(stem,c,r,k,name,v[k],a[k])
    reports=sum(intervals(stem,label,c,r if ext else "both",hist,n) for (c,r),hist in histories.items())
    print("Independently reconstructed",stem,checked,"literal prompt answers,",len(totals),
          "method conditions,",reports,"paired estimates and intervals")


def development():
    # A separate check on previously tracked P48 counts.
    stem="pathway_g2"
    bank=json.loads((D/(stem+".json")).read_bytes())["config"]["bank"]
    logits=iter(load(stem))
    totals=defaultdict(Counter)
    cases=0
    for i,c,o in product(range(48),("ab","ar"),range(2)):
        h=bank[i]
        table={}
        gold={}
        for q in range(4):
            for v,record in enumerate(source.multi(h,q,c,"before",o,1)):
                row=next(logits)
                assert (int(row["index"]),row["code"],int(row["order"]),int(row["q"]),int(row["state"]))==(i,c,o,q,v)
                site,bits,g=parse(record,source.WORDS[c])
                assert row["bits"]==bits
                table[site,bits]=row
                gold[site,bits]=g
        pred=defaultdict(dict)
        for key,row in table.items():
            j,x=key
            anchor=winner(vector(row,"early_",4))
            groups=[r for word in STATES if word[anchor]==x[anchor] and word.count("1")==2
                    for r in (table[j,word],)]
            assert len(groups)==3
            for arm,col in (("B","h0_"),("C","c_"),("F","f_")):
                pred[arm][key]=winner(vector(row,col))
                pred[arm+"_match1"][key]=winner(average([vector(r,col) for r in groups]))
            pred["MP"][key]=winner(vector(row,"mid_")) if j else pred["B"][key]
            pred["L1"][key]=winner(average([vector(row,"h0_"),vector(row,"h1_")])) if j else pred["B"][key]
            cases+=1
        for k,v in pred.items():
            totals[c,k].update(recount(v,gold,pred["B"]))
    assert cases==12288 and next(logits,None) is None
    checked=0
    for origin in ("cancel_policies","contrast_p48_summary"):
        for a in load(origin):
            key=a["code"],a["method"]
            if a["order"]!="both" or key not in totals:
                continue
            assert all(int(a[j])==v for j,v in totals[key].items() if j in a),(origin,key)
            checked+=1
    for a in load("cancel_terms"):
        if a["order"]=="both":
            t=totals[a["code"],"MP"]
            assert all(int(a[f])==t[f] for f in ("born","removed","born_clean"))
            assert int(a["fix_n"])==t["fixed"] and int(a["lose_n"])==t["lost"]
    assert checked==16
    print("P48 independently recounted",cases,"prompts and",checked,"development controls")


def self_test():
    import orbit_data as hd
    import balance_data as bd
    for h in (hd.bank()[0],hd.bank()[-1],bd.bank()[0]):
        for c,o,r in product(("ab","ar"),range(2),range(2)):
            truth={}
            for q in range(4):
                for state,record in enumerate(source.multi(h,q,c,"before",o,r)):
                    j,b,g=parse(record,source.WORDS[c])
                    assert b==hd.flags(h,state) and int(h["order"][j])==q
                    assert g==hd.target(h,q,state,r)
                    truth[j,b]=g
            assert recount(truth,truth,truth)["edits"]==32
            pred=dict(truth)
            pred[1,"0000"]=truth[1,"0100"]
            z=recount(pred,truth,truth)
            assert (z["edits"],z["lost"],z["switch"],z["born_clean"])==(28,1,3,1)
    print("Literal rule, object, verdict and graph checks passed")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("pathway_g2","balance_g2","orbit_g2","orbit_q15","test"))
    args=parser.parse_args()
    if args.study=="test":
        self_test()
    elif args.study=="pathway_g2":
        development()
    else:
        check(args.study)
