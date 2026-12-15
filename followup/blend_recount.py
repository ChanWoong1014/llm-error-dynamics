"""Independently read the English rules, enumerate pairs and recount J96."""
from collections import Counter,defaultdict
from itertools import product
import argparse
import re
import blend_data as bd
import recount_correction as raw

CORE=("B","C","F","T","One","Unit","BU","CU","J","UnitKnown","JKnown")
LABELS={"ab":("A","B"),"ar":("accepted","rejected")}


def parse(record,domain,code):
    _,text,suffix,palette=record
    if domain=="color":
        return raw.parse(record,LABELS[code])
    assert domain=="location" and suffix=="The final location is the"
    rules=dict(re.findall(r"The label (\w+) selects the (original|proposed) location\.",text))
    facts={(name,kind):place for kind,name,place in re.findall(
      r"The (original|proposed) location of the (\w+) (?:was|is) the (\w+)\.",text)}
    noun,=re.findall(r"What is the final location of the (\w+)\?",text)
    rows=re.findall(r"^Change for the (\w+): (\w+)\.$",text,flags=re.M)
    assert len(rows)==4 and len(facts)==8 and set(rules)==set(LABELS[code])
    site=[w for w,b in rows].index(noun)
    codeword=dict(rows)[noun]
    state="".join("1" if label==LABELS[code][0] else "0" for w,label in rows)
    return site,state,palette.index(facts[noun,rules[codeword]])


def recount(table,short,truth):
    choices=defaultdict(dict)
    for k,(v,j) in table.items():
        site,word=k
        predicted_anchor=raw.winner(raw.vector(v,"early_",4))
        a=predicted_anchor
        assert site==j and a==int(v["anchor"])
        ref=short[j,a,word[a]]
        known=short[j,j,word[j]]
        votes=[raw.vector(table[j,w][0],"F_") for w in raw.STATES if w.count("1")==2 and w[a]==word[a]]
        assert len(votes)==3 and ref["unit_sha"]==v["chosen_sha"]
        b,c,f=[raw.vector(v,prefix+"_") for prefix in ("B","C","F")]
        u=raw.vector(ref,"unit_")
        uknown=raw.vector(known,"unit_")
        for name,z in zip(CORE,(b,c,f,raw.average(votes),raw.vector(ref,"only_"),u,
              raw.average([b,u]),raw.average([c,u]),raw.average([f,u]),uknown,raw.average([f,uknown])),strict=True):
            choices[name][k]=raw.winner(z)
        assert choices["J"][k]==int(v["winner"])
    return {k:raw.recount(pred,truth,choices["B"]) for k,pred in choices.items()}


def verify(tag):
    stem="blend_"+tag
    rows=iter(raw.load(stem))
    cropped=iter(raw.load(stem+"_cropped"))
    totals=defaultdict(Counter)
    full=0
    for i,h in enumerate(bd.bank()):
        for dom,c,r,o in product(bd.DOMAINS,LABELS,(1,0),(0,1)):
            table={}
            short={}
            truth={}
            for q in range(4):
                records=bd.prompt(h,dom,c,r,o,q)
                site=None
                for x,record in enumerate(records):
                    j,state,gold=parse(record,dom,c)
                    site=j if site is None else site
                    v=next(rows)
                    assert int(v["index"])==i and v["domain"]==dom and v["code"]==c
                    assert int(v["rule"])==r and int(v["order"])==o and int(v["q"])==q and int(v["state"])==x
                    assert site==j and state==v["bits"] and (j,state) not in truth
                    table[j,state]=v,j
                    truth[j,state]=gold
                    full+=1
                for _ in range(8):
                    a=next(cropped)
                    assert (int(a["index"]),a["domain"],a["code"],int(a["rule"]),int(a["order"]),int(a["q"]))==(i,dom,c,r,o,q)
                    short[site,int(a["site"]),a["bit"]]=a
            assert len(table)==64 and len(short)==32
            for name,obs in recount(table,short,truth).items():
                totals[dom,c,r,i,name].update(obs)
    assert next(rows,None) is None and next(cropped,None) is None
    assert full==98304
    keys=("questions","edges","unrelated","correct","edits","switch","lost","fixed","first_switch","own_both")
    targets=[r for r in raw.load(stem+"_summary") if r["group"]=="all" and r["method"] in CORE]
    assert len(targets)==len(CORE)*8
    for r in targets:
        z=Counter()
        for i in range(96):
            z.update(totals[r["domain"],r["code"],int(r["rule"]),i,r["method"]])
        assert all(z[k]==int(r[k]) for k in keys)
    count=0
    for r in raw.load(stem+"_paired"):
        k=r["metric"]
        if r["contrast"] not in ("J-F","J-Unit","J-BU","J-CU"):
            continue
        first,second=r["contrast"].split("-")
        key=r["domain"],r["code"],int(r["rule"])
        seq=tuple(totals[(*key,i,first)][k]-totals[(*key,i,second)][k] for i in range(96))
        denom={"edits":6144,"correct":12288,"switch":18432,"lost":12288}[k]
        bs=sorted(sum(pick(seq)) for pick in raw.choices(96))
        assert int(r["denominator"])==denom and sum(seq)==float(r["delta"])
        for col,v in zip(("pp","low","high"),(sum(seq),bs[500],bs[19500])):
            assert abs(float(r[col])-100*v/denom)<1.e-7
        count+=1
    assert count==128
    print(tag,"J96 literal recount",full,"answers",len(targets),"conditions",count,"intervals")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=bd.TAGS)
    verify(ap.parse_args().tag)
