"""H96. Fixed new histories, ordered Cartesian product and matched crop inputs."""
from collections import Counter
from itertools import product
import json
import panel as p
import rule_data as rd

BANKS=(
    (901217,"button car chip fan flag fork frame jar map plane radio ring",
     "5ac42d623e5af91486cfb697bd4e47d13b5b713973401a00b3e541b2f2f3319b"),
    (901219,"card wheel motor tree triangle watch window ticket robot rocket bridge tag",
     "926554ada4d88dcf9fd7a0760f121b46723aaacf49790324c69e7183a28d337b"))
CODES=("ab","ar")
RULES=(1,0)
TAGS=("g2","q15")
KEYS=("index","code","rule","order","q")
JOBS=list(product(range(96),CODES,RULES,(0,1),range(4)))
CACHE=p.ROOT/"runs"/"orbit"
BRANCHES=("M","M_direct","M_attn","M_mlp","F_direct","F_attn","F_mlp","Z1","K")
MODES=("only","unit")
SOURCES=["followup/orbit_plan.md","followup/orbit_data.py","followup/orbit_run.py",
         "followup/orbit_branch.py","followup/rule_run.py","followup/rule_data.py"]
# row of the state table corresponding to physical row,bit
REDUCED=list(product(range(4),range(2)))


TOKEN_INFO={
    "g2":((227,"7df4dab120a7386cad3e5ce7993bc40fa627dfeb7ac0883149281f0465681f8c"),
          (203,"8c6a46f16f72dabc9a1d05585f7e19e6345ff27c7f5f285dcfc291f69c0a2917"),
          (143,"614ae744c9bdcb8f19ffe8da0b9c5618f0bebca1cba845e5b8989a58bb5d118e")),
    "q15":((182,"aa8c7045a55bd913ca8c5a09947ff809d4f8aca7509cf11deafa943544b62bf5"),
           (161,"f3e590527cd1e11fda26a7685634a157796f0100129431977d1554712a9b91f0"),
           (107,"8c6f93fc83774dfa65e9d1c2f19f133df58ba4dc74ea13184cd3c40d20d4cc42"))}


def token_info(tag):
    return {k:dict(count=a,unique=b,lengths=[length],hash=h)
            for k,(length,h),a,b in zip(("full",*MODES),TOKEN_INFO[tag],(49152,24576,24576),
                                        (49152,24576,23840),strict=True)}


def bank():
    records=[]
    for seed,names,digest in BANKS:
        data=p.make_bank(seed,names)
        assert p.fingerprint(data)==digest
        assert Counter(h["frame"] for h in data)==dict.fromkeys(("00","01","10","11"),12)
        assert set(Counter(h["order"] for h in data).values())=={2}
        records.extend(data)
    assert len(records)==96
    return records


def prompt(h,code,rule,order,q):
    assert rule in RULES and code in CODES and order in (0,1) and q in range(4)
    return rd.multi(h,q,code,"before",order,rule)


def flags(h,state):
    return "".join(format(state,"04b")[int(i)] for i in h["order"])


def target(h,q,v,rule):
    return rd.truth(h,q,int(format(v,"04b")[q]),rule)


def branch(code,rule):
    return code=="ab" and rule==1


def sampled(h,q):
    return int(h["order"][0])==q


def reduce_prompt(records,kind):
    """Eight prompts with one available decision row, optionally its two facts.

    Only literal lines are read. The anchor is not estimated by this function.
    All anchors are stored. Selecting the queried row explicitly is an oracle.
    """
    assert kind in MODES
    out=[]
    for j,bit in REDUCED:
        info,text,suffix,answers=records[15*bit]
        lines=text.splitlines()
        assert len(lines)==15 and sum(s.startswith("Change for the ") for s in lines)==4
        keep=lines[10+j]
        name=keep.removeprefix("Change for the ").split(": ")[0]
        assert name and name in keep and keep.startswith("Change for the ")
        facts=[s for s in lines[2:10] if kind=="only" or " of the "+name+" " in s]
        assert len(facts)==(8 if kind=="only" else 2)
        text="\n".join([*lines[:2],*facts,keep,lines[-1]])
        out.append((info,text,suffix,answers))
    return out


def design():
    groups=json.loads((p.OUT/"cohorts.json").read_bytes())["groups"]
    before={w for g in ("G96","C48","R48","O48","P48","N48") for w in groups[g]["nouns"]}
    vocab={w for _,names,_ in BANKS for w in names.split()}
    assert len(before)==84 and len(vocab)==24 and not before&vocab
    data=bank()
    assert len(JOBS)==3072
    assert sum(branch(c,d) for i,c,d,o,q in JOBS)==768
    for h in data:
        for d,q,v in product(RULES,range(4),range(16)):
            site=h["order"].index(str(q))
            expected=int(h["colors"][2*q+(int(flags(h,v)[site])^d)])
            assert target(h,q,v,d)==expected==target(h,q,v^15,1-d)
    print("H96",p.fingerprint(data),"batches",len(JOBS),"new nouns",len(vocab))


if __name__=="__main__":
    design()
