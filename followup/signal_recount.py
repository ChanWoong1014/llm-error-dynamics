"""Independent directional, order and donor checks from the matched J96 logits."""
import argparse
from collections import Counter,defaultdict
import json
from math import fsum

import panel as p
import signal_data as d
import blend_data as bd


def recount(vectors,h):
    labels=Counter(units=4)
    choice=Counter()
    for q in range(4):
        a,b,c,e=vectors[q*4:q*4+4]
        # Relative to (rule 1, code A) the direction is positive for original.
        coefficient=[fsum([w,-x,-y,z])/4 for w,x,y,z in zip(a,b,c,e,strict=True)]
        u,v=map(int,h["colors"][2*q:2*q+2])
        old,new=map(int,h["colors"][2*((q-1)%4):2*((q-1)%4)+2])
        labels["a"]+=fsum(row[v]-row[u] for row in [a,b,c,e])/4
        labels["d"]+=coefficient[u]-coefficient[v]
        for k,row in enumerate((a,b,c,e)):
            original=k in (0,3)
            target=u if original else v
            rival=new if original else old
            z=coefficient if original else [-t for t in coefficient]
            for mode,array in (("raw",row),("cross",z)):
                j=array.index(max(array))
                labels[mode]+=int(j==target)
                choice[mode+"_donor_other"]+=int(j==rival)
        labels["raw_pair"]+=int(c.index(max(c))==v and e.index(max(e))==u)
        labels["raw_both"]+=int([x.index(max(x)) for x in (a,b,c,e)]==[u,v,v,u])
    return labels,choice


def verify(tag):
    tag0="signal_"+tag
    data=json.loads((p.OUT/(tag0+".json")).read_bytes())
    hist=bd.bank()
    results=defaultdict(Counter)
    donors=defaultdict(Counter)
    for rec in data["entries"]:
        i,dom,o=rec["job"]
        h=hist[i]
        row=rec["result"]
        for name,trial in [*row["base"].items(),*row["edits"].items()]:
            h1=dict(h)
            if name=="swap":
                h1["colors"]="".join(h["colors"][k^1] for k in range(8))
            v,w=recount(trial["z"],h1)
            results[dom,name].update(v)
            donors[dom,name].update(w)
        for name in d.TIMES:
            for turn in ("","_turn"):
                s=row["base"][name+turn]
                order="original_first" if (h["frame"][-1]=="0")!=(turn!="") else "proposed_first"
                results[dom,name,order].update(recount(s["z"],h)[0])
    count=0
    for kind in ("summary","residual","sentence"):
        for record in p.read_csv(p.OUT/(tag0+"_"+kind+".csv")):
            key=(record["domain"],)
            if kind=="summary":
                key+=record["variant"],
            elif kind=="residual":
                key+=record["depth"]+"_"+record["edit"],
            else:
                key+=record["tense"],record["order"]
            assert results[key]["units"]==192
            assert all(abs(float(record[k])-v)<1.e-6 for k,v in results[key].items())
            count+=1
    assert count==len(results)==70
    for record in p.read_csv(p.OUT/(tag0+"_donor.csv")):
        key=record["domain"],"was_is" if record["edit"]=="base" else record["depth"]+"_"+record["edit"]
        assert all(int(record[k])==v for k,v in donors[key].items())
    print(tag,count,"J96 rows separately verified")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    verify(parser.parse_args().tag)
