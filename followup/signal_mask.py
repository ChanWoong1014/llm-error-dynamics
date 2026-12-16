"""How much of the suffix sensitivity is a third candidate winning? Post hoc."""
from collections import Counter,defaultdict
import argparse
import json
import panel as p
import blend_data as bd
import signal_data as d
import cross_text as ct
from shift import emit


def analyze(tag):
    source=json.loads((p.OUT/f"signal_{tag}.json").read_bytes())
    groups=defaultdict(Counter)
    hist=bd.bank()
    for rec in source["entries"]:
        i,domain,o=rec["job"]
        pool=d.batches(hist[i],domain,o)
        for form,values in rec["result"]["base"].items():
            tally=groups[domain,form]
            for idx,(q,r,b) in enumerate(d.GRID):
                block=values["z"]
                z=ct.difference([block[j] for j in (idx,idx^1,idx^2,idx^3)])
                _,prompt,_,palette=pool[form][idx]
                candidates=[palette.index(v[:-1].rsplit(" ",1)[1]) for v in prompt.splitlines()[2:4]]
                a,t=d.ids(hist[i],q,form)
                assert sorted(candidates)==sorted((a,t))
                gold=(a,t)[b^r]
                for mode,u in (("raw",block[idx]),("cross",z)):
                    winner=ct.best(u)
                    restricted=max(sorted(candidates),key=u.__getitem__)
                    assert winner!=gold or restricted==gold
                    tally[mode]+=int(winner==gold)
                    tally[mode+"_out"]+=int(winner not in candidates)
                    tally[mode+"_mask"]+=int(restricted==gold)
                    tally[mode+"_tie"]+=int(u[a]==u[t])
                tally["answers"]+=1
    for v in groups.values():
        assert v["answers"]==768
    for row in p.read_csv(p.OUT/f"signal_{tag}_summary.csv"):
        z=groups[row["domain"],row["variant"]]
        assert all(z[k]==int(row[k]) for k in ("raw","cross"))
        if not z["cross_tie"]:
            assert z["cross_mask"]==int(row["positive"])*4
    return emit(groups,("domain","variant"))


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    result=analyze(a.tag)
    p.export(p.OUT/f"signal_{a.tag}_mask.csv",p.csv_bytes(result),a.write)
    print(a.tag,len(result),"source value checks")
