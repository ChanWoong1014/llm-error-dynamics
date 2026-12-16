"""Post hoc checks of donor substitution and paired wording effects in J96."""
import argparse
from collections import Counter,defaultdict

import blend_data as bd
import panel as p
from shift import emit
import signal_data as d
import signal_stats as stats


def who(h,scores):
    """The donor for object q is always q-1, with wraparound.

    Test whether subtracting its vector actually makes the donor's opposite
    answer the largest of eight. The off-pair alternatives are all distinct.
    """
    tally=Counter({a+"_"+b:0 for a in ("raw","cross")
                   for b in ("own","own_other","donor","donor_other","other")})
    tally["n"]=0
    for q in range(4):
        a,b=d.ids(h,q,None)
        c,e=d.ids(h,(q-1)%4,None)
        assert len({a,b,c,e})==4
        table=scores[q*4:q*4+4]
        # B (rule 0), A (rule 0), B (rule 1), A (rule 1)
        one=[-u+v+w-x for u,v,w,x in zip(*table)]
        for i,v in enumerate(table):
            s=1 if i in (1,2) else 0
            options={(a,b)[s]:"own",(b,a)[s]:"own_other",
                     (c,e)[s]:"donor",(e,c)[s]:"donor_other"}
            cross=one if s else [-z for z in one]
            for tag,z in (("cross",cross),("raw",v)):
                k=z.index(max(z))
                tally[tag+"_"+options.get(k,"other")]+=1
            tally["n"]+=1
    return tally


def build(tag):
    data,_=stats.checked(tag)
    bank=bd.bank()
    count=defaultdict(Counter)
    per=defaultdict(Counter)
    for (i,dom,o),rec in data.items():
        h=bank[i]
        names={"0_base":rec["base"]["was_is"],**rec["edits"]}
        for name,item in names.items():
            depth,mode=name.split("_",1)
            count[dom,int(depth),mode].update(who(h,item["z"]))
        t={v:list(stats.inspect(h,v,u["z"])) for v,u in rec["base"].items()}
        for q in range(4):
            def val(name,part,original_first):
                return t[name+("_turn" if original_first!=(h["frame"][1]=="0") else "")][q][part]
            for k in ("a","d","raw","cross"):
                def avg(name):
                    return .5*(val(name,k,True)+val(name,k,False))
                def effect(name):
                    return val(name,k,True)-val(name,k,False)
                values={"usual_minus_swapped":avg("was_is")-avg("is_was"),
                 "usual_minus_is":avg("was_is")-avg("is_is"),
                 "usual_minus_was":avg("was_is")-avg("was_was"),
                 "proposed_last_minus_first":effect("was_is"),
                 "proposed_last_minus_first_equal_is":effect("is_is"),
                 "order_x_tense":effect("was_is")-effect("is_was"),
                 "candidate_swap":t["was_is"][q][k]-t["swap"][q][k],
                 "prefix":t["was_is"][q][k]-t["answer"][q][k]}
                for label,diff in values.items():
                    per[dom,label,k,i].update(dict(n=1,total=diff))
    contrasts=defaultdict(Counter)
    for (dom,label,field,i),v in per.items():
        assert v["n"]==8
        delta=v["total"]/8
        if field in ("raw","cross"):
            delta*=25 # 100 / 4 per quartet
        contrasts[dom,label,field].update(dict(histories=1,pos=int(delta>0),neg=int(delta<0),
                   effect=delta/24,bank0=delta/12 if i<48 else 0,bank1=delta/12 if i>=48 else 0))
    for v in count.values():
        for name in ("raw_","cross_"):
            assert sum(x for k,x in v.items() if k.startswith(name))==v["n"]==768
    assert len(count)==34 and len(contrasts)==64
    return dict(donor=emit(count,("domain","depth","edit")),
                paired=emit(contrasts,("domain","contrast","measure")))


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    for key,values in build(a.tag).items():
        p.export(p.OUT/f"signal_{a.tag}_{key}.csv",p.csv_bytes(values),a.write)
        print(a.tag,key,len(values))
