"""Independent recoding from R48V row scores, task-name packets and candidate bits."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import fsum

import cross_data as c
from interaction_recount import compare,span
import panel as p
import repeat_data as r
from transfer_rows import rows

NAMES=("base","intro","field","both")
WORDS=("H","control")
PAIR=("base","both")
OUTCOMES=("a","d","raw","raw_pair","raw_both","cross","original","proposed")
VOTES=("edits","correct","switch","lost")


def winner(vector):
    return vector.index(max(vector))


def audit_four(quartet,old,new):
    predictions=list(map(winner,quartet))
    gold=(old,new,new,old)
    hits=[y==v for y,v in zip(predictions,gold,strict=True)]
    v=[row[new]-row[old] for row in quartet]
    # Average the two positive cells minus the two negative cells.
    contrast=[fsum((b,c,-a,-d)) for a,b,c,d in zip(*quartet,strict=True)]
    high=winner(contrast)
    low=contrast.index(min(contrast))
    assert old!=new
    return Counter(a=fsum(v)/4,d=(v[1]+v[2]-v[0]-v[3])/4,raw=sum(hits),
                   raw_pair=int(hits[2] and hits[3]),raw_both=int(all(hits)),
                   original=hits[0]+hits[3],proposed=hits[1]+hits[2],
                   cross=2*((high==new)+(low==old)))


def masks(z,old,new):
    # Four individual hits, one joint hit, four hits after the rule-label contrast.
    raw=sum((winner(row)==want)<<i for i,(row,want) in enumerate(zip(z,(old,new,new,old),strict=True)))
    diff=[fsum((b,c,-a,-d)) for a,b,c,d in zip(*z,strict=True)]
    opp=9*int(diff.index(min(diff))==old)+6*int(winner(diff)==new)
    return dict(raw=raw,raw_pair=int((raw&12)==12),cross=opp)


def packets(tag,bank):
    data=json.loads((p.OUT/f"framing_{tag}.json").read_bytes())
    lookup={}
    diagnostic=defaultdict(Counter)
    for entry in data["entries"]:
        i,dom,o,part=entry["job"]
        record=entry["result"]
        vectors={k:[v[:8] for v in c.unpack(record["scores"][k]["log"],68,16)] for k in NAMES}
        for j,(q,site) in enumerate(record["pairs"]):
            for k in NAMES:
                lookup.setdefault((i,dom,o,q,site,k),vectors[k][4*j:4*j+4])
        if part:
            continue
        assert list(map(tuple,record["pairs"]))==[(q,bank[i]["order"].index(str(q))) for q in range(4)]
        for group,k in product(WORDS,PAIR):
            vectors[group+"_"+k]=c.unpack(record["transfer"][group][k]["log"],8,16)
        for k,values in vectors.items():
            for q in range(4):
                old,new=map(int,bank[i]["colors"][2*q:2*q+2])
                counts=diagnostic[i,dom,k]
                idx=slice(4*q,4*q+4)
                counts.update(audit_four(values[idx],old,new))
                name=k.split("_")[-1] if "_" in k else "base"
                baseline=masks(vectors[name][idx],old,new)
                for metric,hits in masks(values[idx],old,new).items():
                    counts[metric+"_gain"]+=(hits&~baseline[metric]).bit_count()
                    counts[metric+"_loss"]+=(baseline[metric]&~hits).bit_count()
    assert len(diagnostic)==48*2*8
    return lookup,diagnostic


def votes(tag,bank,lookup):
    reported={(int(y["index"]),y["domain"],int(y["order"])):y for y in rows("framing.predictions",tag)}
    assert len(reported)==192
    source=json.loads((p.OUT/f"repeat_{tag}.json").read_bytes())
    out=defaultdict(Counter)
    for entry in source["entries"]:
        i,dom,vocab,mode,o=entry["job"]
        if vocab!="new" or mode!="single":
            continue
        record=reported.pop((i,dom,o))
        controlled=entry["result"]
        dots=c.unpack(controlled["N"],4,64)
        full=c.unpack(controlled["B"],8,64)
        tally=defaultdict(str)
        ties=Counter()
        for j,(q,x) in enumerate(product(range(4),range(16))):
            site=winner(dots[j])
            h=bank[i]
            b=int(c.d.flags(h,x)[site])
            assert str(site)==record["sites"][j]
            assert int(record["gold"][j])==c.d.target(h,q,x,1)
            tally["B"]+=str(winner(full[j]))
            for arm in NAMES:
                raw=lookup[i,dom,o,q,site,arm]
                plain=raw[2+b]
                diff=[fsum((s,t,-r0,-u))*(1-2*b) for r0,s,t,u in zip(*raw,strict=True)]
                for form,z in (("U",plain),("X",diff)):
                    k=arm+"_"+form
                    tally[k]+=str(winner(z))
                    ties[k]+=int(z.count(max(z))>1)
        for k,answer in tally.items():
            assert answer==record[k]
            baseline=tally["base_X" if k.endswith("_X") else "base_U"]
            counts=compare(answer,record["gold"],tally["B"],baseline)
            counts.update(edges=32,questions=64,unrelated=96)
            hits=[a==b for a,b in zip(answer,record["gold"],strict=True)]
            counts["own_both"]=sum(hits[16*q+x] and hits[16*q+x+(8>>q)] for q in range(4)
                                   for x in range(16) if not x&(8>>q))
            if k!="B":
                counts.update(ties=ties[k])
            out[i,dom,k].update(counts)
    assert not reported and len(out)==48*2*9
    return out


def compare_rows(table,tag,items,column):
    for detail in (True,False):
        totals=defaultdict(Counter)
        for (i,dom,k),values in items.items():
            totals[(i,dom,k) if detail else (dom,k)].update(values)
        data=rows(table[int(detail)],tag)
        for row in data:
            index=(row["domain"],row[column])
            if detail:
                index=(int(row["index"]),*index)
            ref=totals.pop(index)
            for k,x in ref.items():
                if k in ("a","d"):
                    x/=int(row["units"])
                assert abs(float(row[k])-x)<1.e-7,(table,index,k)
        assert not totals


def coefficients(z,exact):
    b,ins,field,both=[z[k] for k in NAMES]
    change=both-b
    h=field-ins
    parts={"both_base":change,"field_intro":h,"intro":(change-h)/2,"field":(change+h)/2,
           "intro_base":ins-b,"field_base":field-b,"coupling":change-(ins-b)-(field-b)}
    if exact:
        parts["natural"]=-change
        for g in WORDS:
            recipient=z[g+"_base"]
            inverse=z[g+"_both"]
            parts[g+"_M"]=(inverse-recipient-change)/2
            parts[g+"_P"]=b-recipient
            parts[g+"_Q"]=inverse-both
        parts["selective"]=.5*(z["control_base"]-z["H_base"]+z["H_both"]-z["control_both"])
    return parts


def estimates(history,units):
    for view,fields in (("exact",OUTCOMES),("U",VOTES),("X",VOTES)):
        for metric in fields:
            def parts(i,dom):
                if view=="exact":
                    values={k:units[i,dom,k][metric] for k in (*NAMES,"H_base","H_both","control_base","control_both")}
                    return coefficients(values,True)
                z={k:history[i,dom,k+"_"+view][metric] for k in NAMES}
                values=coefficients(z,False)
                if view=="U":
                    values["both_vs_X"]=z["both"]-history[i,dom,"base_X"][metric]
                return values
            for i in range(48):
                color=parts(i,"color")
                location=parts(i,"location")
                for k in color:
                    for name,x in zip(("color","location","location_minus_color"),
                                      (color[k],location[k],location[k]-color[k]),strict=True):
                        yield (view,name,k,metric),x


def intervals(tag,history,units):
    groups=defaultdict(list)
    for label,value in estimates(history,units):
        groups[label].append(value)
    assert len(groups)==540
    for row in rows("framing.effects",tag):
        key=tuple(row[k] for k in ("channel","domain","term","metric"))
        seq=groups.pop(key)
        name=key[-1]
        assert len(seq)==48 and abs(sum(seq)-float(row["delta"]))<1.e-6
        denom={"edits":3072,"switch":9216,"lost":6144,"correct":6144,"a":384,"d":384,
               "raw":1536,"raw_pair":384,"raw_both":384,"cross":1536,"original":768,"proposed":768}[name]
        assert denom==int(row["den"])
        scale=(1 if name in ("a","d") else 100)/denom
        values=dict(change=sum(seq),bank0=sum(seq[:24])*2,bank1=sum(seq[24:])*2)
        for step,prefix in ((1,""),(3,"cycle_")):
            seq0=tuple(sum(seq[i:i+step]) for i in range(0,48,step))
            lo,hi=span(48,seq0)
            values[prefix+"low"],values[prefix+"high"]=lo,hi
        for k,x in values.items():
            assert abs(x*scale-float(row[k]))<1.e-7,(key,k)
    assert not groups


def verify(tag):
    bank=r.bank()
    lookup,units=packets(tag,bank)
    history=votes(tag,bank,lookup)
    compare_rows(("framing.diagnostic","framing.units"),tag,units,"arm")
    compare_rows(("framing.summary","framing.histories"),tag,history,"method")
    intervals(tag,history,units)
    print(tag,"12288 questions, 8 diagnostic conditions, 9 application methods and 540 paired comparisons verified")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("q15","g2"))
    verify(ap.parse_args().tag)
