"""Select matched, disjoint confirmations with zero, one or two changed fields.

Source utterances never appear in the exported manifest or checks.
"""
import argparse
from collections import Counter, defaultdict
import json

import dialogue_data as d
import panel as p

SAMPLE=p.OUT/"scope_sample.csv"
POOL=p.OUT/"scope_pool.json"
QUESTIONS=("change","keep","value","retain")
LABELS=dict(d.LABELS,**{
    "add_insurance":"insurance option","additional_luggage":"extra luggage",
    "appointment_date":"appointment date","appointment_time":"appointment time",
    "from":"origin","to":"destination","from_city":"departure city","to_city":"arrival city",
    "journey_start_time":"departure time","num_passengers":"number of passengers",
    "where_to":"destination","private_visibility":"visibility","receiver":"recipient",
    "place_name":"venue","show_type":"screening type","start_date":"start date",
    "end_date":"end date","show_date":"screening date","show_time":"screening time",
})


def label(field):
    return LABELS.get(field,field.replace("_"," "))


def excluded():
    first={r[k] for r in p.read_csv(d.PREVIOUS) for k in ("correction_id","agreement_id")}
    later={r["uid"] for r in p.read_csv(d.SAMPLE)}
    assert len(first)==96 and len(later)==237 and first.isdisjoint(later)
    return first|later


def candidate(turns,i):
    a,b=turns[i-1:i+1]
    if a["speaker"]!="SYSTEM" or b["speaker"]!="USER":
        return
    base,reply=d.flatten(a),d.flatten(b)
    if set(d.acts(base))!={"CONFIRM"} or not 2<=len(base)<=7:
        return
    old=d.state(base)
    if len(old)!=len(base) or len({r[0] for r in base+reply})!=1:
        return
    if d.acts(reply)==["AFFIRM"]:
        changes={}
    else:
        if set(d.acts(reply))!={"INFORM","NEGATE"} or d.acts(reply).count("NEGATE")!=1:
            return
        changes=d.state([r for r in reply if r[1]=="INFORM"])
        if not (1<=len(changes)<=2 and len(changes)+1==len(reply)
                and changes.keys()<=old.keys() and all(old[k]!=v for k,v in changes.items())):
            return
        pair=turns[i+1:i+3]
        if [r["speaker"] for r in pair]!=["SYSTEM","USER"]:
            return
        reconfirm,assent=map(d.flatten,pair)
        if (set(d.acts(reconfirm))!={"CONFIRM"} or d.acts(assent)!=["AFFIRM"]
            or len({r[0] for r in base+reply+reconfirm+assent})!=1):
            return
        new=d.state(reconfirm)
        if (not changes.keys()<=new.keys()<=old.keys() or len(new)!=len(reconfirm)
            or not all(new[k]==(old|changes)[k] for k in new)):
            return
    keys=sorted(old)
    text=[a["utterance"],b["utterance"]]
    assert len({label(k[1]) for k in keys})==len(keys)
    shown=all(any(v and v.casefold() in text[j].casefold() for v in r[4])
              for j,group in enumerate([base,reply]) for r in group if r[1] in {"CONFIRM","INFORM"})
    return dict(turn=i,service=keys[0][0],fields="|".join(k[1] for k in keys),
                size=len(keys),truth="".join(str(int(k in changes)) for k in keys),
                edits=len(changes),spoken=int(shown),source_sha=p.fingerprint(text)),text


def items():
    source=json.loads(d.SOURCE.read_bytes())
    assert source["split"]=="test" and len(source["files"])==34
    skip=excluded()
    seen=set()
    strata=defaultdict(lambda:{0:[],1:[]})
    for name,digest in sorted(source["files"].items()):
        raw=(p.ROOT/"cache"/"corrections"/name).read_bytes()
        assert p.sha(raw)==digest
        for dialog in json.loads(raw):
            uid=dialog["dialogue_id"]
            assert uid not in seen
            seen.add(uid)
            if uid in skip:
                continue
            options=[]
            for i in range(1,len(dialog["turns"])):
                item=candidate(dialog["turns"],i)
                if item is not None:
                    options.append(item)
            if not options:
                continue
            # First correction if one exists, otherwise first direct assent.
            meta,text=min(options,key=lambda item:(item[0]["edits"]==0,item[0]["turn"]))
            order=p.fingerprint([941337,uid])
            strata[meta["service"],meta["fields"]][int(meta["edits"]>0)].append((order,uid,meta,text))
    assert len(seen)==4201 and skip<=seen
    selected=[]
    eligible=Counter()
    for signature,buckets in sorted(strata.items()):
        for group in buckets.values():
            group.sort()
            eligible.update(r[2]["edits"] for r in group)
        for no,yes in zip(buckets[0],buckets[1]):
            pair=len(selected)//2
            for _,uid,meta,text in (no,yes):
                selected.append((dict(pair=pair,uid=uid,**meta),text))
    stats=dict(test=len(seen),excluded=len(skip),source=p.filehash(d.SOURCE),
               prior=[p.filehash(f) for f in (d.PREVIOUS,d.SAMPLE)],
               eligible={str(k):v for k,v in sorted(eligible.items())},
               selected={str(k):v for k,v in sorted(Counter(r["edits"] for r,_ in selected).items())},
               services=len({r["service"] for r,_ in selected}),pairs=len(selected)//2,
               questions=sum(r["size"] for r,_ in selected)*len(QUESTIONS))
    assert len(selected)==len({r["uid"] for r,_ in selected})
    return selected,stats


def examples(rows):
    for i,(meta,text) in enumerate(rows):
        prefix="Agent: "+text[0]+"\nCustomer: "+text[1]+"\n"
        for j,field in enumerate(meta["fields"].split("|")):
            word=label(field)
            forms=(f"Does the customer ask to change the {word}?",
                   f"Should the {word} stay as the agent proposed?",
                   f"Does the customer explicitly provide a different value for the {word}?",
                   f"Does the customer leave the {word} unchanged?")
            for query,s in zip(QUESTIONS,forms):
                yield dict(index=i,slot=j,query=query),prefix+s+" Answer Yes or No."


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    rows,stats=items()
    assert stats["questions"]==sum(1 for _ in examples(rows))
    p.export(SAMPLE,p.csv_bytes([meta for meta,_ in rows]),args.write)
    p.export(POOL,p.json_bytes(stats),args.write)
    print(stats)
    print(Counter((meta["size"],meta["edits"]) for meta,_ in rows))
    print("Surface",sum(meta["spoken"] for meta,_ in rows))


if __name__=="__main__":
    main()
