"""Select original consecutive turns without exporting source text or names."""
import argparse
from collections import Counter
import json
import re

import panel as p

SOURCE=p.ROOT/"results"/"stage2"/"corrections_source.json"
PREVIOUS=SOURCE.with_name("corrections_selection.csv")
SAMPLE=p.OUT/"dialogue_sample.csv"
LABELS={"contact_name":"recipient", "location":"location to share", "device":"playback device",
        "track":"song", "subtitle_language":"subtitle language", "title":"title",
        "property_name":"property", "visit_date":"visit date", "new_alarm_name":"alarm name",
        "new_alarm_time":"alarm time", "date":"date", "event_name":"event",
        "number_of_seats":"number of seats", "time":"time", "class":"travel class",
        "date_of_journey":"travel date", "ride_type":"ride type"}
LABEL_NO=re.compile(r"^\s*(no|nope)\b[\s,.!?:;-]*",re.I)
KINDS=["E","A","S"]
QUESTIONS=["change","keep"]


def flatten(t):
    return [(frame["service"],a["act"],a["slot"],tuple(a["canonical_values"]),tuple(a["values"]))
            for frame in t["frames"] for a in frame["actions"]]


def acts(flat):
    return sorted(x[1] for x in flat)


def state(flat):
    return {(x[0],x[2]):x[3] for x in flat}


def windows():
    omit={r[k] for r in p.read_csv(PREVIOUS) for k in ["correction_id","agreement_id"]}
    assert len(omit)==96
    source=json.loads(SOURCE.read_bytes())
    assert source["split"]=="test" and len(source["files"])==34
    seen=set()
    for name,expected in sorted(source["files"].items()):
        raw=(p.ROOT/"cache"/"corrections"/name).read_bytes()
        assert p.sha(raw)==expected
        for d in json.loads(raw):
            uid=d["dialogue_id"]
            assert uid not in seen
            seen.add(uid)
            if uid in omit:
                continue
            turns=d["turns"]
            for i in range(1,len(turns)-2):
                win=turns[i-1:i+3]
                if [t["speaker"] for t in win]!=["SYSTEM","USER"]*2:
                    continue
                b,x,w,y=map(flatten,win)
                if set(acts(b))!={"CONFIRM"} or set(acts(w))!={"CONFIRM"}:
                    continue
                if acts(x)!=["INFORM","NEGATE"] or acts(y)!=["AFFIRM"]:
                    continue
                if len(set(t[0] for t in b+x+w+y))!=1:
                    continue
                old,new=state(b),state(w)
                change=[t for t in x if t[1]=="INFORM"]
                correction=state(change)
                if len(old)!=2 or len(b)!=2 or not set(correction)<=set(old):
                    continue
                if (old|correction)!=new or old==new:
                    continue
                fields=sorted(key[1] for key in old)
                assert set(fields)<=set(LABELS)
                service,slot=next(iter(correction))
                text=[t["utterance"] for t in win]
                cue=LABEL_NO.match(text[1])
                surface=all(any(v and v.casefold() in text[k].casefold() for v in f[4])
                            for k,piece in [(0,b),(1,change),(2,w)] for f in piece)
                info=dict(uid=uid,turn=i,service=service,field0=fields[0],field1=fields[1],
                          changed=fields.index(slot),spoken=int(surface),cue=cue.group(1).lower() if cue else "",
                          source_sha=p.fingerprint(text))
                yield info,text
                break
    assert len(seen)==4201 and omit<=seen


def items():
    rows=list(windows())
    assert len(rows)==len({u["uid"] for u,t in rows})==237
    return rows


def make_prompt(info,text,kind,slot,q):
    if kind=="E": agent,customer=text[:2]
    elif kind=="A": agent,customer=text[2:]
    elif kind=="S": agent,customer=text[0],text[3]
    elif kind=="T":
        assert info["cue"]
        agent,customer=text[0],LABEL_NO.sub("",text[1],count=1)
        assert customer.strip()
    else: raise ValueError(kind)
    label=LABELS[info[f"field{slot}"]]
    question=(f"Does the customer ask to change the {label}?" if q=="change"
              else f"Should the {label} stay as the agent proposed?")
    prefix="Agent: "+agent+"\nCustomer: "
    prompt=prefix+customer+"\n"+question+" Answer Yes or No."
    return prompt,len(prefix)


def examples(rows):
    for i,(info,text) in enumerate(rows):
        for kind in KINDS+(["T"] if info["cue"] else []):
            for slot in (0,1):
                for q in QUESTIONS:
                    prompt,at=make_prompt(info,text,kind,slot,q)
                    yield dict(index=i,kind=kind,slot=slot,query=q),prompt,at


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    write=ap.parse_args().write
    rows=items()
    p.export(SAMPLE,p.csv_bytes([info for info,_ in rows]),write)
    print(len(rows),"dialogues",sum(1 for _ in examples(rows)),"queries")
    for k in ("service","spoken","cue"):
        print(k,dict(Counter(info[k] for info,_ in rows)))


if __name__=="__main__":
    main()
