"""V96 held out from J96 development. Same prompts, disjoint noun pools."""
from collections import Counter
from itertools import product
from math import isfinite
import json
import struct

import panel as p
import blend_data as bd
import mapprobe_data as mp
import orbit_data as d


COHORTS=(
 (934573,"bed box calculator computer console gift jet letter lock mat monitor passport",
  "40f0e5a8a197a9fe07065eae269e07462ad7e7cb64c690bad98cb20980bea5b5"),
 (934579,"bird bus cookie egg leaf note picture remote ship stick tie train",
  "989e48995a7fe509d68c208e2749509da9f8b0ddc1f2efaf0e98d83015e4e875"))
SELECTED={"g2":{"N":[12,8],"L":[19,4]},"q15":{"N":[2,3],"L":[20,11]}}
PROTOCOL=p.ROOT/"followup"/"cross_plan.md"
TOKENS=p.ROOT/"followup"/"cross_tokens.json"
CACHE=p.ROOT/"runs"/"cross"
KEYS=("index","domain","code","rule","order")
DIRECT=(0,24,48,72)
MIXED=tuple((j%4,(j*13+1)%16) for j in range(16))
RANGE=range(4)
POINTS=list(product(RANGE,range(16)))
UNIT=list(product(RANGE,RANGE,range(2)))
JOBS=list(product(range(96),bd.DOMAINS,d.CODES,d.RULES,range(2)))
SCOPES=list(product(bd.DOMAINS,d.CODES,d.RULES))
SOURCES=["followup/"+k for k in ("cross_plan.md","cross_tokens.json","cross_tokens.py",
         "cross_data.py","cross_text.py","cross_run.py","cross_apply.py",
         "mapprobe_data.py","blend_data.py","blend_apply.py","orbit_data.py","rule_data.py",
         "rule_run.py","single_pass.py","confirm_data.py","online_apply.py","online_text.py")]


def bank():
    records=[]
    prev=json.loads((p.OUT/"cohorts.json").read_bytes())["groups"]
    old={w for group in prev.values() for w in group.get("nouns",[])}
    assert len(old)==132
    names=[]
    for seed,words,digest in COHORTS:
        items=p.make_bank(seed,words)
        assert p.fingerprint(items)==digest and len(items)==48
        assert set(Counter(h["frame"] for h in items).values())=={12}
        assert set(Counter(h["order"] for h in items).values())=={2}
        names.extend(words.split())
        records.extend(items)
    assert len(set(names))==24 and old.isdisjoint(names)
    assert set(names).isdisjoint(bd.ROOMS+p.PALETTE)
    return records


def prompts(h,dom,code,r,o):
    return [bd.prompt(h,dom,code,r,o,q) for q in RANGE]


def reduced(full):
    return [bd.compact(full[q][15*b],a) for q,a,b in UNIT]


def record_hash(full,small):
    assert len(full)==64 and len(small)==32
    return p.fingerprint(dict(full=full,short=small))


def matrix(rows,width,count):
    assert len(rows)==count and all(len(v)==width for v in rows)
    values=[x for row in rows for x in row]
    assert all(isfinite(x) for x in values)
    binary=struct.pack(f"<{len(values)}f",*values)
    assert list(struct.unpack(f"<{len(values)}f",binary))==values
    return mp.pack(binary)


def unpack(packed,width,count):
    raw=mp.unpack(packed,width*count*4)
    rows=list(struct.iter_unpack(f"<{width}f",raw))
    assert len(rows)==count and all(isfinite(x) for row in rows for x in row)
    return rows


def report():
    hist=bank()
    assert len(JOBS)==1536 and len(SCOPES)==8
    print("V96",p.fingerprint(hist),len(JOBS),"groups")
    for tag,heads in SELECTED.items():
        rows=p.read_csv(p.OUT/f"mapprobe_{tag}_screen.csv")
        dev={r["kind"]:[int(r["layer"]),int(r["head"])] for r in rows if r["form"]=="native"}
        assert heads==dict(N=dev["all"],L=dev["last_label"])


if __name__=="__main__":
    report()
