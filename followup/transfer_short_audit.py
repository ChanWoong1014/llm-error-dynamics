"""Quick second calculation of the printed Word tables from per-unit records.

The full release review also reconstructs those records from the frozen scores.
This check never opens an aggregate summary, document generator or GPU.
"""
from collections import Counter
from itertools import combinations,product
from math import fsum
from pathlib import Path
from xml.etree import ElementTree as et
from zipfile import ZipFile

from transfer_rows import rows

FILE=Path(__file__).resolve().parents[1]/"output"/"transfer-short.docx"
CASES=list(product(("g2","q15"),("color","location")))
CONDITIONS=list(product(range(96),range(2)))
NEIGHBORS=[(u,v) for u,v in combinations(range(16),2) if (u^v).bit_count()==1]
METHODS=("B","J","R_U","R_X","N_U","N_X")
assert len(NEIGHBORS)==32


def read(raw):
    with ZipFile(raw) as z:
        root=et.fromstring(z.read("word/document.xml"))
    def value(cell):
        return "".join(v.text or "" for v in cell.findall(".//{*}t"))
    tables=[[[value(c) for c in row.findall("{*}tc")] for row in t.findall("{*}tr")[1:]]
            for t in root.find("{*}body").findall("{*}tbl")[1:]]
    assert [len(t) for t in tables]==[2,4,4,4,4]
    return tables


def blocks(name,tag,dom,count,**kw):
    lines=list(rows(name,tag,domain=dom,**kw))
    if count==96:
        labels={(int(x["index"]),0) for x in lines}
        assert labels=={(i,0) for i in range(count)}
    elif count==192:
        labels={(int(x["index"]),int(x["order"])) for x in lines}
        assert labels==set(CONDITIONS)
    else:
        labels={(int(x["index"]),int(x["order"]),int(x["q"])) for x in lines}
        assert labels=={(i,j,q) for i,j in CONDITIONS for q in range(4)}
    assert len(labels)==len(lines)==count
    return lines


def predicted(tag,dom):
    src=blocks("cross.predictions",tag,dom,192,code="ab",rule=1)
    scores={name:Counter() for name in METHODS}
    for row in src:
        gold=row["gold"]
        assert len(gold)==64 and len(set(gold))==8
        changed={(u,v):[q for q in range(4) if gold[16*q+u]!=gold[16*q+v]] for u,v in NEIGHBORS}
        assert all(len(z)==1 for z in changed.values())
        for method in METHODS:
            y=row[method]
            assert len(y)==64
            complete={x for x in range(16) if y[x::16]==gold[x::16]}
            matched={j for j in range(64) if y[j]==gold[j]}
            baseline={j for j in range(64) if row["B"][j]==gold[j]}
            scores[method].update(correct=len(matched),fixed=len(matched-baseline),lost=len(baseline-matched),
                edits=sum(x in complete and z in complete for x,z in NEIGHBORS),
                switch=sum(y[16*q+x]!=y[16*q+z] for (x,z),who in changed.items() for q in range(4) if q not in who))
    if (tag,dom)==("q15","color"):
        assert scores["N_X"]==dict(edits=5585,correct=12049,fixed=5769,lost=215,switch=40)
        a,=[x for x in src if x["index"]==x["order"]=="0"]
        # ABBB and BBBB in object order. Verify four combinations without mixing in original scores.
        assert [a[k][8] for k in ("gold","B","R_U","R_X","N_U","N_X")]==list("116601")
        assert a["gold"][0]=="0" and a["R_X"][0]==a["R_X"][8]
    return scores


def verify(path=FILE):
    example,edits,limits,choice,attention=read(path)
    assert example==[["기존","침대","갈색","갈색"],["새 선택","계산기","빨강","파랑"]]
    for j,(tag,dom) in enumerate(CASES):
        name=("Granite " if tag=="g2" else "Qwen ")+("색" if dom=="color" else "장소")
        assert all(x[j][0]==name for x in (edits,limits,choice,attention))
        score=predicted(tag,dom)
        assert list(map(int,edits[j][1:]))==[score[k]["edits"] for k in METHODS]
        upper=[]
        for k in ("R","N"):
            cap=blocks("limits.context",tag,dom,192,reader=k)
            if k=="R":
                upper.append(sum(int(x["local"]) for x in cap))
            upper.append(sum(int(x["hi_edits"]) for x in cap))
            assert all(int(x["local"])==int(x["hi_edits"])+int(x["joint_loss"]) for x in cap)
        assert list(map(int,limits[j][1:]))==upper+[score["N_X"]["edits"]]
        units=blocks("limits.units",tag,dom,768,code="ab",rule=1)
        mid=[float(x["mid"]) for x in units]
        gain=[float(x["gain"]) for x in units]
        wide=[t>abs(m) for m,t in zip(mid,gain,strict=True)]
        assert not any(int(x["pair_out"]) or int(x["tied"]) for x in units)
        assert choice[j][1:3]==["%.2f"%(fsum(map(abs,mid))/768),"%.2f"%(fsum(gain)/768)]
        assert list(map(int,choice[j][3:]))==[sum(m>abs(t) for m,t in zip(mid,gain,strict=True)),
                   sum(wide),sum(int(r["X_strict"]) for r in units)]
        counts=[]
        for k in ("base","control","subtract"):
            sub=blocks("fact.histories",tag,dom,96,method=k)
            counts.append(sum(int(x["raw_pair"]) for x in sub))
            if k=="base":
                before=sum(int(x["raw"]) for x in sub)
        assert list(map(int,attention[j][1:4]))==counts and counts[0]==sum(wide)
        after=sum(int(x["raw"]) for x in sub)
        repaired,lost=map(int,attention[j][-2:])
        assert repaired-lost==after-before
    print("Verified short paper from 49152 answers per method, 3072 question pairs, 4 cells and 5 editable tables")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    verify()
