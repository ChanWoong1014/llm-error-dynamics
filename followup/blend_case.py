"""Inspect one J96 question in both tasks and both models using the saved logits."""
import argparse
import csv
import json
from itertools import islice
from math import isfinite

import blend_data as bd
import blend_read
import blend_recount
from recount_correction import average, vector, winner
import panel as p


DEFAULT="0/ab/1/0/1/0"
RECOVERY="1/ab/1/0/1/14"


def parse_id(value):
    try:
        history,code,rule,order,q,state=value.split("/")
        i,r,o,j,x=map(int,(history,rule,order,q,state))
        if (i,"color",code,r,o,j) in bd.JOBS and x in range(16):
            return i,code,r,o,j,x
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected 0..95/ab-or-ar/0..1/0..1/0..3/0..15")


def block(stem,job,count):
    """Read one fixed batch. These verified CSV files have one record per line."""
    idx=bd.JOBS.index(job)
    start=count*idx
    path=p.OUT/(stem+".csv")
    with path.open("rb") as fp:
        header=next(fp).decode("utf8")
        # Only parse the requested records, even for the last history.
        rows=list(islice(fp,start,start+count))
    data=list(csv.DictReader([header,*(r.decode("utf8") for r in rows)]))
    assert len(data)==count and all(blend_read.key(r)==job for r in data)
    return start+2,data


def case(tag,domain,case_id):
    i,code,r,o,q,x=case_id
    stem="blend_"+tag
    job=(i,domain,code,r,o,q)
    h=bd.bank()[i]
    rec=bd.prompt(h,domain,code,r,o,q)[x]
    j,bits,gold=blend_recount.parse(rec,domain,code)
    _,prompt,prefix,options=rec
    offset,rows=block(stem,job,16)
    row=rows[x]
    assert int(row["state"])==x and bits==row["bits"]
    early=vector(row,"early_",4)
    chosen=winner(early)
    first=bits.index(bits[chosen])
    assert chosen==int(row["anchor"]) and first==int(row["first"])
    a,short=block(stem+"_cropped",job,8)
    crop={(int(item["site"]),item["bit"]):(ln,item) for ln,item in enumerate(short,a)}
    assert len(crop)==8
    line,selected=crop[chosen,bits[chosen]]
    known_line,known=crop[j,bits[j]]
    assert row["chosen_sha"]==selected["unit_sha"]
    scores={k:vector(row,k+"_") for k in ("B","F","Unit")}
    assert scores["Unit"]==vector(selected,"unit_")
    scores["J"]=average([scores["F"],scores["Unit"]])
    scores["JKnown"]=average([scores["F"],vector(known,"unit_")])
    assert all(isfinite(x) for v in (*scores.values(),early) for x in v)
    assert winner(scores["J"])==int(row["winner"])
    names=[h["names"][int(k)] for k in h["order"]]
    assert names[j]==h["names"][q]
    assert prompt.splitlines()[10+chosen].startswith("Change for the "+names[chosen]+": ")
    answers={k:options[winner(v)] for k,v in scores.items()}
    return dict(model=tag,task=domain,source=stem+".csv",line=offset+x,crop_source=stem+"_cropped.csv",
                crop_line=line,known_crop_line=known_line,prompt=prompt,
                reduced=bd.compact(rec,chosen)[1],answer_prefix=prefix,
                verdicts=names,bits=bits,question=names[j],chosen=names[chosen],
                first_match=names[first],gold=options[gold],answers=answers,
                anchor_logits=early,logits={k:dict(zip(options,v,strict=True)) for k,v in scores.items()})


def check(identifier,records):
    by={(z["model"],z["task"]):z for z in records}
    assert len(by)==4
    if identifier==RECOVERY:
        z=by["g2","color"]
        assert z["line"]==1056 and z["crop_line"]==525 and z["bits"]=="1101"
        assert z["question"]==z["chosen"]=="hat" and z["first_match"]=="photo"
        assert z["answers"]["F"]==z["answers"]["B"]=="brown"
        assert z["answers"]["Unit"]=="black" and z["answers"]["J"]==z["gold"]=="blue"
        for key,expected in [("F",(21.62,20.28,22.84)),("Unit",(23.73,23.89,14.66)),
                             ("J",(22.68,22.08,18.75))]:
            v=z["logits"][key]
            assert tuple(round(v[c],2) for c in ("blue","black","brown"))==expected
        return
    for (tag,dom),z in by.items():
        assert z["line"]==(18 if dom=="color" else 530)
        assert z["question"]=="file" and z["bits"]=="0000"
        assert z["gold"]==("green" if dom=="color" else "library")
        if tag=="q15" and dom=="location":
            assert z["chosen"]=="pen" and z["crop_line"]==266
            assert z["answers"]["JKnown"]=="library"
            assert "location of the file was" not in z["reduced"]
            assert "What is the final location of the file?" in z["reduced"]
            assert z["answers"]["B"]==z["answers"]["F"]=="library"
            assert z["answers"]["J"]==z["answers"]["Unit"]=="studio"
            for k,gap in [("F",8.62),("Unit",-13.83),("J",-2.61)]:
                x=z["logits"][k]
                assert round(x["library"]-x["studio"],2)==gap
        else:
            assert z["chosen"]=="file" and set(z["answers"].values())=={z["gold"]}


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case",nargs="?",type=parse_id,default=DEFAULT,help="history/code/rule/order/question/state")
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()
    records=[]
    hashes={}
    for tag in ("g2","q15"):
        hashes[tag]=blend_read.meta(tag)["sha"]
        for dom in bd.DOMAINS:
            records.append(case(tag,dom,args.case))
    identifier="/".join(map(str,args.case))
    if identifier in (DEFAULT,RECOVERY):
        check(identifier,records)
    if args.json:
        print(json.dumps(dict(id=identifier,sha256=hashes,observations=records),
                         ensure_ascii=False,indent=2,allow_nan=False))
        return
    print("J96",identifier,"| B 기본 · F 원문 강조 · Unit 축약 · J 결합 · JKnown 축약문에만 참 행을 준 진단")
    for z in records:
        print(z["model"],z["task"],z["source"],z["line"],"행 | 질문",z["question"],
              "| 선택",z["chosen"],"| 첫 일치",z["first_match"],"| 정답",z["gold"],"|",
              " · ".join(k+" "+v for k,v in z["answers"].items()))
    print("실제 지문과 여덟 후보의 점수를 확인하려면 --json을 붙인다.")


if __name__=="__main__":
    main()
