"""Explain one V3-48 question before and after fact-role substitutions.

Only stored scores are used. Labels in each key follow object order, not row
order. For example, q15/location/0/0/BBB/0 asks about the first object under
mapping 0, with all labels set to B. Use --json for a machine-readable record.
"""
import argparse
import json

import latin
from latin_roles import wording
from transfer_rows import one
import three_data as d
import three_stats as s
import three_text as t


def parse(key):
    tag,domain,index,obj,state,mapping=key.split("/")
    i,q,pi=map(int,(index,obj,mapping))
    x=d.STATES.index(tuple(d.LABEL.index(c) for c in state))
    if tag not in d.bd.TAGS or domain not in d.DOMAINS or i not in range(48) or q not in d.XYZ or pi not in range(6):
        raise ValueError("Expected model, attribute, history, object, labels and mapping")
    return tag,domain,i,q,x,pi


def case(key):
    tag,domain,i,q,x,pi=parse(key)
    h=d.bank()[i]
    k=27*q+x
    assert d.ASK[k]==(q,x)
    words=d.palette(domain)
    result={"id":key,"objects":h["names"],"question_object":h["names"][q],
            "labels":dict(zip(h["names"],(d.LABEL[b] for b in d.STATES[x]),strict=True)),
            "rules":dict(zip(d.LABEL,(d.ROLES[r] for r in d.PERMS[pi]),strict=True))}
    target=d.target(h,pi,q,x)
    result["target"]=words[target]
    report={}
    for (n,attr,form),tabs in s.read(tag,report):
        if (n,attr)!=(i,domain):
            continue
        records={m:d.build(h,domain,form,m) for m in tabs}
        table=s.indexed(records,tabs)
        rec=records[pi][k]
        site=t.best(tabs[pi]["N"][k])
        literal=t.literal(rec)
        grid=t.grid(rec,site)
        raw=[table[entry[1]] for entry in grid]
        points=latin.identity(raw)
        ref=one("three.predictions",tag,index=i,domain=attr,form=form,mapping=pi)
        assert str(target)==ref["gold"][k]
        pick={m:t.best(values) for m,values in points.items()}
        pick.update(B=t.best(tabs[pi]["B"][k]),U=t.best(raw[0]),mask_I=t.restricted(rec,site,points["I"]))
        for name in ("B","U","I","P","mask_I"):
            assert pick[name]==int(ref["same_center" if name=="P" else name][k])
        brief=grid[0][1]
        values={}
        for j,word in enumerate(words):
            values[word]={m:points[m][j]/9 for m in ("I","P","Q")}
            assert abs(values[word]["I"]-values[word]["P"]-values[word]["Q"])<1e-8
        result[form]={"row":site,"literal_row":literal,"selected":h["names"][h["rows"][site]],
                      "prompt":rec[1],"short":brief,"prefix":rec[2],
                      "answers":{m:words[j] for m,j in pick.items()},"scores":values}
    assert set(d.FORMS)<=result.keys() and report["jobs"]==1152
    if result["same"]["row"]==result["alias"]["row"]:
        assert wording(result["same"]["short"])==result["alias"]["short"]
    return result


def verify():
    for tag,expected in (("q15",("hall","lab")),("g2",("hall","hall"))):
        c=case(tag+"/location/0/0/BBB/0")
        assert c["question_object"]=="certificate" and c["target"]=="hall"
        assert [c[k]["answers"]["I"] for k in d.FORMS]==list(expected)
        expected_gap={"q15":((.4382,.3204,.1178),(-.1829,-.1890,.0061)),
                      "g2":((7.4883,8.0725,-.5842),(7.8670,8.2122,-.3452))}
        for idx,style in enumerate(d.FORMS):
            row=c[style]
            assert row["answers"]["B"]==({"g2":("gym","hall"),"q15":("hall","gym")}[tag][idx])
            assert row["answers"]["U"]==({"g2":("hall","hall"),"q15":("hall","gym")}[tag][idx])
            assert tuple(round(row["scores"]["hall"][m]-row["scores"]["lab"][m],4)
                         for m in ("I","P","Q"))==expected_gap[tag][idx]
        assert all(c[k]["selected"]=="certificate" for k in d.FORMS)
        assert all(c[k]["answers"]["P"]==c[k]["answers"]["mask_I"]==expected[j]
                   for j,k in enumerate(d.FORMS))
    print("Verified the two models and both wordings of the V3-48 example")


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id",nargs="?",default="q15/location/0/0/BBB/0")
    parser.add_argument("--json",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.verify:
        return verify()
    c=case(args.id)
    if args.json:
        print(json.dumps(c,ensure_ascii=False,indent=2))
        return
    print(c["id"],"target",c["target"],"rules",c["rules"])
    for name in d.FORMS:
        v=c[name]
        print(name,"selected",v["selected"],"answers",v["answers"])
        print(v["short"],v["prefix"],sep=chr(10))
        print("candidate           I         P         Q")
        for word,row in v["scores"].items():
            print(f"{word:11} "+"".join(f"{row[k]:10.4f}" for k in ("I","P","Q")))


if __name__=="__main__":
    main()
