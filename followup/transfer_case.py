"""Read a V96 case and the effects of editing one label, offline."""
import argparse
import json
import re

import cross_data as c
import cross_read as cr
import cross_stats as cs
import cross_text as ct
import panel as p


def parse(key):
    link=re.fullmatch(r"#?(g2|q15)/(color|location)/([0-9]{1,2})/([0-3])/([AB]{4})",key)
    if not link or int(link[3])>=96:
        raise ValueError("Expected model/task/history/question/labels, e.g. q15/color/0/0/ABBB")
    tag,domain,i,q,labels=link.groups()
    x=int(labels.translate(str.maketrans("AB","10")),2)
    return tag,domain,int(i),int(q),x


def ordered_key(key):
    # Preserve the original five-field keys and the parser used by allocation_predict.
    reverse=key.endswith("/BA")
    return parse(key[:-3] if reverse else key),int(reverse)


def explain(h,domain,tables,q,x,changed,order=0):
    prompts=c.prompts(h,domain,"ab",1,order)
    record=prompts[q][x]
    words=record[-1]
    methods,routes,_,_=cs.predict(prompts,tables,1,order)
    output={}
    for name,reader in (("R","R_last_label"),("N","N_noun_colon")):
        j=routes[reader][x][q]
        group=ct.quartet(record,j)
        bit=int(group[0][1].splitlines()[4].endswith(": A."))
        raw=cr.short(tables,1,order,q,j,bit)
        local=ct.contrast(raw)
        assert all(ct.best(v)==methods[name+"_"+k][q,x] for k,v in local.items())
        output[name]=dict(position=j,object=h["names"][int(h["order"][j])],
            scores=tables[1,order][reader][q*16+x],
            texts=[item[1] for item in group],logits=raw,contrast=local["X"])
    original=c.d.target(h,q,x,1)
    other=x^(8>>changed)
    gold=[c.d.target(h,k,z,1) for z in (x,other) for k in range(4)]
    assert [j for j in range(4) if gold[j]!=gold[j+4]]==[changed]
    edge={}
    for key in ("B","F","J","N_J","W_J","R_U","R_X","N_U","N_X","N_mask_X","W_X"):
        answers=[methods[key][k,z] for z in (x,other) for k in range(4)]
        edge[key]=dict(values=[words[j] for j in answers],
            correct=sum(a==b for a,b in zip(answers,gold,strict=True)),
            switched=sum(j!=changed and answers[j]!=answers[j+4] for j in range(4)))
    answer={k:words[values[q,x]] for k,values in methods.items()}
    return dict(body=record[1],prefix=record[2],question=h["names"][q],gold=words[original],
        candidates=words,decision_order=[h["names"][int(a)] for a in h["order"]],
        picked=output,answers=answer,edit=dict(changed=h["names"][changed],
            order=h["names"],gold=[words[j] for j in gold],methods=edge))


def case(key,changed=None):
    (tag,dom,i,q,x),order=ordered_key(key)
    label=key.lstrip("#")
    h=c.bank()[i]
    report={}
    blocks=[t for k,t in cr.load(tag,report) if k==(i,dom,"ab")]
    assert cs.audit_metadata(report)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())
    tables,=blocks
    result=explain(h,dom,tables,q,x,q if changed is None else changed,order)
    row,=[r for r in p.read_csv(p.OUT/f"cross_{tag}_predictions.csv")
          if (int(r["index"]),r["domain"],r["code"],r["rule"],r["order"])==(i,dom,"ab","1",str(order))]
    for key,value in dict(gold=result["gold"],**result["answers"]).items():
        assert result["candidates"][int(row[key][16*q+x])]==value
    return dict(id=label,rule_order="BA" if order else "AB",raw=p.filehash(p.OUT/f"cross_{tag}.json"),**result)


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("id",help="q15/color/0/0/ABBB, append /BA to put the B rule first. Labels follow first mention.")
    ap.add_argument("--change",type=int,choices=range(4),help="object to change in order of mention (0 to 3)")
    ap.add_argument("--json",action="store_true")
    a=ap.parse_args()
    result=case(a.id,a.change)
    if a.json:
        print(json.dumps(result,ensure_ascii=False,indent=2))
    else:
        print(result["id"],result["question"],"정답",result["gold"])
        print("판정문 순서",*result["decision_order"])
        for k,route in result["picked"].items():
            print(k,route["object"],"행 점수",*(round(z,4) for z in route["scores"]))
        print("변경할 물건",result["edit"]["changed"])
        print("방법   개별 답    전후 정답/8    무관 전환/3")
        for k,v in result["edit"]["methods"].items():
            print(f"{k:9} {result['answers'][k]:10} {v['correct']:3} {v['switched']:10}")
