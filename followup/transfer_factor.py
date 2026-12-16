"""Post hoc V96 fusion audit. Keep F fixed and cross the two inputs to U.

A four-way table makes both sequential decompositions explicit. The two
off-diagonals can disagree with the original text. They are diagnostics.
"""
import argparse
from collections import Counter
from itertools import combinations, product
import json
import math

import panel as p
import cross_data as c
import cross_read as read
import cross_stats as scored
import cross_text as ct
import transfer_order as audit
import transfer_rows as rows


SOURCE=p.OUT/"transfer_factor.json"
ARMS=("00","10","01","11")
DIFFS=(("00","10"),("00","01"),("10","11"),("01","11"),("00","11"))
STRATA=("right","same","different")
METRICS=("correct","edits")
STATES=range(16)
NEIGHBORS=[(i,j) for i,j in combinations(STATES,2) if (i^j).bit_count()==1]
assert len(NEIGHBORS)==32


def components(row):
    a,b,c0,d=(row[k] for k in ARMS)
    obj=(b-a+d-c0)/2
    label=(c0-a+d-b)/2
    assert obj+label==d-a and obj-label==b-c0
    return dict(counts=[a,b,c0,d],object_first=b-a,object_last=d-c0,label_first=c0-a,
                label_last=d-b,object=obj,label=label,joint=d-b-c0+a,net=d-a)


def exact(f,u):
    # 2^-149 is the smallest positive binary32 subnormal. Ties go to
    # the first column. This sum does not rely on the main floating point mean.
    assert len(f)==len(u)==8
    total=[int(math.ldexp(x,149))+int(math.ldexp(y,149)) for x,y in zip(f,u,strict=True)]
    return total.index(max(total)),int(total.count(max(total))>1)


def literal(table,full):
    # Check the cached U index by identifying the question, retained fact
    # pair and letter in the reduced text. No ordering assumption about A/B.
    reduced=c.reduced(full)
    assert len(reduced)==len({z[1] for z in reduced})==32
    key={}
    for item,logits in zip(reduced,table["U"],strict=True):
        lines=item[1].splitlines()
        assert len(lines)==6
        name,bit=ct.ROW.fullmatch(lines[4]).groups()
        assert name==ct.NAME.match(lines[2])[1]==ct.NAME.match(lines[3])[1]
        question=ct.ASK.match(lines[5])[1]
        key[question,name,bit]=(item[1],logits)
    assert len(key)==32
    out={}
    for record,vec,f in zip((item for q in full for item in q),table["R_last_label"],table["F"],strict=True):
        lines=record[1].splitlines()
        question=ct.ASK.match(lines[-1])[1]
        choices=[ct.ROW.fullmatch(z).groups() for z in lines[10:14]]
        name,letter=choices[vec.index(max(vec))]
        actual=dict(choices)[question]
        group="right" if question==name else ("same" if letter==actual else "different")
        gold=int(audit.label(record))
        results=[]
        for a,b in ((name,letter),(question,letter),(name,actual),(question,actual)):
            body,unit=key[question,a,b]
            j=[k for k,(n,_) in enumerate(choices) if n==a]
            assert len(j)==1
            prompts=ct.quartet(record,j[0])[:2]
            assert body in [item[1] for item in prompts]
            results.append(exact(f,unit))
        out[record[1]]=(group,gold,results)
    assert len(out)==64 and set(q[1] for g in full for q in g)==set(out)
    return out


def measure(votes,gold):
    complete=[all(votes[16*q+x]==gold[16*q+x] for q in range(4)) for x in STATES]
    answer=dict(correct=sum(a==b for a,b in zip(votes,gold,strict=True)),
                edits=sum(complete[x] and complete[y] for x,y in NEIGHBORS))
    z=audit.measure(p.digits(votes),p.digits(gold))
    assert all(answer[k]==z[k] for k in METRICS)
    return answer


def track(out,f,answer,gold):
    out["n"]+=1
    out["F"]+=f==gold
    for arm,pred in answer.items():
        out[arm]+=pred==gold
    for x,y in DIFFS:
        a,b=answer[x],answer[y]
        out[x+"_"+y+"_fixed"]+=a!=gold and b==gold
        out[x+"_"+y+"_lost"]+=a==gold and b!=gold
        out[x+"_"+y+"_wrong"]+=a!=gold and b!=gold and a!=b
    out["F_00_fixed"]+=f!=gold and answer["00"]==gold
    out["F_00_lost"]+=f==gold and answer["00"]!=gold


def block(h,table,domain,order,ref,groups,ties):
    full=c.prompts(h,domain,"ab",1,order)
    check=literal(table,full)
    series={k:[] for k in ("F",*ARMS)}
    gold=[]
    for q,x in c.POINTS:
        i=16*q+x
        truth=c.d.target(h,q,x,1)
        r=ct.best(table["R_last_label"][i])
        t=h["order"].index(str(q))
        z=c.d.flags(h,x)
        group="right" if r==t else ("same" if z[t]==z[r] else "different")
        f=table["F"][i]
        answer={}
        label,witness,independent=check[full[q][x][1]]
        assert label==group and truth==witness==int(ref["gold"][i])
        for k,(winner,tied) in zip(ARMS,independent,strict=True):
            row=t if k[0]=="1" else r
            bit=int(z[t if k[1]=="1" else r])
            u=table["U"][(4*q+row)*2+bit]
            answer[k]=ct.best(scored.mean(f,u))
            assert answer[k]==winner
            ties[k]+=tied
            series[k].append(winner)
        gold.append(truth)
        series["F"].append(ct.best(f))
        if group=="right":
            assert len(set(answer.values()))==1
        if group!="different":
            assert answer["00"]==answer["01"] and answer["10"]==answer["11"]
        track(groups[group],series["F"][-1],answer,truth)
        track(groups["all"],series["F"][-1],answer,truth)
    for key,method in (("F","F"),("00","J"),("11","W_J")):
        assert p.digits(series[key])==ref[method]
    return {k:measure(vals,gold) for k,vals in series.items()}


def report(tag,domain,cells,groups,ties):
    scope=dict(domain=domain,code="ab",rule=1)
    assert len(cells)==96 and (sum((groups[k]["n"] for k in STRATA))==groups["all"]["n"]==12288)
    for col in groups["all"]:
        assert sum(groups[k][col] for k in STRATA)==groups["all"][col]
    for g in groups.values():
        for x,y in DIFFS:
            key=x+"_"+y
            assert g[key+"_fixed"]-g[key+"_lost"]==g[y]-g[x]
            assert g[key+"_fixed"]+g[key+"_lost"]+g[key+"_wrong"]<=g["n"]
    loss=rows.one("limits.loss",tag,**scope)
    assert groups["right"]["n"]==int(loss["R_right"])
    for ab,source in (("fixed","gain"),("lost","loss")):
        key="F_00_"+ab
        assert groups["all"][key]==int(loss["J_"+source])
        assert groups["right"][key]==int(loss["right_R_"+source])
        assert groups["same"][key]+groups["different"][key]==int(loss["wrong_R_"+source])
    out=dict(strata=groups,ties=ties)
    for m in METRICS:
        def total(lo,hi):
            return {k:sum(cells[i][m][k] for i in range(lo,hi)) for k in ("F",*ARMS)}
        main=total(0,96)
        for k,method in (("F","F"),("00","J"),("11","W_J")):
            assert main[k]==int(rows.one("cross.summary",tag,**scope,method=method)[m])
        if m=="correct":
            assert all(main[k]==groups["all"][k] for k in main)
        banks=[components(total(i,i+48)) for i in (0,48)]
        all_h=components(main)
        signs=[cells[i][m]["10"]-cells[i][m]["01"] for i in range(96)]
        assert sum(signs)==all_h["object"]-all_h["label"]
        assert all(all_h[k]==sum(b[k] for b in banks) for k in ("object","label","net","joint"))
        out[m]=dict(F=main["F"],**all_h,banks=banks,
                    over_equal_under=[sum(x>0 for x in signs),signs.count(0),sum(x<0 for x in signs)])
    return out


def strata_csv(results):
    output=[]
    for cell,v in results.items():
        tag,domain=cell.split("_")
        for name in ("all",*STRATA):
            s=v["strata"][name]
            w=components(s)
            output.append(dict(tag=tag,domain=domain,group=name,n=s["n"],F=s["F"],
                               J=s["00"],object_only=s["10"],label_only=s["01"],W_J=s["11"],
                               object_effect=w["object"],label_effect=w["label"],joint=w["joint"],
                               net=w["net"],**{k:s[k] for k in sorted(s) if "_" in k}))
    return p.csv_bytes(output)


def build():
    results={}
    bank=c.bank()
    for tag in ("g2","q15"):
        refs={(int(x["index"]),x["domain"],int(x["order"])):x
              for x in rows.rows("cross.predictions",tag,code="ab",rule=1)}
        assert len(refs)==384
        cells={d:{} for d in c.bd.DOMAINS}
        groups={d:{k:Counter() for k in (*STRATA,"all")} for d in cells}
        ties={d:Counter() for d in cells}
        stats={}
        for (i,d,code),tables in read.load(tag,stats):
            if code!="ab":
                continue
            assert i not in cells[d]
            z=cells[d][i]={key:Counter() for key in METRICS}
            for o in (0,1):
                scores=block(bank[i],tables[1,o],d,o,refs.pop((i,d,o)),groups[d],ties[d])
                for k,values in scores.items():
                    for m in METRICS:
                        z[m][k]+=values[m]
        assert not refs and scored.audit_metadata(stats)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())
        for d,items in cells.items():
            results[tag+"_"+d]=report(tag,d,items,groups[d],ties[d])
    return results


def example():
    from transfer_case import case
    x=case("q15/location/0/1/BBBB")
    assert (x["question"],x["picked"]["R"]["object"],x["gold"])==("passport","bed","library")
    assert all(x["answers"][k]=="library" for k in ("B","F","W_J","N_X"))
    assert x["answers"]["J"]=="warehouse" and x["body"].count(": B.")==4


def tables(data):
    def show(line):
        return "| "+" | ".join(format(x,",") if type(x)==int else str(x) for x in line)+" |"
    def draw(header,lines):
        return "\n".join([show(header),show(["---"]+["---:"]*(len(header)-1)),*map(show,lines)])
    labels={"g2_color":"Granite 색","g2_location":"Granite 장소",
            "q15_color":"Qwen 색","q15_location":"Qwen 장소"}
    first=[]
    second=[]
    last=[]
    for cell,title in labels.items():
        v=data[cell]
        a,b=v["strata"]["same"],v["strata"]["different"]
        first.append([title,*[a[k] for k in ("n","F","00","11","00_11_fixed","00_11_lost","00_11_wrong")]])
        second.append([title,*[b[k] for k in ("n","00_01_fixed","00_01_lost","00_01_wrong",
                                             "10_11_fixed","10_11_lost","10_11_wrong")]])
    for m,name in (("correct","개별"),("edits","변경")):
        for cell,title in labels.items():
            u=data[cell][m]
            counts="/".join(map(str,u["over_equal_under"]))
            last.append([title+" "+name,*u["counts"],*[format(u[k],",.1f") for k in ("object","label")],
                         u["net"],counts])
    return [draw(["모델·과제","답 수","F","J","물건 교체","복구","손상","오답 전환"],first),
            draw(["모델·과제","답 수","다른 물건 복구","손상","오답 전환","정확한 물건 복구","손상","오답 전환"],second),
            draw(["모델·과제·지표","J","물건만","표지만","W_J","물건 항","표지 항","합","물건 우세/동률/열세"],last)]


def test():
    for seq in product(range(3),repeat=4):
        a,b,c0,d=seq
        z=components(dict(zip(ARMS,seq,strict=True)))
        assert z["joint"]==a+d-b-c0 and z["net"]==d-a
        if b==a and c0==d:
            assert z["object"]==0
        if c0==a and b==d:
            assert z["label"]==0
    assert exact([1]*8,[1]*8)==(0,1)
    assert exact([1]*8,[0]*7+[2**-149])==(7,0)
    labels=[1-(x>>(3-q)&1) for q in range(4) for x in STATES]
    assert measure([0]*64,labels)==dict(correct=32,edits=0)
    assert measure(labels,labels)==dict(correct=64,edits=32)
    for a,b,truth,mark in ((0,1,1,"fixed"),(1,0,1,"lost"),(0,1,2,"wrong")):
        dummy=Counter()
        track(dummy,a,{"00":a,"01":a,"10":b,"11":b},truth)
        assert dummy["00_10_"+mark]==1 and dummy["01_11_"+mark]==1


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--test",action="store_true")
    group.add_argument("--write",action="store_true")
    group.add_argument("--json",action="store_true")
    args=parser.parse_args()
    test()
    if not args.test:
        data=build()
        p.export(SOURCE,(json.dumps(data,indent=2,sort_keys=True)+"\n").encode("utf8"),args.write)
        p.export(SOURCE.with_suffix(".csv"),strata_csv(data),args.write)
        example()
        text=(p.ROOT/"followup"/"COMPARE.md").read_text(encoding="utf8")
        for table in tables(data):
            if text.count(table)!=1:
                raise ValueError("Check the matched-input comparison table in COMPARE.md")
        if args.json:
            print(json.dumps(data,sort_keys=True))
        else:
            for k,v in data.items():
                for m in METRICS:
                    r=v[m]
                    print(k,m,r["counts"],"object",r["object"],"label",r["label"],"net",r["net"])
