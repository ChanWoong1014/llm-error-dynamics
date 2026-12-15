"""Derive the short paper's numerical fields from reproducible evidence."""
import argparse
import io
import math
from pathlib import Path
import re
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo

import panel as p

SRC=p.ROOT/"followup"/"manuscript"
OUT=p.ROOT/"output"
STEM="selective-transfer"
LABELS={"g2":"Granite 2B","q15":"Qwen 1.5B","k21":"Kanana 2.1B","s17":"SmolLM2 1.7B"}


def read(name):
    return list(p.read_csv(p.OUT/(name+".csv")))


def main_rows(tag):
    name="gate_"+tag+"_ar_"
    result={row["method"]:row for row in read(name+"summary") if row["group"]=="all"}
    extra,=read(name+"benefit")
    return result,extra


def commands(preview):
    fields={}
    def store(name,value):
        assert name.isalpha() and name not in fields
        fields[name]=str(value)
    def number(x):
        return f"{int(x):,}"
    def percent(x):
        return f"{float(x):.2f}"
    def interval(a,b):
        return "$["+percent(a)+", "+percent(b)+"]$"
    g,benefit=main_rows("g2")
    pair={(r["group"],r["comparison"]):r for r in read("gate_g2_ar_paired")}
    def ci(k):
        r=pair["all",k]
        return interval(r["low"],r["high"])
    b,c,t,f=g["B"],g["C"],g["G"],g["GF"]
    assert int(t["edits"])==int(c["edits"]) and int(t["edit_loss"])==1
    assert int(t["loss0"])<int(c["loss0"]) and int(t["applied"])*2<int(t["questions"])
    assert -3<float(pair["all","G-C_edits"]["low"])< -2
    assert float(pair["all","C-G_loss0"]["low"])>0
    assert float(benefit["D_U_edits_low"])<0<float(benefit["D_U_edits_high"])
    values=dict(NAll=t["questions"],NApply=t["applied"],CLoss=c["loss0"],GLoss=t["loss0"],
          NEdges=t["edges"],NSuccess=t["edits"],HarmGap=int(c["loss0"])-int(t["loss0"]),
          LostLess=int(c["lost"])-int(t["lost"]),Missed=int(c["fixed"])-int(t["fixed"]),
          CEFixed=c["edit_fix"],CELost=c["edit_loss"],GEFixed=t["edit_fix"],GELost=t["edit_loss"],
          TopEdits=g["Top"]["edits"],TopLoss=g["Top"]["loss0"],ExtraGF=int(f["edits"])-int(t["edits"]))
    risk,=[x for x in read("gate_g2_ar_sources") if x["own"]=="0" and x["relation"]=="opposite" and x["high"]=="1"]
    assert risk["G_lost"]==t["loss0"]
    values["RiskN"]=risk["n"]
    for name,x in values.items():
        store(name,number(x))
    store("HarmCI",ci("C-G_loss0"))
    store("HarmPP",percent(pair["all","C-G_loss0"]["pp"]))
    store("EditCI",ci("G-C_edits"))
    store("TopCI",ci("G-Top_edits"))
    store("TopPP",percent(pair["all","G-Top_edits"]["pp"]))
    store("ApplyPct",percent(100*int(t["applied"])/int(t["questions"])))
    for i,key in enumerate(("BankOne","BankTwo")):
        store(key,"$"+percent(pair["bank"+str(i),"G-C_edits"]["low"])+"$")
    lines=[]
    for m in ("B","U","C","H","G","F","GF"):
        name={"B":"기본","U":"균등","C":"항상 전달","H":"집중도","G":"선택 전달","F":"첫 일치","GF":"선택 첫 일치"}[m]
        label=(r"\good{"+name+" G}" if m=="G" else name+" "+m)
        lines.append(" & ".join([label]+[number(g[m][k]) for k in ("applied","fixed","lost","edits")])+r"\\")
    store("PrimaryRows","\n".join(lines))
    assert int(c["edit_fix"])-int(t["edit_fix"])==int(c["edit_loss"])-int(t["edit_loss"])
    store("BaseEdits",number(b["edits"]))
    store("EditTrade",number(int(c["edit_fix"])-int(t["edit_fix"])))
    other=[]
    for tag,name in LABELS.items():
        if preview and not (p.OUT/f"gate_{tag}_ar_benefit.csv").exists():
            continue
        panel,record=main_rows(tag)
        nums=[record["applied"],record["top_changed"]]+[panel[m]["edits"] for m in ("B","C","G")]
        other.append(" & ".join([name]+[number(x) for x in nums])+r"\\")
        if tag!="g2":
            assert int(record["fixed"])==int(record["lost"])==0
        if tag=="s17":
            assert int(record["wrong_to_wrong"])==int(record["top_changed"])==1
            assert record["meets_B_vs_C"]=="True"
            store("SmolGap",number(int(panel["G"]["edits"])-int(panel["C"]["edits"])))
        if tag=="q15":
            assert int(record["top_changed"])==0 and record["meets_B_vs_C"]=="True"
            assert record["score_changed"]==record["applied"]
            store("QApply",number(nums[0]))
    if preview and "SmolGap" not in fields:
        store("SmolGap","?")
    store("OtherRows","\n".join(other))
    pd={r["method"]:r for r in read("gate_g2_pd_summary") if r["group"]=="all"}
    change,=read("wording_g2_changes")
    loss,=[r for r in read("gate_g2_pd_paired") if r["group"]=="all" and r["comparison"]=="G-C_edits"]
    misses,=[x for x in read("gate_g2_pd_sources") if x["own"]=="1" and x["relation"]=="target" and x["high"]=="0"]
    assert float(loss["high"])< -3 and misses["G_fixed"]=="0"
    for name,value in dict(PdLossC=pd["C"]["loss0"],PdLossG=pd["G"]["loss0"],
                            PdEditsC=pd["C"]["edits"],PdEditsG=pd["G"]["edits"],
                            FlipPolicy=int(change["ar_only"])+int(change["pd_only"]),
                            SamePeak=change["same_row_switch"],BelowPeak=misses["n"],BelowFix=misses["C_fixed"]).items():
        store(name,number(value))
    store("PdCI",interval(loss["low"],loss["high"]))
    tr={r["method"]:r for r in read("gate_g2_ar_transitions")}
    gt=tr["G"]
    assert int(gt["mix_only"])==int(gt["mix_from_base_ok"])+int(gt["mix_from_arm_ok"])
    for k,v in dict(OtherPairs=gt["unrelated"],MixCount=gt["mix_only"],
              BaseFlip=tr["B"]["kept_flip"],AlwaysFlip=tr["C"]["kept_flip"],
              GateFlip=gt["kept_flip"],MixBase=gt["mix_from_base_ok"],
              MixAlways=gt["mix_from_arm_ok"]).items():
        store(k,number(v))
    example(fields)
    confirmed={r["method"]:r for r in read("confirm_fixed_summary")}
    z,=[r for r in read("confirm_fixed_paired") if r["method"]=="GF"
        and r["reference"]=="G" and r["metric"]=="edits"]
    assert int(z["delta"])==int(confirmed["GF"]["edits"])-int(confirmed["G"]["edits"])
    assert confirmed["G"]["applied"]==confirmed["GF"]["applied"] and float(z["lo"])>0
    assert int(confirmed["GF"]["lost"])==int(confirmed["G"]["lost"])==0
    summary={r["group"]:r for r in read("donor_summary")}
    owner=summary["owner"]
    assert owner["E_changed"]=="0" and int(owner["EC_up"])-int(owner["EC_down"])==int(owner["E"])-int(owner["C"])
    for k,v in dict(NewFixed=confirmed["G"]["edits"],NewFirst=confirmed["GF"]["edits"],
                    More=int(z["delta"]),OwnerN=owner["n"],OwnerWon=owner["EC_up"],
                    OwnerLost=owner["EC_down"],FirstWon=summary["gate_on"]["FC_up"],
                    FirstLost=summary["gate_on"]["FC_down"]).items():
        store(k,number(v))
    store("FirstCI",interval(z["lo"],z["hi"]))
    if not preview or (p.OUT/"confirm_free_summary.csv").is_file():
        store("GenerationText",generation())
    else:
        store("GenerationText",r"별도 이력의 생성 결과를 수집 중이다. 이 문구는 내부 조판 검사에서만 사용한다.")
    return "% Derived by followup/short_paper.py\n"+"".join(
           "\\newcommand{\\"+k+"}{"+v+"}\n" for k,v in fields.items())


def example(fields):
    # The earliest damage sorted by stable public IDs.
    bank=p.histories()
    def values(row):
        e=[float(row[f"e{k}"]) for k in range(4)]
        j=e.index(max(e))
        v=[math.exp(x-e[j]) for x in e]
        return j,[x/sum(v) for x in v]
    def top(row,k):
        return max(range(8),key=lambda j:float(row[k+str(j)]))
    for row in sorted(read("gate_g2_ar"),key=lambda r:tuple(int(r[k]) for k in ("index","state","q"))):
        i,b,q=[int(row[k]) for k in ("index","state","q")]
        h=bank[i]
        bit=format(b,"04b")
        gold=int(h["colors"][2*q+int(bit[q])])
        j,f=values(row)
        if row["bits"][j]=="1" and f[j]>.95 and top(row,"B")==gold and top(row,"C")!=gold:
            break
    assert (i,b,q)==(47,9,2) and (gold,top(row,"C"))==(0,1)
    assert h["names"][int(h["order"][j])]=="keyboard" and h["names"][q]=="block"
    import case
    picks=[case.query(f"g2-ar/G/95/{i}/{b}/{nth}") for nth in range(4)]
    assert [r["object"] for r in picks]==["keyboard","bench","block","bin"]
    assert [r["answers"]["gold"] for r in picks]==["white","brown","red","black"]
    assert [r["answers"]["base"] for r in picks]==["white","brown","red","gray"]
    assert [r["answers"]["selected"] for r in picks]==["white","brown","blue","black"]
    assert not any(any(e["eight_correct"].values()) for e in picks[2]["edits"])
    peer=case.query("g2-ar/G/95/47/13/2")
    assert peer["answers"]==dict(gold="red",base="red",always="blue",selected="red")
    assert sum(a!=b for a,b in zip(picks[2]["input"].splitlines(),peer["input"].splitlines()))==1
    assert peer["input"]==picks[2]["input"].replace("bench: rejected.","bench: accepted.")
    slot,=[x for x in peer["positions"] if x["early_pick"]]
    assert slot["name"]=="keyboard" and slot["early_pct"]<95
    fields["PeerPeak"]=f"{slot['early_pct']:.2f}"
    colors="빨강 파랑 초록 노랑 검정 흰색 갈색 회색".split()
    nouns=dict(block="블록",keyboard="키보드",bench="벤치",bin="통")
    lines=[]
    for pos,idx in enumerate(map(int,h["order"])):
        label=nouns[h["names"][idx]]
        if idx==q:
            label=r"\Key{"+label+"}"
        xs=[label]+[colors[int(h["colors"][2*idx+a])] for a in (0,1)]
        amount=fr"{100*f[pos]:.2f}\pct"
        if 0<f[pos]<.00005:
            amount=r"$<0.01$\pct"
        if pos==j:
            amount=r"\bad{"+amount+"}"
        lines.append(" & ".join(xs+["승인" if bit[idx]=="1" else "거절",amount])+r"\\")
    fields["ExampleRows"]="\n".join(lines)
    fields["ExamplePeak"]=f"{100*f[j]:.2f}"
    late=[math.exp(float(row[f"l{k}"])) for k in range(4)]
    owner=h["order"].index(str(q))
    fields["OriginalMass"]=f"{100*float(row['lmass']):.2f}"
    fields["TargetShare"]=f"{100*late[owner]/sum(late):.2f}"
    fields["TargetWidth"]=f"{28*late[owner]/sum(late):.5f}"
    fields["WrongShare"]=f"{100*late[j]/sum(late):.2f}"
    fields["WrongWidth"]=f"{28*late[j]/sum(late):.5f}"
    fields["BeforeScore"]=f"{float(row['B0'])-float(row['B1']):+.2f}"
    fields["AfterScore"]=f"{float(row['C0'])-float(row['C1']):+.2f}"

def generation():
    free={(r["scoring"],r["method"]):r for r in read("confirm_free_summary")}
    assert int(free["lead","B"]["edges"])==1536
    lead=[int(free["lead",m]["edits"]) for m in ("B","G","GF")]
    strict=int(free["strict","G"]["edits"])
    return (f"같은 48이력에서 구절을 빼고 최대 12토큰을 탐욕 생성했다. 첫 단어가 정답 색인 경우의 변경 성공은 "
            f"B {lead[0]:,}건, G {lead[1]:,}건, GF {lead[2]:,}건이다. "
            f"색과 선택적 마침표만 쓰고 종료하는 조건에서 G는 {strict:,}건이었다. "
            "각 방식은 입력 한 건의 정보만으로 첫 토큰 예측 직전에 개입했다.")


def files(derived):
    parts={n:(SRC/n).read_bytes() for n in (STEM+".tex","sources.tex","layout.tex")}
    parts["tables.tex"]=derived
    parts["README.txt"]=("Private draft. Select XeLaTeX and main file "+STEM+".tex.\\n"
                         "Use a Korean CJK font supported by layout.tex. "
                         "The measurements in tables.tex are fixed. The conference template, "
                         "authorship and submission are pending review.\\n").replace("\\n","\n").encode()
    return parts


def package(parts):
    content=io.BytesIO()
    with ZipFile(content,"w") as z:
        for rel,raw in sorted(parts.items()):
            entry=ZipInfo(rel,(2026,12,15,0,0,0))
            entry.compress_type=ZIP_DEFLATED
            entry.create_system=3
            entry.external_attr=0o100644<<16
            z.writestr(entry,raw)
    return content.getvalue()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group()
    g.add_argument("--preview",action="store_true")
    g.add_argument("--write",action="store_true")
    args=ap.parse_args()
    body=commands(args.preview).encode()
    if args.preview:
        for name,x in files(body).items():
            p.atomic(p.ROOT/"runs"/"short-check"/name,x)
        print("Preview -> runs/short-check")
        return
    p.export(SRC/"tables.tex",body,args.write)
    raw=package(files(body))
    p.export(OUT/(STEM+"-source.zip"),raw,args.write)
    print("Source verified",len(raw),p.sha(raw))


if __name__=="__main__":
    main()
