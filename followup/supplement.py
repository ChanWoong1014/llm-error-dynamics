"""Build the private review appendix from checked exports, without model access."""
import argparse
from functools import lru_cache
import json
import re

import panel as p
from short_paper import package

STEM="selective-evidence"
SRC=p.ROOT/"followup"/"appendix"
OUT=p.ROOT/"output"
PREVIEW=p.ROOT/"runs"/"evidence-preview"
WORK=p.ROOT/"runs"/"evidence-rebuilt"
TAGS={"g2":"Granite","k21":"Kanana","q15":"Qwen","s17":"SmolLM2"}
NAMES=("repeat","position","generation","carrier","dialogue")


@lru_cache(None)
def table(stem):
    return list(p.read_csv(p.OUT/(stem+".csv")))


def get(stem,**match):
    result,=[r for r in table(stem) if all(r[k]==str(t) for k,t in match.items())]
    return result


def num(value):
    if isinstance(value,int) or str(value).lstrip("-").isdigit():
        return f"{int(value):,}" if int(value)>=0 else f"\u2212{-int(value):,}"
    raise ValueError(value)


def sign(value,places=2):
    f=float(value)
    n=f"{abs(f):.{places}f}"
    if float(n)==0:
        return "$"+n+"$"
    return "$"+("+" if f>0 else "-")+n+"$"


def ci(row,places=2):
    a,b=(("low","high") if "low" in row else ("lo","hi"))
    return f"$[{float(row[a]):.{places}f}, {float(row[b]):.{places}f}]$"


def cells(*values):
    return " & ".join(str(v) for v in values)+r"\\"


def pair(x,y):
    return num(x)+r" \move{} "+num(y)


def plot(r,color):
    a,b=(("low","high") if "low" in r else ("lo","hi"))
    lo,hi,mid=map(float,(r[a],r[b],r["pp"]))
    assert -4<=lo<=mid<=hi<=6
    return "\\ciPlot{%.3f}{%.3f}{%.3f}{%s}"%((4+lo)*6.6,(hi-lo)*6.6,(4+mid)*6.6,color)


def repeat():
    results,comparison,anchors=[],[],[]
    bank_rows={}
    for bank,stage in (("G96","seen"),("C48","seen"),("O48","extra")):
        rows={m:get("robustness_"+stage+"_summary",bank=bank,method=m) for m in ("B","C","G","GF","F")}
        bank_rows[bank]=rows
        assert rows["G"]["applied"]==rows["GF"]["applied"]
        assert rows["C"]["loss0"]!=rows["G"]["loss0"]
        results.append(cells(bank,num(rows["G"]["questions"]),num(rows["G"]["applied"]),
                    pair(rows["C"]["loss0"],rows["G"]["loss0"]),
                    *[num(rows[method]["edits"]) for method in ("B","C","G","F","GF")],num(rows["G"]["edges"])))
    for first,last,color in (("G","C","navy"),("GF","G","mark")):
        for bank,rows in bank_rows.items():
            stage="extra" if bank=="O48" else "seen"
            r=get("robustness_"+stage+"_paired",contrast=first+"-"+last,bank=bank,metric="edits")
            if bank=="C48":
                r=get("confirm_fixed_paired",method=first,reference=last,metric="edits",scoring="fixed")
            assert int(r["delta"])==int(rows[first]["edits"])-int(rows[last]["edits"])
            comparison.append(cells(bank,first+"$-$"+last,sign(r["delta"],0),
                 plot(r,color),sign(r["pp"]),ci(r)))
    for name in ("G","Z","Y","GF","ZF"):
        r=get("anchor_held_summary",tag="g2",bank="both",method=name)
        assert sum(int(r[k]) for k in ("kept_ok","kept_flip","kept_static_wrong"))==9216
        anchors.append(cells(name,*[num(r[k]) for k in ("applied","switch","mix_only","kept_flip",
                                                "kept_static_wrong","lost","update_ok","edits")]))
    def delta(contrast,metric):
        return get("anchor_held_paired",tag="g2",bank="both",metric=metric,contrast=contrast)
    flip=delta("G-Z","kept_flip")
    edits=delta("Z-G","edits")
    assert float(flip["low"])<0 and -3<float(edits["low"])< -2
    assert get("anchor_held_checks",tag="g2",bank="both")["joint"]=="False"
    return dict(RepeatRows=results,CIRows=comparison,AnchorRows=anchors,
                FlipNet=num(flip["delta"]),FlipRange=ci(flip),
                EditDecline=num(-int(edits["delta"])),EditRange=ci(edits),
                CorrectKept=num(delta("Z-G","kept_ok")["delta"]),
                FirstDiff=sign(delta("ZF-Z","edits")["delta"],0),
                PromptDiff=sign(delta("ZF-GF","edits")["delta"],0))


def position():
    calib,roles,choices=[],[],[]
    for t,label in TAGS.items():
        stem="offset_"+t+"_"
        base,raw,new,limit=[get(stem+"summary",method=x) for x in ("B","C","T","UB")]
        effect=get(stem+"paired",contrast="T-C",metric="edits")
        available=int(base["questions"])-int(limit["correct"])
        wrong=int(base["questions"])-int(base["correct"])
        assert available==sum(int(r["none"]) for r in table(stem+"changes"))
        cases=table(stem+"cases")
        overlap=get(stem+"overlap",contrast="T-C")
        assert all(r["T"]!=r["C"] for r in cases)
        assert int(overlap["edits_first"])-int(overlap["edits_second"])==int(effect["delta"])
        calib.append(cells(label,pair(raw["owner"],new["owner"]),num(len(cases)),
                         sign(int(new["correct"])-int(raw["correct"]),0),
                         *[num(r["edits"]) for r in (base,raw,new)],ci(effect),
                         num(available)+" / "+num(wrong)))
        a,b=[get(stem+"roles",term=x,group="all") for x in ("owner","earlier")]
        assert a["denominator"]==b["denominator"]=="4608"
        roles.append(cells(label,a["owner_wins"]+" / "+a["other_wins"],sign(a["pp"]),ci(a),
                     b["earlier_wins"]+" / "+b["later_wins"],sign(b["pp"]),ci(b)))
        r=get(stem+"targets",metric="edits",contrast="OF-O")
        w=get(stem+"targets",metric="correct",contrast="OF-O")
        choices.append(cells(label,w["wins_over_owner"]+" / "+w["loss_to_owner"],
                             *[num(r[k]) for k in ("O","OF","OL","US")],sign(r["delta"],0),ci(r)))
    e=get("offset_g2",index=0,state=13,q=3)
    assert e["bits"]=="1110"
    def gap(key):
        values=[float(e[f"{key}_{k}"]) for k in range(8)]
        assert values.index(max(values))=={"R0":2,"R2":1}[key]
        return sign(values[2]-values[1])
    return dict(CalibrationRows=calib,RoleRows=roles,KnownRows=choices,TruePosition=gap("R2"),
                FirstPosition=gap("R0"),ChangedKanana=num(int(get("offset_k21_summary",method="T")["owner"])-
                                                       int(get("offset_k21_summary",method="C")["owner"])))


SCORES=[("fixed_space","고정 + 공백"),("free_space","구절 없음 + 공백"),("free_bare","구절 없음 + 붙임"),
        ("free_either","구절 없음 + 두 표기"),("free_vocab","전체 어휘 1토큰"),
        ("free_lead","생성 첫 단어"),("free_strict","종료까지 엄격")]
CONTEXT=[("fixed","fixed","고정","고정"),("fixed","free","고정","구절 없음"),
         ("lead","fixed","첫 단어","고정"),("lead","free","첫 단어","구절 없음"),
         ("lead","matched","첫 단어","수량 일치"),("lead","approval","첫 단어","승인만")]


def generation():
    checks=json.loads((p.OUT/"prefix_g2_check.json").read_bytes())
    assert checks["inputs"]==6144 and not checks["aggregate_mismatches"]
    assert all(value==0 for k,value in checks.items() if "different" in k or "max_" in k)
    rows,mix,path=[],[],[]
    score={}
    for task,name in SCORES:
        modes={k:get("prefix_g2_summary",method=k,task=task) for k in ("B","C","G","GF")}
        score[task]=int(modes["G"]["edits"])-int(modes["B"]["edits"])
        assert modes["G"]["applied"]==modes["GF"]["applied"]
        row=get("prefix_g2_paired",contrast="GF-G",metric="edits",task=task)
        rows.append(cells(name,num(modes["G"]["applied"]),*[num(modes[k]["edits"]) for k in ("B","C","G","GF")],
                          sign(score[task],0),sign(row["delta"],0),ci(row)))
    steps=["fixed_space","free_space","free_either","free_vocab","free_lead"]
    names=["시작 문구 제거","후보 표기 확장","전체 어휘 선택","첫 단어 판독"]
    parts=[]
    for label,a,b in zip(names,steps[:-1],steps[1:],strict=True):
        point=get("prefix_g2_path",method="G-B",metric="edits",start=a,end=b)
        v=score[b]-score[a]
        assert int(point["delta"])==v
        path.append(cells(label,pair(score[a],score[b]),sign(v,0),sign(point["pp"]),ci(point)))
        parts.append(v)
    assert sum(parts)==score[steps[-1]]-score[steps[0]]
    for mode,pol,sc,selection in CONTEXT:
        r=get("context_cells",scoring=mode,policy=pol)
        mix.append(cells(sc,selection,num(r["applied"]),num(r["G_edits"]),
                  sign(int(r["G_edits"])-int(r["C_edits"]),0),
                  num(r["GF_edits"]),sign(int(r["GF_edits"])-int(r["G_edits"]),0),
                  r["G_fixed"]+" / "+r["G_lost"]))
    comp=get("context_policy",scoring="lead",method="G",contrast="fixed-matched",metric="edits")
    diff=get("context_changes")
    assert int(diff["fixed_only"])+int(diff["free_only"])==int(checks["gate_changed"])
    word=get("prefix_g2_words",method="G")
    assert int(word["split_new_edits"])==int(word["lead_edits"])-int(word["vocab_edits"])
    assert int(word["brown_correct"])==int(word["lead_correct"])-int(word["vocab_correct"])
    return dict(GenRows=rows,PathRows=path,ContextRows=mix,GateSwapped=num(checks["gate_changed"]),
                SplitBrown=num(word["brown"]),BrownCorrect=num(word["brown_correct"]),
                WordExtra=num(word["split_new_edits"]),StartsThe=num(word["other"]),
                SamePeak=num(diff["same_pick_switch"]),SumChange=sign(sum(parts),0),
                MatchedGain=sign(comp["delta"],0),MatchedBounds=ci(comp),
                PrefixTests=num(checks["by_method_inputs"]))


def carrier():
    results=json.loads((p.OUT/"carrier_g2_check.json").read_bytes())
    assert results["exploratory"]
    rules=[]
    for t in ("g2","q15"):
        for timing,name in (("before","판정 앞"),("after","판정 뒤")):
            a=get("rule_"+t+"_summary",task="single",timing=timing,term="both",code="ar")
            b=get("rule_"+t+"_order_paired",task="single",timing=timing,code="ar")
            c=get("rule_"+t+"_order_paired",task="multi",timing=timing,code="ar")
            assert a["count"]==str(int(b["first"])+int(b["reordered"]))
            rules.append(cells(TAGS[t],name,num(a["count"]),num(b["both"]),num(c["both"])))
    effects=[]
    def effect(code,key,metric="margin"):
        z=get("carrier_g2_summary",code=code,term=key,place="peer",outcome=metric)
        assert z["histories"]=="48" and z["pairs"]=="2304"
        return z
    for term,label in (("v00","원규칙 / 원규칙"),("v01","원규칙 / 반대"),
                      ("v10","반대 / 원규칙"),("v11","반대 / 반대"),
                      ("donor","기증 규칙 차이 D"),("receiver","수신 규칙 차이 H")):
        r=effect("ar",term)
        arm=effect("ar",term,"choice")
        ref=effect("ab",term)
        effects.append(cells(label,sign(r["mean"],3),ci(r,3),sign(arm["mean"],3),ci(arm,3),
                             sign(ref["mean"],3),ci(ref,3)))
    assert results["donor_positive"]==(float(effect("ar","donor")["low"])>0)
    assert results["both_receivers_follow_donor"] and all(
        (float(effect("ar",k)["low"])>0 if k[-1]=="0" else float(effect("ar",k)["high"])<0)
        for k in ("v00","v10","v01","v11"))
    assert float(effect("ab","v11")["high"])<0<float(effect("ab","y1")["low"])
    actions=[]
    for direction,name in ((0,"원규칙"),(1,"반대")):
        for m in (("B","C","G","GF") if direction==0 else ("B","C","G","GM","GF","GMF")):
            r=get("carrier_g2_actions",code="ar",r=direction,method=m)
            actions.append(cells(name,m,*[num(r[x]) for x in ("applied","fixed","lost","flips","edits")]))
    c=get("carrier_g2_paired",code="ar",r=1,contrast="GM-G")
    baseline=get("carrier_g2_exchange",code="ar",r=0)
    reverse=get("carrier_g2_exchange",code="ar",r=1)
    assert all(int(r["pairs"])==2304 and int(r["flip"])==sum(int(r[k]) for k in ("full","one","neither"))
               for r in (baseline,reverse))
    return dict(RuleRows=rules,ValueRows=effects,ActionRows=actions,GMDelta=sign(c["delta"],0),
                BaseExchange=num(baseline["full"])+" / "+num(baseline["flip"]),
                ReverseExchange=num(reverse["full"])+" / "+num(reverse["flip"]),
                DamagedBoth=num(baseline["new_loss"])+" / "+num(baseline["both_correct"]),
                DamagedReverse=num(reverse["new_loss"])+" / "+num(reverse["both_correct"]),
                GMRange=ci(c),VDonor=sign(effect("ar","donor")["mean"],3),
                NeutralTotal=sign(effect("ab","y1")["mean"],3),NeutralRest=sign(effect("ab","rest1")["mean"],3),
                PeerY=pair_text(effect("ar","y0"),effect("ar","y1")),
                PeerRest=pair_text(effect("ar","rest0"),effect("ar","rest1")))


def pair_text(x,y):
    return sign(x["mean"],3)+" / "+sign(y["mean"],3)


def dialogue():
    groups,methods,controls=[],[],[]
    for t,name in TAGS.items():
        stem="scope_"+t+"_"
        r=get("dialogue_"+t+"_gap",ref="A")
        x=[get(stem+"overview",method=m) for m in ("C","B","M","V")]
        groups.append(cells(name,pair(r["error_base"],r["error_e"]),r["rank_both"]+" / "+r["both"],
                            *[num(a["exact"]) for a in x]))
    for m in ("C","B","M","T","V","F","VM"):
        stem="scope_g2_"
        data={k:get(stem+"summary",method=m,group=k)
              for k in ("zero","one","partial2","both2","all")}
        r=get(stem+"overview",method=m)
        assert sum(int(data[k]["exact"]) for k in ("zero","one","partial2","both2"))==int(r["exact"])
        methods.append(cells(m,*[data[k]["exact"] for k in ("zero","one","partial2","both2","all")],
                 r["pair_success"],data["all"]["false_change"],data["all"]["missed"]))
    for name in ("M-B","M-C","M-V","M-T","V-C"):
        r=get("scope_g2_paired",contrast=name,metric="exact")
        omit=[float(u["exact_pp"]) for u in table("scope_g2_omissions") if u["contrast"]==name]
        assert len(omit)==16
        mix=[get("scope_g2_mixtures",contrast=name,change_percent=i) for i in (10,50,90)]
        assert mix[1]["delta_pp"]==r["pp"]
        controls.append(cells(name.replace("-","$-$"),sign(r["delta"],0),sign(r["pp"]),ci(r),
                              sign(min(omit))+" / "+sign(max(omit)),sign(mix[0]["delta_pp"]),
                              sign(mix[2]["delta_pp"])))
    rates=[get("scope_g2_mixtures",contrast=m+"-0",change_percent=50) for m in ("M","V")]
    assert all(float(r["second_percent"])==50 for r in rates)
    a,h=[get("scope_g2_votes",method=k) for k in ("A","H")]
    delta=get("scope_g2_vote_pairs",contrast="H-A")
    assert int(h["all"])-int(a["all"])==int(delta["delta"])
    assert float(delta["low"])<=0<=float(delta["high"])
    return dict(DialogueRows=groups,ScopeRows=methods,SensitivityRows=controls,
                VoteBase=num(a["all"]),VoteMean=num(h["all"]),VoteRange=ci(delta),
                BaselineM=sign(rates[0]["delta_pp"]),BaselineV=sign(rates[1]["delta_pp"]))


def prepare(partial=False):
    parts={"style.tex":(SRC/"style.tex").read_bytes()}
    values={}
    builders={name:globals().get(name) for name in NAMES}
    missing=[]
    for index,(name,builder) in enumerate(builders.items(),1):
        rel=name+".tex"
        needed=dict(generation="prefix_g2_check.json",carrier="carrier_g2_check.json",dialogue="scope_s17_mixtures.csv")
        waiting=name in needed and not (p.OUT/needed[name]).exists()
        if partial and (builder is None or not (SRC/rel).is_file() or waiting):
            parts[rel]=("\\titlepagehead{"+str(index)+"}{내부 조판 검사}{"+name+"}\n").encode()
            missing.append(name)
            continue
        if builder is None:
            raise ValueError("Missing page "+name)
        parts[rel]=(SRC/rel).read_bytes()
        current=builder()
        if values.keys()&current.keys():
            raise ValueError("Duplicated command")
        values.update(current)
    numbers=[]
    for k,v in values.items():
        if not re.fullmatch(r"[A-Za-z]+",k):
            raise ValueError("Bad macro "+k)
        value="\n".join(v) if isinstance(v,list) else v
        if not isinstance(value,str) or not value.strip():
            raise ValueError("Empty field "+k)
        numbers.append("\\newcommand{\\"+k+"}{"+value+"}\n")
    parts["numbers.tex"]="".join(numbers).encode()
    parts[STEM+".tex"]=(SRC/(STEM+".tex")).read_bytes()
    parts["README.txt"]=(
        "Private research appendix. Set the main file to "+STEM+".tex and compile with XeLaTeX.\n"
        "The five sections and labels in style.tex are editable. numbers.tex is a snapshot\n"
        "of checked experimental tables. The reader does not need weights or private links.\n"
        "The manuscript and this review appendix are separate. No conference format is implied.\n").encode()
    if not partial:
        assert not missing and all("내부 조판 검사".encode() not in v for v in parts.values())
        assert all(("\\"+k).encode() in b"".join(parts[n+".tex"] for n in NAMES) for k in values)
    else:
        print("Local typesetting only. Omitted",missing)
    return parts


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    action=ap.add_mutually_exclusive_group()
    action.add_argument("--preview",action="store_true")
    action.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    parts=prepare(args.preview)
    if args.preview:
        if PREVIEW.resolve()!=PREVIEW or PREVIEW.parent.parent!=p.ROOT:
            raise ValueError("Unexpected preview directory")
        for rel,raw in parts.items():
            p.atomic(PREVIEW/rel,raw)
        return
    p.export(SRC/"numbers.tex",parts["numbers.tex"],args.write)
    bundle=package(parts)
    p.export(OUT/(STEM+"-source.zip"),bundle,args.write)
    print("Checked 5-page appendix source",len(parts),"files",p.sha(bundle))


if __name__=="__main__":
    main()
