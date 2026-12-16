"""Derive manuscript tables and contrasts from the checked-in study records."""
from functools import lru_cache
import json

import panel as p
import pathway_data as pd


@lru_cache(maxsize=80)
def rows(name):
    return tuple(p.read_csv(p.OUT/(name+".csv")))


def select(name, **fields):
    return [r for r in rows(name) if all(r[k]==str(x) for k,x in fields.items())]


def one(name, **fields):
    got=select(name,**fields)
    assert len(got)==1,(name,fields,len(got))
    return got[0]


def number(x):
    return f"{int(x):,}"


def signed(x):
    return "$"+f"{float(x):+.2f}"+"$"


def frac(a,b):
    return f"{100*int(a)/int(b):.2f}"


def interval(r):
    return f"$[{float(r['low']):.2f}, {float(r['high']):.2f}]$"


def line(*cells):
    return " & ".join(map(str,cells))+r"\\"


def puzzle(put):
    case=json.loads((p.OUT/"cancel_examples.json").read_bytes())["ab_loss"]
    assert case["id"]=="ab/0/1/3/1" and case["group"]=="neg_pos"
    assert case["endpoint"]==1 and case["gold"]==1 and case["other"]==6
    h=pd.bank()[0]
    assert h["names"]==["crate","rack","paddle","puzzle"]
    assert h["order"]=="1320" and h["colors"]=="20374516"
    prompts=pd.prompt(h,"ab",1,3)
    assert prompts[1][1].replace("rack: B.","rack: A.")==prompts[5][1]
    assert prompts[1][1].splitlines()[10:]==[
        "Change for the rack: B.","Change for the puzzle: A.","Change for the paddle: B.",
        "Change for the crate: B.","What is the final color of the puzzle? Give only the color."]
    assert prompts[1][1].splitlines()[1]=="The label B selects the proposed color. The label A selects the original color."
    assert prompts[1][2]=="The final color is"
    assert prompts[1][3]=="red blue green yellow black white brown gray".split()
    data=[r for r in p.read_csv(p.OUT/"pathway_g2.csv")
          if [r[x] for x in ("index","code","order","q")]==["0","ab","1","3"]
          and r["state"] in {"1","5"}]
    assert [r["bits"] for r in data]==["0100","1100"]
    margins=[]
    for i,r in enumerate(data):
        b,w,m=([float(r[prefix+str(k)]) for k in range(8)] for prefix in ("h0_","h1_","mid_"))
        avg=[(x+y)/2 for x,y in zip(b,w)]
        assert [z.index(max(z)) for z in (b,w,avg,m)]==([1,6,6,6] if i else [1]*4)
        assert all(z.count(max(z))==1 for z in (b,w,avg,m))
        raw,swap,linear,mean=[z[1]-z[6] for z in (b,w,avg,m)]
        margins.append(raw)
        if i:
            for k,x in zip(("gap_before","gap_linear","gap_after"),(raw,linear,mean)):
                assert abs(x-case[k])<1e-5
            put("SwapScore",f"${swap:+.2f}$")
            put("MidScore",f"${linear:+.2f}$")
        def score(x):
            return f"$+{x:.2f}$" if x>0 else fr"\numneg{{{x:.2f}}}"
        put(("FirstMargins","SecondMargins")[i]," & ".join(map(score,(raw,linear,mean))))
    put("AcrossScore",f"${sum(margins)/2:+.2f}$")



def diagnosis(put):
    first=[]
    trials=[]
    for name,title in (("cancel_terms","개발"),("balance_g2_decomposition","원인 확인")):
        for code,label in (("ab","A/B"),("ar","영어")):
            z=one(name,code=code,order="both")
            assert int(z["pairs"])==2304
            v=lambda k:int(z[k])
            assert v("b_switch")+v("born")-v("removed")==v("m_switch")
            assert v("path011")+v("path001")==v("born")
            assert v("to_gold_own")<=v("lose_n")
            first.append(line(title,label,*(number(z[k]) for k in
                ("b_switch","l_switch","m_switch","born","removed","born_clean","removed_clean","fix_n","lose_n"))))
            if code=="ab":
                key="Dev" if name=="cancel_terms" else "New"
                for suffix,k in (("Before","b_switch"),("After","m_switch"),("Cost","lose_n"),
                                 ("Own","to_gold_own"),("Common","path011"),("Born","born"),("Gone","removed")):
                    if key+suffix not in {"DevOwn","DevCost","DevCommon","NewCommon","NewAfter"}:
                        put(key+suffix,number(z[k]))
                assert abs(float(z["cross"])+float(z["v2"])+float(z["residual"])-float(z["change"]))<1.e-6
                trials.append(line(title,*(f"${float(z[k]):+.3f}$" for k in ("cross","v2","residual","change")),
                              number(z["path011"]),number(z["born"])))
    put("TurnRows","\n".join(first))
    put("SquareRows","\n".join(trials))
    def paired(contrast):
        return one("balance_g2_paired",code="ab",order="both",metric="first_switch",contrast=contrast)
    def n(k):
        return one("balance_g2_summary",code="ab",order="both",method=k)
    values=[]
    for contrast,label in (("M-B","M"),("Z1-B","Z"),("K-B","K"),("Z15-B","H")):
        key=contrast.split("-")[0]
        r,y,b=paired(contrast),n(key),n("B")
        assert int(y["first_switch"])-int(b["first_switch"])==int(r["delta"])
        values.append(line(label,y["first_switch"],signed(r["pp"]),interval(r)))
    put("DiagRows","\n".join(values))
    for k in ("M-B","Z1-B","Z1-K"):
        assert float(paired(k)["low"])<=0<=float(paired(k)["high"])
    put("PrimaryCI",interval(paired("M-B")))
    put("IsolatedCI",interval(paired("Z1-K")))
    put("DeltaM",signed(paired("M-B")["pp"]))
    put("NetNew",signed(float(paired("M-B")["delta"])).replace(".00",""))
    put("ControlCount",n("Z15")["first_switch"])
    rows1=[]
    for k,name in (("V","첫 값"),("W","첫 비중"),("D","뒤 세 판정"),("T","그 밖의 위치와 잔차")):
        r=one("balance_g2_contributions",code="ab",order="both",term=k,metric="first_switch")
        if k=="D":
            assert float(r["order_max"])<0
            put("RemainderD",signed(r["pp"]))
        else:
            assert float(r["order_min"])<0<float(r["order_max"])
        rows1.append(line(name,signed(r["pp"]),interval(r),signed(r["order_min"]),signed(r["order_max"])))
    put("ContribRows","\n".join(rows1))
    s=select("balance_g2_signs",code="ab")
    assert sum(int(r["pairs"]) for r in s)==2304
    def triple(group):
        a,=[r for r in s if r["group"]==group]
        return f'{number(a["pairs"])}쌍 중 전환이 {a["b_switch"]}쌍에서 {a["m_switch"]}쌍으로'
    put("NegPos",triple("neg_pos"))
    put("NegNeg",triple("neg_neg"))
    assert sum(int(r["pairs"]) for r in s if r["group"] not in ("neg_pos","neg_neg"))==26



MODELS=(("g2","Granite"),("q15","Qwen"))
CONDITIONS=(("ab",1,"A 원래"),("ab",0,"A 제안"),("ar",1,"영어 원래"),("ar",0,"영어 제안"))


def hrow(tag,k,c="ab",rule=1):
    return one("orbit_"+tag+"_summary",group="all",code=c,rule=rule,method=k)


def hp(tag,k,metric="edits"):
    return one("orbit_"+tag+"_paired",code="ab",rule=1,contrast=k,metric=metric)


def sign(x):
    return "통과" if x else "미충족"


def values(r,ks):
    return [number(r[k]) for k in ks.split()]


def remedy(put):
    ab,orig,compare=[],[],[]
    control,scope,paths=[],[],[]
    for tag,label in MODELS:
        checks=json.loads((p.OUT/("orbit_"+tag+"_check.json")).read_bytes())["condition"]
        for c,i,show in CONDITIONS:
            test,=[r for r in checks if r["code"]==c and r["rule"]==i]
            f,t,u=[hrow(tag,k,c,i) for k in ("F","T","Unit")]
            assert int(t["edits"])==test["selected"]
            assert int(t["correct"])-int(f["correct"])==int(t["vs_F_fix"])-int(t["vs_F_lose"])
            rank=str(test["rank_low"])
            if test["rank_high"]!=test["rank_low"]:
                rank+="--"+str(test["rank_high"])
            scope.append(line(label,show,number(f["edits"]),number(t["edits"]),number(u["edits"]),
                              number(f["correct"]),number(t["correct"]),number(f["switch"]),
                              number(t["switch"]),rank,sign(test["joint_F"])))
        for k in ("B","F","T","Unit","TB","TC","Two","Full","One","Known","UnitKnown"):
            a=hrow(tag,k)
            assert values(a,"questions edges peers unrelated")==["12,288","6,144","4,608","18,432"]
            assert int(a["correct"])-int(hrow(tag,"B")["correct"])==int(a["fixed"])-int(a["lost"])
            if tag=="g2" and k in ("B","F","T","Unit"):
                ab.append(line("U" if k=="Unit" else k,*values(a,"edits correct switch lost")))
            if tag=="g2":
                orig.append(line({"Unit":"U","UnitKnown":"U 참 행","Known":"T 참 행"}.get(k,k),
                    *values(a,"edits correct switch fixed lost vs_F_fix vs_F_lose"),
                    f"{float(a['unique_prompts']):.2f}"))
        for comp,metric,what in (("T-F","edits","T와 F · 성공"),("T-F","correct","T와 F · 정답"),
            ("T-F","switch","T와 F · 전환"),("T-TB","edits","T와 TB"),("T-TC","edits","T와 TC"),
            ("T-Mean56","edits","T와 56개 평균"),("T-Two","edits","T와 Two"),
            ("T-Unit","edits","T와 U")):
            z=hp(tag,comp,metric)
            assert int(z["histories"])==96
            if tag=="g2":
                compare.append(line(what,signed(z["pp"]),interval(z),signed(z["bank0"]),
                              signed(z["bank1"]),signed(z["order0"]),signed(z["order1"])))
                if metric=="edits" and comp=="T-F":
                    put("GainT",signed(z["pp"]))
                    put("GainRange",interval(z))
        s=one("orbit_"+tag+"_trace_counts",group="all",code="ab",rule=1,method="M")
        assert int(s["after"])-int(s["before"])==int(s["born"])-int(s["removed"])
        assert int(s["lost"])==sum(int(s[k]) for k in ("own_color","first_color","other_color"))
        if tag=="g2":
            for suffix,k in [("Added","born"),("Clamped","born_also_direct"),("Lost","lost"),("Own","own_color"),
                             ("Basic","before"),("After","after"),("Clean","born_clean")]:
                put("H"+suffix,number(s[k]))
        control.append(line(label,*values(s,"before after born removed born_clean born_also_direct fixed lost own_color first_color")))
        for k,measure,desc in (("M","first_switch","M 전환"),("F","edits","F 성공"),("T","edits","T 성공")):
            r=[int(hrow(tag,k+v)[measure]) for v in ("_direct","_attn","_mlp","")]
            z=hp(tag,k+"_interaction",measure)
            assert sum([r[3],-r[2],-r[1],r[0]])==float(z["delta"])
            paths.append(line(label,desc,*(number(x) for x in r),signed(z["pp"]),interval(z)))
        if tag=="g2":
            m=hp(tag,"M-B","first_switch")
            put("HDelta",signed(m["pp"]))
            put("HRange",interval(m))
            put("HInt",signed(hp(tag,"M_interaction","first_switch")["pp"]))
    put("HCompare","\n".join(compare))
    put("HTrace","\n".join(control))
    put("HPath","\n".join(paths))
    put("HTasks","\n".join(scope))
    put("HTop","\n".join(ab))
    put("HMethods","\n".join(orig))


def matched(put):
    loss,rule,ab=[],[],[]
    for tag,label in MODELS:
        stem="rescue_"+tag
        for k in ("F","T","S"):
            row=one(stem+"_summary",method=k,code="ab",rule=1)
            end=lambda g:one(stem+"_endpoints",group=g,method=k)
            born=one(stem+"_pairs",group="born_clean",method=k)
            assert int(born["n"])==sum(int(born[j]) for j in ["both","stable_wrong","switch"])
            assert int(row["correct"])-int(hrow(tag,"F")["correct"])==int(row["vs_F_fix"])-int(row["vs_F_lose"])
            loss.append(line(label,k,*values(born,"n both stable_wrong switch"),
                              number(end("10")["right"])+"/"+number(end("10")["n"]),
                              number(end("11")["wrong"])+"/"+number(end("11")["n"]),
                              *values(row,"vs_F_fix vs_F_lose edits")))
        for k in ("F","T","Known","Unit","UnitKnown"):
            a=hrow(tag,k)
            b=one("orbit_"+tag+"_responsiveness",method=k,code="ab",rule=1,group="all")
            assert int(a["correct"])==int(a["right_hit"])+int(a["right_miss"])
            assert int(a["own_both"])==int(b["both_good"])
            name={"Known":"T 참 행","UnitKnown":"U 참 행","Unit":"U"}.get(k,k)
            rule.append(line(label,name,*values(a,"hits right_hit right_miss correct"),
                                *values(b,"both_good constant inverse other")))
        for k in ("F","Unit","J","JKnown"):
            t=one("combine_"+tag+"_summary",method=k,code="ab",rule=1)
            ab.append(line(label,{"Unit":"U","JKnown":"J 참 행"}.get(k,k),*values(t,"edits correct lost switch right_hit right_miss")))
    put("HMended","\n".join(loss))
    put("HQuestion","\n".join(rule))
    put("HShort","\n".join(ab))


def mechanism(put):
    details,route=[],[]
    for tag,label in MODELS:
        stem="later_"+tag
        def pair(k,metric="first_switch"):
            return one(stem+"_paired",contrast=k,metric=metric)
        def total(k):
            return one(stem+"_summary",group="all",method=k)
        for k in ("M","MP","MW","MD"):
            a=total(k)
            t=one(stem+"_pairs",group="all",part="born_clean",method=k)
            group=lambda part:one(stem+"_endpoints",group="all",part=part,method=k)
            b,c=group("10"),group("11")
            lost=int(c["n"])-int(c["right"])
            assert lost+int(b["n"])-int(b["right"])==int(a["lost"])
            assert int(a["correct"])-int(total("B")["correct"])==int(a["fixed"])-int(a["lost"])
            details.append(line(label,k,*values(a,"first_switch edits correct"),number(t["both"])+"/"+number(t["n"]),
                                number(b["right"])+"/"+number(b["n"]),number(lost)+"/"+number(c["n"])))
        for arm,prefix in (("F",""),("T","T")):
            alt=prefix+"Last"
            start=pair(arm+"-"+alt,"edits")
            end=pair(prefix+"F0-"+alt+"0","edits")
            gap=pair(arm+"-"+alt+"_reduction","edits")
            assert abs(float(start["pp"])-float(end["pp"])-float(gap["pp"]))<1e-6
            route.append(line(label,arm,*(number(total(k)["edits"]) for k in
                (arm,alt,prefix+"Equal",prefix+"Head",prefix+"F0",alt+"0")),
                signed(gap["pp"]),interval(gap)))
        if tag=="g2":
            for k,name in (("MD-M","Combined"),("MP-MW","ByValue"),("MP_avg","ValuePart"),("MW_avg","WeightPart")):
                r=pair(k)
                put(name,signed(r["pp"]))
                if name in {"Combined","ByValue"}:
                    put(name+"Interval",interval(r))
            for key,field in (("LaterAfter","first_switch"),("LaterWin","edits")):
                put(key,number(total("MD")[field]))
            put("MidWin",number(total("M")["edits"]))
            put("WinInterval",interval(pair("MD-M","edits")))
            z={r["b_z_k_m"]:int(r["n"]) for r in select(stem+"_profiles",group="all")}
            assert len(z)==16 and sum(z.values())==4608
            s=one("orbit_g2_trace_counts",group="all",code="ab",rule=1,method="M")
            assert sum(z[k] for k in ("0001","0011","0101","0111"))==int(s["born"])
            for key,code in [("OnlyDelta","0101"),("OnlyShared","0011"),("ByBoth","0111"),("NeedBoth","0001")]:
                put(key,number(z[code]))
            for key,k in (("StartGap","F-Last"),("EndGap","F0-Last0"),("SameMargin","T-TEqual")):
                z=pair(k,"edits")
                put(key,interval(z) if key=="SameMargin" else signed(z["pp"]))
    put("LaterRows","\n".join(details))
    put("RouteRows","\n".join(route))


def direct(put):
    checks=[]
    for tag,label in MODELS:
        for batch in (16,1):
            a=one("online_"+tag+"_summary",batch=batch)
            n=12288 if batch==16 else 48
            assert int(a["n"])==n and int(a["sha"])==n
            if batch==16:
                assert all(int(a[k])==n for k in "position first set_exact f t s original_logits pooled_logits".split())
                assert all(int(a["same_"+k])==n*3 for k in ("anchor","first","logits"))
                assert float(a["max_t"])==0
            checks.append(line(label,batch,*values(a,"n position set_exact f t s"),f"{float(a['max_t']):.5f}"))
        bad,=select("online_"+tag+"_differences",mismatch=1)
        assert int(bad["batch"])==1 and bad["index"]=="50" and bad["q"]=="1"
        assert (bad["order"],bad["state"])==(("0","3") if tag=="g2" else ("1","4"))
        selected={a["batch"]:a for a in p.read_csv(p.OUT/("online_"+tag+".csv"))
                  if all(a[k]==bad[k] for k in ["index","order","q","state"])}
        assert set(selected)=={"1","16"}
        for batch,name in (("16","Batch"),("1","Single")):
            a=selected[batch]
            y=[sum(float(a[f"v{v}_{j}"]) for v in range(3))/3 for j in range(8)]
            assert y.index(max(y))==int(a["T"])
            if tag=="g2":
                assert a["original_anchor"]=="3" and a["T"]==("0" if batch=="16" else "4")
                put(name+"Gap","$"+f"{y[0]-y[4]:+.4f}"+"$")
            else:
                assert a["T"]=="0" and a["original_anchor"]==("1" if batch=="16" else "0")
    put("DirectRows","\n".join(checks))


def jrow(tag,k,d="color",code="ab",rule=1):
    return one("blend_"+tag+"_summary",domain=d,code=code,rule=rule,group="all",method=k)


def jc(base,metric="edits",d="color",tag="g2",code="ab",rule=1):
    return one("blend_"+tag+"_paired",domain=d,code=code,rule=rule,
               contrast="J-"+base,metric=metric)


def axis(z):
    """Small interval plot. All estimates are oriented so that gains are positive."""
    lo,mid,hi=z
    assert -5<=lo<=mid<=hi<=35
    a,b,c=[(k+5)*1.2 for k in z]
    return "\\spanCI{%.3f}{%.3f}{%.3f}"%(a,b,c-a)


def fusion(put):
    rows_top,extra,bars=[],[],[]
    for k in ("B","F","Unit","BU","CU","J"):
        a=jrow("g2",k)
        assert values(a,"questions edges unrelated")==["12,288","6,144","18,432"]
        assert int(a["correct"])-int(jrow("g2","B")["correct"])==int(a["fixed"])-int(a["lost"])
        show={"Unit":"U"}.get(k,k)
        rows_top.append(line(show,*values(a,"edits correct switch lost")))
    put("JTop","\n".join(rows_top))
    for k in ("B","F","T","Unit","BU","CU","J","Unit2","Norm","Prob","J2","J3","JKnown"):
        a=jrow("g2",k)
        opt=select("blend_g2_near",domain="color",code="ab",rule=1,method=k)
        limits="--"
        if opt:
            r,=opt
            assert int(r["edits_low"])<=int(a["edits"])<=int(r["edits_high"])
            limits=number(r["edits_low"])+"--"+number(r["edits_high"])
        extra.append(line({"Unit":"U","Unit2":"U2","JKnown":"J 참 행"}.get(k,k),
                         *values(a,"edits correct switch fixed lost"),limits))
    put("JExtra","\n".join(extra))
    comparisons=(("F","edits","F 대비 성공"),("Unit","edits","U 대비 성공"),
                 ("F","correct","F 대비 정답"),("Unit","correct","U 대비 정답"),
                 ("F","switch","F 대비 전환 감소"),("Unit","lost","U 대비 손상 감소"),
                 ("BU","edits","BU 대비 성공"),("CU","edits","CU 대비 성공"))
    for k,metric,label in comparisons:
        z=jc(k,metric)
        r=-1 if metric in ("switch","lost") else 1
        def point(a):
            return r*float(z[a])
        assert point("delta")==r*(int(jrow("g2","J")[metric])-int(jrow("g2",k)[metric]))
        lo,hi=sorted((point("low"),point("high")))
        a,b=sorted((point("cycle_low"),point("cycle_high")))
        assert min(lo,a)>0
        bars.append(line(label,axis((lo,point("pp"),hi)),signed(point("pp")),
                    interval(dict(low=lo,high=hi)),interval(dict(low=a,high=b))))
    put("JIntervals","\n".join(bars))
    for k,n in (("Unit","OverShort"),("BU","OverBasic"),("CU","OverPoint")):
        z=jc(k)
        put(n,signed(z["pp"]))
        if k=="Unit":
            put("ShortRange",interval(z))
    for k,n in (("edits","JEdits"),("lost","JLost"),("switch","JSwitch"),("correct","JCorrect"),
                ("fix_Unit","JFixU"),("lose_Unit","JLoseU")):
        put(n,number(jrow("g2","J")[k]))
    for key,k,relative in (("JBenefit","edits","Unit"),("JSaved","lost","Unit"),
                           ("JSwitchCost","switch","Unit"),("JCost","lost","F")):
        put(key,number(abs(float(jc(relative,k)["delta"]))))
    put("JRate",frac(jrow("g2","J")["edits"],6144))
    put("UnitRate",frac(jrow("g2","Unit")["edits"],6144))
    put("ULost",number(jrow("g2","Unit")["lost"]))
    put("USwitch",number(jrow("g2","Unit")["switch"]))
    put("OrigRate",frac(hrow("g2","B")["correct"],12288))
    for d,name in (("location","Room"),("color","Color")):
        f,j=[jrow("g2",k,d) for k in ("F","J")]
        a,b=[int(j[v])-int(f[v]) for v in ("right_hit","right_miss")]
        assert a+b==int(j["correct"])-int(f["correct"])
        for k,x in (("Right",a),("Wrong",b),("Net",a+b)):
            put(name+k,"$"+f"{x:+,d}"+"$")
    put("RoomRate",signed(jc("F","correct","location")["pp"]))
    put("RoomCI",interval(jc("F","correct","location")))


def transfer(put):
    tests,breaks=[],[]
    for tag,name in MODELS:
        r=json.loads((p.OUT/("blend_"+tag+"_check.json")).read_bytes())
        assert r["checks"]["verified"]==98304 and r["reps"]==20000 and len(r["results"])==8
        for d,topic in (("color","색"),("location","장소")):
            for code,rule,description in CONDITIONS:
                y,=[v for v in r["results"] if (v["domain"],v["code"],v["rule"])==(d,code,rule)]
                b,f,u,j=[jrow(tag,k,d,code,rule) for k in ("B","F","Unit","J")]
                assert int(j["correct"])==int(j["right_hit"])+int(j["right_miss"])
                assert int(j["correct"])-int(u["correct"])==int(j["fix_Unit"])-int(j["lose_Unit"])
                tests.append(line(name,topic,description,*(number(z["edits"]) for z in (b,f,u,j)),
                    *values(j,"correct lost switch"),sign(y["joint"]),sign(y["extra_joint"])))
                if code=="ab" and rule==1:
                    breaks.append(line(name,topic,*values(j,"hit"),number(f["right_hit"]),number(j["right_hit"]),
                                      number(j["miss"]),number(f["right_miss"]),number(j["right_miss"]),
                                      number(jrow(tag,"JKnown",d)["edits"])))
        put("Pass"+name,str(sum(int(v["joint"]) for v in r["results"])))
        put("Extra"+name,str(sum(int(v["extra_joint"]) for v in r["results"])))
    f,j=[jrow("q15",k) for k in ("F","J")]
    put("QRight",number(j["hit"]))
    put("QWrong",number(j["miss"]))
    put("QBefore",number(f["edits"]))
    put("QSuccess",number(j["edits"]))
    put("QHitNet",number(int(j["right_hit"])-int(f["right_hit"])))
    put("QFall",number(int(f["right_miss"])-int(j["right_miss"])))
    assert int(j["right_hit"])>int(f["right_hit"]) and int(f["right_miss"])>int(j["right_miss"])
    put("JTransfer","\n".join(tests))
    put("JPositions","\n".join(breaks))
