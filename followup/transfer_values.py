"""Generate paper tables from the frozen outputs, including the worked example."""
import re

import panel as p
from transfer_rows import data,one,rows


TAGS={"g2":"Granite","q15":"Qwen"}
DOMAINS={"color":"색","location":"장소"}
CELLS=[(tag,domain,title+" "+task) for tag,title in TAGS.items() for domain,task in DOMAINS.items()]


def count(n):
    return format(int(n),",")


def diff(n):
    return "$"+format(int(n),"+,")+"$" if int(n) else "0"


def num(x,digits=2):
    x=float(x)
    s=format(x,f".{digits}f")
    if s.startswith("-") and float(s)==0:
        s=s[1:]
    return "$"+s+"$"


def average(v,field,n="units",digits=2):
    return num(float(v[field])/int(v[n]),digits)


def line(*args):
    return " & ".join(count(cell) if type(cell)==int else str(cell) for cell in args)+r" \\"


def add(put,key,items):
    assert len(items)>0 and len({r.count(" & ") for r in items})==1,key
    put(key,"%\n"+"\n".join(items)+"%\n")


def development(put):
    shift,bias,locators,hidden,donor=[],[],[],[],[]
    for tag,domain,label in CELLS:
        dev=dict(domain=domain,code="ab",rule=1)
        v=one("shift.damage",tag,**dev)
        n=int(v["hit_n"])
        assert int(v["miss_n"])+n==12288
        hit=int(v["hit_J"])-int(v["hit_F"])
        miss=int(v["miss_J"])-int(v["miss_F"])
        j=one("shift.summary",tag,**dev,method="raw_J")
        f=one("shift.summary",tag,**dev,method="F")
        assert int(j["correct"])-int(f["correct"])==hit+miss
        shift.append(line(label,n,diff(hit),diff(miss),diff(hit+miss)))
        if tag=="g2" and domain=="location":
            assert (hit,miss,int(f["edits"]),int(j["edits"]))==(296,-623,1401,1448)
        raw=one("shift.routing",tag,**dev,selector="raw")
        center=one("shift.routing",tag,**dev,selector="center")
        assign=one("shift.routing",tag,**dev,selector="assign")
        assert int(raw["hits"])==n
        phase=one("mapprobe.phases",tag,domain=domain,form="native",term="last")
        pct=float(phase["common"])*100/float(phase["total"])
        bias.append(line(label,int(raw["all_same"]),int(raw["choice0"]),n,int(center["hits"]),
                         int(assign["hits"]),f"{pct:.1f}"+r"\%"))
        unit=one("shift.unit",tag,domain=domain,code="ab")
        assert (int(unit["items"]),int(unit["sign_correct"]))==(768,768)
        assert int(unit["pair_1"])==[676,459,12,28][len(shift)-1]
        if tag=="q15" and domain=="color":
            assert int(unit["proposed_1"])==756
        base=one("signal.summary",tag,domain=domain,variant="was_is")
        assert int(base["units"])==192
        depths=[20,30,36,40] if tag=="g2" else [14,21,25,28]
        for i,depth in enumerate(depths):
            def at(k):
                q=one("signal.residual",tag,domain=domain,depth=depth,edit=k)
                assert int(q["units"])==192
                expected=1 if k=="erase" else 2
                assert abs(float(q["requested"])/float(q["start"])-expected)<1.e-6
                return q
            e,r,t,o=map(at,("erase","invert","roll","donor"))
            name=label if not i else ""
            pair=lambda z: z["raw"]+" / "+z["cross"]
            hidden.append(line(name,depth,average(e,"d"),average(r,"d"),average(t,"d"),average(o,"d"),
                               pair(r),pair(t),pair(o)))
        dv,rv=[one("signal.donor",tag,domain=domain,depth=depths[2],edit=k) for k in ("donor","roll")]
        assert int(dv["n"])==int(rv["n"])==768
        donor.append(line(label,average(base,"a"),average(base,"d"),pair(base),depths[2],
                          int(dv["cross_donor_other"]),int(rv["cross_donor_other"])))
    for tag,model in TAGS.items():
        for name,kind in (("R","old"),("L","last_label"),("N","all")):
            x=one("mapprobe.screen",tag,kind=kind,form="native")
            assert x["total"]=="1536"
            if name=="N":
                assert (x["query"],x["key"],x["color"],x["location"])==("noun","colon","1536","1536")
            locators.append(line(model if name=="R" else "",name,
                                 "이름 → 콜론" if name=="N" else "끝 → 표지",
                                 x["layer"]+", "+x["head"],int(x["color"]),int(x["location"])))
    for key,items in (("DevPairRows",shift),("CommonRows",bias),("HeadRows",locators),
                      ("HiddenRows",hidden),("OtherRows",donor)):
        add(put,key,items)


def example(put):
    from transfer_case import case
    worked(put,case("q15/color/0/0/ABBB"))


def worked(put,c):
    assert list(c["candidates"])==p.PALETTE
    assert c["decision_order"]==["bed","passport","calculator","gift"]
    assert c["question"]=="calculator" and c["gold"]=="blue"
    idx=c["picked"]
    assert (idx["R"]["object"],idx["N"]["object"])==("bed","calculator")
    assert [c["answers"][k] for k in ("B","J","R_U","R_X","N_U","N_X")]==[
        "blue","brown","brown","brown","red","blue"]
    answers=c["edit"]
    assert answers["order"]==["calculator","passport","gift","bed"]
    assert answers["gold"]=="blue green yellow brown red green yellow brown".split()
    assert c["prefix"]=="The final color is"
    text=idx["N"]["texts"][0]
    assert text=="\n".join(c["body"].splitlines()[i] for i in (0,1,2,6,12,14))
    assert not re.search(r"[%_#{}&\\$]",text)
    put("ShortPrompt",text.replace("\n","\\\\\n"))
    en="bed passport calculator gift".split()
    ko="침대 여권 계산기 선물".split()
    color=dict(zip(p.PALETTE,"빨강 파랑 초록 노랑 검정 흰색 갈색 회색".split(),strict=True))
    body=c["body"].splitlines()
    table=[]
    for j,x in enumerate(en):
        def value(role):
            t,=[v for v in body if f"The {role} color of the {x} " in v]
            return color[t[:-1].split()[-1]]
        def score(k,highlight):
            z=num(idx[k]["scores"][j])
            return "\\"+highlight+"{"+z+"}" if j==idx[k]["position"] else z
        marker=body[j+10]
        assert marker.startswith("Change for the "+x+": ")
        table.append(line(ko[j],value("original")+"/"+value("proposed"),marker[-2],score("R","bad"),score("N","good")))
    add(put,"CaseSelectors",table)
    z=idx["N"]["logits"]
    d=idx["N"]["contrast"]
    assert [num(v[0]-v[1],3) for v in z[:2]]==["$3.320$","$3.177$"]
    assert num(d[1],3)=="$1.022$"
    table=[]
    for word,values in zip(p.PALETTE,zip(*z,d,strict=True),strict=True):
        a,b,r,h,s=values
        assert abs((a-b-r+h)/4-s)<1e-9
        table.append(line(word,*(num(x,3) for x in values)))
    add(put,"TraceRows",table)
    table=[]
    for k,title,correct in (("B","원문 $B$",5),("J","기존 $J$",2),
                            ("N_U","$N_U$",7),("N_X","$N_X$",8)):
        v=answers["methods"][k]
        assert (v["correct"],v["switched"])==(correct,0)
        w=[color[a] for a in v["values"]]
        table.append(line(title,", ".join(w[:4]),", ".join(w[4:]),r"\good{8/8}" if correct==8 else f"{correct}/8"))
    add(put,"CaseAnswers",table)


def digits(row,*keys):
    return [int(row[k]) for k in keys]


def values(row,keys):
    return digits(row,*keys.split())


def rounded(x,n=1):
    v=float(x)
    s=f"{v:.{n}f}"
    if float(s)==0:
        s=f"{0:.{n}f}"
    return s


def bounds(row,prefix="",n=1):
    a,b=(float(row[prefix+s]) for s in ("low","high"))
    assert a<=b
    return "$["+rounded(a,n)+", "+rounded(b,n)+"]$"


def point(row):
    return num(row["pp"],1)+" "+bounds(row)


def collect(put,items):
    for name,items in items.items():
        add(put,name,items)


def cross(put,cells=CELLS):
    blocks={}
    def append(name,*args):
        blocks.setdefault(name,[]).append(line(*args))
    for tag,domain,label in cells:
        def obs(kind,code="ab",rule=1,**filter):
            return one("cross."+kind,tag,domain=domain,code=code,rule=rule,**filter)
        def all_methods(code="ab",rule=1):
            v={r["method"]:r for r in rows("cross.summary",tag,domain=domain,code=code,rule=rule)}
            assert len(v)==42
            for j in v.values():
                assert values(j,"questions edges unrelated")==[12288,6144,18432]
                assert int(j["correct"])+int(j["lost"])==int(v["B"]["correct"])+int(j["fixed"])
            return v
        def effect(contrast,metric="edits"):
            v=obs("intervals",contrast=contrast,metric=metric)
            assert int(v["histories"])==96
            return v
        methods=all_methods()
        def edits(names):
            return [int(methods[name]["edits"]) for name in names.split()]
        def correct(names):
            return [int(methods[name]["correct"]) for name in names.split()]
        dec=obs("decisions")
        assert dec["primary"]=="1"
        ok=all(float(effect("N_X-"+m,k)["low"])>0 for m in ("B","J") for k in ("edits","correct"))
        safe=all(int(methods["N_X"][k])<=int(methods["J"][k]) for k in ("lost","switch"))
        assert int(dec["meets"])==int(ok and safe)
        assert int(dec["factor_edits"])==int(all(float(effect("N_X-"+k)["low"])>0 for k in ("R_X","N_U")))
        append("MainEdits",label,*edits("B J R_X N_U N_X"))
        append("MainQuestions",label,*correct("B J N_X"),*values(methods["N_X"],"lost switch"))
        append("Components",label,*edits("R_U R_X N_U N_X"),
               *[point(effect(k)) for k in ("N_X-R_X","N_X-N_U","interaction")])
        for k,m in enumerate(("B","J")):
            e,a=effect("N_X-"+m),effect("N_X-"+m,"correct")
            for v,field in ((e,"edits"),(a,"correct")):
                assert float(v["delta"])==int(methods["N_X"][field])-int(methods[m][field])
            append("MainIntervals",label if not k else "",m,point(e),bounds(e,"cycle_"),
                   num(e["bank0"],1),num(e["bank1"],1),point(a),bounds(a,"cycle_"))
        for k,m in enumerate(("B","F","J","N_X")):
            v=methods[m]
            append("MainDetails",label if not k else "",m.replace("N_X","$N_X$"),
                   *values(v,"edits correct lost fixed switch own_both tokens"))
        err=obs("errors")
        loss=one("limits.loss",tag,domain=domain,code="ab",rule=1)
        assert digits(loss,"F","J")==correct("F J")
        assert int(loss["wrong_R_loss"])<=int(loss["J_loss"])
        right=int(loss["right_R_gain"])-int(loss["right_R_loss"])
        wrong=int(loss["wrong_R_gain"])-int(loss["wrong_R_loss"])
        assert right+wrong==int(loss["J"])-int(loss["F"])
        same=next(x for x in p.read_csv(p.OUT/"transfer_factor.csv")
                  if (x["tag"],x["domain"],x["group"])==(tag,domain,"same"))
        assert same["J"]==same["label_only"] and same["W_J"]==same["object_only"]
        append("FuseRows",label,int(loss["R_right"]),diff(right),diff(wrong),
               *values(loss,"wrong_R_loss wrong_R_own wrong_R_N_rescue wrong_R_W_rescue"),
               *values(same,"n J W_J"))
        append("ReaderSlots",label,*(int(obs("selection",reader=h+"_"+place)["hits"])
                 for h in ("R","N") for place in ("last_label","last_colon","noun_label","noun_colon")))
        append("Transfers",label,*(int(obs("selection",reader=k)["hits"]) for k in
                  ("R_last_label","L_last_label","N_last_label","N_noun_colon","P")),
               *values(err,"wrong_row_lost right_row_lost masked_fixed"))
        b=one("limits.boundary",tag,domain=domain,code="ab",rule=1)
        assert int(b["n"])==768 and int(b["both"])-int(b["pair_out"])==int(b["strict"])
        append("Threshold",label,num(b["abs_mid"]),num(b["gain"]),
               *values(b,"nonpositive positive_new strict"),num(b["X_gain"]),
               *values(b,"X_both X_pair_out X_strict"))
        if domain=="color":
            v=one("limits.joint",tag,code="ab",rule=1)
            append("JointRows",TAGS[tag],
                   *values(v,"both only_color only_location none color room_m_color_g color_m_room_g location"))
        central={v["method"]:v for v in rows("center.summary",tag,domain=domain,code="ab",rule=1)}
        for k in ("U","X"):
            for metric in ("correct","edits","lost","fixed","switch","tokens"):
                assert central[k][metric]==methods["N_"+k][metric]
        append("CalibrateRows",label,*(int(central[k]["edits"]) for k in
             ("U","dev_word","batch_word","dev_role","dev_main","local_mean","prob_X","X")))
        append("CalibrationDetail",label,*(int(central[k]["correct"]) for k in
             ("U","dev_word","batch_word","dev_role","dev_main","local_mean","prob_X","X")))
        append("Alternatives",label,*edits("N_flip N_rule N_double N_flip_both N_rule_both N_double_both N_X"))
        append("Structural",label,*edits("L_X P_X W_X first_X next_X N_mask_U N_mask_X N_full N_keep"))
        append("InputCost",label,*[int(methods[k]["tokens"]) for k in
                                   ("B","J","N_flip","N_X","W_X","P_X","N_keep")])
        for k,(code,r,title) in enumerate((("ab",1,"A 원래"),("ab",0,"A 제안"),
                                            ("ar",1,"승인 원래"),("ar",0,"승인 제안"))):
            mm=all_methods(code,r)
            z=mm["N_X"]
            append("Rules",label if not k else "",title,
                 *(int(mm[j]["edits"]) for j in ("B","J","N_U","N_flip","N_flip_both","N_X","N_mask_X")),
                 *values(z,"correct lost switch"))
    collect(put,blocks)


def threshold_plot(put,cells=CELLS):
    table=[]
    for tag,domain,label in cells:
        arm=one("limits.boundary",tag,domain=domain,code="ab",rule=1)
        n=int(arm["n"])
        below=int(arm["nonpositive"])
        above=int(arm["above"])
        between=n-above-below
        assert min(below,above,between)>=0 and n==768
        if not int(arm["tied"]):
            assert above==int(arm["both"])
        bar=r"\splitbar"+"".join("{"+f"{v*34/n:.4f}"+"}" for v in (below,between,above))
        table.append(line(label,bar,below,between,above))
    add(put,"ThresholdBars",table)
