"""Match quantitative prose in the primary manuscript to saved observations.

Tables and their page locations have separate checks. Each prose anchor is
intentionally unique. The explanatory text still requires scientific review.
"""
import json
import re
import transfer_compare
from transfer_rows import one, rows
import panel as p
from transfer_values import CELLS


def f(value):
    return f"{float(value):.2f}"


def quantitative(parts):
    seen=[]
    def check(page,key,*values,until=None):
        lines=parts[page+".tex"].decode("utf8").splitlines()
        line,=[s for s in lines if key in s]
        if until:
            assert until in line
            line=line.split(until,1)[0]
        # Keep repeated measurements and thousands separators distinct.
        line=re.sub(r"(?<=\d)--(?=\d)"," ",line)
        found=[m.replace(",","") for m in re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?",line)]
        expected=[str(int(x)) if isinstance(x,float) and x.is_integer() else str(x) for x in values]
        assert found==expected,(page,key,found,values)
        seen.append((page,key,found))

    dev={"code":"ab","rule":1}
    def select(table,i,**kw):
        tag,dom,_=CELLS[i]
        return one(table,tag,domain=dom,**kw)
    def common(table,i,**kw):
        return select(table,i,**dev,**kw)
    def edits(i,method):
        return int(common("cross.summary",i,method=method)["edits"])
    def gap(i,method):
        return f(100*(edits(i,"N_X")-edits(i,method))/6144)

    indices=range(4)
    bounds=[common("limits.boundary",i) for i in indices]
    caps=[int(select("limits.ceiling",i,reader="R")["hi_edits"]) for i in indices]
    result=[edits(i,"N_X") for i in indices]
    import transfer_witness
    cert=[x for x in transfer_witness.verified() if x["reader"]=="R"]
    assert [(x["model"],x["domain"]) for x in cert]==[(t,d) for t,d,_ in CELLS]
    assert [x["separate"] for x in cert]==caps
    shared_cap=cert[2]["global_max"]
    check("abstract","정답을 아는",6144,caps[2],shared_cap,768,bounds[0]["same_new"],bounds[1]["same_new"],
          96,min(result),max(result))

    v=common("shift.damage",1)
    h=int(v["hit_J"])-int(v["hit_F"])
    m=int(v["miss_F"])-int(v["miss_J"])
    check("method","장소에서는 맞는 행",h,m,common("shift.summary",1,method="F")["edits"],
          common("shift.summary",1,method="raw_J")["edits"])
    assert all(int(common("shift.damage",i)["miss_n"])>6144 for i in (2,3))
    u=[select("shift.unit",i,code="ab") for i in indices]
    check("method","주 조건에서 올바른 물건",96,768,*(x["pair_1"] for x in u),u[2]["proposed_1"])
    sites=[one("mapprobe.screen",tag,kind="all",form="native") for tag in ("g2","q15")]
    check("method","질의·키 위치 조합",24,16,0,*(x[k] for x in sites for k in ("layer","head")))

    check("outcome","주 판정을 통과",*(gap(i,"B") for i in indices),3)
    check("outcome","행만 고치거나",edits(2,"N_U"),gap(2,"R_X"),gap(2,"N_U"),gap(0,"R_X"),gap(1,"R_X"))
    assert edits(2,"R_X")==0
    assert all(common("cross.decisions",i)["meets"]=="1" for i in indices)
    assert all(common("cross.decisions",i)["factor_edits"]=="1" for i in (2,3))
    check("outcome","모든 이력에 한 표",caps[2],shared_cap)
    check("outcome","동시 상한보다",*(f(100*(result[i]-caps[i])/6144) for i in (2,0)),0)
    delta=select("limits.ceiling_intervals",0,measure="edits",contrast="N_X-R_cap")
    assert float(delta["low"])<=0<=float(delta["high"])
    check("outcome","제안이 계속 앞선",*(r["same_new"] for r in bounds[:2]),
          *(f(r[k]) for k in ("abs_mid","gain") for r in bounds[:2]),bounds[2]["positive_new"],0)
    assert all(x["X_both"]==x["n"]=="768" for x in bounds)
    check("outcome","두 후보만 구분",768,*(x["X_pair_out"] for x in bounds[2:]))
    check("outcome","같은 비용으로 두 설명",*(edits(i,"N_rule_both") for i in (2,3)))

    cheap=[common("cross.summary",i,method="W_X") for i in indices]
    assert cheap[0]["edits"]==cheap[1]["edits"]
    for i,r0 in enumerate(cheap):
        assert int(r0["edits"])>result[i] and int(r0["full"])==0
        assert int(r0["tokens"])<int(common("cross.summary",i,method="N_X")["tokens"])
    check("outcome","원문 추론을 생략",*(cheap[i]["edits"] for i in (0,2,3)))

    matched=transfer_compare.build()["correct"]
    z=matched["g2_location"]
    a=matched["interaction"]["J-B"]
    check("mechanism","정답률 이득은",z["J-B"]["delta"],-z["J-F"]["delta"],z["W_J-F"]["delta"],
          *(f(matched[tag+"_color-location"]["J-B"]["pp"]) for tag in ("g2","q15")),
          *(f(a[k]) for k in ("pp","low","high")))
    same,=[x for x in p.read_csv(p.OUT/"transfer_factor.csv") if
           (x["tag"],x["domain"],x["group"])==("q15","location","same")]
    check("mechanism","표지는 같은 경우",same["n"],same["J"],same["W_J"])
    def hits(i,reader):
        return common("cross.selection",i,reader=reader)["hits"]
    check("mechanism","질의만 이름으로",*(hits(i,k) for i in (2,0) for k in ("R_last_label","R_noun_label")),
          hits(2,"N_last_label"))
    n=select("bridge.readers",2,site="N")
    resp=select("bridge.response",2,baseline="B",method="N_flat")
    assert n["n"]==n["selected"]==resp["questions"] and resp["changed"]==resp["wrong_switch"]=="1"
    check("mechanism","콜론 위치는",96,int(n["n"])//(16*4),n["selected"],resp["strict"],1,2,1)
    def reduction(i):
        before,after=[select("bridge.summary",i,method=m) for m in ("B","R_flat")]
        assert before["questions"]==after["questions"]=="1536"
        return int(before["correct"])-int(after["correct"])
    assert all(reduction(i)==0 for i in (2,3))
    check("mechanism","표지 네 곳을 균등화하자",reduction(0),reduction(1))
    pairs={x["contrast"]:x for x in p.read_csv(p.OUT/"bridge_matched.csv")
           if x["operation"]=="R_flat_control" and x["metric"]=="correct"}
    check("bridge","모델별 집계 뒤의 비교",*(f(pairs[k][v]) for k in ("color","location","interaction")
          for v in ("change","low","high")))
    base=select("signal.summary",2,variant="was_is")
    swap,roll=[select("signal.residual",2,depth=25,edit=k) for k in ("invert","roll")]
    check("mechanism","마지막 토큰의 은닉",96,28,25,768,base["cross"],swap["cross"],base["raw"],
          swap["raw"],roll["cross"],roll["raw"])
    change=[select("fact.roles",i,method="subtract") for i in indices]
    assert all(r["old_lost"]==r["new_lost"]=="0" for r in change[:2])
    check("mechanism","두 값의 질의",*(r["old_fixed"] for r in change[:3]),change[2]["new_lost"],
          f(change[3]["a"]),f(change[3]["d"]))
    check("mechanism","네 답을 동시에",select("fact.offset",3,operator="base")["both_8_unit"],until="(부록 R)")
    def answer(i,k):
        a,b=[int(select("cue.summary",i,variant="native.was_is."+v)[k]) for v in ("answer","is")]
        return a-b
    assert "응답을 \\texttt{Answer" in parts["mechanism.tex"].decode("utf8")
    r=select("cue.rewrite",1,scenario="was_is.is",metric="raw_pair")
    check("mechanism","장소의 도입부",r["base"],r["code"],until="단위로")
    hand=select("swap.boundary",3,rule=1,arm="H")
    original=select("swap.boundary",3,rule=1,arm="base")
    both=[select("swap.boundary",i,rule=1,arm=arm) for i in (1,3) for arm in ("base","H")]
    check("mechanism","색에서 장소로 옮기자",answer(1,"raw"),answer(3,"raw"),-answer(3,"cross"),
          *(x["both"] for x in both),hand["u_up"],hand["short"])
    check("swap","Qwen 장소에서",hand["u_up"],hand["short"],hand["fixed"],hand["lost"],
          original["both"],hand["both"])
    item=select("latin.roles",3,role="temporary")
    check("discussion","임시 장소",item["n"],item["before"],item["after"],until="개로 줄었다")

    # Samples are selected for exposition. Recheck the individual unrounded
    # winner, not just the two displayed margins in the table.
    from transfer_case import case
    def triple(x):
        return f"{float(x):.3f}"
    def example(tag):
        x=case(tag+"/color/0/0/ABBB")["picked"]["N"]
        assert x["object"]=="calculator"
        scores=x["logits"]
        def best(z,t):
            data=list(z)
            data[0]-=t/2
            data[1]+=t/2
            return max(range(len(data)),key=data.__getitem__)
        assert [best(z,0) for z in scores[:2]]==[0,0]
        if tag=="g2":
            assert [best(z,10) for z in scores[:2]]==[1,0]
        else:
            assert [best(z,0) for z in scores]==[0,0,0,1]
            assert scores[0][0]-scores[0][1]>scores[1][0]-scores[1][1]
            assert max(range(8),key=x["contrast"].__getitem__)==1
            check("example","앞 세 열에서",1,1,4,triple(x["contrast"][1]),
                  *(triple(z[0]-z[1]) for z in scores[:2]))
        return [triple(z[0]-z[1]) for z in scores[:2]]
    check("scalar","부록 A의 계산기",*example("g2"),10,*example("q15"))
    check("locators","기존 헤드에서 질의",int(hits(2,"R_noun_label"))-int(hits(2,"R_last_label")),
          int(hits(2,"R_last_label"))-int(hits(2,"N_last_label")))
    misses=[]
    for i in (2,3):
        tag,dom,_=CELLS[i]
        wrong=[r for r in rows("limits.units",tag,domain=dom,code="ab",rule=1,order=1)
               if int(r["X_strict"])==0]
        misses.extend([len(wrong),len({r["index"] for r in wrong})])
    check("assignment","위 오류는",*(common("cross.errors",i)["masked_fixed"] for i in (2,3)),*misses)
    arm="native.was_is.answer"
    e=select("cue.gap",3,variant=arm)
    rivals={r["word"]:int(r["new"]) for r in rows("cue.rivals","q15",domain="location",variant=arm)}
    effects=[float(select("cue.gap_intervals",3,variant=arm,metric=k)["change"]) for k in ("h","R")]
    check("wording","사후 분석에서 부록",answer(3,"raw"),e["lost"],e["fixed"],
          triple(-effects[0]),triple(effects[1]),e["outside"],sum(rivals.values()),
          *(rivals[w] for w in ("hall","gym","office")))
    w=select("cue.rewrite",3,scenario="was_is.is",metric="cross")
    terms=[triple(one("cue.path","g2",scenario="was_is.is",metric="a",term=k)["change"])
           for k in ("native","wording","values","article")]
    check("framing","부록 I의",w["histories"],*(r[k] for k in ("base","code","fixed","lost")),
          *terms,w["base"],w["code"],48)

    def all_hits(tag,top):
        grid={}
        for r in rows("mapprobe.grid",tag,form="native"):
            key=r["query"],r["key"],int(r["layer"]),int(r["head"])
            sites=grid.setdefault(key,{})
            assert r["domain"] not in sites and r["total"]=="1536"
            sites[r["domain"]]=int(r["correct"])
        assert all(set(d)=={"color","location"} for d in grid.values())
        variants={k[:2] for k in grid}
        heads={k[2:] for k in grid}
        assert len(variants)==16 and len(grid)==len(variants)*len(heads)
        perfect=[k for k,d in grid.items() if min(d.values())==1536]
        targeted=[k for k in perfect if k[:2]==("noun","colon")]
        best=(top["query"],top["key"],int(top["layer"]),int(top["head"]))
        assert min(perfect)==best
        return len(heads),len(perfect),len(targeted)
    locations=[all_hits(tag,top) for tag,top in zip(("g2","q15"),sites,strict=True)]
    check("locators","각 조합에서",*(x[0] for x in locations))
    check("locators","두 과제에서 모두 완전한",*(x[1] for x in locations),*(x[2] for x in locations))

    overlaps=[]
    for i,(tag,domain,_) in enumerate(CELLS):
        spec=json.loads((p.OUT/f"fact_{tag}_spec.json").read_bytes())
        groups=spec["groups"][domain]["sites"]
        A,D,H=[set(map(tuple,groups[k])) for k in ("A","D","H")]
        assert len(A)==len(D)==4 and A|D==H
        overlaps.append(len(A&D))
        assert select("overlap.decisions",i,check="shared")["meets"]=="1"
        assert select("overlap.decisions",i,check="correction")["meets"]=="0"
    check("mechanism","양쪽 차집합에",min(overlaps),max(overlaps))

    # The main equal-input contrast is R-X, not the post-hoc R-Z losses.
    costs=[one("repeat.budget","q15",domain=dom,vocab="new",mode="single",
               metric="edits",term="total") for dom in ("color","location","color_minus_location")]
    assert float(costs[0]["low"])>0>float(costs[1]["high"]) and float(costs[2]["low"])>0
    category=dict(domain="location",scope="single")
    hurt=one("schedule.groups","q15",event="loss",**category)
    gain=one("schedule.groups","q15",event="gain",**category)
    assert all(int(hurt[j])==0 for j in ("other_row","new_opposite","new_outside"))
    assert int(gain["questions"])==0 and int(hurt["questions"])==16*int(hurt["groups"])
    size=one("schedule.summary","q15",method="Z",**category)["answers"]
    check("cost","사후에 장소에서",48,4,size,hurt["questions"],hurt["histories"],
          hurt["groups"],hurt["old_outside"],hurt["old_opposite"])

    def repeated(i,scope,method):
        return select("repeat.summary",i,mode=scope,method=method,vocab="new")
    for i in (2,3):
        current=repeated(i,"single","perm_join_X")
        assert current["edits"]==current["edges"]=="3072"
        for k in ("edits","correct"):
            assert int(repeated(i,"shared","perm_center_X")[k])<int(repeated(i,"shared","N_X")[k])
        for mode in ("single","shared"):
            effect=select("repeat.calibration_intervals",i,mode=mode,vocab="new",
                        left="X_four",right="max_four")
            assert float(effect["low"])>0
    check("discussion","네 질문이 필요",96,48,current["edges"],
          *(repeated(i,"shared","perm_join_X")["edits"] for i in (2,3)))
    best=select("repeat.calibrated",3,vocab="new",mode="single")
    assert int(best["main_four"])>int(best["max_four"])
    check("scalar","두 과제에서 모두 기준",best["units"],best["beyond"],best["missed"])
    def joint(i,method):
        return select("interaction.summary",i,scope="single",method=method)
    def added(i):
        a,b=joint(i,"joint_X"),joint(i,"N_X")
        assert int(a["loss_edits"])==int(a["loss_answers"])==0
        assert int(a["gain_edits"])==int(a["edits"])-int(b["edits"])
        assert int(a["wrong_off_row"])==int(b["wrong_off_row"])
        assert int(a["edits"])<int(joint(i,"N_mask_X")["edits"])
        d=select("interaction.decisions",i,scope="single")
        assert int(d["versus_X"])==int(d["sites_supported"])==int(i==2)
        assert int(d["versus_center"])==0
        return a["gain_edits"]
    check("mechanism","새 단어가 겹치지",added(2),added(3))
    for metric in ("edits","correct"):
        delta=select("interaction.intervals",3,scope="single",left="joint_X",right="N_X",metric=metric)
        assert float(delta["low"])==0
    check("internal","맞는 물건을 고른 뒤에도",
          *(joint(i,m)["wrong_on_row"] for i in (2,3) for m in ("N_X","joint_X")),0)
    # A tie in aggregate accuracy might mask different damaged questions.
    different=[]
    for dom in ("color","location"):
        y=list(rows("interaction.predictions","q15",scope="single",domain=dom))
        assert len(y)==96 and all(len(r["gold"])==64 for r in y)
        pairs=[(j,s,g) for r in y for j,s,g in zip(r["joint_X"],r["subtract_X"],r["gold"],strict=True)]
        assert all((j==g)==(s==g) for j,s,g in pairs)
        different.append(sum(j!=s for j,s,g in pairs))
        assert all(j!=g or m==g for r in y for j,m,g in zip(r["joint_X"],r["N_mask_X"],r["gold"],strict=True))
    assert not different[0]
    check("internal","사후에 차감",different[1])
    granite_predictions=list(rows("interaction.predictions","g2"))
    assert len(granite_predictions)==768
    assert all(r["joint_X"]==r["N_X"] for r in granite_predictions)
    example=cert[2]["example"]
    fixed=example["fixed"]
    assert example["requested"]==[["red","white"],["blue","gray"]]
    best_pair=max(map(sum,fixed.values()))
    check("ceiling","달걀의 색을 묻는데",*(x[0] for x in example["blocks"]),*example["free"],best_pair)
    def phrasing(i,method):
        return select("framing.summary",i,method=method)
    def ratio(i,arm):
        return select("framing.diagnostic",i,arm=arm)
    before,after=phrasing(1,"base_U"),phrasing(1,"both_U")
    original,patched,reworded,reverse=[ratio(1,k) for k in ("base","H_base","both","H_both")]
    assert int(before["edits"])+int(after["gain_edits"])-int(after["loss_edits"])==int(after["edits"])
    check("framing","행 선택부터",after["gain_edits"],after["loss_edits"],after["gain_answers"],after["loss_answers"])
    check("framing","비중을 받으면",*(v["raw_pair"] for v in (original,patched,reworded,reverse)))
    import framing_loss_recount as lost_ranks
    ranks=[r for t in ("q15","g2") for r in lost_ranks.audit(t)]
    assert len(ranks)==8
    loc,=[r for r in ranks if r["model"]=="q15" and r["domain"]=="location" and r["mode"]=="X"]
    assert loc["lost"]==loc["answers"]["outside"] and loc["cost"]==loc["edges"]["outside"]
    assert loc["ties"]==0
    keys=loc["unique"]["outside"]
    meter=loc["example"]
    assert meter["key"]==(0,0,0,"B") and meter["what"]=="timer"
    assert [meter[k] for k in ("target","opposite","winner")]==["hospital","market","school"]
    assert meter["d1"]>0 and meter["before"]>0>meter["after"]
    def third(value):
        return format(value,".3f")
    check("framing","사후 검산에서",loc["lost"],keys,keys-loc["also_weaker"],
          third(meter["before"]),third(meter["after"]),2,
          third(-loc["mean"]["half"]),third(-loc["mean"]["center"]))
    check("mechanism","새 어휘에서 장소",before["edits"],after["edits"],loc["lost"])
    return seen
