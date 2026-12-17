"""Generate intervention and generalization tables, offline from verified CSVs."""
import json

import panel as p
from transfer_values import CELLS,DOMAINS,TAGS,add,average,bounds,collect,count,line,num,one,rounded,rows,values


def gap(row,n=2):
    return num(row["change"],n)+" "+bounds(row,n=n)


def pair(row,x="edits",y="correct"):
    return count(row[x])+" / "+count(row[y])


def mark(value):
    assert value in (0,1,"0","1")
    return "충족" if int(value) else "미달"


def fact_sets(put,cells=CELLS):
    results=[]
    for tag,dom,label in cells:
        spec=json.loads((p.OUT/f"fact_{tag}_spec.json").read_bytes())["groups"][dom]["sites"]
        aa,dd=[set(map(tuple,spec[k])) for k in ("A","D")]
        assert len(aa)==len(dd)==4 and aa|dd==set(map(tuple,spec["H"]))
        def names(group):
            return r"\enspace ".join(f"({layer}, {head})" for layer,head in sorted(group))
        results.append(line(label,names(aa&dd),names(aa-dd),names(dd-aa)))
    add(put,"SharedHeads",results)


def attention(put,cells=CELLS):
    fact_sets(put,cells)
    uniform,values_table,main=[],[],[]
    for tag,dom,label in cells:
        def test(treatment,control,measure):
            return one("fact.intervals",tag,domain=dom,left=treatment,right=control,measure=measure)
        tt={r["method"]:r for r in rows("fact.summary",tag,domain=dom)}
        assert len(tt)==10 and all(int(z["units"])==768 for z in tt.values())
        pre,post=tt["base"],tt["subtract"]
        delta_a=test("A","A_control","a")
        delta_d=test("D","D_control","d")
        cond=one("fact.decisions",tag,domain=dom)
        main.append(line(label,average(pre,"a"),average(pre,"d"),num(delta_a["change"]),
                         num(delta_d["change"]),int(pre["raw_pair"]),int(post["raw_pair"])))
        uniform.append(line(label,gap(delta_a),gap(test("A","A_control","d")),
                             gap(test("D","D_control","a")),gap(delta_d)))
        for j,(k,title) in enumerate((("raw_pair","두 답"),("raw","개별"))):
            values_table.append(line(label if not j else "",title,
                *(int(tt[m][k]) for m in ("base","subtract","control","add","center","joint")),
                gap(test("subtract","base",k),1),mark(cond["joint_interval"]) if not j else ""))
        primary=[test("subtract",arm,k) for arm in ("base","control","add") for k in ("raw_pair","raw")]
        assert int(cond["joint_interval"])==all(float(v["low"])>0 for v in primary)
    collect(put,dict(FactMain=main,FactNeutral=uniform,FactCounts=values_table))


def verify_wording_text():
    arm="native.was_is.answer"
    for tag,gain,loss in [("g2",195,0),("q15",18,432)]:
        def sample(v):
            return one("cue.summary",tag,domain="location",variant=v)
        before,now=sample("native.was_is.is"),sample(arm)
        assert int(now["raw"])-int(before["raw"])==gain
        assert int(before["cross"])-int(now["cross"])==loss
        err=one("cue.gap",tag,domain="location",variant=arm)
        assert values(err,"fixed lost opposite")==[0,loss,0]
    assert values(err,"outside correct masked")==[438,1098,1536]
    for m,delta in (("h",-.108),("R",.170)):
        change=one("cue.gap_intervals","q15",domain="location",variant=arm,metric=m)
        assert round(float(change["change"]),3)==delta
    counts={r["word"]:int(r["new"]) for r in rows("cue.rivals","q15",domain="location",variant=arm)}
    assert sum(counts.values())==434 and [counts[w] for w in ("hall","gym","office")]==[162,128,72]
    v=one("cue.intervals","g2",domain="color",measure="a",test="native_is_was")
    assert [round(float(v[k]),2) for k in ("low","high")]==[-.23,.18]


def budget(put,fresh=True):
    items=[]
    for study,label,vocab,n in (("cross","V96","old",6144),("repeat","R48V","new",3072)):
        if not fresh and study=="repeat":
            continue
        for dom,task in DOMAINS.items():
            def part(term):
                return one(study+".budget","q15",vocab=vocab,domain=dom,mode="single",
                           term=term,metric="edits")
            total=part("total")
            order,rule=part("order"),part("rule")
            assert int(total["den"])==n
            assert abs(float(total["change"])-float(order["change"])-float(rule["change"]))<1.e-8
            assert int(total["R"])-int(total["X"])==int(total["gained_edits"])-int(total["lost_edits"])
            items.append(line(label+" "+task,*(int(total[m]) for m in ("X","Z","XV","R")),
                         num(order["change"]),num(rule["change"]),gap(total)))
    add(put,"MatchedCost",items)


def verify_overlap_text():
    for term,metrics in (("delta",[27.86]),("average_only",[19.10,16.06,22.18])):
        x=one("overlap.paired","q15",op="minus",source="selected",measure="raw_pair",term=term)
        assert [round(-float(x[k]),2) for k in ("change","high","low")[:len(metrics)]]==metrics
    for dom,observed in (("color",[.171,2.365]),("location",[.167,.274])):
        def value(key):
            x=one("overlap.motion","q15",domain=dom,method="minus_selected_2",measure=key)
            assert values(x,"color_heads location_heads")==[2,1]
            return round(float(x["change"]),3)
        assert [value(k) for k in ("moved","drop_a")]==observed


def wording(put,cells=CELLS):
    verify_wording_text()
    delta,nuance,result=[],[],[]
    for tag,dom,label in cells:
        def test(key,measure="a"):
            return one("cue.intervals",tag,domain=dom,test=key,measure=measure)
        def stat(key):
            z=one("cue.summary",tag,domain=dom,variant=key)
            assert int(z["units"])==384
            return z
        match=test("native_match")
        directions=[float(test("native_"+v)["change"]) for v in ("was_is","is_was")]
        assert abs(.5*(directions[0]-directions[1])-float(match["change"]))<1.e-8
        verdict=one("cue.decisions",tag,domain=dom,style="native")
        assert int(verdict["meets"])==(directions[0]>0>directions[1] and float(match["low"])>0)
        delta.append(line(label,*map(num,directions),gap(match),gap(test("same_verbs")),
                           num(test("native_match","d")["change"]),mark(verdict["meets"])))
        nuance.append(line(label,gap(test("plain_match")),gap(test("article_match")),
                            gap(test("article_minus_plain")),gap(test("answer_minus_native"))))
        for j,(arm,title) in enumerate((("native.was_is.is","원형"),("native.was_is.answer","Answer"),
                                       ("colon.none.answer","콜론 + Answer"))):
            v=stat(arm)
            result.append(line(label if not j else "",title,average(v,"a"),average(v,"d"),
                        *values(v,"raw raw_pair cross cross_mask")))
    collect(put,dict(CueDirection=delta,CueArticle=nuance,CueResponses=result))


def swap(put,tags=tuple(TAGS)):
    across,changes,summary=[],[],[]
    for tag in tags:
        label=TAGS[tag]
        def obs(key,metric="a"):
            return one("swap.effects",tag,pair=key,metric=metric)
        def test(key,kind):
            return one("swap.intervals",tag,pair=key,metric="a",measure=kind)
        def subgroup(arm,side):
            v=one("swap.summary",tag,pair="native",side=side,arm=arm)
            assert int(v["units"])==384
            return v
        for j,(k,task) in enumerate((("native","원형"),("answer","Answer"),("plain","공통"),
                ("article","공통 + the"),("match_color","색 일치"),("match_location","장소 일치"))):
            v=obs(k)
            assert abs(float(v["H_moved"])+float(v["H_residual"])-float(v["delta"]))<1.e-8
            assert abs(float(v["H_moved"])-float(v["control_moved"])-float(v["versus_control"]))<1.e-8
            ok=one("swap.decisions",tag,pair=k)
            flag=mark(ok["meets"]) if int(ok["direction_allowed"]) else "전제 미달"
            across.append(line(label if j==0 else "",task,num(v["delta"]),gap(test(k,"H_moved")),
                       num(v["control_moved"]),gap(test(k,"versus_control")),flag))
        v=obs("native")
        summary.append(line(label,gap(test("native","delta")),num(v["H_forward"]),
            num(v["H_reverse"]),num(v["H_swapped"]),num(v["H_residual"]),num(obs("native","d")["H_moved"])))
        for j,(side,name) in enumerate((("T","장소"),("S","색"))):
            start=subgroup("base",side)
            end=subgroup("H",side)
            ref=subgroup("control",side)
            assert int(start["raw"])+int(end["fixed"])-int(end["lost"])==int(end["raw"])
            bound=one("swap.boundary",tag,domain="location" if side=="T" else "color",arm="H",rule=1)
            assert int(bound["both"])==int(end["raw_pair"])
            assert int(bound["fixed"])-int(bound["lost"])==int(end["raw_pair"])-int(start["raw_pair"])
            changes.append(line(label if not j else "",name,int(start["raw"]),int(end["raw"]),int(ref["raw"]),
                            *values(end,"fixed lost"),int(start["raw_pair"]),int(end["raw_pair"]),
                            *values(bound,"u_up short fixed lost")))
    collect(put,dict(SwapEffects=across,SwapChanges=changes,SwapMechanism=summary))


def bridge(put,cells=CELLS):
    readers,control,terms=[],[],[]
    for tag,dom,label in cells:
        vals={r["method"]:r for r in rows("bridge.summary",tag,domain=dom)}
        assert all(values(v,"questions edges unrelated")==[1536,768,2304] for v in vals.values())
        def who(site):
            return one("bridge.readers",tag,domain=dom,site=site)
        def test(x,metric="correct"):
            return one("bridge.intervals",tag,domain=dom,contrast=x,metric=metric)
        def scaled(contrast):
            # Report role effects in thousandths, including the bounds.
            raw=test(contrast,"margin")
            x={k:1000*float(raw[k]) for k in ("change","low","high")}
            decimals=1 if min(map(abs,x.values()))>=10 else 2
            while decimals<6 and any(v and round(v,decimals)==0 for v in x.values()):
                decimals+=1
            return gap(x,decimals)
        sensitivity=one("bridge.response",tag,domain=dom,baseline="B",method="N_flat")
        stable,changed=values(sensitivity,"strict changed")
        assert stable+changed<=1536 and changed==int(vals["N_flat"]["changed"])
        readers.append(line(label,int(who("R")["selected"]),int(who("R_center")["selected"]),
            int(who("N")["selected"]),num(100*float(who("N")["mass"]),3),
            *[int(vals[k]["correct"]) for k in ("B","R_center","R_route","N_flat","N_own","N_next")],stable,changed))
        for j,site in enumerate(("N","R")):
            flat,route="B-"+site+"_flat",site+"_own-"+site+"_next"
            control.append(line(label if not j else "",site,
                    scaled(flat),scaled(site+"_flat_control"),
                    scaled(route),scaled(site+"_destination_control"),
                    num(test(flat)["change"],1),num(test(route)["change"],1)))
        for j,(metric,title) in enumerate((("edits","변경"),("correct","개별"))):
            terms.append(line(label if not j else "",title,
                    *[int(vals[m][metric]) for m in ("F_R","F_N","NF_R","NF_N","NC_N","N_U","N_X")],
                    gap(test("N_X-NF_N",metric),1)))
    collect(put,dict(BridgeReaders=readers,BridgeEffects=control,BridgeFusion=terms))


def three(put,cells=CELLS):
    gains,detail,components,main=[],[],[],[]
    for tag,dom,label in cells:
        for j,form in enumerate(("same","alias")):
            kw=dict(domain=dom,form=form)
            methods={v["method"]:v for v in rows("three.summary",tag,**kw)}
            latin={v["method"]:v for v in rows("latin.summary",tag,**kw)}
            assert len(methods)==11 and len(latin)==6
            def test(k,metric="edits"):
                return one("three.intervals",tag,contrast="I-"+k,measure=metric,**kw)
            def edits(names):
                return [int(methods[m]["edits"]) for m in names.split()]
            y=methods["I"]
            assert values(y,"questions edges triples unrelated")==[23328,23328,7776,46656]
            for k,m in (("I","I"),("same_center","P")):
                for v in ("correct","edits","own_all","switch","lost"):
                    assert methods[k][v]==latin[m][v]
            title=label if j==0 else ""
            name="공유" if j==0 else "치환"
            ok=one("three.decisions",tag,**kw)
            assert int(ok["meets"])==all(float(test(k,m)["low"])>0 for k in ("U","B") for m in ("edits","correct"))
            gains.append(line(title,name,*edits("B U label rule same I W_I mask_I"),mark(ok["meets"])))
            detail.append(line(title,name,*values(y,"correct own_all lost switch"),
                       gap(test("B"),1),gap(test("U"),1),gap(test("U","correct"),1)))
            e=one("latin.energy",tag,**kw)
            q=one("latin.diagnostic",tag,**kw)
            assert int(q["n"])==23328 and int(q["Q_literal_correct"])<=7776
            p=latin["P"]
            assert int(p["correct"])-int(y["correct"])==int(q["P_wins"])-int(q["I_wins"])
            ci=one("latin.intervals",tag,contrast="I-P",metric="edits",**kw)
            components.append(line(title,name,rounded(100*float(e["P_fraction"])),
                  *[int(latin[m]["edits"]) for m in ("I","P","Q","P18","mask_P")],
                  *values(q,"P_wins I_wins"),gap(ci,1)))
            if not j:
                main.append(line(label,*edits("B U I same_center"),int(y["correct"])))
    collect(put,dict(ThreeEdit=gains,ThreeDetail=detail,Diagonal=components,ThreeMain=main))


def binary(put,cells=CELLS):
    joint,orders=[],[]
    for tag,dom,label in cells:
        kw=dict(domain=dom,code="ab",rule=1)
        src={z["method"]:z for z in rows("allocation2.summary",tag,**kw)}
        assert len(src)==20
        ref=src["ind_open_X"]
        trial=src["perm_join_X"]
        tests=[one("allocation2.intervals",tag,measure=m,**kw) for m in ("edits","correct")]
        for field,ci in zip(("edits","correct"),tests,strict=True):
            assert float(ci["delta"])==int(trial[field])-int(ref[field])
        joint.append(line(label,*(int(src[k]["edits"]) for k in
            "ind_open_X perm_open_X ind_top_X ind_join_X perm_join_U perm_join_X".split()),
            *values(trial,"correct exact_set"),gap(tests[0],1)))
        def recover(order):
            result=0
            groups=list(rows("cross.predictions",tag,order=order,**kw))
            assert len(groups)==96
            for row in groups:
                # Candidates of distinct objects are disjoint. If the restricted
                # version is right, N must have selected the correct row.
                result+=sum(a==b!=c for a,b,c in zip(row["gold"],row["N_mask_X"],row["N_X"],strict=True))
            return result
        orders_at=[recover(v) for v in (0,1)]
        assert sum(orders_at)==int(one("cross.errors",tag,**kw)["masked_fixed"])
        if tag=="q15":
            assert orders_at==[0,192 if dom=="color" else 24]
        second=one("allocation2.summary",tag,domain=dom,code="ar",rule=1,method="perm_join_X")
        orders.append(line(label,*orders_at,*values(trial,"recovered damaged lost switch"),
                           gap(tests[1],1),*values(second,"edits correct miss_order")))
    collect(put,dict(AssignBinary=joint,AssignOrder=orders))


def ternary(put,cells=CELLS):
    table=[]
    for tag,dom,label in cells:
        for j,form in enumerate(("same","alias")):
            kw=dict(domain=dom,form=form)
            src={z["method"]:z for z in rows("allocation3.summary",tag,**kw)}
            assert len(src)==30
            e=one("allocation3.intervals",tag,measure="edits",**kw)
            trial=src["perm_join_I"]
            assert int(trial["edits"])-int(src["ind_open_I"]["edits"])==float(e["delta"])
            table.append(line(label if not j else "","원형" if not j else "치환",
                 *(int(src[k]["edits"]) for k in
                       "ind_open_I perm_open_I ind_top_I perm_join_I perm_join_P".split()),
                 *values(trial,"exact_set correct damaged"),gap(e,1)))
    add(put,"AssignThree",table)


def allocation(put,cells=CELLS):
    binary(put,cells)
    ternary(put,cells)


def repeated(put,cells=CELLS):
    tables,changes,order=[],[],[]
    for tag,dom,label in cells:
        for j,(vocab,mode,title) in enumerate((("old","single","기존"),("old","shared","기존 중복"),
                                                ("new","single","교체"),("new","shared","교체 중복"))):
            kw=dict(domain=dom,vocab=vocab,mode=mode)
            src={z["method"]:z for z in rows("repeat.summary",tag,**kw)}
            assert len(src)==17
            def test(k,metric="edits"):
                return one("repeat.intervals",tag,contrast=k,metric=metric,**kw)
            def change(k):
                return gap(test(k),1)
            assert values(src["B"],"edges questions unrelated")==[3072,6144,9216]
            if mode=="shared":
                assert int(src["perm_join_X"]["edits"])<=1920
            tables.append(line(label if not j else "",title,*(int(src[k]["edits"]) for k in
                   "B N_U N_X perm_open_X perm_join_X perm_center_X perm_low_X perm_mask_X W_mask_X".split())))
            if vocab!="new":
                continue
            single=mode=="single"
            check="new_words" if single else "allow_repeats"
            flag=one("repeat.decisions",tag,domain=dom,check=check)
            method="perm_join_X" if single else "perm_center_X"
            x=src[method]
            v=method+"-N_X"
            changes.append(line(label if single else "","단독" if single else "중복",
                "일대일" if single else "$C$",*values(x,"correct lost switch"),change(v),gap(test(v,"correct"),1),
                "–" if single else change(method+"-perm_join_X"),mark(flag["passes"])))
            if single:
                name="W_X_Afirst-Bfirst"
                effects=[test(name,k) for k in ("edits","correct")]
                z=one("repeat.decisions",tag,domain=dom,check="order")
                arms=[one("repeat.order",tag,method="W_X",order=j,**kw) for j in (0,1)]
                assert int(z["passes"])==all(float(y["low"])>0 for y in effects)
                assert all(v["edges"]=="1536" and v["questions"]=="3072" for v in arms)
                order.append(line(label,*[pair(y) for y in arms],*(gap(y,1) for y in effects),
                           change("N_X_Afirst-Bfirst"),mark(z["passes"])))
    collect(put,dict(RepeatMain=tables,RepeatTrade=changes,RepeatOrder=order))


def overlap(put,cells=CELLS):
    verify_overlap_text()
    shared,changes,other=[],[],[]
    for tag,dom,label in cells:
        def result(k):
            return one("overlap.summary",tag,domain=dom,method=k)
        def test(group,metric="a",source="selected",op="flat"):
            return one("overlap.contributions",tag,domain=dom,op=op,group=group,source=source,measure=metric)
        def flag(key):
            return mark(one("overlap.decisions",tag,domain=dom,check=key)["meets"])
        for j,key in enumerate(("a","d")):
            s=test("shared",key)
            n=test("shared",key,"net")
            a=test("average_only",key)
            d=test("rule_only",key)
            a1=test("shared",key,op="minus")
            a2=test("average_only",key,op="minus")
            a3=test("rule_only",key,op="minus")
            for group,arm in (((s,a,d),"flat_selected_7"),((a1,a2,a3),"minus_selected_7")):
                base,treatment=result("base"),result(arm)
                assert int(base["units"])==int(treatment["units"])==384
                observed=(float(base[key])-float(treatment[key]))/384
                assert abs(sum(float(x["change"]) for x in group)-observed)<1.e-7
            shared.append(line(label if not j else "",f"${key}$",gap(s),gap(n),num(s["first"]),
                       num(s["last"]),num(a["change"]),num(d["change"]),flag("shared") if not j else ""))
            other.append(line(label if not j else "",f"${key}$",gap(a1),gap(a2),gap(a3),
                     gap(test("average_only",key,"net","minus"))))
        candidate=result("minus_selected_2")
        for j,(field,title) in enumerate((("raw_pair","두 답"),("raw","개별"))):
            e=one("overlap.intervals",tag,domain=dom,against="base",measure=field)
            changes.append(line(label if not j else "",title,*[int(result(m)[field]) for m in
                 ("base","minus_selected_7","minus_control_2","plus","minus_selected_2")],
                 gap(e,1),"–" if not j else int(candidate["fixed"]),"–" if not j else int(candidate["lost"]),
                 flag("correction") if not j else ""))
    collect(put,dict(CommonShare=shared,CommonMinus=other,CommonTrade=changes))


def provenance(require_all=True):
    import records
    import transfer_catalog as cat
    import three_data as d
    import repeat_data as r
    specs={"g2":("ibm-granite/granite-3.3-2b-instruct","707f574c6205",40,32,14),
           "q15":("Qwen/Qwen2.5-1.5B-Instruct","989aa7980e4c",28,12,None)}
    fingerprint={"J96":("1488a1e661d1",96,24,[920207,920209]),
        "V96":("462afd000c03",96,24,[934573,934579]),
        "V3-48":("0baf8214a9f4",48,18,[956003,956051]),
        "R48V":("a2c81971f79d",48,24,[995503,995539])}
    design=json.loads((p.OUT/"transfer_cohorts.json").read_bytes())
    assert set(design["groups"])==set(fingerprint)
    for k,v in design["groups"].items():
        assert (v["history_digest"][:12],v["n"],len(v["nouns"]),v["seeds"])==fingerprint[k]
    assert p.PALETTE=="red blue green yellow black white brown gray".split()
    assert d.palette("color")==p.PALETTE+["gold"]
    assert d.palette("location")=="office hall library studio gym warehouse store gallery lab".split()
    assert r.FRESH==dict(color="orange silver tan ruby lime mint azure rust".split(),
                         location="school hotel station factory hospital market restaurant shop".split())
    checked=0
    for manifest in cat.jobs():
        if manifest["raw"] is None:
            continue
        study,tag=manifest["study"],manifest["tag"]
        path=p.OUT/manifest["raw"]
        if not require_all and not path.exists():
            continue
        raw=json.loads(path.read_bytes())
        cfg=raw["config"]
        records.verify_model(tag,cfg)
        repo,rev,layers,heads,day=specs[tag]
        assert (cfg["model"],cfg["revision"][:12],cfg["chat_date"])==(repo,rev,day)
        assert (cfg["torch"],cfg["transformers"],cfg["dtype"])==("2.14.1+cu130","4.57.6","float16")
        assert cfg["card"]=="NVIDIA GeForce RTX 5060" and cfg["cuda"]=="13.0"
        if study=="mapprobe":
            assert (cfg["layers"],cfg["heads"])==(layers,heads)
        assert cfg["batch"]==(9 if study=="three" else 16)
        assert cfg["histories"]==design["groups"][manifest["cohort"]]["history_digest"]
        assert cfg["jobs"]==design["uses"][study]["job_digest"]
        assert len(raw["entries"])==manifest["expected_checkpoints"]
        if study in ("cross","three","repeat"):
            audit_path=p.OUT/f"{study}_{tag}_audit.json"
            if require_all or audit_path.exists():
                audit=json.loads(audit_path.read_bytes())
                assert audit["direct"]==dict(cross=1024,three=432,repeat=512)[study]
        checked+=1
    assert checked==22 if require_all else checked>0
    return checked


def competition(put,tags=tuple(TAGS)):
    import transfer_gap
    import transfer_order
    table=[]
    for tag in tags:
        profiles={v["domain"]:v for v in transfer_gap.report(tag,"cross")}
        checks=list(transfer_order.build(tag,"cross"))
        for dom,task in DOMAINS.items():
            x=profiles[dom]
            row,=[k for k in checks if k["domain"]==dom]
            for o,key in enumerate(("A","B")):
                assert row["units"][o]["any_wrong"]+x[key]["both"]==384
                assert abs(2*x[key]["h"]-row["units"][o]["mean_d"])<1.e-7
            if tag=="q15":
                assert [k["affected_histories"] for k in row["units"]]==[0,22 if dom=="color" else 3]
                assert [k["any_wrong"] for k in row["units"]]==[0,24 if dom=="color" else 3]
            ci=x["effects"]["gap"]
            table.append(line(TAGS[tag]+" "+task,*[num(x[o][k],3) for k in ("h","R") for o in ("A","B")],
               f'{x["A"]["both"]} / {x["B"]["both"]}',x["Ah_BR"],x["Bh_AR"],num(ci["mean"],2)+" "+bounds(ci,n=2)))
    add(put,"RadiusRows",table)


def paired(put):
    import transfer_compare
    from transfer_values import diff
    result=transfer_compare.build()
    table=[]
    for tag,dom,label in CELLS:
        effects=result["correct"][tag+"_"+dom]
        table.append(line(label,*[diff(effects[k]["delta"]) for k in ("F-B","W_J-F","J-W_J","J-B")]))
    add(put,"FuseSteps",table)


def ceiling(put,cells=CELLS):
    import transfer_witness
    global_caps={(x["model"],x["domain"],x["reader"]):x["global_max"] for x in transfer_witness.verified()}
    quick,broad,methods=[],[],[]
    for tag,dom,label in cells:
        r={x["reader"]:x for x in rows("limits.ceiling",tag,domain=dom)}
        assert set(r)=={"R","W","N","N_end","R_name"}
        for name in ("R","N","W"):
            rec=r[name]
            assert int(rec["hi_edits"])+int(rec["forced"])==6144
            assert int(rec["local"])-int(rec["joint_loss"])==int(rec["hi_edits"])
            assert int(rec["hi_edits"])>=max(values(rec,"U_edits X_edits"))
            assert int(rec["hi_correct"])>=max(values(rec,"U_correct X_correct"))
        def contrast(key):
            return one("limits.ceiling_intervals",tag,domain=dom,measure="edits",contrast=key)
        delta=contrast("N_X-R_cap")
        assert abs(6144*float(delta["change"])/100-int(r["N"]["X_edits"])+int(r["R"]["hi_edits"]))<1.e-6
        quick.append(line(label,*values(r["R"],"local hi_edits"),int(r["N"]["hi_edits"]),int(r["N"]["X_edits"])))
        for name in ("R","N"):
            broad.append(line(label if name=="R" else "",name,
                        *values(r[name],"cells ambiguous hi_correct local joint_loss hi_edits"),
                        global_caps[tag,dom,name],*values(r[name],"U_edits X_edits")))
        methods.append(line(label,*[int(r[n]["hi_edits"]) for n in ("R","R_name","N_end","N")],
                  gap(contrast("R_name-R"),1),gap(delta,1)))
    collect(put,dict(CapMain=quick,CapInputs=broad,CapReaders=methods))


def composed(put,cells=CELLS):
    combine,diagnosis=[],[]
    for tag,dom,label in cells:
        def arm(op,m):
            return one("fact.composition",tag,domain=dom,operator=op,mode=m)
        for mode in ("U","X"):
            def interval(k):
                v=arm(k,mode)
                assert int(v["observed"])==int(one("limits.ceiling",tag,domain=dom,reader="N")["hits"])
                return count(v["lo_edits"])+" / "+count(v["hi_edits"])
            raw=arm("base",mode)
            n=int(one("cross.summary",tag,domain=dom,method="N_"+mode,code="ab",rule=1)["edits"])
            assert int(raw["lo_edits"])<=n<=int(raw["hi_edits"])
            combine.append(line(label if mode=="U" else "",mode,n,interval("subtract"),interval("joint"),
                *[int(arm(k,mode)["W_edits"]) for k in ("base","subtract","joint")]))
        z=one("fact.roles",tag,domain=dom,method="subtract")
        initial=one("fact.roles",tag,domain=dom,method="base")
        for key in ("old","new"):
            assert int(z[key])-int(initial[key])==int(z[key+"_fixed"])-int(z[key+"_lost"])
        diagnosis.append(line(label,num(z["a"]),num(z["d"]),*values(z,"old_fixed old_lost new_fixed new_lost proposed_to_both "
                           "proposed_to_original"),int(initial["complete"]),int(z["complete"])))
    collect(put,dict(CapComposed=combine,RoleChanges=diagnosis))


def internal(put,cells=CELLS):
    observed,fresh,effects=[],[],[]
    for tag,dom,label in cells:
        def arm(k,name):
            return one("interaction.summary",tag,scope=k,domain=dom,method=name)
        def edits(k,names):
            return [int(arm(k,m)["edits"]) for m in names.split()]
        actual=arm("V96","joint_X")
        ref=arm("V96","N_X")
        assert int(ref["edits"])==int(one("cross.summary",tag,domain=dom,code="ab",rule=1,method="N_X")["edits"])
        for op in ("subtract","joint"):
            for mode in ("U","X"):
                cap=one("fact.composition",tag,domain=dom,operator=op,mode=mode)
                value=int(arm("V96",op+"_"+mode)["edits"])
                assert int(cap["lo_edits"])<=value<=int(cap["hi_edits"])
        observed.append(line(label,*edits("V96","N_X subtract_U subtract_X joint_U joint_X"),
                             *values(actual,"gain_edits loss_edits wrong_on_row wrong_off_row")))
        for k,title in (("single","단독"),("shared","공유")):
            key=dict(scope=k,domain=dom)
            main=arm(k,"joint_X")
            assert int(main["questions"])==6144 and int(main["edges"])==3072
            assert int(arm(k,"N_X")["edits"])==int(one("repeat.summary",tag,domain=dom,
                vocab="new",mode=k,method="N_X")["edits"])
            fresh.append(line(label if k=="single" else "",title,*edits(k,
                "N_U subtract_U N_X Afirst_X sham_X center_X joint_X N_mask_X")))
            check=one("interaction.decisions",tag,**key)
            changes=[]
            for right in ("N_X","sham_X"):
                for m in ("edits","correct"):
                    row=one("interaction.intervals",tag,left="joint_X",right=right,metric=m,**key)
                    assert int(row["delta"])==int(main[m])-int(arm(k,right)[m])
                    changes.append(gap(row,1))
            effects.append(line(label if k=="single" else "",title,*changes,
                            *values(check,"extra_lost extra_switch")))
    collect(put,dict(InternalObserved=observed,InternalFresh=fresh,InternalEffects=effects))


def calibrated(tag,dom,study,vocab,mode):
    key=dict(vocab=vocab,mode=mode,domain=dom)
    u=one(study+".calibrated",tag,**key)
    x=one(study+".calibration_intervals",tag,left="X_four",right="max_four",**key)
    assert int(u["units"])==(768 if study=="fact" else 384)
    assert int(x["delta"])==int(u["X_four"])-int(u["max_four"])
    assert int(u["max_four"])==int(u["positive"])-sum(values(u,"label_dominant rule_dominant outside"))
    assert int(x["passes"])==int(float(x["low"])>0 and int(x["delta"])>0)
    return u,x


def verify_shift_example():
    # Appendix A's original example, now scored on both models.
    import transfer_calibration as cal
    import transfer_offset_limit as limit
    for tag,gaps,valid in (("g2",(7.189,12.929),True),("q15",(3.320,3.177),False)):
        key,prompts,z=next(cal.reference(tag))
        assert key==("V96","single","color",0,0,0)
        assert prompts[0][1].splitlines()[4]=="Change for the calculator: B."
        a,b,_=cal.ids(prompts)
        assert (a,b)==(1,0) and prompts[0][-1][a]=="blue" and prompts[0][-1][b]=="red"
        assert tuple(row.index(max(row)) for row in z[2:])==(b,b)
        assert tuple(round(z[k][b]-z[k][a],3) for k in (3,2))==gaps
        for goal in ("main","both"):
            assert (limit.interval(z,a,b,goal,8) is not None)==valid
            assert limit.success(z,a,b,goal,8,10)==valid
        assert limit.decompose(z,a,b)["cross"]==1


def scalar(put,cells=CELLS):
    verify_shift_example()
    direction,limits=[],[]
    for tag,dom,label in cells:
        def layer(operator):
            r=one("fact.offset",tag,domain=dom,operator=operator)
            assert int(r["units"])==768
            return r
        base=layer("base")
        direction.append(line(label,*values(base,"main_8_zero main_8_common main_8_order main_8_unit "
            "reverse_8_unit separate_8 both_8_unit"),int(layer("subtract")["both_8_unit"]),
            int(layer("joint")["both_8_unit"])))
        u,x=calibrated(tag,dom,"fact","V96","single")
        assert all(u[new]==base[old] for new,old in (("max_four","both_8_unit"),("X_four","cross")))
        limits.append(line(label,*values(u,"U_four role_four main_four max_four label_dominant rule_dominant X_four"),gap(x)))
    collect(put,dict(OffsetTwo=direction,OffsetFour=limits))


def fresh_scalar(put,cells=CELLS):
    transfer=[]
    for tag,dom,label in cells:
        for mode,title in (("single","단독"),("shared","공유")):
            u,x=calibrated(tag,dom,"repeat","new",mode)
            transfer.append(line(label if mode=="single" else "",title,
                *values(u,"U_four role_four main_four max_four X_four beyond missed"),gap(x)))
    add(put,"FreshOffset",transfer)


def original_wording():
    """Check the numbers quoted in the task-wording discovery paragraph."""
    where=dict(scenario="was_is.is")
    for tag,metric,want in (("g2","raw_pair",[209,363,162,8]),("q15","cross",[1530,1382,6,154])):
        z=one("cue.rewrite",tag,**where,domain="location",metric=metric)
        assert list(values(z,"base code fixed lost"))==want
    decomposition=[float(one("cue.path","g2",**where,metric="a",term=k)["change"])
                   for k in ("native","wording","values","article")]
    assert abs(decomposition[0]-sum(decomposition[1:]))<1.e-8
    assert [round(x,3) for x in decomposition]==[4.457,5.276,.178,-.998]


def new_wording(put,cells=CELLS):
    original_wording()
    applied,exact,transfer=[],[],[]
    for tag,dom,label in cells:
        def lookup(k):
            r=one("framing.summary",tag,domain=dom,method=k)
            assert values(r,"edges questions unrelated")==[3072,6144,9216]
            return r
        def raw(k):
            r=one("framing.diagnostic",tag,domain=dom,arm=k)
            assert values(r,"units answers")==[384,1536]
            return r
        def delta(metric,term="both_base",channel="exact"):
            return one("framing.effects",tag,channel=channel,domain=dom,metric=metric,term=term)
        def verdict(check,contrasts):
            r=one("framing.decisions",tag,domain=dom,check=check)
            assert int(r["n"])==len(contrasts)
            assert bool(int(r["meets"]))==all(contrasts)
            return mark(r["meets"])
        def positive(r):
            return float(r["low"])>0
        du,cu=[delta(metric,channel="U") for metric in ("edits","correct")]
        for channel in "UX":
            previous=one("repeat.summary",tag,vocab="new",mode="single",domain=dom,method="N_"+channel)
            observed=lookup("base_"+channel)
            assert all(observed[k]==previous[k] for k in ("correct","edits","lost","fixed","switch"))
        for name,effect in (("edits",du),("correct",cu)):
            assert int(lookup("both_U")[name])-int(lookup("base_U")[name])==float(effect["delta"])
        applied.append(line(label,*[int(lookup(method)["edits"]) for method in
                        ("base_U","intro_U","field_U","both_U","base_X","both_X")],
                        gap(du,1),gap(cu,1),verdict("application",[positive(du),positive(cu)])))
        pair_change=delta("raw_pair")
        a=delta("a")
        assert float(pair_change["delta"])==int(raw("both")["raw_pair_gain"])-int(raw("both")["raw_pair_loss"])
        assert abs(float(a["change"])-float(raw("both")["a"])+float(raw("base")["a"]))<1e-7
        exact.append(line(label,*[int(raw(arm)["raw_pair"]) for arm in ("base","intro","field","both")],
                     *values(raw("both"),"raw_pair_gain raw_pair_loss"),gap(delta("raw_pair","field_intro"),1),
                     gap(a,2),verdict("correct_row",[positive(pair_change),float(a["high"])<0])))
        d,first,second,ctrl,diff=[delta("a",k) for k in ("natural","H_P","H_Q","control_M","selective")]
        assert abs(float(d["change"])+float(a["change"]))<1.e-7
        assert abs((float(first["change"])+float(second["change"]))/2
                   -float(ctrl["change"])-float(diff["change"]))<1.e-7
        transfer.append(line(label,num(d["change"],2),gap(first),gap(second),num(ctrl["change"],2),gap(diff),
                        verdict("transfer",list(map(positive,(d,first,second,diff))))))
    collect(put,dict(WordApplied=applied,WordExact=exact,WordTransfer=transfer))
