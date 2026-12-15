"""Audit a rendered appendix independently of the TeX table builders."""
import argparse
import re
import zipfile

from pypdf import PdfReader

import panel as p
import supplement as s


def norm(text):
    return re.sub(r"\s+","",text.replace("\u2212","-").replace("\u2013","-"))


def row(text,*parts):
    key=norm(" ".join(map(str,parts)))
    assert text.count(key)==1,("expected one occurrence",key)


def n(value):
    return format(int(value),",")


def signed(value,digits=2):
    v=float(value)
    z=f"{v:+.{digits}f}"
    return z if float(z)!=0 else f"{abs(v):.{digits}f}"


def bounds(r,dp=2):
    low,high=(r["low"],r["high"]) if "low" in r else (r["lo"],r["hi"])
    return f"[{float(low):.{dp}f},{float(high):.{dp}f}]"


def case(stem,**criteria):
    rows=[item for item in p.read_csv(p.OUT/(stem+".csv"))
          if all(item[k]==str(v) for k,v in criteria.items())]
    assert len(rows)==1,(stem,criteria)
    return rows[0]


def repeat(text):
    row(text,"이력 질문 G 적용 거절 손상 C→G B C G F GF 총 변경")
    for bank in ("G96","C48","O48"):
        study="robustness_"+("extra" if bank=="O48" else "seen")
        entries={}
        for name in ("B","C","G","F","GF"):
            stem={"G96":"gate_g2_ar","C48":"confirm_fixed","O48":"offset_g2"}[bank]
            if bank=="O48" and name in ("F","GF"):
                a=case("anchor_held_summary",tag="g2",bank="forced",method=name)
            else:
                a=case(stem+"_summary",method=name,**({"group":"all"} if bank=="G96" else {}))
            entries[name]=a
        size=96 if bank=="G96" else 48
        c,g=entries["C"],entries["G"]
        start=[bank,n(64*size),n(g["applied"]),c["loss0"],"→",g["loss0"]]
        values=[n(entries[k]["edits"]) for k in "B C G F GF".split()]
        row(text,*start,*values,n(32*size))
        # A regression once put F and GF in the wrong column in a preview.
        # Test an actual swapped cell pair, even when every number is present.
        assert values[-1]!=values[-2]
        swapped=[*values[:-2],values[-1],values[-2]]
        assert norm("".join(start+swapped+[n(32*size)])) not in text
        for ref in ("G-C","GF-G"):
            a,b=ref.split("-")
            if bank=="C48":
                r=case("confirm_fixed_paired",method=a,reference=b,metric="edits")
            else:
                r=case(study+"_paired",bank=bank,contrast=ref,metric="edits")
            assert int(entries[a]["edits"])-int(entries[b]["edits"])==int(r["delta"])
            row(text,bank,ref,signed(r["delta"],0),signed(r["pp"]),bounds(r))
    row(text,"방식 적용 선택 전환 분기 영향 답 전환 오답 유지 손상 갱신 정답 변경 성공")
    for name in ("G","Z","Y","GF","ZF"):
        r=case("anchor_held_summary",method=name,tag="g2",bank="both")
        row(text,name,*[n(r[k]) for k in "applied switch mix_only kept_flip kept_static_wrong lost update_ok edits".split()])
    for contrast,metric in (("Z-G","edits"),("G-Z","kept_flip")):
        assert bounds(case("anchor_held_paired",tag="g2",bank="both",metric=metric,contrast=contrast)) in text


def position(text):
    row(text,"모델 행 적중 C→T 답 변화 정답 차 B C T T-C 구간 불가 / 오답")
    row(text,"모델 OF 복구 / 손실 O OF OL US OF-O 95% 구간")
    for t,label in (("g2","Granite"),("q15","Qwen"),("k21","Kanana"),("s17","SmolLM2")):
        stem="offset_"+t+"_"
        b,c,new,ub=[case(stem+"summary",method=x) for x in ("B","C","T","UB")]
        diff=case(stem+"overlap",contrast="T-C")
        change=int(diff["answers_first"])-int(diff["answers_second"])
        a=case(stem+"paired",contrast="T-C",metric="edits")
        changed=sum(1 for _ in p.read_csv(p.OUT/(stem+"cases.csv")))
        row(text,label,n(c["owner"]),"→",n(new["owner"]),changed,signed(change,0),
            n(b["edits"]),n(c["edits"]),n(new["edits"]),bounds(a),n(3072-int(ub["correct"])),
            "/",n(3072-int(b["correct"])))
        parts=[]
        for term,x,y in (("owner","owner","other"),("earlier","earlier","later")):
            u=case(stem+"roles",term=term,group="all")
            parts.extend([u[x+"_wins"],"/",u[y+"_wins"],signed(u["pp"]),bounds(u)])
        row(text,label,*parts)
        known=case(stem+"targets",metric="edits",contrast="OF-O")
        q=case(stem+"targets",metric="correct",contrast="OF-O")
        row(text,label,q["wins_over_owner"],"/",q["loss_to_owner"],
            *[n(known[k]) for k in ("O","OF","OL","US")],signed(known["delta"],0),bounds(known))
    assert "274개" in text and "-1.23" in text and "+2.24" in text


def generation(text):
    row(text,"채점 G 적용 B C G GF G-B GF-G 95% 구간")
    tasks=("fixed_space","free_space","free_bare","free_either","free_vocab","free_lead","free_strict")
    tags=("고정 + 공백","구절 없음 + 공백","구절 없음 + 붙임","구절 없음 + 두 표기",
          "전체 어휘 1토큰","생성 첫 단어","종료까지 엄격")
    delta={}
    for task,name in zip(tasks,tags,strict=True):
        c={m:case("prefix_g2_summary",method=m,task=task) for m in ("B","C","G","GF")}
        r=case("prefix_g2_paired",task=task,contrast="GF-G",metric="edits")
        delta[task]=int(c["G"]["edits"])-int(c["B"]["edits"])
        assert int(c["GF"]["edits"])-int(c["G"]["edits"])==int(r["delta"])
        row(text,name,n(c["G"]["applied"]),*[n(c[m]["edits"]) for m in ("B","C","G","GF")],
            signed(delta[task],0),signed(r["delta"],0),bounds(r))
    rungs=[tasks[i] for i in (0,1,3,4,5)]
    for a,b in zip(rungs[:-1],rungs[1:],strict=True):
        r=case("prefix_g2_path",method="G-B",start=a,end=b,metric="edits")
        row(text,n(delta[a]),"→",n(delta[b]),signed(delta[b]-delta[a],0),signed(r["pp"]),bounds(r))
    for scoring,policy in (("fixed","fixed"),("fixed","free"),("lead","fixed"),("lead","free"),
                          ("lead","matched"),("lead","approval")):
        r=case("context_cells",scoring=scoring,policy=policy)
        a="고정" if scoring=="fixed" else "첫 단어"
        b={"fixed":"고정","free":"구절 없음","matched":"수량 일치","approval":"승인만"}[policy]
        row(text,a,b,n(r["applied"]),n(r["G_edits"]),signed(int(r["G_edits"])-int(r["C_edits"]),0),
           n(r["GF_edits"]),signed(int(r["GF_edits"])-int(r["G_edits"]),0),r["G_fixed"],"/",r["G_lost"])
    assert "15,360" in text and "331" in text
    r=case("prefix_g2_words",method="G")
    row(text,"Brown으로 시작한",n(r["brown"]),"개 중",n(r["brown_correct"]),"개가 정답")
    row(text,"더 맞힌 변경",n(r["split_new_edits"]),"건")
    row(text,"The로 시작한",n(r["other"]),"개")


def carrier(text):
    row(text,"모델 규칙 위치 단독 양방향 / 768 단독 네 답 / 384 네 물건 네 답 / 3,072")
    row(text,"수신 / 기증 영어 점수 95% 구간 영어 1위 95% 구간 문자 점수 95% 구간")
    x,y=[case("carrier_g2_exchange",code="ar",r=r) for r in (0,1)]
    for title,col,den in (("양방향 교환","full","flip"),("새 손상","new_loss","both_correct")):
        row(text,title,n(x[col]),"/",n(x[den]),"및",n(y[col]),"/",n(y[den]))
    for tag,title in (("g2","Granite"),("q15","Qwen")):
        for timing,where in (("before","판정 앞"),("after","판정 뒤")):
            a,b=[case("rule_"+tag+"_order_paired",code="ar",timing=timing,task=k) for k in ("single","multi")]
            row(text,title,where,int(a["first"])+int(a["reordered"]),n(a["both"]),n(b["both"]))
    for lab,key in (("원규칙 / 원규칙","v00"),("원규칙 / 반대","v01"),("반대 / 원규칙","v10"),
                   ("반대 / 반대","v11"),("기증 규칙 차이 D","donor"),("수신 규칙 차이 H","receiver")):
        values=[]
        for code,outcome in (("ar","margin"),("ar","choice"),("ab","margin")):
            r=case("carrier_g2_summary",code=code,term=key,outcome=outcome,place="peer")
            values.extend([signed(r["mean"],3),bounds(r,3)])
        row(text,lab,*values)
    row(text,"규칙 방식 적용 복구 손상 무관한 전환 변경 성공")
    for r in p.read_csv(p.OUT/"carrier_g2_actions.csv"):
        if r["code"]!="ar" or r["method"]=="U" or r["method"]=="F":
            continue
        if r["r"]=="0" and "M" in r["method"]:
            continue
        row(text,"반대" if r["r"]=="1" else "원규칙",r["method"],
            *[n(r[k]) for k in ("applied","fixed","lost","flips","edits")])
    for term in ("y1","rest1"):
        r=case("carrier_g2_summary",code="ab",term=term,outcome="margin",place="peer")
        row(text,signed(r["mean"],3))
    assert "2,304" in text and "24,576" in text


def dialogue(text):
    row(text,"모델 유지 오류 둘 다 변경 중 순위 C B M V")
    for tag,title in (("g2","Granite"),("q15","Qwen"),("k21","Kanana"),("s17","SmolLM2")):
        a=case("dialogue_"+tag+"_gap",ref="A")
        row(text,title,a["error_base"],"→",a["error_e"],a["rank_both"],"/",a["both"],
            *[case("scope_"+tag+"_summary",group="all",method=m)["exact"] for m in "C B M V".split()])
    row(text,"방식 동의 한 곳 두 곳 일부 두 곳 전부 전체 짝 성공 오변경 놓침")
    for m in "C B M T V F VM".split():
        a=case("scope_g2_summary",group="all",method=m)
        r=case("scope_g2_overview",method=m)
        row(text,m,*[case("scope_g2_summary",group=k,method=m)["exact"]
                     for k in ("zero","one","partial2","both2")],
                     r["exact"],r["pair_success"],a["false_change"],a["missed"])
    for c in ("M-B","M-C","M-V","M-T","V-C"):
        d=case("scope_g2_paired",contrast=c,metric="exact")
        vals=[float(u["exact_pp"]) for u in p.read_csv(p.OUT/"scope_g2_omissions.csv") if u["contrast"]==c]
        row(text,c,signed(d["delta"],0),signed(d["pp"]),bounds(d),signed(min(vals)),"/",signed(max(vals)),
            *[signed(case("scope_g2_mixtures",contrast=c,change_percent=q)["delta_pp"]) for q in (10,90)])
    assert "273" in text and "546" in text
    row(text,"B로 정하면",case("scope_g2_votes",method="A")["all"],
        "건, M으로 정하면",case("scope_g2_votes",method="H")["all"],"건이다")
    row(text,"차이의 95% 구간",bounds(case("scope_g2_vote_pairs",contrast="H-A")),"%p")


def log(folder):
    raw=(folder/(s.STEM+".log")).read_text(encoding="utf8")
    assert re.search(r"Output written on .*5 pages",raw)
    assert not re.search(r"Overfull|Missing character|undefined references|undefined citations|"
                         r"Rerun to get|LaTeX Error|multiply defined",raw,re.I)


def pdf(folder,preview=False):
    path=folder/(s.STEM+".pdf")
    doc=PdfReader(path,strict=True)
    assert not doc.is_encrypted and len(doc.pages)==5
    assert doc.metadata.author=="Anonymous" and doc.metadata.title=="독립 판정 간섭 실험의 근거와 해석 범위"
    assert len(doc.outline)==5
    destinations=doc.named_destinations
    labels=["part"+str(i) for i in range(1,6)]
    assert all(doc.get_destination_page_number(destinations[k])==i for i,k in enumerate(labels))
    texts=[]
    anchors=[]
    for idx,page in enumerate(doc.pages):
        w,h=map(float,(page.mediabox.width,page.mediabox.height))
        assert abs(w-595.28)<.8 and abs(h-841.89)<.8
        links=[]
        for a in page.annotations or ():
            obj=a.get_object()
            assert obj["/Subtype"]=="/Link" and obj["/A"]["/S"]=="/GoTo"
            x,y,u,v=map(float,obj["/Rect"])
            assert 0<=x<u<=w and 0<=y<v<=h
            links.append(str(obj["/A"]["/D"]))
        assert links==labels
        anchors.extend(links)
        body=norm(page.extract_text())
        assert body.endswith(f"{idx+1}/5")
        assert all(t not in body for t in ("??","TODO","\ufffd","@@","file://","Users\\","github.com/"))
        texts.append(body)
        if "내부조판검사" in body:
            assert preview and idx>=2
            continue
        assert len(body)>550 and "scripts/evidence.py" in body
        globals()[s.NAMES[idx]](body)
    print("Appendix",len(texts),"pages",len(anchors),"links |",p.filehash(path))
    return texts,anchors


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    opts=ap.add_mutually_exclusive_group()
    for name in ("preview","extract","recompiled"):
        opts.add_argument("--"+name,action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parts=s.prepare(args.preview)
    if args.preview:
        assert all((s.PREVIEW/name).read_bytes()==data for name,data in parts.items())
        log(s.PREVIEW)
        pdf(s.PREVIEW,True)
        return
    assert (s.SRC/"numbers.tex").read_bytes()==parts["numbers.tex"]
    bundle=s.OUT/(s.STEM+"-source.zip")
    assert bundle.read_bytes()==s.package(parts)
    with zipfile.ZipFile(bundle) as zipped:
        assert sorted(zipped.namelist())==sorted(parts)
        assert zipped.testzip() is None
        assert all(zipped.read(name)==raw for name,raw in parts.items())
    checked=pdf(s.OUT/"pdf")
    if args.extract:
        assert s.WORK.resolve()==s.WORK and s.WORK.parent.parent==p.ROOT
        for name,raw in parts.items():
            f=s.WORK/name
            assert f.resolve().parent==s.WORK and not f.is_symlink()
            if f.exists():
                if f.read_bytes()!=raw:
                    raise ValueError("Rebuild copy modified "+name)
            else:
                p.atomic(f,raw)
        print("Matching package written under runs/evidence-rebuilt")
    if args.recompiled:
        assert all((s.WORK/name).read_bytes()==raw for name,raw in parts.items())
        log(s.OUT/"pdf")
        log(s.WORK)
        assert pdf(s.WORK)==checked
        print("Recompiled tables, page text, internal links and logs verified")


if __name__=="__main__":
    main()
