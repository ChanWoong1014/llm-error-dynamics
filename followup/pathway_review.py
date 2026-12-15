"""Rebuild the P48 chart and embedded tables, and audit the plotted intervals.

The audit uses per-history exports instead of the in-memory analysis and
regenerates the sample by indexing 48 random draws for each replicate.
Default operation is read-only. The two review outputs share one source.
"""
import argparse
import json
import math
import random
from itertools import product
from pathlib import Path
from xml.etree import ElementTree as xml
from xml.sax.saxutils import escape

import panel as p

CODES={"ab":"A/B","ar":"영어"}
TOP=[("V","V  첫 판정 값"),("Z","Z  헤드 출력"),("Y","Y  전체 문장")]
BOTTOM=[("MP-B","first_switch","기본 대비 전환 감소"),
        ("MP-B","edits","기본 대비 성공 증가"),
        ("MP-LP","edits","LP 대비 성공 증가"),
        ("MP-F","edits","F 대비 성공 증가")]
BEGIN="<!-- P48 generated begin -->"
END="<!-- P48 generated end -->"
FILE=Path(__file__).with_name("PATHWAY.md")
FIGURE="pathway-summary.svg"


def unique(rows,**keys):
    item,=[r for r in rows if all(str(r[k])==str(v) for k,v in keys.items())]
    return item


def effect(t,c,term,metric="margin",order="both",site="peer"):
    return unique(t["summary"],code=c,term=term,metric=metric,order=order,site=site)


def contrast(t,c,pair,metric):
    return unique(t["paired"],code=c,contrast=pair,metric=metric,order="both")


def action(t,c,method):
    return unique(t["actions"],code=c,method=method,order="both")


def triple(r,key="mean"):
    return tuple(float(r[k]) for k in (key,"low","high"))


def audit(t):
    # A second implementation starting from rounded (9-place) history tables.
    gen=random.Random(891113)
    draws=[bytes(int(gen.random()*48) for _ in range(48)) for _ in range(20000)]
    n=0

    def check(expected,seq):
        nonlocal n
        assert len(seq)==48
        scores=sorted(sum(seq[j] for j in d)/48 for d in draws)
        for actual,want in zip([sum(seq)/48,scores[500],scores[19500]],expected,strict=True):
            assert abs(actual-want)<1.e-8,(actual,want)
        n+=1

    for c in CODES:
        rows=[unique(t["sign_histories"],code=c,index=i,site="peer") for i in range(48)]
        def one(r):
            v,y,z,s,a,x=[float(r[k]) for k in ("V","Y","Z","S","A","X")]
            assert abs(y-s-a-x-float(r["P"]))<1.e-8
            return dict(V=v,Y=y,Z=z,local=z-v,outside=y-z,excess=y+v-2*z,
                        P=float(r["P"]),S=s,A=a,X=x,SA=s+a,X_SA=x-s-a)
        stats=list(map(one,rows))
        for key in stats[0]:
            check(triple(effect(t,c,key)),[r[key] for r in stats])
        profiles={(r["method"],int(r["index"])):r for r in t["action_histories"]
                  if r["code"]==c and r["order"]=="both"}
        assert len(profiles)==48*8
        for pair,metric in [(a,b) for a,b,_ in BOTTOM]+[("MP-M","edits"),("MP-B","correct")]:
            row=contrast(t,c,pair,metric)
            first,base=pair.split("-")
            delta=[int(profiles[first,i][metric])-int(profiles[base,i][metric]) for i in range(48)]
            sign=-1 if metric=="first_switch" else 1
            denom={"first_switch":2304,"edits":3072,"correct":6144}[metric]
            assert int(row["sign"])==sign and int(row["denominator"])==denom
            assert int(row["delta"])==sign*sum(delta)
            check(triple(row,"pp"),[sign*4800*d/denom for d in delta])
    assert n==36
    return n


def fmt(val,d=2):
    x=float(val)
    if not x:
        return f"{0:.{d}f}"
    if abs(x)<.5*10**(-d):
        return ("−" if x<0 else "+")+f"{abs(x):.1e}"
    return ("−" if x<0 else "+")+f"{abs(x):.{d}f}"


def label(values,d=2):
    z,lo,hi=values
    return f"{fmt(z,d)} [{fmt(lo,d)}, {fmt(hi,d)}]"


def panels(t):
    top=[(name,[triple(effect(t,c,k)) for c in CODES]) for k,name in TOP]
    bottom=[(name,[triple(contrast(t,c,pair,metric),"pp") for c in CODES]) for pair,metric,name in BOTTOM]
    return top,bottom


def axis(rows):
    peak=max(abs(x) for _,pairs in rows for triple_ in pairs for x in triple_)
    assert math.isfinite(peak)
    if not peak:
        return 1.
    unit=10**math.floor(math.log10(peak))
    return next(k*unit for k in (1,1.5,2,2.5,3,4,5,6,8,10,12) if k*unit>=peak*1.04)


def svg(data,preview=False):
    navy,teal,dim,plum="#122e3d","#007365","#425e6a","#744d86"
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="874" viewBox="0 0 1160 874" role="img" aria-labelledby="title desc">',
         '<title id="title">첫 판정의 값과 문장 전체의 효과, 첫 값을 평균한 결과</title>',
         '<desc id="desc">위쪽은 제안 색과 원래 색의 로짓 차이 변화량이다. 아래쪽은 MP가 대조보다 나아진 정도다. 원은 A/B, 마름모는 영어 조건이다. 각 선은 48이력 단위 대응 구간이다. 숫자는 아래 관련 표에서 읽을 수 있다.</desc>',
         '<rect width="1160" height="874" rx="16" fill="#f4f6f2"/>',
         '<g font-family="Segoe UI, Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif">']
    def text(x,y,s,size=17,w=500,fill=navy,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(s)}</text>')
    def line(x1,y1,x2,y2,col,width=1):
        out.append(f'<line x1="{x1:.3f}" y1="{y1}" x2="{x2:.3f}" y2="{y2}" stroke="{col}" stroke-width="{width}"/>')
    def symbol(x,y,index):
        if index:
            out.append(f'<path d="M {x:.3f} {y-6} l 6 6 -6 6 -6 -6 z" fill="{plum}" stroke="white" stroke-width="1"/>')
        else:
            out.append(f'<circle cx="{x:.3f}" cy="{y}" r="5.8" fill="{teal}" stroke="white" stroke-width="1"/>')
    text(32,34,"화면 검사용 가상 값" if preview else "P48    /    GRANITE 3.3 2B    ·    L20H18    /    역규칙",16,700,plum if preview else teal)
    text(32,76,"무관한 첫 판정을 바꿨을 때의 점수와 교정 손익",29,700)
    symbol(799,60,0)
    text(815,66,"A/B",17,700,teal)
    symbol(897,60,1)
    text(914,66,"accepted / rejected",17,700,plum)
    for top,rows,head,sub in (
        (102,data[0],"01    제안 색과 원래 색의 점수 차이 변화","오른쪽일수록 제안 색 쪽으로 이동  ·  로짓 단위"),
        (442,data[1],"02    첫 값을 평균하는 MP의 대조 대비 변화","오른쪽일수록 MP에 유리  ·  퍼센트포인트")):
        ext=axis(rows)
        y0=top+85
        end=y0+len(rows)*74
        out.append(f'<rect x="18" y="{top}" width="1124" height="{end-top+16}" rx="12" fill="white" stroke="#d3dfdc"/>')
        text(40,top+36,head,21,700)
        text(1116,top+35,sub,16,500,dim,"end")
        text(40,top+70,"비교",15,600,dim)
        text(284,top+70,"표지",15,600,dim,"middle")
        text(845,top+70,"평균과 개별 95% 구간",15,600,dim)
        # Fixed zero, separate units per panel.
        for j in range(-2,3):
            x=580+111*j
            lab=f"{ext*j/2:g}".replace("-","−")
            text(x,top+70,lab,15,650 if not j else 450,navy if not j else dim,"middle")
            line(x,y0,x,end,"#819896" if not j else "#dce8e6",1.7 if not j else 1)
        for i,(name,pairs) in enumerate(rows):
            y=y0+74*i
            line(40,y,1118,y,"#dde8e4")
            text(40,y+43,name,17,650)
            for j,(code,(z,lo,hi)) in enumerate(zip(CODES.values(),pairs,strict=True)):
                cy=y+22+30*j
                col=plum if j else teal
                text(284,cy+6,code,16,650,col,"middle")
                cx,x1,x2=[580+222*x/ext for x in (z,lo,hi)]
                assert 357<x1<=x2<803 and 357<cx<803
                line(x1,cy,x2,cy,col,3.3)
                for x in (x1,x2):
                    line(x,cy-5,x,cy+5,col,1.8)
                symbol(cx,cy,j)
                text(845,cy+6,label((z,lo,hi)),17,550,col)
    text(31,863,"합성 이력 48개 단위로 20,000회 복원추출  ·  표지당 무관한 첫 행 2,304쌍  ·  성공률은 3,072건 중 변경 전후 여덟 답을 모두 맞힌 비율",15,500,dim)
    out+=["</g>","</svg>"]
    raw=("\n".join(out)+"\n").encode("utf8")
    root=xml.fromstring(raw)
    assert len(root.findall(".//{*}circle"))==len(root.findall(".//{*}path"))==8
    return raw


def markdown(t):
    def cell(c,k,**opts):
        return label(triple(effect(t,c,k,**opts)),3)
    lines=["![첫 판정과 문장의 변화량, 첫 값 평균의 교정 손익과 개별 구간](../output/pathway-summary.svg)",
           "", "**그림 해석**  위쪽은 첫 판정이 질문과 무관한 쌍이다. B에서 A로, 영어는 rejected에서 accepted로 바꾼다. 왼쪽이면 원래 색, 오른쪽이면 제안 색의 상대 점수가 높아졌다. 아래쪽은 MP가 대조보다 나을수록 양수다. 두 부분은 단위와 가로축 눈금이 다르다.",
           "", "표지마다 합성 이력 48개를 썼다. 두 설명 순서를 같은 이력 안에서 합쳤다. 대괄호는 이력 단위로 20,000번 복원추출한 개별 95% 구간이다. 여러 비교를 동시에 보장하는 구간으로 해석하지 않는다.",
           "", "### 첫 판정만 바꾼 효과와 문장 전체의 효과",
           "", "| 표지와 조건 | 첫 값 V | 헤드 전체 Z | 문장 전체 Y |",
           "|---|---:|---:|---:|"]
    add=lines.append
    for c,name in CODES.items():
        for scope,opts in (("무관",{}),("설명 0",dict(order="0")),("설명 1",dict(order="1")),
                           ("무관, 1위 지표",dict(metric="choice")),("자기 판정",dict(site="self"))):
            add("| "+name+" · "+scope+" | "+" | ".join(cell(c,k,**opts) for k in ("V","Z","Y"))+" |")
    lines+=["","설명 순서 0과 1을 나눈 두 행도 무관한 쌍이다. ‘1위 지표’는 제안 색 +1, 원래 색 −1, 그 외 색 0으로 코딩한 값이다. 다른 행은 모두 색 점수 차이다. 자기 판정은 두 문장의 정답이 다르다.",
            "", "### 한 쌍에서 동시에 나타나는 방향",
            "", "| 표지 | V↓ Y↑ | V↑ Y↓ | 둘 다 ↑ | 둘 다 ↓ | 하나 이상 0 | 평균 V↓ Y↑인 이력 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for c,name in CODES.items():
        r=unique(t["signs"],code=c,site="peer",kind="all")
        assert int(r["pairs"])==2304
        fields=("neg_pos","pos_neg","positive","negative","zero")
        assert sum(int(r[k]) for k in fields)==2304
        add("| "+name+" | "+" | ".join(f'{int(r[k]):,}' for k in fields)+f' | {r["hist_neg_pos"]}/48 |')
    lines+=["","왼쪽 다섯 수는 표지마다 무관한 2,304쌍을 나눈 것이다. 마지막 열은 이력별 평균을 구한 뒤 센 수다. [방향별 복구와 손상](../results/followup/pathway_g2_signs.csv)과 [이력별 집계](../results/followup/pathway_g2_sign_histories.csv)도 볼 수 있다.",
            "", "### 다른 계산이 얼마나 기여했는가", "",
            "| 분해한 항 | A/B | 영어 |",
            "|---|---:|---:|"]
    for k,name in (("local","같은 헤드의 잔여 효과 Z−V"),("outside","헤드 교환 후 남은 효과 Y−Z"),
                   ("excess","위 두 행의 차이 (Y−Z)−(Z−V)"),("P","첫 값 P"),("S","뒤쪽 값 S"),
                   ("A","주의 가중치 등 A"),("X","수신 문장 X"),("SA","S+A"),("X_SA","X−(S+A)")):
        add("| "+name+" | "+" | ".join(cell(c,k) for c in CODES)+" |")
    lines+=["","앞 세 행은 양 끝에서 계산한다. P부터 X까지의 네 값은 교체 순서 24개에 같은 비중을 준다. [원표](../results/followup/pathway_g2_summary.csv)의 order_min과 order_max는 다음 범위의 양 끝이다.",
            "", "| 24가지 교체 순서에 따른 전체 평균 범위 | P | S | A | X |",
            "|---|---:|---:|---:|---:|"]
    for c,name in CODES.items():
        values=[]
        for k in "PSAX":
            a=effect(t,c,k)
            values.append(fmt(a["order_min"],3)+" ~ "+fmt(a["order_max"],3))
        add("| "+name+" | "+" | ".join(values)+" |")
    lines+=["", "### 첫 판정의 값을 평균한 교정과 대조", "",
            "**기본 B**에 대해 M은 항상 첫 값을 평균하고 MP는 질문이 첫 물건과 무관할 때만 평균한다. 같은 대상에서 LP는 최종 점수를 평균한다. C와 F는 각각 앞 헤드의 1위 행과 그 단어가 처음 나온 행으로 주의를 모은다. G와 GM은 조건부로 C를 적용한다.",
            "", "| 표지 | 방법 | 정답 / 6,144 | 복구 / 손상 | 무관 전환 / 2,304 | 자기 두 답 성공 / 768 | 여덟 답 성공 / 3,072 |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for c,name in CODES.items():
        for k in ("B","M","MP","LP","C","F","G","GM"):
            r=action(t,c,k)
            assert [int(r[z]) for z in ("questions","peers","selves","edges")]==[6144,2304,768,3072]
            a,b,d,e,f,g=[f'{int(r[z]):,}' for z in ("correct","fixed","lost","first_switch","self_pair","edits")]
            add(f"| {name} | {k} | {a} | {b} / {d} | {e} | {f} | {g} |")
    lines+=["","무관 전환은 첫 행의 판정만 바꿨을 때 1위가 달라진 쌍이다. LP는 두 입력에 같은 평균을 사용해 여기서 전환이 항상 0이다. 전환을 줄여도 양쪽에서 같은 오답만 선택할 수 있다. 복구와 손상은 질문 단위다.",
            "", "| MP의 이득 (%p) | A/B | 영어 |","|---|---:|---:|"]
    for pair,metric,title in BOTTOM+[("MP-M","edits","M 대비 성공 증가"),("MP-B","correct","기본 대비 개별 정답 증가")]:
        add("| "+title+" | "+" | ".join(label(triple(contrast(t,c,pair,metric),"pp")) for c in CODES)+" |")
    lines+=["", "[방법별 계수](../results/followup/pathway_g2_actions.csv) · [대응 차이](../results/followup/pathway_g2_paired.csv) · [판정과 실행 검사](../results/followup/pathway_g2_check.json) · [표와 그림 재생성](pathway_review.py)"]
    return "\n".join(lines)


def preview():
    # Nonzero widths and means in opposite directions exercise autoscaling.
    def demo(title,i):
        z=(-1)**i*(i+.5)
        return (title,[(z,z-.2,z+.35),(-z,-z-.4,-z+.8)])
    return ([demo(name,i) for i,(_,name) in enumerate(TOP)],
            [demo(name,3*i) for i,(_,_,name) in enumerate(BOTTOM)])


def self_test():
    assert axis([("constant",[(0.,0.,0.)])])==1.
    for n in (.001,1.4,6.,9.6,99.):
        assert axis([("bounds",[(0.,-n,n)])])>n
    example=svg(preview(),True)
    assert example==svg(preview(),True) and "화면 검사용 가상 값" in example.decode()
    print("P48 chart bounds, two units, deterministic SVG and 14 fixture intervals checked")
    return example


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--preview",action="store_true",help="Draw synthetic intervals under runs/ only")
    mode.add_argument("--write",action="store_true",help="Replace the figure and the marked section only")
    args=parser.parse_args()
    if args.preview or args.self_test:
        raw=self_test()
        if args.preview:
            p.atomic(p.ROOT/"runs"/FIGURE,raw)
        return
    names=("summary","signs","sign_histories","actions","paired","action_histories")
    tables={n:list(p.read_csv(p.OUT/f"pathway_g2_{n}.csv")) for n in names}
    count=audit(tables)
    spec=json.loads((p.OUT/"pathway_g2_check.json").read_bytes())
    assert spec["seed"]==891113 and spec["reps"]==20000
    main_result=float(effect(tables,"ab","V")["high"])<0<float(effect(tables,"ab","Y")["low"])
    assert main_result==spec["primary_confirmed"]
    old=FILE.read_text(encoding="utf8")
    assert old.count(BEGIN)==old.count(END)==1
    start,rest=old.split(BEGIN)
    saved,end=rest.split(END)
    fresh="\n\n"+markdown(tables)+"\n\n"
    p.export(p.ROOT/"output"/FIGURE,svg(panels(tables)),args.write)
    if args.write:
        p.atomic(FILE,(start+BEGIN+fresh+END+end).encode("utf8"))
    elif saved!=fresh:
        raise ValueError("Unexpected change to the generated P48 tables in PATHWAY.md")
    print("P48 review tables and SVG agree with",count,"independently recomputed history intervals")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
