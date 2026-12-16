"""Package all matched H96 first-line pairs as a private, offline explainer."""
import argparse
import json
from collections import Counter

import panel as p
import orbit_data as d
import later_stats as later
from cancellation_core import mean, top

TEMPLATE=p.ROOT/"followup"/"correction_view.html"
OUTPUT=p.ROOT/"output"/"correction-review.html"
METHODS=("B","M","MP","MW","MD","F","T","Unit","J")
WORDS=dict(zip(("button car chip fan flag fork frame jar map plane radio ring "
                "card wheel motor tree triangle watch window ticket robot rocket bridge tag").split(),
               "단추 자동차 칩 선풍기 깃발 포크 액자 병 지도 비행기 라디오 반지 카드 바퀴 모터 나무 삼각형 시계 창문 표 로봇 로켓 다리 꼬리표".split(),strict=True))


def compact(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def label(h,j,x):
    return int(h["colors"][2*int(h["order"][j])+int(not (x&(8>>j)))])


def summarize(pred,gold):
    out={k:Counter() for k in METHODS}
    for g in range(192):
        base=pred[g]["B"]
        for k in METHODS:
            a=pred[g][k]
            for x in range(16):
                for j in range(4):
                    i=4*x+j
                    z=a[i]==gold[g][i]
                    b=base[i]==gold[g][i]
                    out[k]["correct"]+=int(z)
                    out[k]["fixed"]+=int(z and not b)
                    out[k]["lost"]+=int(b and not z)
                for bit in (8,4,2,1):
                    if bit&x:
                        continue
                    y=x^bit
                    out[k]["edits"]+=int(all(a[4*t+j]==gold[g][4*t+j] for t in (x,y) for j in range(4)))
                    for j in range(4):
                        if bit!=(8>>j) and a[4*x+j]!=a[4*y+j]:
                            out[k]["switch"]+=1
                            if bit==8:
                                out[k]["first_switch"]+=1
            out[k]["first_switch"]+=0
            out[k]["switch"]+=0
    return out


def panel(tag,bank):
    # Reconstruct the selected short input without using the true row as the selector.
    short={}
    for r in p.read_csv(p.OUT/f"orbit_{tag}_cropped.csv"):
        if (r["code"],r["rule"])==("ab","1"):
            key=tuple(int(r[k]) for k in ("index","order","q","site","bit"))
            assert key not in short
            short[key]=tuple(float(r["unit_"+str(i)]) for i in range(8))
    assert len(short)==6144
    pred,anchors,gold=[],[],[]
    for i,o,rows in later.data(tag):
        assert 2*i+o==len(pred)
        h=bank[i]
        scores=later.score(rows)
        one={k:"" for k in METHODS}
        locator,truth="",""
        for x in range(16):
            for j in range(4):
                _,pos,_,answer=rows[j,x]
                assert label(h,j,x)==answer
                truth+=str(answer)
                locator+=str(pos)
                bit=int(bool(x&(8>>pos)))
                u=short[i,o,int(h["order"][j]),pos,bit]
                for k in METHODS:
                    vector=(u if k=="Unit" else mean(scores["F"][j,x],u) if k=="J" else scores[k][j,x])
                    one[k]+=str(top(vector))
        assert all(len(z)==64 and set(z)<=set("01234567") for z in one.values())
        pred.append(one)
        anchors.append(locator)
        gold.append(truth)
    stats=summarize(pred,gold)
    refs={r["method"]:r for r in p.read_csv(p.OUT/f"later_{tag}_summary.csv") if r["group"]=="all"}
    for r in p.read_csv(p.OUT/f"combine_{tag}_summary.csv"):
        if r["code"]=="ab" and r["rule"]=="1" and r["method"] in ("Unit","J"):
            refs[r["method"]]=r
    fields={"correct","fixed","lost","edits","switch","first_switch"}
    for k,a in stats.items():
        assert set(a)==fields and all(int(refs[k][key])==a[key] for key in a),(tag,k,a)
        assert a["correct"]==stats["B"]["correct"]+a["fixed"]-a["lost"]
    n=0
    for g in range(192):
        for i in range(32):
            if i%4==0:
                continue
            z=pred[g]
            assert gold[g][i]==gold[g][32+i]
            n+=int(gold[g][i]==z["B"][i]==z["B"][32+i] and z["M"][i]!=z["M"][32+i])
    count,=[int(r["born_clean"]) for r in p.read_csv(p.OUT/f"orbit_{tag}_trace_counts.csv")
            if (r["code"],r["rule"],r["group"],r["method"])==("ab","1","all","M")]
    assert n==count
    print(tag,len(pred)*24,"pairs,",n,"split correct pairs, 54 counts matched")
    return dict(pred=pred,anchor=anchors,stats=stats)


def content():
    bank=d.bank()
    stories=[]
    for h in bank:
        names=[h["names"][int(j)] for j in h["order"]]
        pairs=[h["colors"][2*int(j):2*int(j)+2] for j in h["order"]]
        assert all(n in WORDS and n.isascii() and n.isalpha() for n in names)
        assert sorted("".join(pairs))==list("01234567")
        stories.append(dict(names=names,colors=pairs))
    assert len(stories)==96
    data=dict(models={tag:panel(tag,bank) for tag in d.TAGS},stories=stories,words=WORDS,methods=METHODS)
    text=TEMPLATE.read_text(encoding="utf8")
    assert text.count("@@DATA@@")==1 and "<" not in compact(data)
    return text.replace("@@DATA@@",compact(data)).encode("utf8")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    html=content()
    p.export(OUTPUT,html,args.write)
    print(OUTPUT.name,len(html),p.sha(html))
