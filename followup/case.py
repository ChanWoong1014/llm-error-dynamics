"""Retrieve an offline viewer case and the four edits touching its state.

Example: python -S -X utf8 followup/case.py g2-ar/G/95/47/9/2 --json
"""
import argparse
import json
import math
import re

import panel as p
import gate_stats as g


def parse(value):
    pattern=r"#?([a-z0-9]+)-([a-z]{2})/(G|GF|H)/(\d{1,3})/(\d{1,2})/(\d{1,2})/(\d)"
    m=re.fullmatch(pattern,value,flags=re.ASCII)
    if not m:
        raise ValueError("Use model-style/policy/percent/index/state/q")
    tag,style,mode,*args=m.groups()
    if (tag,style) not in p.PANELS or not all(str(int(x))==x and int(x)<=z
                                               for x,z in zip(args,(100,95,15,3))):
        raise ValueError("Unknown model, style or out-of-range selector")
    return tag,style,mode,*map(int,args)


def query(value):
    tag,style,mode,cut,i,b,q=parse(value)
    stem=f"gate_{tag}_{style}"
    path=p.OUT/f"{stem}.csv"
    meta=json.loads(path.with_suffix(".json").read_bytes())
    bank=p.histories()
    h=bank[i]
    assert meta["rows"]==p.filehash(path) and bank==meta["config"]["banks"]
    rows={(int(r["state"]),int(r["q"])):r for r in p.read_csv(path) if int(r["index"])==i}
    assert len(rows)==64
    def answer(state,k):
        row=rows[state,k]
        r=g.decode(row)
        bits=format(state,"04b")
        assert r["labels"]=="".join(bits[int(n)] for n in h["order"])
        use=r["conf"]>cut/100 and (mode=="H" or r["a"])
        name=("F" if mode=="GF" else "C") if use else "B"
        if cut==95:
            assert name==g.choose(r,mode)
        gold=int(h["colors"][2*k+int(bits[k])])
        y=r["pred"]
        return dict(gold=gold,base=y["B"],always=y["C"],selected=y[name],rule=name)
    def pass4(state,name):
        scores=[answer(state,k) for k in range(4)]
        return all(z["gold"]==z[name] for z in scores)
    target=answer(b,q)
    original=rows[b,q]
    decoded=g.decode(original)
    winners={m:p.PALETTE[j] for m,j in target.items() if m!="rule"}
    chosen=target["rule"]
    decision=decoded["first"] if chosen=="F" else decoded["eidx"]
    slots=[]
    def share(letter):
        scores=[float(original[letter+str(n)]) for n in range(4)]
        vals=[math.exp(x-max(scores)) for x in scores]
        return [100*x/sum(vals) for x in vals]
    for j,k in enumerate(map(int,h["order"])):
        slots.append(dict(index=j,name=h["names"][k],word=p.WORDS[style][1-int(original["bits"][j])],
                  queried=k==q,early_pick=j==decoded["eidx"],early_pct=share("e")[j],
                  late_pct=share("l")[j],after_pct=share("l")[j] if chosen=="B" else 100.*(j==decision)))
    changes=[]
    for k,noun in enumerate(h["names"]):
        adjacent=b^(8>>k)
        ok={name:pass4(b,name) and pass4(adjacent,name) for name in ("base","always","selected")}
        after=answer(adjacent,q)
        counterpart={m:p.PALETTE[j] for m,j in after.items() if m!="rule"}
        changes.append(dict(flip=noun,other_state=adjacent,other_answers=counterpart,eight_correct=ok,
              code=f"{tag}-{style}/{mode}/{cut}/{i}/{adjacent}/{q}"))
    _,prompt,suffix,palette=p.prompts(h,q,p.WORDS[style])[b]
    def logits(prefix):
        return {col:float(original[prefix+str(j)]) for j,col in enumerate(palette)}
    return dict(code=value.lstrip("#"),is_locked_primary=(tag,style,mode,cut)==("g2","ar","G",95),
                raw="results/followup/"+path.name,sha256=meta["rows"],input_sha=original["input_sha"],
                locators=p.sites(tag),index=i,state=b,q=q,object=h["names"][q],input=prompt,
                answer_prefix=suffix,answers=winners,executed=chosen,
                late_mass=float(original["lmass"]),positions=slots,edits=changes,
                base_logits=logits("B"),selected_logits=logits(chosen))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("code")
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()
    try:
        result=query(args.code)
    except (ValueError,FileNotFoundError) as exc:
        ap.error(str(exc))
    if args.json:
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
        return
    print(result["code"],"|",result["raw"],"|",result["object"],"|",result["executed"])
    print("정답 · 기본 · 항상 전달 · 현재",*result["answers"].values())
    for slot in result["positions"]:
        print(slot["name"],slot["word"],"앞 %.2f%% 뒤 %.2f%% → %.2f%%"%(
              slot["early_pct"],slot["late_pct"],slot["after_pct"]))
    print("한 판정 교체 후 여덟 답 성공 · 기본 / 항상 전달 / 현재")
    for e in result["edits"]:
        print(e["code"],e["flip"],*(int(x) for x in e["eight_correct"].values()))


if __name__=="__main__":
    main()
