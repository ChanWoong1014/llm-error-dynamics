"""Post hoc task wording versus value lists and articles on the saved cue subset.

Use only conditions crossing all three wordings with the same tense and answer
verb. No new runs. This path decomposition is not a model mediation analysis.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import fsum,isclose
import re

import cue_stats as cs
import paired48
import panel as p
from transfer_fact_roles import read_roles
from transfer_rows import rows

DOM=("color","location")
STYLES=("native","plain","article")
TENSES=("was_is","is_was")
VERBS=("is","was")
SCALE={"a":1/8,"d":1/8,"raw":100/32,"raw_pair":100/8,"raw_both":100/8,"cross":100/32}
CORE="was_is.is"


def decompose(c,l,c0,l0,c1,l1):
    # c,l are the native prompts. 0 and 1 are the matched code templates
    # without/with articles. The native color (place) has 0 (1) articles per slot.
    values=((l0-c0)+(l1-c1))/2
    article=((c1-c0)+(l1-l0))/2
    native=l-c
    rewrite_c=c0-c
    rewrite_l=l1-l
    wording=rewrite_c-rewrite_l
    assert isclose(native,values+article+wording,abs_tol=1.e-9)
    assert isclose(l1-c0,values+article,abs_tol=1.e-9)
    assert isclose(native+rewrite_l-rewrite_c,l1-c0,abs_tol=1.e-9)
    return dict(native=native,wording=wording,values=values,article=article,
        value_plain=l0-c0,value_article=l1-c1,article_color=c1-c0,article_location=l1-l0,
        interaction=(l1-c1)-(l0-c0),code_gap=l1-c0,rewrite_color=rewrite_c,rewrite_location=rewrite_l)


def normalize(record,dom,style):
    """Return a common skeleton; preserve all positions, labels and role words."""
    _,body,end,options=record
    lines=body.splitlines()
    assert len(lines)==6 and len(options)==len(set(options))==8
    article=style=="article" or (style=="native" and dom=="location")
    noun=dom if style=="native" else "code"
    stem=dict(color="paint",location="move",code="update")[noun]
    assert stem+" decision" in lines[0]
    assert sum(l.split().count(noun)+l.split().count(noun+".") for l in lines)==6
    if article:
        assert end.endswith(" the")
        end=end[:-4]
    for j in (2,3):
        left,word=lines[j][:-1].rsplit(" ",1)
        assert lines[j][-1]=="." and left.endswith(" the")==article
        if article:
            left=left[:-4]
        lines[j]=left+" @"+str(options.index(word))+"."
    skeleton="\n".join(lines+[end])
    return re.sub(r"\b"+noun+r"\b","field",skeleton.replace(stem+" decision","decision"))


def measure(batch,z):
    """Derive every target from literal words, and check the column orientation."""
    read_roles(batch)
    answer={key:[] for key in ("raw","raw_pair","raw_both","cross","original","proposed")}
    total=Counter()
    for q in range(4):
        scores=z[q*4:q*4+4]
        flags=[]
        vals=[]
        signed=[]
        for j,(_,body,_,words) in enumerate(batch[q*4:q*4+4]):
            lines=body.splitlines()
            pair={v.split()[1]:words.index(v.split()[-1][:-1]) for v in lines[2:4]}
            assert len(pair)==2 and pair["original"]!=pair["proposed"]
            labels=dict(re.findall(r"The label ([AB]) selects the (original|proposed) ",lines[1]))
            target=labels[lines[4][-2]]
            assert labels["A"]==("original" if j>=2 else "proposed")
            assert target==("proposed" if j in (1,2) else "original")
            row=scores[j]
            val=row[pair["proposed"]]-row[pair["original"]]
            vals.append(val)
            signed.append(val if target=="proposed" else -val)
            x=[fsum(scores[j^k][w]*s for k,s in enumerate((1,-1,-1,1))) for w in range(8)]
            ok=int(max(range(8),key=row.__getitem__)==pair[target])
            answer["cross"].append(int(max(range(8),key=x.__getitem__)==pair[target]))
            answer["raw"].append(ok)
            answer[target].append(ok)
            flags.append(ok)
        answer["raw_both"].append(int(all(flags)))
        answer["raw_pair"].append(int(all(flags[2:])))
        total.update(a=fsum(vals)/4,d=fsum(signed)/4)
    return dict(total,**{k:sum(v) for k,v in answer.items()}),answer


def read(tag):
    audit={}
    per=defaultdict(Counter)
    matched={}
    changes=defaultdict(Counter)
    meta=json.loads(cs.u.TOKENFILE.read_bytes())[tag]["sizes"]
    for (i,dom,o),h,data,_ in cs.read(tag,audit):
        trials=cs.u.trials(h,dom,o)
        for tense,verb in product(TENSES,VERBS):
            scenario=tense+"."+verb
            def key(s):
                return s+"."+scenario
            fixed="article" if dom=="location" else "plain"
            size=meta[dom][key("native")]
            assert size==meta[dom][key(fixed)]
            skeleton=[normalize(rec,dom,"native") for rec in trials[key("native")]]
            assert matched.setdefault((i,o,scenario),skeleton)==skeleton
            outputs={}
            for style in STYLES:
                name=key(style)
                assert skeleton==[normalize(rec,dom,style) for rec in trials[name]]
                total,answers=measure(trials[name],data[name][0])
                per[i,dom,name].update(total)
                if style in ("native",fixed):
                    outputs[style]=answers
            before,after=outputs["native"],outputs[fixed]
            for metric in before:
                a,b=before[metric],after[metric]
                gains=sum(x<y for x,y in zip(a,b,strict=True))
                losses=sum(x>y for x,y in zip(a,b,strict=True))
                assert sum(b)-sum(a)==gains-losses
                changes[scenario,dom,metric,i].update(
                    n=len(a),base=sum(a),code=sum(b),fixed=gains,lost=losses)
    assert audit==json.loads((p.OUT/f"cue_{tag}_audit.json").read_bytes())
    assert len(matched)==384 and len(per)==48*2*12
    checked=0
    for ref in rows("cue.histories",tag):
        index=int(ref["index"]),ref["domain"],ref["variant"]
        if index not in per:
            continue
        checked+=1
        a=per[index]
        assert int(ref["units"])==8 and a["raw"]==a["original"]+a["proposed"]
        for measure0 in SCALE:
            assert abs(float(ref[measure0])-a[measure0])<1.e-7
    assert checked==len(per)
    return per,changes


def build(tag):
    per,changes=read(tag)
    summary=[]
    transitions=[]
    for tense,verb in product(TENSES,VERBS):
        scenario=tense+"."+verb
        for metric,scale in SCALE.items():
            series=defaultdict(list)
            for i in cs.u.HIST:
                data=[per[i,dom,style+"."+scenario][metric]*scale
                      for style in STYLES for dom in DOM]
                for k,v in decompose(*data).items():
                    series[k].append(v)
            for term,seq in series.items():
                summary.append(dict(scenario=scenario,metric=metric,term=term,
                    units="logits" if metric in ("a","d") else "pp",**paired48.effect(cs.SEED,seq)))
        for dom,metric in product(DOM,("raw","raw_pair","raw_both","cross","original","proposed")):
            tally=Counter()
            seq=[]
            for i in cs.u.HIST:
                row=changes[scenario,dom,metric,i]
                tally.update(row)
                assert row["n"]==dict(raw=32,raw_pair=8,raw_both=8,cross=32,original=16,proposed=16)[metric]
                seq.append((row["fixed"]-row["lost"])*100/row["n"])
            ci=paired48.effect(cs.SEED,seq)
            assert abs((tally["code"]-tally["base"])*100/tally["n"]-ci["change"])<1.e-8
            if metric in SCALE:
                ref,=[r for r in summary if r["scenario"]==scenario and r["metric"]==metric
                      and r["term"]=="rewrite_"+dom]
                assert all(abs(ref[k]-v)<1.e-8 for k,v in ci.items())
            transitions.append(dict(scenario=scenario,domain=dom,metric=metric,**tally,**ci))
    assert len(summary)==288 and len(transitions)==48
    return dict(path=summary,rewrite=transitions)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("g2","q15"))
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    for name,rows0 in build(a.tag).items():
        p.export(p.OUT/f"cue_{a.tag}_{name}.csv",p.csv_bytes(rows0),a.write)
        print(a.tag,name,len(rows0),"matched")
        for r0 in rows0:
            if r0["scenario"]==CORE and r0["metric"] in ("a","raw_pair") and (
                name=="rewrite" or r0["term"] in ("native","values","article","wording")):
                print(r0.get("term",r0.get("domain")),r0["metric"],
                      *(round(r0[k],3) for k in ("change","low","high")))
