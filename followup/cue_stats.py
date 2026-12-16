"""Cue effects and calibration across matched V96 domains. Standard library only."""
import argparse
from collections import Counter,defaultdict
from itertools import product
from math import fsum
import json

import panel as p
import cue_data as u
from paired48 import effect
from records import verify_model
from shift import emit
from signal_stats import inspect

SEED=967019
KEYS=("a","d","raw","cross","cross_mask")
HEAD_FIELDS=tuple(f"{group}_{field}" for group in (*u.GROUPS,"A_diff","D_diff") for field in ("qk","weight"))
NAMES=tuple(".".join(arm) for arm in u.TEMPLATES)


def read(tag,report):
    raw=json.loads((p.OUT/f"cue_{tag}.json").read_bytes())
    cfg=raw["config"]
    assert cfg["tag"]==tag and raw["stamp"]==p.fingerprint(cfg)
    verify_model(tag,cfg)
    bank=u.c.bank()
    assert cfg["histories"]==p.fingerprint(bank) and cfg["jobs"]==p.fingerprint(u.JOBS) and cfg["batch"]==16
    assert set(u.sources(tag))<=cfg["sources"].keys()
    for rel,sha in cfg["sources"].items():
        path=(p.ROOT/rel).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==sha
    base=json.loads((p.OUT/f"fact_{tag}.json").read_bytes())
    assert all(cfg[x]==base["config"][x] for x in ("model","revision","manifest","torch","dtype","chat_date","transformers"))
    earlier={tuple(row["job"]):row["result"] for row in base["entries"]}
    units=json.loads(u.TOKENFILE.read_bytes())[tag]
    hashes=[]
    groups=u.spec(tag)
    checked=0
    for j,(job,entry) in enumerate(zip(u.JOBS,raw["entries"],strict=True)):
        assert tuple(entry["job"])==job and entry["stamp"]==raw["stamp"]
        i,dom,o=job
        data=entry["result"]
        assert p.fingerprint(data)==entry["sha"]
        hashes.append(entry["sha"])
        assert set(data)==set(NAMES)
        assert p.fingerprint({k:v["sha"] for k,v in data.items()})==units["jobs"][j]
        assert {k:v["meta"] for k,v in data.items()}==units["sizes"][dom]
        sites=cfg["heads"][dom]
        assert list(map(tuple,sites))==u.sites(groups[dom])
        table={}
        for name in NAMES:
            rows=u.c.unpack(data[name]["log"],8+3*len(sites),16)
            z=[list(rec[:8]) for rec in rows]
            if name==u.BASE:
                prev=earlier[job]
                assert z==prev["rows"]["base"]["z"] and data[name]["sha"]==prev["sha"]
                assert data[name]["meta"]["positions"]==prev["positions"]
                checked+=len(z)
            attention={}
            for k,site in enumerate(sites):
                scores=[rec[8+3*k:11+3*k] for rec in rows]
                assert all(abs(a)<=s+1.e-6 and g*a>=-1.e-6 and 0<=s<=1.00001 for g,a,s in scores)
                attention[tuple(site)]=scores
            table[name]=(z,attention)
        yield job,bank[i],table,groups[dom]["sites"]
    assert checked==3072
    report.update(stamp=raw["stamp"],jobs=len(hashes),entries=p.fingerprint(hashes),identical=checked)


def score(h,z,attn,groups):
    total=Counter()
    for k,v in enumerate(inspect(h,None,z)):
        total.update({j:v[j] for j in ("units","a","abs_a","d","raw","raw_pair","raw_both","proposed","cross","positive")})
        i,j=u.sd.ids(h,k,None)
        for x in range(4):
            obs=z[k*4+x]
            tgt=(i,j)[x in (1,2)]
            dd=[fsum(z[k*4+(x^mask)][n]*sign for mask,sign in enumerate((1,-1,-1,1)))
                for n in (i,j)]
            pick=(i,j)[int(dd[1]>dd[0] or (dd[1]==dd[0] and j<i))]
            pred=max(sorted((i,j)),key=obs.__getitem__)
            total["cross_mask"]+=int(pick==tgt)
            total["raw_mask"]+=int(pred==tgt)
    assert total["units"]==4 and total["raw_mask"]>=total["raw"] and total["cross_mask"]>=total["cross"]
    for group in u.GROUPS:
        members=groups[group]
        assert len(members)==4
        for j,key in enumerate(("qk","weight","mass")):
            # 16 prompts x 4 heads, report sums over four quartets like a and d.
            total[group+"_"+key]=fsum(v[j] for site in members for v in attn[tuple(site)])/16
            if group in ("A_control","D_control"):
                total[group[0]+"_diff_"+key]=total[group[0]+"_"+key]-total[group+"_"+key]
    return total


def contrasts():
    for style in ("native","plain","article"):
        yield style+"_match",KEYS+HEAD_FIELDS
        for tense in (u.sd.TIMES if style=="native" else u.sd.TIMES[:2]):
            yield style+"_"+tense,("a","d")
    yield "article_minus_plain",KEYS+HEAD_FIELDS
    yield "answer_minus_native",KEYS
    yield "colon_minus_native",KEYS
    yield "same_verbs",("a","d")


def evaluation(means,dom,metric,label):
    def at(key):
        return means[dom,key][metric]
    def difference(style,tense):
        return at(f"{style}.{tense}.is")-at(f"{style}.{tense}.was")
    def interaction(style):
        return (difference(style,"was_is")-difference(style,"is_was"))*.5
    if label=="article_minus_plain":
        return interaction("article")-interaction("plain")
    if label=="answer_minus_native":
        return at("native.was_is.answer")-at(u.BASE)
    if label=="colon_minus_native":
        return at("colon.none.answer")-at(u.BASE)
    if label=="same_verbs":
        return .5*(difference("native","is_is")+difference("native","was_was"))
    style,term=label.split("_",1)
    return interaction(style) if term=="match" else difference(style,term)


def tests(per):
    hist=defaultdict(dict)
    for (i,dom,variant),vals in per.items():
        assert vals["units"]==8
        hist[i][dom,variant]={k:x*(100/32 if k in ("raw","cross","cross_mask") else 1/8) for k,x in vals.items()}
    assert len(hist)==48
    for key,names in contrasts():
        for metric in names:
            for dom in (*u.bd.DOMAINS,"location_minus_color"):
                contrast=[]
                for i in u.HIST:
                    if dom=="location_minus_color":
                        delta=evaluation(hist[i],"location",metric,key)-evaluation(hist[i],"color",metric,key)
                    else:
                        delta=evaluation(hist[i],dom,metric,key)
                    contrast.append(delta)
                unit="pp" if metric in ("raw","cross","cross_mask") else "qk" if metric.endswith(
                     "_qk") else "probability" if metric.endswith("_weight") else "logit"
                yield dict(domain=dom,test=key,measure=metric,unit=unit,**effect(SEED,contrast))


def build(tag):
    report={}
    per=defaultdict(Counter)
    groups=defaultdict(Counter)
    for (i,dom,o),h,matrices,sites in read(tag,report):
        for name,(z,attn) in matrices.items():
            val=score(h,z,attn,sites)
            per[i,dom,name].update(val)
            groups[dom,name].update(val)
    assert len(groups)==42 and all(v["units"]==384 for v in groups.values())
    test=list(tests(per))
    decisions=[]
    for dom in u.bd.DOMAINS:
        lookup={row["test"]:row for row in test if row["measure"]=="a" and row["domain"]==dom}
        for style in ("native","plain","article"):
            forward,reverse,both=(lookup[f"{style}_{v}"] for v in ("was_is","is_was","match"))
            crossed=forward["change"]>0>reverse["change"]
            decisions.append(dict(domain=dom,style=style,crossed=int(crossed),
                  match_interval=int(both["low"]>0),meets=int(both["low"]>0 and crossed),
                  cycle=int(both["cycle_low"]>0 and crossed)))
    return dict(summary=emit(groups,("domain","variant")),
           histories=emit(per,("index","domain","variant")),intervals=test,decisions=decisions),report


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=u.bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    tables,report=build(a.tag)
    for key,rows in tables.items():
        p.export(p.OUT/f"cue_{a.tag}_{key}.csv",p.csv_bytes(rows),a.write)
    p.export(p.OUT/f"cue_{a.tag}_audit.json",p.json_bytes(report),a.write)
    print(a.tag,"verified",report,"decisions",tables["decisions"])
