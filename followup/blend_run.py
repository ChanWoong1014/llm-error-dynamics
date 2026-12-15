"""Offline sequential J96 runner. No references or other policies enter J."""
import argparse
import json
import time

import native as n
import online_apply
import panel as p
import blend_apply as call
import blend_data as bd
import orbit_data as d
import rule_data as rd
import rule_run as rr

TOK=p.ROOT/"followup"/"blend_tokens.json"


def block(m,h,job,heads):
    i,dom,c,r,o,q=job
    words=rd.WORDS[c]
    records=bd.prompt(h,dom,c,r,o,q)
    # Score J first, from one unedited string per row.
    results,meta=call.respond(m,records,words,heads)
    # Separate controls. Neither true row nor the label-to-hue mapping enters J.
    b,bmeta=call.whole(m,records,words,heads,"B")
    loc,cmeta=call.whole(m,records,words,heads,"C")
    assert all(bmeta[k]==cmeta[k]==meta[k] for k in bmeta)
    reduced={}
    sizes={"full":meta.pop("length")}
    for kind in bd.MODES:
        batch=d.reduce_prompt(records,kind)
        scores,sizes[kind]=call.reduced(m,batch+batch)
        assert scores[:8]==scores[8:]
        reduced[kind]=dict(zip(d.REDUCED,scores[:8],strict=True))
    assert sizes["unit"]==meta.pop("unit_length")
    rows=[]
    same=0
    for s,(item,base,pos) in enumerate(zip(results,b,loc,strict=True)):
        bits=d.flags(h,s)
        f,unit=item["original"],item["compact"]
        for k in ("sha","anchor","early"):
            assert f[k]==base[k]==pos[k]
        j=f["anchor"]
        assert pos["dest"]==j and f["dest"]==bits.index(bits[j])
        if pos["dest"]==f["dest"]:
            assert pos["logits"]==f["logits"]
            same+=1
        assert unit==reduced["unit"][j,int(bits[j])]
        row=dict(state=s,sha=f["sha"],bits=bits,anchor=j,first=f["dest"],
                 chosen_sha=unit["sha"],winner=item["winner"])
        rr.add_scores(row,"early_",f["early"])
        for name,origin in zip(bd.ARMS,(base,pos,f,unit),strict=True):
            rr.add_scores(row,name+"_",origin["logits"])
        rows.append(row)
    crops=[]
    for j,b0 in d.REDUCED:
        row=dict(site=j,bit=b0)
        for kind in bd.MODES:
            a=reduced[kind][j,b0]
            row[kind+"_sha"]=a["sha"]
            rr.add_scores(row,kind+"_",a["logits"])
        crops.append(row)
    return dict(rows=rows,crops=crops,meta=dict(**meta,same=same,sizes=sizes))


def persist(tag,config,checks,whole,crops,digests):
    assert len(checks)==6144 and len(whole)==98304 and len(crops)==49152
    for k in ("full",*bd.MODES):
        sha=[a["sha"] for a in whole] if k=="full" else [a[k+"_sha"] for a in crops]
        assert dict(count=len(sha),unique=len(set(sha)),sha=p.fingerprint(sha))==digests["hashes"][k]
    files={".csv":rr.ordered_csv(whole,[*bd.KEYS,"state","sha","bits","anchor","first","chosen_sha","winner"]),
           "_cropped.csv":rr.ordered_csv(crops,[*bd.KEYS,"site","bit","only_sha","unit_sha"])}
    info=dict(config=config,stamp=p.fingerprint(config),checks=checks,tokens=digests,
              sha={k:p.sha(v) for k,v in files.items()})
    files[".json"]=p.json_bytes(info)
    for k,raw in files.items():
        path=p.OUT/("blend_"+tag+k)
        assert len(raw)<95000000
        if path.exists() and path.read_bytes()!=raw:
            raise ValueError("Preserving existing unique export "+path.name)
    for k,raw in files.items():
        path=p.OUT/("blend_"+tag+k)
        if not path.exists():
            p.atomic(path,raw)
    print("Complete J96",tag,info["stamp"],{k:len(v) for k,v in files.items()},flush=True)


def run(tag,limit):
    if not __debug__ or tag not in bd.TAGS:
        raise RuntimeError("Use an authorized model with assertions")
    if (bd.CACHE/"STOP").exists():
        print("Paused before loading")
        return
    bd.design()
    bank=bd.bank()
    digest=json.loads(TOK.read_bytes())[tag]
    prior=json.loads((p.OUT/("orbit_"+tag+".json")).read_bytes())
    model=n.load(tag)
    heads=online_apply.sites(tag)
    cfg=n.provenance(tag,bd.SOURCES)
    for k in ("tag","model","revision","sites","dtype","torch","transformers","chat_date"):
        assert cfg[k]==prior["config"][k],k
    cfg.update(bank=p.fingerprint(bank),jobs=p.fingerprint(bd.JOBS),batch=16,locators=heads[0],
           recipient=heads[1],prior=p.filehash(p.OUT/("orbit_"+tag+".json")),
           locator_file=p.filehash(p.ROOT/"results"/"stage2"/(tag+"_locator.json")))
    stamp=p.fingerprint(cfg)
    folder=bd.CACHE/tag/stamp
    print("J96",tag,stamp,flush=True)
    start=time.monotonic()
    whole=[]
    crops=[]
    checks=[]
    for j,job in enumerate(bd.JOBS):
        if j==limit or (bd.CACHE/"STOP").exists():
            print("Paused at",j,stamp,flush=True)
            return
        key=dict(zip(bd.KEYS,job,strict=True))
        path=folder/f"{j:04d}.json"
        if path.is_file():
            obj=json.loads(path.read_bytes())
            result=obj["result"]
            assert obj["stamp"]==stamp and obj["key"]==key and obj["sha"]==p.fingerprint(result)
        else:
            result=block(model,bank[job[0]],job,heads)
            p.atomic(path,p.json_bytes(dict(key=key,stamp=stamp,result=result,sha=p.fingerprint(result))))
        assert len(result["rows"])==16 and len(result["crops"])==8
        assert {k:[v] for k,v in result["meta"]["sizes"].items()}==digest["sizes"][job[1]]
        for dst,k in ((whole,"rows"),(crops,"crops")):
            dst.extend(dict(**key,**v) for v in result[k])
        checks.append(dict(**key,**result["meta"]))
        if j==0 or (j+1)%64==0:
            print(tag,"J96",j+1,"/",len(bd.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    persist(tag,cfg,checks,whole,crops,digest)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=bd.TAGS)
    ap.add_argument("--limit",type=int)
    a=ap.parse_args()
    run(a.tag,a.limit)
