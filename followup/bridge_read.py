"""CPU-only validation of every intervention site and routing target."""
import json
from math import exp,fsum

import bridge_data as d
import cross_read as cr
import cross_text as ct
import panel as p
from records import verify_model


def unpack(raw):
    def matrix(k,keys,n):
        assert set(raw[k])==set(keys)
        return {h:d.c.unpack(raw[k][h],n,64) for h in keys}
    return (matrix("logits",d.MODES,8),matrix("movement",d.EDIT,5),
            matrix("features",d.HEADS,10),matrix("directions",d.EDIT,4))


def centers(features):
    cols={}
    for h in ("R","R0"):
        values=features[h]
        for x in range(16):
            estimate=[fsum(values[16*q+x][j] for q in range(4))/4 for j in range(4)]
            for u in range(x,64,16):
                cols[h,u]=[v-estimate[j] for j,v in enumerate(values[u][:4])]
    return cols


def softmax(z):
    x=[exp(v-max(z)) for v in z]
    return [v/fsum(x) for v in x]


def distance(a,b):
    return max(abs(x-y) for x,y in zip(a,b,strict=True))


def validate(h,reference,obs,report):
    logits,movement,features,directions=obs
    center=centers(features)
    for q,x in d.c.POINTS:
        a=h["order"].index(str(q))
        idx=q*16+x
        row=d.c.d.flags(h,x)
        r=ct.best(features["R"][idx][:4])
        n=ct.best(features["N"][idx][:4])
        for name,src in (("B","B"),("F","F"),("R","R_last_label"),("N","N_noun_colon")):
            u=logits[name][idx] if name in logits else features[name][idx][:4]
            v=reference[src][idx]
            err=distance(u,v)
            assert err<1.e-4 and ct.best(u)==ct.best(v),(name,err)
            report["cross_delta"]=max(err,report["cross_delta"])
        if row[r]==row[n]:
            assert logits["F"][idx]==logits["NF"][idx]
            report["same_F"]+=1
        if row.index(row[n])==n:
            assert logits["NC"][idx]==logits["NF"][idx]
            report["same_NC"]+=1
        for site in d.HEADS:
            block=features[site][idx]
            score=block[:4]
            mass=fsum(block[4:8])
            assert all(u>=0 for u in block[4:]) and mass<=1.000001
            assert block[8]<.012
            report["peak"]=max(report["peak"],block[8])
            err=distance([mass*x for x in softmax(score)],block[4:8])
            assert err<2.e-6,(site,score,mass,err)
            report["weight_delta"]=max(report["weight_delta"],err)
        for key,site in d.EDIT.items():
            actual=directions[key][idx]
            expect=d.reweight(key,a,row,r,n,center.get((site,idx)))
            delta=distance(actual,expect)
            assert all(0<=x<=1 for x in actual) and abs(fsum(actual)-1)<1.e-6 and delta<1.e-5,(key,delta)
            report["target_delta"]=max(report["target_delta"],delta)
            weights=features[site][idx][4:8]
            l1=fsum(abs(fsum(weights)*u-v) for u,v in zip(actual,weights,strict=True))
            moved,asked,change,total,drift=movement[key][idx]
            assert 0<=moved<=1.000001 and asked>=0 and change>=0 and total<1.e-6 and drift==0.
            assert abs(moved*2-l1)<2.e-6
            if change==0.:
                assert logits[key][idx]==logits["B"][idx]
            report["edits"]+=1
        report["answers"]+=1
    return center


def read(tag,report):
    obj=json.loads((p.OUT/f"bridge_{tag}.json").read_bytes())
    cfg=obj["config"]
    stamp=obj["stamp"]
    assert cfg["tag"]==tag and stamp==p.fingerprint(cfg)
    verify_model(tag,cfg)
    bank=d.c.bank()
    assert cfg["histories"]==p.fingerprint(bank) and cfg["jobs"]==p.fingerprint(d.JOBS)
    assert cfg["batch"]==16 and cfg["positions"]==d.sites(tag) and cfg["operations"]==d.EDIT
    assert cfg["sites"]==p.sites(tag) and cfg["reference"]==p.filehash(p.OUT/f"cross_{tag}.json")
    assert set(d.SOURCES)<=cfg["sources"].keys()
    for path,sha in cfg["sources"].items():
        target=(p.ROOT/path).resolve()
        assert target.is_relative_to(p.ROOT) and p.filehash(target)==sha,path
    source=json.loads((p.OUT/f"cross_{tag}.json").read_bytes())
    cr.metadata(tag,source["config"],source["stamp"])
    for k in ("tag","model","revision","manifest","sites","dtype","torch","transformers","cuda","chat_date"):
        assert cfg[k]==source["config"][k]
    meta=json.loads(d.c.TOKENS.read_bytes())[tag]
    saved=json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())
    assert source["stamp"]==saved["stamp"]
    assert saved["entries"]==p.fingerprint([entry["sha"] for entry in source["entries"]])
    report.update(stamp=stamp,peak=0.,answers=0,edits=0,cross_delta=0.,weight_delta=0.,
                  target_delta=0.,same_F=0,same_NC=0)
    hashes=[]
    for (i,dom),entry in zip(d.JOBS,obj["entries"],strict=True):
        assert entry["job"]==[i,dom] and entry["stamp"]==stamp
        raw=entry["result"]
        assert entry["sha"]==p.fingerprint(raw)
        hashes.append(entry["sha"])
        j=d.reference(i,dom)
        origin=source["entries"][j]
        assert origin["job"]==[i,dom,"ab",1,0] and origin["stamp"]==source["stamp"]
        assert p.fingerprint(origin["result"])==origin["sha"]
        assert raw["signature"]==meta["signatures"][j]==origin["result"]["inputs"]
        assert all(raw[k]==meta["sizes"][dom][k] for k in ("query","slots","full"))
        ref=cr.expand(origin["result"])
        obs=unpack(raw)
        center=validate(bank[i],ref,obs,report)
        # Reversed key, same order. Needed only for the matched X comparison.
        inv=source["entries"][j+2]
        assert inv["job"]==[i,dom,"ab",0,0] and inv["stamp"]==source["stamp"]
        assert p.fingerprint(inv["result"])==inv["sha"]
        assert inv["result"]["inputs"]==meta["signatures"][j+2]
        yield (i,dom),obs,center,{(1,0):ref,(0,0):cr.expand(inv["result"])}
    report["entries"]=p.fingerprint(hashes)
    assert report["answers"]==3072 and report["edits"]==55296
