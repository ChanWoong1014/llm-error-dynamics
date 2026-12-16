"""Independent export checks and conversion to question/selected-row units."""
import json
from math import isfinite
import re

import framing_data as d
from interaction_read import delta
import panel as p
from records import verify_model
from transfer_fact_roles import read_roles

MEAS=("mass","moved","displacement","odds_change")
CHECKS=("reconstruct","linear","probability")


def transfer(item,report):
    assert set(item)=={"change","check","log"}
    for k,x,y in zip(CHECKS,item["check"],(.012,2.e-5,2.e-6),strict=True):
        assert 0<=x<y
        report["peaks"][k]=max(report["peaks"][k],x)
    stats=dict(zip(MEAS,item["change"],strict=True))
    assert all(isfinite(x) and x>=0 for x in stats.values())
    assert stats["moved"]<=stats["mass"]+1.e-6 and stats["mass"]<=1.00001
    return d.it.c.unpack(item["log"],8,16),stats


def unpack(rec,meta):
    assert set(rec)=={"sha","meta","log"}
    assert re.fullmatch(r"[0-9a-f]{64}",rec["sha"])
    assert rec["meta"]==meta
    rows=d.it.c.unpack(rec["log"],68,16)
    for row in rows:
        for i in range(8,68,3):
            odds,weight,mass=row[i:i+3]
            assert 0<=mass<=1.00001 and abs(weight)<=mass+1.e-6 and odds*weight>=-1.e-6
    return [z[:8] for z in rows]


def checks(packet,raw,report):
    assert set(packet)==set(d.sw.GROUPS)
    for group,sides in packet.items():
        assert set(sides)==set(d.REFERENCE)
        for receiver,item in sides.items():
            vals,info=transfer(item,report)
            assert info["moved"]<.001 and info["odds_change"]<.01
            report["self_moved"]=max(report["self_moved"],info["moved"])
            for old,new in zip(raw[receiver],vals,strict=True):
                report["self_n"]+=1
                report["self_changed"]+=int(d.it.t.best(old)!=d.it.t.best(new))
                err=max(abs(a-b) for a,b in zip(old,new,strict=True))
                report["self_peak"]=max(report["self_peak"],err)


def baseline_rows(prior):
    """Reorder the four R48V rows independently of labels or current model outputs."""
    out={}
    for item in prior["entries"]:
        i,dom,which,mode,o=item["job"]
        if (which,mode)!=("new","single"):
            continue
        grid=d.it.c.unpack(item["result"]["U"],8,64)
        for j in range(16):
            q,site=divmod(j,4)
            base=4*j
            out[(i,dom,o),q,site]=[grid[base+n] for n in (2,3,0,1)]
    assert len(out)==len(d.KEYS)*16
    return out


def read(tag,report):
    raw=json.loads((p.OUT/f"framing_{tag}.json").read_bytes())
    cfg=raw["config"]
    assert cfg["tag"]==tag and raw["stamp"]==p.fingerprint(cfg)
    verify_model(tag,cfg)
    table,queue=d.design(tag)
    expected=d.configs(tag,table,queue)
    assert all(cfg[k]==v for k,v in expected.items())
    assert set(d.sources(tag))<=cfg["sources"].keys()
    for path,digest in cfg["sources"].items():
        obj=(p.ROOT/path).resolve()
        assert obj.is_relative_to(p.ROOT) and p.filehash(obj)==digest
    prior=json.loads((p.OUT/f"repeat_{tag}.json").read_bytes())
    assert all(prior["config"][k]==cfg[k] for k in d.META)
    meta=json.loads(d.sw.u.TOKENFILE.read_bytes())[tag]["sizes"]
    baseline=baseline_rows(prior)
    report.update(stamp=raw["stamp"],reference=prior["stamp"],jobs=len(queue),vectors=0,peak=0.,
                  self_peak=0.,self_n=0,self_changed=0,self_moved=0.,texts=0,
                  peaks=dict.fromkeys(CHECKS,0.),keys=len(table),correct_rows=0,extra_rows=0)
    selections={k:{} for k in table}
    diagnostic={}
    measures={}
    hashes=[]
    for (job,pairs),entry in zip(queue.items(),raw["entries"],strict=True):
        key=job[:3]
        rec=entry["result"]
        assert tuple(entry["job"])==job and raw["stamp"]==entry["stamp"]
        assert p.fingerprint(rec)==entry["sha"] and tuple(map(tuple,rec["pairs"]))==pairs
        hashes.append(entry["sha"])
        prompts=d.prompts(key,pairs)
        assert rec["text"]==p.fingerprint(prompts)
        assert set(rec["scores"])==set(d.ARMS)
        assert len(set(x["sha"] for x in rec["scores"].values()))==4
        for group in prompts.values():
            read_roles(group)
            report["texts"]+=len(group)
        vals={arm:unpack(y,meta[key[1]][d.sw.BASE]) for arm,y in rec["scores"].items()}
        for j,(q,site) in enumerate(pairs):
            cut={k:rows[j*4:j*4+4] for k,rows in vals.items()}
            prev=selections[key].setdefault((q,site),cut)
            for k in d.ARMS:
                if prev is not cut:
                    for x,y in zip(prev[k],cut[k],strict=True):
                        assert max(abs(l-r) for l,r in zip(x,y,strict=True))<.0002
                        assert d.it.t.best(x)==d.it.t.best(y)
            for x,y in zip(baseline[key,q,site],cut["base"],strict=True):
                delta(x,y,report)
        assert ("identity" in rec)==d.identity(job)
        assert ("transfer" in rec)==(job[-1]==0)
        if job[-1]:
            continue
        assert key not in diagnostic and pairs==d.reference_pairs(key)
        diagnostic[key]=dict(vals)
        measures[key]={}
        assert set(rec["transfer"])==set(d.sw.GROUPS)
        for group,sides in rec["transfer"].items():
            assert set(sides)==set(d.REFERENCE)
            for target,packet in sides.items():
                name=group+"_"+target
                out,info=transfer(packet,report)
                diagnostic[key][name]=out
                measures[key][name]=info
        if d.identity(job):
            checks(rec["identity"],vals,report)
    assert len(diagnostic)==192 and report["self_n"]==512
    assert report["texts"]==64*len(queue) and report["vectors"]==16*len(queue)
    report["digest"]=p.fingerprint(hashes)
    for key in d.KEYS:
        picks=d.it.picks(table[key])
        asked={(j//16,a) for j,a in enumerate(picks)}
        assert set(selections[key])==asked|set(d.reference_pairs(key))
        report["correct_rows"]+=4
        report["extra_rows"]+=len(selections[key])-4
        yield key,table[key],selections[key],diagnostic[key],measures[key]
