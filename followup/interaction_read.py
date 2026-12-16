"""Verify inputs, checksums, previous scores, literal reruns and direct probes."""
from collections import Counter
from itertools import product
import json
from math import isfinite

import interaction_data as d
import panel as p
from records import verify_model


def delta(a,b,stats):
    value=max(abs(y-x) for x,y in zip(a,b,strict=True))
    assert value<.0002 and d.t.best(a)==d.t.best(b)
    stats["peak"]=max(stats["peak"],value)
    stats["vectors"]+=1


def reference(tag):
    """Get a matching baseline for every possible row and question."""
    controls={}
    for first in (True,False):
        name="cross" if first else "repeat"
        for entry in json.loads((p.OUT/f"{name}_{tag}.json").read_bytes())["entries"]:
            i,dom,a,b,o=entry["job"]
            if first and a=="ab":
                grid=d.c.unpack(entry["result"]["matrices"]["U"],8,32)
                for q,j in product(d.Q,repeat=2):
                    z=controls.setdefault((("V96",i,dom,o),q,j),[None]*4)
                    start=(4*q+j)*2
                    z[2*b:2*b+2]=grid[start:start+2]
            elif not first and a=="new":
                grid=d.c.unpack(entry["result"]["U"],8,64)
                for q,j in product(d.Q,repeat=2):
                    start=(4*q+j)*4
                    controls[(b,i,dom,o),q,j]=[grid[start+v] for v in (2,3,0,1)]
    assert len(controls)==768*16 and all(None not in v for v in controls.values())
    return controls


def check_rows(rec,modes,records,stats):
    assert set(rec["rows"])==set(modes)
    assert list(d.f.condition(records))==rec["condition"]
    i,j=rec["positions"]
    assert 0<i<j and len(rec["sha"])==64
    for method,block in rec["rows"].items():
        assert len(block["z"])==16
        assert all(len(x)==8 and all(map(isfinite,x)) for x in block["z"])
        assert all(isfinite(v) and v>=0 for v in block["check"])
        rel,moved,size,mass,over=block["check"]
        assert rel<.012 and over<1.e-6 and moved<=mass+.000001 and mass<=1.00001
        stats["max_relative"]=max(stats["max_relative"],rel)


def literal(tag):
    lookup={}
    for entry in json.loads((p.OUT/f"fact_{tag}.json").read_bytes())["entries"]:
        i,dom,o=entry["job"]
        key="V96",i,dom,o
        for q in d.Q:
            site=d.bank(True)[i]["order"].index(str(q))
            lookup[key,q,site]={k:v["z"][q*4:q*4+4] for k,v in entry["result"]["rows"].items()}
    assert len(lookup)==384*4
    return lookup


def store(rec,parts,key,lookup,stats,probe=False):
    for n,(q,site) in enumerate(parts):
        name=key,q,site
        z={k:v["z"][n*4:n*4+4] for k,v in rec["rows"].items()}
        if name in lookup:
            before=lookup[name]
            assert before.keys()==z.keys()
            for k in z:
                for u,v in zip(before[k],z[k],strict=True):
                    delta(u,v,stats)
        else:
            assert not probe
            lookup[name]=z


def read(tag,stats):
    table,jobs=d.layout(tag)
    data=json.loads((p.OUT/f"interaction_{tag}.json").read_bytes())
    cfg=data["config"]
    assert data["stamp"]==p.fingerprint(cfg) and cfg["tag"]==tag and cfg["batch"]==16
    verify_model(tag,cfg)
    assert cfg["reader"]==d.c.SELECTED[tag]["N"] and cfg["modes"]==list(d.FRESH)
    assert cfg["jobs"]==p.fingerprint(list(jobs.items())) and cfg["keys"]==p.fingerprint(list(table))
    assert set(d.SOURCES+d.files(tag))<=cfg["sources"].keys()
    for name,digest in cfg["sources"].items():
        path=(p.ROOT/name).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==digest
    prev=json.loads((p.OUT/f"fact_{tag}.json").read_bytes())["config"]
    for k in ("tag","model","revision","manifest","torch","transformers","dtype","chat_date"):
        assert cfg[k]==prev[k]
    d.specification(tag)
    lookup=literal(tag)
    probes={}
    hashes=[]
    stats.update(jobs=len(jobs),stamp=data["stamp"],peak=0.,vectors=0,max_relative=0.,direct=0)
    for (job,pairs),entry in zip(jobs.items(),data["entries"],strict=True):
        assert tuple(entry["job"])==job and data["stamp"]==entry["stamp"]
        rec=entry["result"]
        assert rec["pairs"]==[list(v) for v in pairs] and entry["sha"]==p.fingerprint(rec)
        hashes.append(entry["sha"])
        key=job[:4]
        full=d.inputs(key)
        records=d.pack(full,pairs)
        modes=d.f.MODES if key[0]=="V96" else d.FRESH
        check_rows(rec,modes,records,stats)
        store(rec,pairs,key,lookup,stats)
        assert ("direct" in rec)==d.probe(key,job[-1])
        if "direct" in rec:
            probes[key]=rec["direct"]
    for key,probe in probes.items():
        full=d.inputs(key)
        pairs=[]
        for q,x in enumerate(d.EXAMPLES):
            scores=table[key][16*q+x]
            delta(scores,probe["dots"][q],stats)
            assert d.t.best(scores)==probe["picked"][q]
            pairs.append((q,d.t.best(scores)))
            stats["direct"]+=1
        check_rows(probe,d.FRESH,d.pack(full,pairs),stats)
        store(probe,pairs,key,lookup,stats,True)
    assert stats["direct"]==64
    baseline=reference(tag)
    for ident,info in lookup.items():
        for v,w in zip(info["base"],baseline[ident],strict=True):
            delta(v,w,stats)
    stats["entries"]=p.fingerprint(hashes)
    stats["quartets"]=dict(Counter(k[0] for k,q,a in lookup))
    stats["filled_V96"]=stats["quartets"]["V96"]-1536
    assert stats["filled_V96"]=={"g2":4,"q15":8}[tag]
    for key,dots in table.items():
        part={(q,a):lookup[key,q,a] for q,a in set((n//16,j) for n,j in enumerate(d.picks(dots)))}
        yield key,d.inputs(key),dots,part
