"""Read V96 with strict origin checks. No CUDA or inference package imports."""
from itertools import product
from math import isfinite
import json

import cross_data as c
import cross_text as ct
import panel as p
from records import verify_model,verify_record

READERS=tuple("_".join(names) for names in product("RLN",("noun","last"),("colon","label")))
ROUTES={"R":"R_last_label","L":"L_last_label","N":"N_noun_colon"}
SCHEMA=set(READERS)|{"B","F","U"}


def metadata(tag,cfg,stamp):
    assert cfg["tag"]==tag and stamp==p.fingerprint(cfg)
    verify_model(tag,cfg)
    assert cfg["batch"]==16 and cfg["sites"]==p.sites(tag)
    assert cfg["readers"]==dict(R=p.HEADS[tag][0],**c.SELECTED[tag])
    assert cfg["histories"]==p.fingerprint(c.bank()) and cfg["jobs"]==p.fingerprint(c.JOBS)
    assert set(c.SOURCES)<=cfg["sources"].keys()
    for rel,digest in cfg["sources"].items():
        path=(p.ROOT/rel).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==digest,rel
    names=[f"blend_{tag}.json",f"shift_{tag}_summary.csv",f"mapprobe_{tag}_screen.csv","cohorts.json"]
    assert cfg["development"]=={k:p.filehash(p.OUT/k) for k in names}
    prior=json.loads((p.OUT/names[0]).read_bytes())["config"]
    for key in ("tag","model","revision","manifest","sites","dtype","chat_date","torch","transformers"):
        assert cfg[key]==prior[key]
    loc=verify_record(f"results/stage2/{tag}_locator.json",cfg["locator_hash"])
    assert loc["split"]=="dev" and loc["tag"]==tag
    assert cfg["locator"]==loc["locator"] and cfg["recipient"]==loc["recipient"]
    rows=p.read_csv(p.OUT/names[2])
    dev={v["kind"]:[int(v["layer"]),int(v["head"])] for v in rows if v["form"]=="native"}
    assert c.SELECTED[tag]==dict(N=dev["all"],L=dev["last_label"])


def expand(row):
    assert set(row["matrices"])==SCHEMA
    return {name:c.unpack(buf,4 if name in READERS else 8,32 if name=="U" else 64)
            for name,buf in row["matrices"].items()}


def short(tables,r,o,q,a,b):
    """Natural input, label flip, role flip, both. No rule reordering."""
    index=(q*4+a)*2
    return tuple(tables[t,o]["U"][index+x] for t,x in ((r,b),(r,b^1),(r^1,b),(r^1,b^1)))


def compare_vectors(a,b):
    assert all(isfinite(v) for v in a) and len(a)==len(b)
    delta=max(abs(x-y) for x,y in zip(a,b))
    assert delta<1.e-4 and ct.best(a)==ct.best(b)
    return delta


def direct_check(h,sets,tables,report):
    for (r,o),items in sets.items():
        for (q,x),out in zip(c.MIXED,items,strict=True):
            ref=tables[r,o]["N_noun_colon"][q*16+x]
            a=ct.best(ref)
            assert out["index"]==a
            delta=compare_vectors(out["loc"],ref)
            b=int(c.d.flags(h,x)[a])
            scores=short(tables,r,o,q,a,b)
            assert len(set(u["sha"] for u in out["units"]))==4
            for actual,expected in zip(out["units"],scores,strict=True):
                delta=max(delta,compare_vectors(actual["logits"],expected))
            ans=ct.difference(scores)
            delta=max(delta,compare_vectors(out["x"],ans))
            assert out["answer"]==ct.best(ans)
            report["direct"]+=1
            report["max_direct_delta"]=max(report["max_direct_delta"],delta)


def load(tag,report):
    data=json.loads((p.OUT/f"cross_{tag}.json").read_bytes())
    cfg=data["config"]
    stamp=data["stamp"]
    metadata(tag,cfg,stamp)
    token=json.loads(c.TOKENS.read_bytes())[tag]
    bank=c.bank()
    report.update(stamp=stamp,jobs=0,max_relative=0.,direct=0,max_direct_delta=0.,sizes=token["sizes"])
    tables={}
    direct={}
    records=[]
    for n,(job,entry) in enumerate(zip(c.JOBS,data["entries"],strict=True)):
        i,dom,code,r,o=job
        assert tuple(entry["job"])==job and entry["stamp"]==stamp
        row=entry["result"]
        assert p.fingerprint(row)==entry["sha"]
        records.append(entry["sha"])
        assert row["inputs"]==token["signatures"][n] and row["meta"]==token["sizes"][dom]
        assert 0<=row["peak"]<.012
        report["jobs"]+=1
        report["max_relative"]=max(report["max_relative"],row["peak"])
        assert (r,o) not in tables
        tables[r,o]=expand(row)
        assert (i in c.DIRECT)==("direct" in row)
        if i in c.DIRECT:
            direct[r,o]=row["direct"]
        if (r,o)==(0,1):
            assert set(tables)=={(1,0),(1,1),(0,0),(0,1)}
            direct_check(bank[i],direct,tables,report)
            yield (i,dom,code),tables
            tables={}
            direct={}
    assert not tables and not direct and report["jobs"]==1536 and report["direct"]==1024
    report["entries"]=p.fingerprint(records)
