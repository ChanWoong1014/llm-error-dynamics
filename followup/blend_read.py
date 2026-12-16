"""Read-only checks for both two-pass predictions and exhaustive crop controls."""
from collections import Counter
import json
import math
import panel as p
import blend_data as bd
import orbit_data as d
from orbit_read import vec
from records import verify_model, verify_record
from cancellation_core import top,mean


def meta(tag):
    stem="blend_"+tag
    info=json.loads((p.OUT/(stem+".json")).read_bytes())
    cfg=info["config"]
    assert cfg["tag"]==tag and info["stamp"]==p.fingerprint(cfg)
    verify_model(tag,cfg)
    assert cfg["sites"]==p.sites(tag) and cfg["batch"]==16 and cfg["dtype"]=="float16"
    assert cfg["prior"]==p.filehash(p.OUT/("orbit_"+tag+".json"))
    prior=json.loads((p.OUT/("orbit_"+tag+".json")).read_bytes())["config"]
    for k in ("tag","model","revision","sites","dtype","torch","transformers","chat_date"):
        assert cfg[k]==prior[k]
    assert cfg["bank"]==p.fingerprint(bd.bank()) and cfg["jobs"]==p.fingerprint(bd.JOBS)
    # Legacy locator JSON was CRLF at inference and LF in the baseline Git tree.
    spec=verify_record(f"results/stage2/{tag}_locator.json",cfg["locator_file"])
    assert spec["tag"]==tag and spec["split"]=="dev"
    assert cfg["locators"]==spec["locator"] and cfg["recipient"]==spec["recipient"]
    assert set(bd.SOURCES)<=cfg["sources"].keys()
    for rel,digest in cfg["sources"].items():
        path=(p.ROOT/rel).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==digest,rel
    assert info["tokens"]==json.loads((p.ROOT/"followup"/"blend_tokens.json").read_bytes())[tag]
    assert info["sha"]=={k:p.filehash(p.OUT/(stem+k)) for k in (".csv","_cropped.csv")}
    return info


def key(row):
    return tuple(row[k] if k in ("domain","code") else int(row[k]) for k in bd.KEYS)


def unpack(tag,report):
    raw=meta(tag)
    stem="blend_"+tag
    common=iter(p.read_csv(p.OUT/(stem+".csv")))
    reduced=iter(p.read_csv(p.OUT/(stem+"_cropped.csv")))
    digests={k:[] for k in raw["tokens"]["hashes"]}
    field=Counter()
    bank=bd.bank()
    current={}
    crop={}
    maximum=0.
    self_hash={}
    for job,check in zip(bd.JOBS,raw["checks"],strict=True):
        i,domain,c,r,o,q=job
        h=bank[i]
        assert key(check)==job
        assert 0<=check["relative"]<.012
        maximum=max(maximum,check["relative"])
        assert check["positions"]==sorted(set(check["positions"])) and len(check["positions"])==4
        assert 0<check["positions"][0]<check["positions"][-1]<check["sizes"]["full"]-1
        assert {k:[v] for k,v in check["sizes"].items()}==raw["tokens"]["sizes"][domain]
        j=h["order"].index(str(q))
        index={}
        for site,b in d.REDUCED:
            row=next(reduced)
            assert key(row)==job and int(row["site"])==site and int(row["bit"])==b
            record={}
            for mode in bd.MODES:
                digest=row[mode+"_sha"]
                digests[mode].append(digest)
                z=vec(row,mode)
                assert all(math.isfinite(v) for v in z)
                record[mode]=z
                record[mode+"_sha"]=digest
                if site==j and mode=="unit":
                    g=d.target(h,q,b*15,r)
                    assert self_hash.setdefault(digest,(g,z))==(g,z)
            index[site,b]=record
            crop[o,j,site,b]=record
        same=0
        for x in range(16):
            row=next(common)
            assert key(row)==job and int(row["state"])==x
            digests["full"].append(row["sha"])
            bits=d.flags(h,x)
            assert row["bits"]==bits
            e=vec(row,"early",4)
            a=top(e)
            f=bits.index(bits[a])
            assert a==int(row["anchor"]) and f==int(row["first"])
            field["anchor_ties"]+=int(e.count(e[a])>1)
            z={k:vec(row,k) for k in bd.ARMS}
            assert all(math.isfinite(x) for vals in [e,*z.values()] for x in vals)
            if a==f:
                assert z["C"]==z["F"]
                same+=1
            t=index[a,int(bits[a])]
            assert row["chosen_sha"]==t["unit_sha"] and z["Unit"]==t["unit"]
            assert top(mean(z["F"],t["unit"]))==int(row["winner"])
            field["verified"]+=1
            current[o,j,int(bits,2)]=(z,e,d.target(h,q,x,r))
        assert same==check["same"]
        if (o,q)==(1,3):
            assert len(current)==128 and len(crop)==64
            yield (i,domain,c,r),current,crop
            current={}
            crop={}
    assert not current and not crop and next(common,None) is next(reduced,None) is None
    for k,a in digests.items():
        assert raw["tokens"]["hashes"][k]==dict(count=len(a),unique=len(set(a)),sha=p.fingerprint(a))
    assert field["verified"]==98304
    report.update(field,max_relative=maximum,token_info=raw["tokens"],
        known_unit_hashes=len(self_hash),known_unit_hits=sum(g==top(v) for g,v in self_hash.values()))
