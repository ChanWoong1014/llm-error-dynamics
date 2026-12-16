"""One complete simulated framing replay, without inference or writes.

All scores below are artificial. Keep the fake files confined to a local dictionary.
The only authentic inputs are the design, model identity and nominal token lengths.
"""
from collections import Counter,defaultdict
import csv
import io
import json
from pathlib import Path
import random
from unittest.mock import patch

import framing_data as d
import framing_recount as audit
import framing_stats as s
import panel as p
from repeat_stats import unit
from transfer_order import label

TAG="q15"
FAKE_REPEAT=p.OUT/f"repeat_{TAG}.json"
FAKE_FRAME=p.OUT/f"framing_{TAG}.json"
matrix=d.it.c.matrix


def synthetic_repeat(rng,meta):
    cfg=dict(meta,tag=TAG,jobs=p.fingerprint(d.it.r.JOBS),histories=p.fingerprint(d.it.bank(False)),
             reader=d.it.c.SELECTED[TAG]["N"])
    stamp=p.fingerprint(cfg)
    entries=[]
    ref=[]
    sums=defaultdict(Counter)
    orig={}
    for job in d.it.r.JOBS:
        i,dom,level,mode,o=job
        result={}
        if level=="new":
            key=i,dom,o
            h=d.it.bank(False)[i]
            sites=[h["order"].index(str(q)) for q in d.it.Q]
            dots=[]
            for q,x in d.it.c.POINTS:
                wrong=x==3 and q<1+i%4 and i%3
                selected=(sites[q]+int(bool(wrong)))%4
                dots.append([int(a==selected) for a in d.it.Q])
            result.update(N=matrix(dots,4,64))
        if (level,mode)==("new","single"):
            inputs=d.full(key)
            zs=[tuple(rng.randint(-2,2) for _ in range(8)) for _ in range(64)]
            basic=[tuple(rng.randrange(3) for _ in range(8)) for _ in range(64)]
            for q in d.it.Q:
                for a in d.it.Q:
                    offs=(q*4+a)*4
                    orig[key,q,a]=[zs[offs+j] for j in (2,3,0,1)]
            result.update(B=matrix(basic,8,64),U=matrix(zs,8,64))
            names=defaultdict(str)
            for n,(q,x) in enumerate(d.it.c.POINTS):
                row=inputs[q][x]
                selected=dots[n].index(1)
                z=unit(zs,q,selected,row)
                names["B"]+=str(audit.winner(basic[n]))
                names["gold"]+=label(row)
                names["N_U"]+=str(audit.winner(z[0]))
                names["N_X"]+=str(audit.winner(d.it.t.difference(z)))
            ref.append(dict(index=i,domain=dom,order=o,**names))
            for k in ("B","N_U","N_X"):
                sums[dom,k].update(audit.compare(names[k],names["gold"],names["B"],names[k]))
                sums[dom,k]["unrelated"]+=3*32
        entries.append(dict(stamp=stamp,job=job,result=result,sha=p.fingerprint(result)))
    assert len(ref)==192
    return p.json_bytes(dict(stamp=stamp,config=cfg,entries=entries)),ref,sums,orig


def synthetic_frame(rng,meta,orig):
    table,queue=d.design(TAG)
    cfg=dict(meta,tag=TAG,**d.configs(TAG,table,queue))
    cfg["sources"]={x:p.filehash(p.ROOT/x) for x in d.sources(TAG)}
    stamp=p.fingerprint(cfg)
    sizes=json.loads(d.sw.u.TOKENFILE.read_bytes())[TAG]["sizes"]
    entries=[]
    def logits():
        return [tuple(rng.randint(-2,2) for _ in range(8)) for _ in range(4)]
    def intervention(score):
        return dict(log=matrix(score,8,16),check=[0.,0.,0.],change=[.125,0.,0.,0.])
    for job,pairs in queue.items():
        key=job[:3]
        full=d.prompts(key,pairs)
        scores={}
        all_z={}
        for arm in d.ARMS:
            matched={(q,a):orig[key,q,a] if arm=="base" else logits() for q,a in set(pairs)}
            z=all_z[arm]=sum((matched[pt] for pt in pairs),[])
            grid=[list(row)+[0.,0.,.125]*20 for row in z]
            scores[arm]=dict(log=matrix(grid,68,16),sha=p.fingerprint(full[arm]),meta=sizes[job[1]][d.sw.BASE])
        result=dict(pairs=pairs,text=p.fingerprint(full),scores=scores)
        if not job[-1]:
            result["transfer"]={g:{k:intervention(sum((logits() for _ in d.it.Q),[]))
                                   for k in d.REFERENCE} for g in d.sw.GROUPS}
        if d.identity(job):
            result["identity"]={g:{k:intervention(all_z[k]) for k in d.REFERENCE} for g in d.sw.GROUPS}
        entries.append(dict(stamp=stamp,job=job,result=result,sha=p.fingerprint(result)))
    return p.json_bytes(dict(stamp=stamp,config=cfg,entries=entries))


def simulate():
    rng=random.Random(221839)
    cfg=json.loads((p.OUT/f"cue_{TAG}.json").read_bytes())["config"]
    meta={k:cfg[k] for k in d.META}
    raw,ref,sums,orig=synthetic_repeat(rng,meta)
    virtual={FAKE_REPEAT:raw}
    saved_read=Path.read_bytes
    saved_sha=p.filehash
    def read(path):
        return virtual[path] if path in virtual else saved_read(path)
    def digest(path):
        return p.sha(virtual[path]) if path in virtual else saved_sha(path)
    def summary(name,tag,**key):
        assert name=="repeat.summary" and tag==TAG and key["mode"]=="single" and key["vocab"]=="new"
        return sums[key["domain"],key["method"]]
    with patch.object(Path,"read_bytes",read),patch.object(p,"filehash",digest):
        virtual[FAKE_FRAME]=synthetic_frame(rng,meta,orig)
        with patch.object(s,"rows",return_value=ref),patch.object(s,"one",summary):
            tables,checks=s.build(TAG)
        assert checks["self_n"]==512 and checks["self_peak"]==checks["peak"]==0.
        assert checks["extra_rows"]>0 and checks["correct_rows"]==768
        assert checks["jobs"]>192 and len(tables["effects"])==540
        reports={"framing."+key:list(csv.DictReader(io.StringIO(p.csv_bytes(values).decode())))
                 for key,values in tables.items()}
        def fetch(table,tag):
            assert tag==TAG
            return reports[table]
        with patch.object(audit,"rows",fetch):
            audit.verify(TAG)
            # One altered winner must not pass the second implementation.
            row=reports["framing.predictions"][3]
            row["field_X"]=str((int(row["field_X"][0])+1)%8)+row["field_X"][1:]
            try:
                audit.votes(TAG,d.it.r.bank(),audit.packets(TAG,d.it.r.bank())[0])
            except AssertionError:
                pass
            else:
                raise AssertionError("Corrupted synthetic prediction passed")
    print("Simulation only, no experiment results:",checks["extra_rows"],"extra rows,",
          checks["jobs"],"batches, corrupt answer rejected")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Active assertions required")
    simulate()
