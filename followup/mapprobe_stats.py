"""Audit the J96 screen from packed choices and saved floating-point attention scores."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import isfinite

import blend_data as bd
from cancellation_core import top
import mapprobe_data as d
import panel as p
from records import verify_model
from shift import where, emit

PHASE=("earlier","rotation","content","last")
ALL=range(4)


def reference(tag):
    old={}
    ref=json.loads((p.OUT/f"blend_{tag}.json").read_bytes())
    path=p.OUT/f"blend_{tag}.csv"
    assert p.filehash(path)==ref["sha"][".csv"]
    for r in p.read_csv(path):
        i=int(r["index"])
        if i not in d.HIST or (r["code"],r["order"],r["rule"])!=("ab","0","1"):
            continue
        key=i,r["domain"],int(r["q"]),int(r["state"])
        old[key]=dict(sha=r["sha"],early=[float(r["early_"+str(k)]) for k in ALL],
                     B=[float(r["B_"+str(k)]) for k in range(8)])
    assert len(old)==3072
    return ref,old


def check(tag):
    dataset=json.loads((p.OUT/f"mapprobe_{tag}.json").read_bytes())
    cfg=dataset["config"]
    stamp=dataset["stamp"]
    assert stamp==p.fingerprint(cfg) and cfg["tag"]==tag
    verify_model(tag,cfg)
    bank=bd.bank()
    assert cfg["histories"]==p.fingerprint(bank) and cfg["jobs"]==p.fingerprint(d.JOBS)
    assert cfg["batch"]==16 and cfg["prior"]==p.filehash(p.OUT/f"blend_{tag}.json")
    assert set(d.SOURCES)<=cfg["sources"].keys()
    for rel,digest in cfg["sources"].items():
        q=(p.ROOT/rel).resolve()
        assert q.is_relative_to(p.ROOT) and p.filehash(q)==digest
    ref,old=reference(tag)
    assert all(cfg[k]==ref["config"][k] for k in ("tag","dtype","model","revision","sites","torch","chat_date","transformers"))
    n,h=cfg["layers"],cfg["heads"]
    assert (n,h)=={"g2":(40,32),"q15":(28,12)}[tag]
    layer,head=cfg["sites"][0]
    pos=(layer*h+head)*4+3
    width=n*h*4
    cells=defaultdict(list)
    phases=defaultdict(dict)
    result=Counter()
    deltaQ=deltaB=0.
    hashes=[]
    token=json.loads((p.OUT/"mapprobe_tokens.json").read_bytes())[tag]
    for key,entry,expected_batch in zip(d.JOBS,dataset["entries"],token,strict=True):
        i,dom,form,q=key
        assert tuple(entry["job"])==key and entry["stamp"]==stamp
        row=entry["result"]
        assert entry["sha"]==p.fingerprint(row)
        assert list(key)==expected_batch["job"]
        assert all(row[k]==expected_batch[k] for k in ("seq","points","rows"))
        hashes.append(entry["sha"])
        pts,cols=row["points"],row["rows"]
        assert len(set(cols))==16 and cols==sorted(cols) and pts[0]>cols[-1]
        assert pts==[pts[0],pts[0]+1,pts[-1]-1,pts[-1]]
        buf=d.unpack(row["choices"],width*16)
        correct=bank[i]["order"].index(str(q))
        assert len(row["qk"])==len(row["answers"])==16
        for x,(v,z) in enumerate(zip(row["qk"],row["answers"])):
            assert len(z)==8 and len(v)==4 and all(len(a)==4 for a in v)
            assert all(isfinite(t) for a in [*v,z] for t in a)
            chunk=buf[x*width:(x+1)*width]
            cells[dom,form,correct].append(chunk)
            assert (chunk[pos]//16)%4==top(v[3])
            assert (chunk[pos-1]//16)%4==top(v[0])
            if form=="native":
                expected=old[i,dom,q,x]
                deltaQ=max(deltaQ,max(abs(a-b) for a,b in zip(expected["early"],v[3])))
                deltaB=max(deltaB,max(abs(a-b) for a,b in zip(expected["B"],z)))
                result["old_qk_same"]+=int(top(expected["early"])==top(v[3]))
                result["old_B_same"]+=int(top(expected["B"])==top(z))
            phases[i,dom,form,x][q]=v
        if form=="native":
            assert expected_batch["inputs"]==p.fingerprint([old[i,dom,q,x]["sha"] for x in range(16)])
    result.update({"jobs":len(d.JOBS)})
    # Original FP32 values were serialized to nine significant digits.
    assert deltaQ<.0001 and deltaB<.0001 and result["old_qk_same"]==result["old_B_same"]==3072
    report=dict(**result,peak_qk=deltaQ,peak_B=deltaB,stamp=stamp,entries=p.fingerprint(hashes))
    return cfg,cells,phases,report


def counts(cells,n,h):
    """Each byte encodes four key positions. Translate first, sum second."""
    tables={(j,k):bytes(int((x//(4**k))%4==j) for x in range(256)) for j,k in product(ALL,ALL)}
    for dom,form,k in product(bd.DOMAINS,d.TEMPLATES,ALL):
        assert all(len(cells[dom,form,j])==384 for j in ALL)
        # Transpose in small groups to avoid retaining a large list of tuples.
        scores=[0]*(n*h*4)
        for j in ALL:
            examples=cells[dom,form,j]
            for batch in range(0,384,64):
                hits=[buf.translate(tables[j,k]) for buf in examples[batch:batch+64]]
                scores=[a+sum(b) for a,b in zip(scores,zip(*hits),strict=True)]
        for index,num in enumerate(scores):
            lh,query=divmod(index,4)
            l,head=divmod(lh,h)
            yield dict(domain=dom,form=form,query=d.WHERE[query],key=d.KEYS[k],
                       layer=l,head=head,correct=num,total=1536)


def locate(bank,phases):
    groups=defaultdict(Counter)
    for (i,dom,form,state),rows in phases.items():
        assert set(rows)==set(ALL)
        true=[bank[i]["order"].index(str(q)) for q in ALL]
        for t,key in enumerate(PHASE):
            matrix=[rows[q][t] for q in ALL]
            choices,tie=where(matrix,list(ALL))
            demean=[[v-sum(row)/4 for v in row] for row in matrix]
            total=sum(x*x for row in demean for x in row)
            col=4*sum((sum(c)/4)**2 for c in zip(*demean))
            assert col<=total+1.e-7
            out=groups[dom,form,key]
            out.update(dict(n=4,common=col,total=total,ties=int(tie),
                  all_same=int(len(set(choices["raw"]))==1),first=choices["raw"].count(0)))
            for name in ("raw","center","assign"):
                out[name]+=sum(x==y for x,y in zip(choices[name],true))
    return emit(groups,("domain","form","term"))


def changes(bank,groups):
    """Paired changes, distinguishing replacement of query content from RoPE."""
    counts=defaultdict(Counter)
    for (i,dom,form,x),v in groups.items():
        for q in ALL:
            correct=bank[i]["order"].index(str(q))
            for a,b in ((0,1),(0,2),(1,3),(2,3),(0,3)):
                left,right=v[q][a],v[q][b]
                u,t=top(left),top(right)
                change=[f-g for f,g in zip(left,right)]
                center=sum(change)/4
                norm=sum((f-center)**2 for f in change)
                counts[dom,form,PHASE[a],PHASE[b]].update(
                    dict(total=1,changed=int(u!=t),lost=int(u==correct!=t),fixed=int(u!=correct==t),
                         distance2=norm))
    return emit(counts,("domain","form","before","after"))


def analyze(tag):
    cfg,cells,phases,report=check(tag)
    n,h=cfg["layers"],cfg["heads"]
    layer,head=cfg["sites"][0]
    arena=list(counts(cells,n,h))
    out=locate(bd.bank(),phases)
    score={(a["query"],a["key"],a["layer"],a["head"],a["domain"],a["form"]):a["correct"] for a in arena}
    assert len(score)==len(arena)==n*h*16*6
    for v in out:
        if v["term"] in ("last","earlier"):
            q="last" if v["term"]=="last" else "penultimate"
            assert v["n"]==1536 and v["raw"]==score[q,"label",layer,head,v["domain"],v["form"]]
    def rank(key):
        pair=[score[(*key,dom,"native")] for dom in bd.DOMAINS]
        return -min(pair),-sum(pair),key
    keys=list(product(d.WHERE,d.KEYS,range(n),range(h)))
    summary=[]
    for kind,key in (("old",("last","label",layer,head)),
                     ("last_label",min((a for a in keys if a[:2]==("last","label")),key=rank)),
                     ("all",min(keys,key=rank))):
        for form in d.TEMPLATES:
            a,b,l,j=key
            summary.append(dict(kind=kind,query=a,key=b,layer=l,head=j,form=form,total=1536,
                                **{dom:score[(*key,dom,form)] for dom in bd.DOMAINS}))
    return dict(grid=arena,phases=out,screen=summary,changes=changes(bd.bank(),phases)),report


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    tables,report=analyze(a.tag)
    for key,rows in tables.items():
        p.export(p.OUT/("mapprobe_"+a.tag+"_"+key+".csv"),p.csv_bytes(rows),a.write)
    p.export(p.OUT/f"mapprobe_{a.tag}_audit.json",p.json_bytes(report),a.write)
    print(a.tag,"verified",report)
    print(*tables["screen"][::3],sep="\n")
