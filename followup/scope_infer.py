"""No-network local scorer for the separate variable-size correction test."""
import argparse
import json
import time
import torch

import dialogue_tokens as t
import panel as p
import native as n
import scope_select as source

CACHE=p.ROOT/"runs"/"scope_size"
BATCH=16


def prepare(tokenizer,items):
    rows=[]
    for info,prompt in source.examples(items):
        # No cue intervention here. Re-use the exact D237 answer boundary test.
        _,seq,answer,spans=t.encode_one(tokenizer,(dict(info,kind="scope"),prompt,0))
        assert not spans
        rows.append((info,seq,answer))
    assert len(rows)==9632 and len({tuple(a) for _,_,a in rows})==1
    assert all(set(meta)=={"index","slot","query"} for meta,_,_ in rows)
    return rows


@torch.inference_mode()
def batch(m,rows):
    meta,seq,answers=zip(*rows)
    tid,mask,last=n.tensorize(seq,m.device)
    idx=torch.arange(len(seq),device=m.device)
    out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=False)
    vec=out.last_hidden_state[idx,last]
    weights=m.m.lm_head.weight[answers[0]].float()
    scores=(vec.float() @ weights.T)/getattr(m.m.config,"logits_scaling",1.)
    assert torch.isfinite(scores).all()
    # Only the two candidates and an out-of-set indicator are exported.
    choice=m.m.lm_head(vec).argmax(-1)
    top=torch.full_like(choice,2)
    for j,key in enumerate(answers[0]):
        top[choice==key]=j
    vals=scores.tolist()
    return [dict(**row,sha=p.fingerprint(seq[i]),length=len(seq[i]),top=z,no=vals[i][0],yes=vals[i][1])
            for i,(row,z) in enumerate(zip(meta,top.tolist()))]


def recheck(tag,rows):
    raw=p.OUT/f"scope_{tag}.csv"
    print(tag,"validated token boundaries",len(rows),"max tokens",max(len(a[1]) for a in rows),flush=True)
    if not raw.is_file():
        return
    for old,(info,seq,a) in zip(p.read_csv(raw),rows,strict=True):
        assert all(old[k]==str(v) for k,v in info.items())
        assert old["sha"]==p.fingerprint(seq) and int(old["length"])==len(seq)
    cfg=json.loads(raw.with_suffix(".json").read_bytes())["config"]
    assert cfg["answer_tokens"]==a and cfg["inputs"]==p.fingerprint([x[1] for x in rows])
    print(tag,"all input hashes and answer token IDs matched",flush=True)


def run(tag,items,limit,tokens):
    if tokens:
        tokenizer=t.AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
        if tag=="g2":
            t.freeze(tokenizer,t.LATER)
        recheck(tag,prepare(tokenizer,items))
        return
    m=n.load(tag)
    rows=prepare(m.t,items)
    cfg=n.provenance(tag,["followup/dialogue_data.py","followup/dialogue_tokens.py",
                           "followup/scope_select.py","followup/scope_infer.py","followup/scope_plan.md"])
    cfg.update(sample=p.filehash(source.SAMPLE),pool=p.filehash(source.POOL),
               inputs=p.fingerprint([x[1] for x in rows]),batch=BATCH,prefix=t.PREFIX,
               answer_tokens=rows[0][2],mode="candidate_only")
    stamp=p.fingerprint(cfg)
    folder=CACHE/tag/stamp
    results=[]
    start=time.monotonic()
    for serial,k in enumerate(range(0,len(rows),BATCH)):
        if serial==limit or (CACHE/"STOP").is_file():
            print(tag,"partial only",serial,flush=True)
            return
        path=folder/f"{serial:03d}.json"
        block=rows[k:k+BATCH]
        if path.exists():
            saved=json.loads(path.read_bytes())
            chunk=saved["rows"]
            assert (saved["stamp"],saved["serial"],saved["sha"])==(stamp,serial,p.fingerprint(chunk))
        else:
            chunk=batch(m,block)
            p.atomic(path,p.json_bytes(dict(stamp=stamp,serial=serial,rows=chunk,sha=p.fingerprint(chunk))))
        for r,(info,seq,_) in zip(chunk,block,strict=True):
            assert all(r[f]==v for f,v in info.items()) and r["sha"]==p.fingerprint(seq)
            results.append({f:r[f] for f in "index slot query sha length top no yes".split()})
        if serial%64==0:
            print(tag,len(results),"/",len(rows),"seconds",round(time.monotonic()-start,1),flush=True)
    assert len(results)==len(rows)
    raw=p.csv_bytes(results)
    manifest=p.json_bytes(dict(config=cfg,stamp=stamp,rows=p.sha(raw)))
    for suffix,data in [("csv",raw),("json",manifest)]:
        dest=p.OUT/f"scope_{tag}.{suffix}"
        if dest.exists() and dest.read_bytes()!=data:
            raise ValueError("Export exists with other bytes "+dest.name)
        if not dest.is_file():
            p.atomic(dest,data)
    recheck(tag,rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=[*p.HEADS,"all"])
    ap.add_argument("--limit",type=int)
    ap.add_argument("--tokens-only",action="store_true")
    args=ap.parse_args()
    if not __debug__ or args.tag=="all" and not args.tokens_only:
        ap.error("Use assertions, and run only one model at a time")
    items,stats=source.items()
    assert p.csv_bytes([r for r,_ in items])==source.SAMPLE.read_bytes()
    assert p.json_bytes(stats)==source.POOL.read_bytes()
    for key in p.HEADS if args.tag=="all" else [args.tag]:
        run(key,items,args.limit,args.tokens_only)
