"""J96 development screen. Four query positions by four row landmarks."""
import base64
from itertools import product
import json
import zlib

import blend_data as bd
import panel as p

HIST=(*range(12),*range(48,60))
TEMPLATES=("native","answer","neutral")
JOBS=list(product(HIST,bd.DOMAINS,TEMPLATES,range(4)))
WHERE=("noun","question","penultimate","last")
KEYS=("noun","colon","label","period")
CACHE=p.ROOT/"runs"/"mapprobe"
SOURCES=["followup/"+name for name in ("shift_plan.md","mapprobe_data.py","mapprobe_run.py",
         "blend_data.py","orbit_data.py","rule_data.py")]


def prompts(h,dom,template,q):
    assert template in TEMPLATES
    source=bd.prompt(h,dom,"ab",1,0,q)
    if template=="native":
        return source
    if template=="answer":
        return [(info,text,"Answer:",palette) for info,text,_,palette in source]
    # Only the eight candidate words and associated fact values differ.
    out=[]
    for info,text,_,_ in bd.prompt(h,"color","ab",1,0,q):
        lines=text.replace("paint decision","update decision").replace("color","code").splitlines()
        for i in range(2,10):
            pre,word=lines[i][:-1].rsplit(" ",1)
            lines[i]=pre+" "+bd.palette(dom)[p.PALETTE.index(word)]+"."
        out.append((info,"\n".join(lines),"Answer:",bd.palette(dom)))
    return out


def pack(data):
    return base64.b64encode(zlib.compress(data,6)).decode("ascii")


def unpack(value,size):
    z=zlib.decompressobj()
    buf=z.decompress(base64.b64decode(value,validate=True),size+1)
    assert z.eof and not z.unused_data and not z.unconsumed_tail and len(buf)==size
    return buf


def sealed(path,data):
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError("Preserve original results "+path.name)
    else:
        p.atomic(path,data)


def checkpoint(folder,n,job,cfg,compute):
    path=folder/f"{n:05d}.json"
    if path.exists():
        rec=json.loads(path.read_bytes())
        assert tuple(rec["job"])==job and cfg==rec["stamp"]
        result=rec["result"]
        assert rec["sha"]==p.fingerprint(result)
    else:
        result=compute()
        rec=dict(job=job,stamp=cfg,result=result,sha=p.fingerprint(result))
        p.atomic(path,p.json_bytes(rec))
    return rec
