"""Hash all frozen J96 inputs with both cached tokenizers. No model loading."""
import argparse
import json
import os
import sys
from types import SimpleNamespace
import panel as p
import blend_data as bd
import rule_data as rd
import orbit_data as d

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(p.ROOT/"experiments"))
from transformers import AutoTokenizer
from scope_run import format_input
from granite_context import freeze,LATER

DST=p.ROOT/"followup"/"blend_tokens.json"


def check(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    vocab={w for _,s in bd.VOCAB for w in s.split()}|set(bd.ROOMS+p.PALETTE)|set(sum(rd.WORDS.values(),()))
    ids={w:t.encode(" "+w,add_special_tokens=False) for w in vocab}
    assert len({tuple(v) for v in ids.values()})==len(vocab) and set(map(len,ids.values()))=={1}
    bank=bd.bank()
    names=("full",*bd.MODES)
    buf={k:[] for k in names}
    lengths={dom:{k:set() for k in names} for dom in bd.DOMAINS}
    for j,(i,dom,c,r,o,q) in enumerate(bd.JOBS):
        h=bank[i]
        orig=bd.prompt(h,dom,c,r,o,q)
        yes,no=[ids[a][0] for a in rd.WORDS[c]]
        for kind in names:
            batch=orig if kind=="full" else d.reduce_prompt(orig,kind)
            inputs=[format_input(m,prompt,suffix) for _,prompt,suffix,_ in batch]
            seq=t(inputs,add_special_tokens=False,return_attention_mask=False)["input_ids"]
            assert len(set(map(len,seq)))==1
            lengths[dom][kind].add(len(seq[0]))
            buf[kind].extend(p.fingerprint(a) for a in seq)
            if kind=="full":
                changes=[k for k,(a,b) in enumerate(zip(seq[0],seq[15],strict=True)) if a!=b]
                assert len(changes)==4
                for state,x in enumerate(seq):
                    flags=d.flags(h,state)
                    assert [x[k] for k in changes]==[yes if b=="1" else no for b in flags]
                    assert all(a==b or k in changes for k,(a,b) in enumerate(zip(x,seq[0],strict=True)))
                if j%8==0:
                    for answer in bd.palette(dom):
                        assert t.encode(inputs[0]+" "+answer,add_special_tokens=False)==seq[0]+ids[answer]
            else:
                for (site,b),line in zip(d.REDUCED,batch,strict=True):
                    assert line==bd.compact(orig[15*b],site,kind)
                for a,b in zip(seq[::2],seq[1::2],strict=True):
                    assert [(x,y) for x,y in zip(a,b,strict=True) if x!=y]==[(no,yes)]
        if (j+1)%1536==0:
            print(tag,j+1,"of",len(bd.JOBS),flush=True)
    sizes={domain:{k:sorted(z) for k,z in x.items()} for domain,x in lengths.items()}
    assert all(len(v)==1 for x in sizes.values() for v in x.values())
    protected={k:dict(count=len(z),unique=len(set(z)),sha=p.fingerprint(z)) for k,z in buf.items()}
    assert protected["full"]["count"]==protected["full"]["unique"]==98304
    print(tag,sizes,protected)
    return dict(sizes=sizes,hashes=protected)


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    bd.design()
    out=p.json_bytes({tag:check(tag) for tag in bd.TAGS})
    if a.write and DST.exists() and DST.read_bytes()!=out:
        raise ValueError("A different tokenizer digest already exists")
    p.export(DST,out,a.write)
