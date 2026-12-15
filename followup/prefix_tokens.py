"""Check token boundaries for both C48 contexts using only the cached tokenizer."""
import argparse
import json
import os
import sys

import confirm_data as d
import panel as p

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(p.ROOT/"experiments"))
from granite_context import freeze,LATER
from transformers import AutoTokenizer

FORMS=("fixed","free")


def setup(t):
    ids=[]
    for space in (" ",""):
        for word in p.PALETTE:
            token,=t.encode(space+word,add_special_tokens=False)
            ids.append(token)
    assert len(set(ids))==16
    colors={}
    for token in sorted(set(t.get_vocab().values())):
        decoded=t.decode([token],skip_special_tokens=True,
                         clean_up_tokenization_spaces=False).strip().lower()
        if decoded in p.PALETTE:
            colors[str(token)]=p.PALETTE.index(decoded)
    assert all(colors[str(t)]==i%8 for i,t in enumerate(ids))
    return ids,colors


def inspect(t,h,q,ids):
    seq={}
    for form in FORMS:
        batch=[]
        for _,prompt,prefix,words in d.records(h,q,form):
            x=t.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,
                                    add_generation_prompt=True)+prefix
            assert words==p.PALETTE
            batch.append(x)
        strings=[s+space+c for s in batch for space in (" ","") for c in p.PALETTE]
        encode=lambda texts:t(texts,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        seq[form]=encode(batch)
        joined=encode(strings)
        for k,code in enumerate(joined):
            assert code==seq[form][k//16]+[ids[k%16]],(form,k)
    for extended,base in zip(seq["fixed"],seq["free"],strict=True):
        assert len(extended)>len(base) and extended[:len(base)]==base
    return seq


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recheck",action="store_true")
    args=ap.parse_args()
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/"g2"),local_files_only=True)
    freeze(t,LATER)
    ids,colors=setup(t)
    print("Color token IDs",ids,"whole first tokens",len(colors),flush=True)
    if args.recheck:
        cfg=json.loads((p.OUT/"prefix_g2.json").read_bytes())["config"]
        assert cfg["candidate_ids"]==ids and colors==cfg["single_colors"]
        old={(int(r["index"]),int(r["q"]),int(r["state"]),r["form"]):r
             for r in p.read_csv(p.OUT/"prefix_g2.csv")}
        assert len(old)==6144
    n=0
    suffixes=set()
    for i,h in enumerate(d.bank()):
        for q in range(4):
            seq=inspect(t,h,q,ids)
            for state in range(16):
                base=seq["free"][state]
                suffixes.add(tuple(seq["fixed"][state][len(base):]))
                for form,rows in seq.items():
                    if args.recheck:
                        r=old[i,q,state,form]
                        assert p.fingerprint(rows[state])==r["input_sha"] and len(rows[state])==int(r["length"])
                    n+=1
    assert len(suffixes)==1
    print("Checked",n,"inputs and",n*16,"boundaries, suffix",suffixes,flush=True)


if __name__=="__main__":
    main()
