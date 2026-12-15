"""Check inputs only against the preceding task and local tokenizers."""
import os
import sys
from types import SimpleNamespace

import panel as p
sys.path.insert(0,str(p.ROOT/"experiments"))
os.environ.update(TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import carry
import withhold
import word_cross
import role_data
import routing
from scope_run import encode
from transformers import AutoTokenizer
from granite_context import freeze, LATER


def main():
    assert p.PALETTE==list(carry.PALETTE)
    old = set(carry.NOUNS[0]+carry.NOUNS[1]+role_data.NAMES+role_data.FOILS+word_cross.WORDS)
    old.update(w for entries in withhold.LISTS.values() for ab in entries for w in ab)
    old.update(w for ab in withhold.ALIAS for w in ab)
    old.update("lock clock wheel seat board ring robot bus train fan camera window".split())
    bank=p.histories()
    vocab={n for h in bank for n in h["names"]}
    assert len(vocab)==24 and vocab.isdisjoint(old)
    for tag in p.HEADS:
        print(tag, p.sites(tag), flush=True)
        t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
        if tag=="g2":
            freeze(t,LATER)
        m=SimpleNamespace(t=t)
        assert all(len(t.encode(" "+w,add_special_tokens=False))==1 for w in vocab)
        for model,style in p.PANELS:
            if model!=tag:
                continue
            yes,no=p.WORDS[style]
            count=0
            for h in bank:
                for q in range(4):
                    records=p.prompts(h,q,(yes,no))
                    for i,(_,prompt,_,_) in enumerate(records):
                        expected=carry.prompt(h["names"],[p.PALETTE[int(c)] for c in h["colors"]],
                            list(map(int,h["order"])),tuple(map(int,h["frame"])),list(map(int,format(i,"04b"))),q)
                        assert prompt==expected.replace("accepted",yes).replace("rejected",no)
                    ids,_,_=encode(m,records)
                    assert len(set(map(len,ids)))==1
                    diffs=[i for i,(a,b) in enumerate(zip(ids[0],ids[-1])) if a!=b]
                    assert len(diffs)==4
                    for i,seq in enumerate(ids):
                        bits=format(i,"04b")
                        for j,o in enumerate(h["order"]):
                            assert seq[diffs[j]]==t.encode(" "+(no,yes)[int(bits[int(o)])],add_special_tokens=False)[0]
                        assert all(v==ids[0][k] or k in diffs for k,v in enumerate(seq))
                    count+=16
            print(style,count,"verified prompts",flush=True)


if __name__=="__main__":
    main()
