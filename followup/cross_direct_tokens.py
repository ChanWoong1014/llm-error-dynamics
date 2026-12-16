"""Post-run offline identity check for the separately executed V96 trials."""
import argparse
import json
from types import SimpleNamespace

from blend_tokens import AutoTokenizer,freeze,LATER,format_input
import blend_data as bd
import cross_data as c
import cross_text as ct
import panel as p


def verify(tag):
    raw=json.loads((p.OUT/f"cross_{tag}.json").read_bytes())
    bank=c.bank()
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    count=0
    for entry in raw["entries"]:
        i,dom,code,r,o=entry["job"]
        if i not in c.DIRECT:
            continue
        records=c.prompts(bank[i],dom,code,r,o)
        items=[]
        sig=[]
        for (q,x),obs in zip(c.MIXED,entry["result"]["direct"],strict=True):
            u=records[q][x]
            a=ct.best(obs["loc"])
            assert a==obs["index"]
            items.extend([u,*ct.quartet(u,a)])
            sig.extend([obs["sha"],*(b["sha"] for b in obs["units"])])
        texts=[format_input(m,prompt,suffix) for _,prompt,suffix,_ in items]
        seq=t(texts,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        assert [p.fingerprint(x) for x in seq]==sig
        count+=len(texts)
    assert count==5120
    print(tag,count,"direct V96 token identities",flush=True)


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    verify(parser.parse_args().tag)
