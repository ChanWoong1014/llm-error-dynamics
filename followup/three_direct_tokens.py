"""Re-tokenize the direct nine-variant trials without loading weights."""
import argparse
import json
from types import SimpleNamespace
import panel as p
import three_data as d
import three_text as w
from blend_tokens import AutoTokenizer,freeze,LATER,format_input


def verify(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    bank=d.bank()
    n=0
    raw=json.loads((p.OUT/f"three_{tag}.json").read_bytes())
    for entry in raw["entries"]:
        i,dom,form,pi=entry["job"]
        if i not in d.DIRECT:
            continue
        rows=d.build(bank[i],dom,form,pi)
        items=[]
        wanted=[]
        for (q,x),data in zip(d.MIXED,entry["result"]["direct"],strict=True):
            record=rows[27*q+x]
            assert data["position"]==w.best(data["sites"])
            items.extend([record,*w.grid(record,data["position"])])
            wanted.extend([data["sha"],*data["short"]])
        lines=[format_input(m,text,prefix) for _,text,prefix,_ in items]
        tokens=t(lines,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        assert list(map(p.fingerprint,tokens))==wanted
        n+=len(items)
    assert n==4320
    print(tag,n,"direct three-state inputs checked")


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.bd.TAGS)
    verify(parser.parse_args().tag)
