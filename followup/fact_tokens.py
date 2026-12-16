"""Offline identity checks of the V96 one-object mechanism prompts."""
import argparse
import json
from types import SimpleNamespace

from blend_tokens import AutoTokenizer,freeze,LATER,format_input
import blend_data as bd
import cross_data as c
import fact_data as d
from fact_stats import JOBS
import panel as p


def check(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    docs=json.loads((p.OUT/f"fact_{tag}.json").read_bytes())
    bank=c.bank()
    sig=[]
    for job,unit in zip(JOBS,docs["entries"],strict=True):
        i,dom,o=job
        records=d.prompts(bank[i],dom,o)
        text=[format_input(m,body,suffix) for _,body,suffix,_ in records]
        seq=t(text,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        row=unit["result"]
        assert p.fingerprint(list(map(p.fingerprint,seq)))==row["sha"]
        for sent,ids in zip(records,seq,strict=True):
            wanted=[line[:-1].rsplit(" ",1)[1] for line in sent[1].splitlines()[2:4]]
            assert [t.decode([ids[j]]) for j in row["positions"]]==[" "+word for word in wanted]
        sig.append(row["sha"])
    info=json.loads((p.OUT/f"fact_{tag}_audit.json").read_bytes())
    assert info["inputs"]==p.fingerprint(sig)
    print(tag,len(sig)*16,"short inputs checked",flush=True)


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    check(parser.parse_args().tag)
