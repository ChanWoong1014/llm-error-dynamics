"""Compare all supplement token streams against the local offline tokenizers."""
import argparse
import json
from types import SimpleNamespace

from blend_tokens import AutoTokenizer,freeze,LATER,format_input
import interaction_data as d
import panel as p


def check(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    def tokenize(records):
        texts=[format_input(m,body,suffix) for _,body,suffix,_ in records]
        raw=t(texts,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        assert len(set(map(len,raw)))==1
        return raw
    def compare(records,z):
        raw=tokenize(records)
        assert p.fingerprint(list(map(p.fingerprint,raw)))==z["sha"]
        for record,ids in zip(records,raw,strict=True):
            words=[line[:-1].split()[-1] for line in record[1].splitlines()[2:4]]
            assert [t.decode([ids[k]]) for k in z["positions"]]==[" "+w for w in words]
        return len(raw)
    total=probes=0
    jobs=d.layout(tag)[1]
    doc=json.loads((p.OUT/f"interaction_{tag}.json").read_bytes())
    for (job,pairs),entry in zip(jobs.items(),doc["entries"],strict=True):
        assert tuple(entry["job"])==job
        key=job[:4]
        full=d.inputs(key)
        row=entry["result"]
        total+=compare(d.pack(full,pairs),row)
        if "direct" in row:
            a=row["direct"]
            sample=d.example_rows(full)[:4]
            assert list(map(p.fingerprint,tokenize(sample)))==a["full"]
            parts=[rec for orig,site in zip(sample,a["picked"],strict=True)
                   for rec in d.canonical(orig,site)]
            total+=compare(parts,a)
            probes+=len(sample)
    assert probes==64 and total==16*(len(jobs)+16)
    print(tag,"supplement tokens",total,"shorts and",probes,"full inputs verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.c.bd.TAGS)
    check(parser.parse_args().tag)
