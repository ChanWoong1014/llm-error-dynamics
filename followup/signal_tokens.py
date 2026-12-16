"""Offline, tokenizer-only verification of all original and manipulated prompts."""
import argparse
from types import SimpleNamespace
import panel as p
import blend_data as bd
import signal_data as d
from blend_tokens import AutoTokenizer,format_input,freeze,LATER


def build(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    bank=bd.bank()
    jobs=[]
    for i,dom,o in d.JOBS:
        trials={}
        for name,batch in d.batches(bank[i],dom,o).items():
            texts=[format_input(m,prompt,suffix) for _,prompt,suffix,_ in batch]
            seq=t(texts,add_special_tokens=False,return_attention_mask=False)["input_ids"]
            assert len(seq)==len(d.GRID) and len(set(map(len,seq)))==1
            for k,(q,r,b) in enumerate(d.GRID):
                text=batch[k][1]
                a,c=d.ids(bank[i],q,name)
                for role,j in zip(("original","proposed"),(a,c)):
                    line,=[v for v in text.splitlines() if v.startswith("The "+role+" ")]
                    assert line.endswith(" "+bd.palette(dom)[j]+".")
                assert f"The label A selects the {('proposed','original')[r]} " in text
                assert f"Change for the {bank[i]['names'][q]}: {('B','A')[b]}." in text
                # Exact minimal changes in the occupied slots.
                for step,amount in ((1,1),(2,2),(3,3)):
                    assert sum(u!=v for u,v in zip(seq[k],seq[k^step],strict=True))==amount
                if name=="was_is":
                    for answer in bd.palette(dom):
                        assert t.encode(texts[k]+" "+answer,add_special_tokens=False)==seq[k]+t.encode(
                            " "+answer,add_special_tokens=False)
            trials[name]=dict(sha=[p.fingerprint(x) for x in seq],length=len(seq[0]))
        jobs.append(dict(job=[i,dom,o],identity=p.fingerprint(trials)))
    print(tag,len(jobs),"verified")
    return jobs


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    p.export(p.OUT/"signal_tokens.json",p.json_bytes({tag:build(tag) for tag in bd.TAGS}),args.write)
