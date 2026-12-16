"""Independently recover the token batches used in the J96 screening intervention."""
import argparse
from types import SimpleNamespace
import panel as p
import blend_data as bd
from blend_tokens import AutoTokenizer,format_input,freeze,LATER
import mapprobe_data as d


def build(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    bank=bd.bank()
    results=[]
    for i,dom,form,q in d.JOBS:
        block=d.prompts(bank[i],dom,form,q)
        full=[format_input(m,prompt,suffix) for _,prompt,suffix,_ in block]
        seq=t(full,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        assert len(seq)==16 and len(set(map(len,seq)))==1
        changed=[k for k,v in enumerate(zip(*seq)) if len(set(v))>1]
        assert len(changed)==4
        rows=[i+o for i in changed for o in (-2,-1,0,1)]
        ask,=[j for j,x in enumerate(seq[0]) if j>rows[-1] and t.decode([x])=="?"]
        last=len(seq[0])-1
        results.append(dict(job=[i,dom,form,q],seq=p.fingerprint(seq),rows=rows,
                            points=[ask-1,ask,last-1,last],
                            inputs=p.fingerprint([p.fingerprint(x) for x in seq])))
    print(tag,len(results),"batches")
    return results


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    p.export(p.OUT/"mapprobe_tokens.json",
             p.json_bytes({tag:build(tag) for tag in bd.TAGS}),parser.parse_args().write)
