"""Token positions for local inference only. Does not save any utterances."""
import os
import re
import sys
from collections import Counter
from types import SimpleNamespace

import panel as p
import dialogue_data as d

sys.path.insert(0,str(p.ROOT/"experiments"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
from granite_context import freeze,LATER
from transformers import AutoTokenizer

PREFIX="The answer is"
SPAN=re.compile(r"\b\w+(?:['’]\w+)?",re.UNICODE)


def encode_one(t,record):
    info,prompt,at=record
    text=t.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,
                               add_generation_prompt=True)+PREFIX
    token=t(text,add_special_tokens=False,return_offsets_mapping=True)
    seq=token["input_ids"]
    answer=[]
    for label in (" No"," Yes"):
        code,=t.encode(label,add_special_tokens=False)
        assert t.encode(text+label,add_special_tokens=False)==seq+[code]
        answer.append(code)
    assert len(set(answer))==2
    start=text.index(prompt)+at
    spans=[]
    if info["kind"]=="E" and d.LABEL_NO.match(prompt[at:]):
        left=text.index("\n",start)
        matches=list(SPAN.finditer(text,start,left))[:2]
        assert len(matches)==2 and matches[0].group(0).lower() in ("no","nope")
        for word in matches:
            ids=[j for j,(b,e) in enumerate(token["offset_mapping"]) if b<word.end() and e>word.start()]
            assert ids and max(ids)<len(seq)-1
            spans.append(ids)
        assert min(spans[1])>max(spans[0])
    return (info,seq,answer,spans)


def validate(t,examples):
    out=[encode_one(t,row) for row in examples]
    assert len(out)==3428
    assert sum(bool(v[-1]) for v in out)==146*4
    assert len({tuple(v[2]) for v in out})==1
    return out


def main():
    rows=d.items()
    examples=list(d.examples(rows))
    for tag in p.HEADS:
        t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
        if tag=="g2":
            freeze(t,LATER)
        out=validate(t,examples)
        print(tag,len(out),max(len(z[1]) for z in out),dict(Counter(len(z[3][0]) for z in out if z[-1])))


if __name__=="__main__":
    main()
