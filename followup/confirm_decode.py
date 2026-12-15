"""Optional independent local tokenizer audit of all stored greedy token IDs."""
import os
import sys
import re
import json
import panel as p
import confirm_data as d

os.environ.update(TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
from transformers import AutoTokenizer


def main():
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/"g2"),local_files_only=True)
    cfg=json.loads((p.OUT/"confirm_free.json").read_bytes())["config"]
    eos=set(cfg["eos"])
    total=0
    for r in p.read_csv(p.OUT/"confirm_free.csv"):
        for method in d.SINGLE:
            values=list(map(int,r[method+"_ids"].split()))
            stop=values[-1] in eos
            raw=values[:-1] if stop else values
            assert len(values)<=12 and not eos.intersection(raw)
            text=t.decode(raw,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip().lower()
            first=-1
            strict=-1
            for k,name in enumerate(p.PALETTE):
                if re.match(name+r"\b",text):
                    first=k
                    if stop and text in (name,name+"."):
                        strict=k
            assert first==int(r[method+"_choice"]) and strict==int(r[method+"_strict"])
            assert int(stop)==int(r[method+"_stopped"]) and len(raw)==int(r[method+"_length"])
            total+=1
    assert total==21504
    print("all generated results decoded",total)


if __name__=="__main__":
    main()
