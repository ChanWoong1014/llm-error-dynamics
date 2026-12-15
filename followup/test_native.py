"""Offline CPU integration test using tiny random networks and local tokenizers.

The random networks are fixtures only. They never read checkpoint weights,
write artifacts, use the GPU, or enter any reported result.
"""
import os
from types import SimpleNamespace
from unittest.mock import patch

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import native as n
import panel as p
import rule_run as rr
import rule_data as rd
import dialogue_data as dd
import dialogue_run as dr
import dialogue_tokens as dt
from granite_context import freeze,LATER


def fixture(tag):
    dirname=str(p.ROOT/"models"/tag)
    t=AutoTokenizer.from_pretrained(dirname,local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    cfg=AutoConfig.from_pretrained(dirname,local_files_only=True)
    for k,v in dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,head_dim=8).items():
        setattr(cfg,k,v)
    cfg._attn_implementation="sdpa"
    model=AutoModelForCausalLM.from_config(cfg,dtype=torch.float32).eval().cpu()
    return SimpleNamespace(m=model,t=t,tag=tag,layers=model.model.layers,device="cpu")


def exercise(tag):
    m=fixture(tag)
    h=p.histories()[0]
    rows,checks=n.block(m,p.prompts(h,0,p.WORDS["ar"]),p.WORDS["ar"],control=True)
    assert len(rows)==16 and checks["identity"]
    info=dict(field0="device",field1="track",cue="nope")
    text=["On the radio?","Nope, on the player.","On the player?","Yes."]
    data=[dt.encode_one(m.t,x) for x in dd.examples([(info,text)])]
    out=dr.batch(m,data,True)
    assert len(out["rows"])==16 and out["check"]["identity"]
    if tag in rd.TAGS:
        h=rd.bank()[0]
        for conditions in [("ab","after",0),("ar","before",1)]:
            assert len(rr.single(m,h,conditions))==8
            raw,notes=rr.multi(m,h,0,conditions,True)
            assert len(raw)==16 and notes[0]["identity"]
            if conditions[1]=="after":
                assert not any(x["key"] or x["value"] for x in notes)
    print(tag,"tiny random CPU checks passed",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(4387)
    for tag in p.HEADS:
        with patch.dict(p.HEADS,{tag:[[0,0],[1,1]]}):
            exercise(tag)
