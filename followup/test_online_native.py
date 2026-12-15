"""Compare the four-forward implementation to native lookup on CPU fixtures."""
from unittest.mock import patch
import torch

import panel as p
import native as n
import rule_data as rd
import orbit_data as d
import online_text as t
import online_apply as a
import online_run as r
import test_native as tiny


def check(tag):
    model=tiny.fixture(tag)
    heads=([[0,0],[0,1],[0,2]],[1,1])
    bank=d.bank()
    for i,c,o in ((0,"ab",0),(48,"ar",1)):
        words=rd.WORDS[c]
        recs=d.prompt(bank[i],c,1,o,2)
        truth,_=n.block(model,recs,words,True,keep=("F",))
        direct=a.apply(model,recs,words,heads)
        for item,z in zip(recs,direct,strict=True):
            group=[item,*t.variants(item,words,z["original"]["anchor"])]
            for prompt,score in zip(group,[z["original"],*z["variants"]],strict=True):
                val=truth[recs.index(prompt)]
                assert score["sha"]==val["input_sha"]
                assert score["anchor"]==max(range(4),key=lambda j:val["e"+str(j)])
                # Identical sequences can move to a different batch index.
                assert all(abs(score["logits"][j]-val["F"+str(j)])<2.e-6 for j in range(8))
        z=a.apply(model,recs[11:12],words,heads)[0]
        assert [z[k] for k in ("F","T","S")]==[direct[11][k] for k in ("F","T","S")]
    many=r.batch(model,bank[0],(16,0,1,2),heads)
    single=r.batch(model,bank[0],(1,0,1,2),heads)
    assert single[0]["state"]==3 and len(many)==16
    assert single[0]["original_sha"]==many[3]["original_sha"]
    print(tag,"matched all native FP32 variants for two fixtures and singleton paths")


if __name__=="__main__":
    torch.manual_seed(1903)
    torch.set_num_threads(1)
    assert __debug__
    for tag in d.TAGS:
        assert a.sites(tag)[0][0]==p.HEADS[tag][0]
        with patch.dict(p.HEADS,{tag:[[0,0],[1,1]]}):
            check(tag)
