"""CPU-only fixture for the direct P48 swaps. Reads local tokenizer and config."""
from unittest.mock import patch
import torch
import panel as p
import pathway_data as pd
import pathway_run as pr
import test_native as tiny


def synthetic():
    torch.manual_seed(4947)
    peer=torch.arange(16)^4
    pos=5
    v=torch.randn((16,24,8))
    v[:,:pos]=0.
    a=torch.randn((16,24)).softmax(1)
    for dtype in (torch.float32,torch.float16):
        obs=dict(a=a,v=v,z=(a[:,:,None]*v).sum(1).to(dtype))
        hybrid=pr.mix(obs,peer,pos)
        err=pr.independent_check(obs,peer,pos,hybrid)
        assert err<.0015
        for key in range(8):
            assert torch.equal(hybrid[key],hybrid[key^7][peer])
        assert torch.equal(hybrid["mid"],(obs["z"].float()+.5*a[:,pos,None]*(v[peer,pos]-v[:,pos])).to(dtype))
    bad=v.clone()
    bad[0,2,0]=1
    try:
        pr.mix(dict(obs,v=bad),peer,pos)
    except AssertionError:
        pass
    else:
        raise AssertionError("Mismatched prefix should fail")


def main():
    assert __debug__
    torch.set_num_threads(1)
    pd.design()
    synthetic()
    data=pd.bank()
    with patch.dict(p.HEADS,{"g2":[[0,0],[1,1]]}):
        m=tiny.fixture("g2")
        assert m.device=="cpu" and len(m.layers)==2
        for f in range(4):
            h=next(x for x in data if x["order"][0]==str(f))
            for q in (f,(f+1)%4):
                result=pr.block(m,h,pd.CODES[f%2],f//2,q)
                assert result["stats"]["identity"]==(q==f)
                assert len(result["rows"])==16
                assert len({r["sha"] for r in result["rows"]})==16
                assert any(r["h0_"+str(j)]!=r["h1_"+str(j)] for r in result["rows"] for j in range(8))
    print("CPU swaps in both precisions, all four first positions, and eight tiny blocks agree")


if __name__=="__main__":
    main()
