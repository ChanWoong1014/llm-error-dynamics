"""CPU-only fixture for the direct N48 contrasts. Reads local tokenizer and config."""
from unittest.mock import patch
import torch
import panel as p
import balance_data as pd
import balance_run as pr
import test_native as tiny


def synthetic():
    torch.manual_seed(1831)
    peer=torch.arange(16)^4
    slots=torch.tensor([4,9,14,19]).repeat(16,1)
    pos=4
    v=torch.randn(16,24,8)
    v[:,:pos]=0.
    a=torch.randn(16,24).softmax(1)
    for dtype in (torch.float32,torch.float16):
        obs=dict(a=a,v=v,z=(a[:,:,None]*v).sum(1).to(dtype))
        values,gram,dz,check=pr.divide(obs,peer,slots)
        assert len(values)==19 and check["precision"]<.0015
        assert gram.shape==(16,15) and dz.shape==(16,)
        assert torch.equal(values["mid_"],(obs["z"].float()+.5*a[:,pos,None]*(v[peer,pos]-v[:,pos])).to(dtype))
        z=obs["z"].float()
        for x in range(16):
            y=x^4
            def row(u,i):
                return a[u,i]*v[u,i]
            # Reconstruct known relative contributions without using the implementation formula.
            products=[row(y,i)-row(x,i) for i in range(24)]
            vary=.5*(a[y,pos]+a[x,pos])*(v[y,pos]-v[x,pos])
            other_words=sum(products[i] for i in (9,14,19))
            pieces=[vary,products[pos]-vary,other_words,z[y]-z[x]-products[pos]-other_words]
            for mask in range(16):
                target=z[x]+.5*sum(u for j,u in enumerate(pieces) if mask&(1<<j))
                torch.testing.assert_close(values[f"z{mask}_"][x].float(),target,atol=.001,rtol=.001)
            assert abs(float(dz[x]-(z[y]-z[x]).square().sum()))<1.e-5
        assert torch.equal(values["z15_"],values["z15_"][peer])
        # If the weight agrees, the common shift is zero.
        shared=a.clone()
        shared[peer[:4]]=a[:4]
        shared[peer[8:12]]=a[8:12]
        h=dict(a=shared,v=v,z=(shared[:,:,None]*v).sum(1).to(dtype))
        w=pr.divide(h,peer,slots)[0]
        assert torch.equal(w["mid_"],w["z1_"]) and torch.equal(w["k_"],h["z"])
    bad=v.clone()
    bad[0,2,0]=1.
    try:
        pr.divide(dict(obs,v=bad),peer,slots)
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
                assert any(r["z0_"+str(j)]!=r["z1_"+str(j)] for r in result["rows"] for j in range(8))
    print("N48 center checks in both precisions, all four first positions, and eight tiny blocks agree")


if __name__=="__main__":
    main()
