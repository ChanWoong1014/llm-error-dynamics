"""Compare actual hook outputs with independent full attention on CPU networks."""
import torch

import framing_data as d
import framing_apply as app
import test_native as tiny
from test_swap_native import propensities,reference


@torch.inference_mode()
def check(tag):
    m=tiny.fixture(tag)
    sites=dict(H=[(0,0),(1,1),(1,3)],control=[(0,1),(1,0),(1,2)])
    cases=0
    for job in ((0,"color",0,0),(24,"location",1,0),(1,"location",0,1)):
        key=job[:3]
        pairs=d.reference_pairs(key)
        if job[3]:
            pairs=tuple((q,(site+1)%4) for q,site in pairs)
        rows=d.prompts(key,pairs)
        result=app.block(m,job,pairs,sites)
        for k in d.ARMS:
            full=torch.tensor(d.it.c.unpack(result["scores"][k]["log"],26,16))[:,:8]
            plain=reference(m,rows[k],None,[])
            torch.testing.assert_close(full,plain)
        if job[3]:
            assert "transfer" not in result and "identity" not in result
            continue
        odds={k:propensities(m,rows[k]) for k in d.REFERENCE}
        for j,k in enumerate(d.REFERENCE):
            for path in ("identity","transfer"):
                sender=k if path=="identity" else d.REFERENCE[1-j]
                for group,chosen in sites.items():
                    target=reference(m,rows[k],odds[sender],chosen)
                    packet=result[path][group][k]
                    obs=torch.tensor(d.it.c.unpack(packet["log"],8,16))
                    torch.testing.assert_close(target,obs,rtol=2.e-5,atol=1.e-6)
                    if path=="identity":
                        assert packet["change"][1]<1.e-6
                    cases+=16
    assert cases==256
    print(tag,cases,"independent distributions on small CPU fixtures")


if __name__=="__main__":
    assert __debug__
    torch.manual_seed(9313)
    torch.set_num_threads(1)
    for model in ("q15","g2"):
        check(model)
