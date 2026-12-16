"""Fixture checks for factorial transformations and whole-residual transplants."""
import torch
import test_native as tiny
import native as n
import blend_data as bd
import signal_data as d
import signal_run as run


@torch.inference_mode()
def exercise(tag):
    m=tiny.fixture(tag)
    h=bd.bank()[0]
    for dom in bd.DOMAINS:
        items=d.batches(h,dom,0)
        source=items[d.VAR[0]]
        for ix,(q,r,b) in enumerate(d.GRID):
            assert source[ix][1].splitlines()[4].endswith(": "+("A" if b else "B")+".")
            for name,records in items.items():
                a,c=d.ids(h,q,name)
                for k,j in zip(("original","proposed"),(a,c)):
                    line,=[v for v in records[ix][1].splitlines() if v.startswith("The "+k+" ")]
                    assert line.endswith(" "+bd.palette(dom)[j]+".")
        trace=run.block(m,items,(1,2))
        batch=n.tokens(m,source)
        seq,tid,mask,last,w,scale=batch
        net=m.m.model
        original=net(input_ids=tid,attention_mask=mask,use_cache=True,output_hidden_states=True)
        for i in (0,1):
            x=original.hidden_states[i][:,-1]
            torch.testing.assert_close(net.norm(x).float()@w.T/scale,torch.tensor(trace["curve"][2*i]))
        z=original.last_hidden_state[:,-1].float()@w.T/scale
        torch.testing.assert_close(z,torch.tensor(trace["base"]["was_is"]["z"]))
        torch.testing.assert_close(z,torch.tensor(run.run_one(m,batch)[0]))
        # Inject an independently assembled quartet into the previous block output.
        def edit(module,args,out):
            value=out if torch.is_tensor(out) else out[0]
            value=value.clone()
            for ix in range(0,16,4):
                u=value[ix:ix+4,-1]
                v=(-u[0]+u[1]+u[2]-u[3])/4
                value[ix:ix+4,-1]=u+torch.stack([v,-v,-v,v])*2
            return value if torch.is_tensor(out) else (value,*out[1:])
        hook=m.layers[0].register_forward_hook(edit)
        try:
            ref=net(input_ids=tid,attention_mask=mask,use_cache=True).last_hidden_state[:,-1]
        finally:
            hook.remove()
        torch.testing.assert_close(ref.float()@w.T/scale,torch.tensor(trace["edits"]["1_invert"]["z"]))
        print("Verified small",tag,dom,len(items),flush=True)


if __name__=="__main__":
    torch.manual_seed(5630)
    torch.set_num_threads(1)
    trial=torch.randn(16,64)
    signs=torch.tensor(d.signs()).view(4,4,1)
    x=trial.reshape(4,4,-1)
    for mode in d.PATCH:
        y,stat=run.alter(trial,mode)
        y=y.reshape_as(x)
        torch.testing.assert_close(y.mean(1),x.mean(1))
        torch.testing.assert_close(stat[:,1],stat[:,2])
        torch.testing.assert_close(stat[:,1],stat[:,0]*(1 if mode=="erase" else 2))
        if mode in ("erase","invert"):
            torch.testing.assert_close((y*signs).mean(1),(x*signs).mean(1)*(0 if mode=="erase" else -1))
    for tag in bd.TAGS:
        exercise(tag)
