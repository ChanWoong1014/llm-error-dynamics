"""All primary comparisons, same native forward path, matched batch sizes and order.

No new head selection, fitting or tuning on the holdout.
"""
import argparse,time
import numpy as np
import torch
from scope_data import OUT,save,data,isolate
from head_replay import tensorize
from route_eval import NativeIntervention,load_spec
from gates import get_gains,GainHooks
from engine import Decoder
from scope_run import response,infer
from scope_stats import analyze

@torch.inference_mode()
def run(tag,bs):
    m=Decoder(tag,bs)
    j,h=load_spec(tag)['other_top1'][0]
    gain=get_gains(m)
    ops={'base':[]}
    for name in ['route','mask','match','anti-route','ortho']:
        ops['one_'+name]=[(j,h,'span:'+name)]
    for alg in ['ce','pair','shuffle']:ops[alg]=[]
    x=list(data(split='blind'))
    rows=[];checks=[]
    for key,op in ops.items():
        errors=[];out=[]
        for i in range(0,len(x),bs):
            group=x[i:i+bs]
            f=NativeIntervention(m,group,op)
            if key in ['ce','pair','shuffle']:
                with GainHooks(m,gain[key],f.last):
                    z,g,ok=f.run()
            else:z,g,ok=f.run()
            if f.match:errors.extend(f.match)
            out.extend(response(tag,r,key,v,int(t),hit,len(s)) for r,v,t,hit,s in zip(group,z,g,ok,f.seq))
        e=float(torch.stack(errors).max()) if errors else 0.
        assert e<.075 and len(out)==1280
        checks.append(dict(mode=key,n=len(out),max_z_error=e))
        print(tag,key,round(time.time()-m.start,1),e,flush=True)
        rows+=out
        save(OUT/f'{tag}_native_holdout.partial',rows)
    rows+=infer(m,[(r,isolate(p),s,v) for r,p,s,v in x],'focus')
    path=OUT/f'{tag}_native_holdout.csv'
    save(path.with_suffix('.partial'),rows)
    path.with_suffix('.partial').replace(path)
    save(OUT/f'{tag}_native_holdout_checks.csv',checks)
    analyze(path)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=['g2','q15'],required=True)
    p.add_argument('--bs',type=int,default=16)
    a=p.parse_args()
    assert a.bs%8==0
    run(a.tag,a.bs)
