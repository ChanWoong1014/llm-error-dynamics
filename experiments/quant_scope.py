"""Scale/precision sensitivity on the same original and space-corrected inputs.
Never load the seven-billion parameter model at full precision on the local GPU.
"""
import argparse,time,torch
from scope_run import one,Decoder,adapt,infer,average
from scope_stats import analyze
from scope_data import save,data,OUT,TASKS
from dialogue import combined

def run(tag,bs,probe=False):
    assert tag=='q7' or tag.endswith('nf4')
    m=Decoder(tag,bs)
    assert not getattr(m.m,'hf_device_map',{}).get('lm_head','').__str__().startswith(('cpu','disk'))
    if probe:
        rows=infer(m,list(data())[:8],'base')
        print('finite',len(rows),max(abs(r['margin']) for r in rows),'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
        return
    name=OUT/f'{tag}_precision.csv'
    rows=[]
    for d,l in TASKS:
        rows+=one(m,d,l,'test','original' if d=='color' else 'space')
        print(tag,d,l,'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
        save(name.with_suffix('.partial'),rows)
    for l in ['ko','en']:
        x=list(combined(l))
        base=infer(m,x,'base')
        rows+=base+average(tag,x,base)
        for mode in ('focus','explicit'):rows+=infer(m,list(combined(l,mode=mode)),mode)
        print(tag,l,len(rows),round(time.time()-m.start,1),flush=True)
        save(name.with_suffix('.partial'),rows)
    name.with_suffix('.partial').replace(name)
    analyze(name)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q7')
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    run(a.tag,a.bs,a.probe)
