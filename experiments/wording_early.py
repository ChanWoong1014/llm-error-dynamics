"""Factorial readout of the previously selected, early question-site intervention."""
import argparse,hashlib,time
import torch
import numpy as np
from scope_data import OUT,save
from scope_run import Decoder,response
from early_path import parts,array_pos,validate_tags
from edge import verify,run_site
from wording import inputs,frames,render,N

@torch.inference_mode()
def batch(m,x,source,reader):
    seq=verify(m,x)
    pos=parts(m,x)['noun']
    indices={'noun':array_pos(m,pos)}
    table=[]
    for mode in ('base','delimiter'):
        f=run_site(m,x,source,reader,indices,mode)
        z,g,free=f.run()
        e=max((float(t) for t in f.match),default=0.)
        assert e<.075,(mode,e)
        table.extend(response(m.tag,item,mode,a,int(b),int(c)) for item,a,b,c in zip(x,z,g,free))
    _,pairs=f.tmp[source[0]]
    (wa,va),(wb,vb)=pairs['own'],pairs['other']
    assert (wa>1.e-14).all() and (wb>0).all() and (wa+wb<=1.00001).all()
    shift=(wb*va/wa-vb).norm(dim=-1).flatten()
    values=torch.stack([wa.flatten(),wb.flatten(),shift],1).cpu().tolist()
    assert len(values)==len(x)
    for i,(u,v,d) in enumerate(values):
        before=seq[i][:pos[i][0]+1]
        h=hashlib.sha256(np.asarray(before,dtype='<i4').tobytes()).hexdigest()
        for k in (i,len(x)+i):
            table[k].update(weight_own=u,weight_other=v,shift_norm=d,through_noun=h,
                            reconstruction_error=e,source_pos=pos[i][0],length=len(seq[i]))
    return table

def check():
    from mechanism_checks import tiny
    torch.manual_seed(42)
    m=tiny('q3')
    parts0=list(frames())[0]
    for mask in range(32):
        a,b=[batch(m,list(render(parts0,s)),(1,1),(2,1)) for s in (mask,mask+32)]
        assert len(a)==len(b)==16
        for r,s in zip(a,b):
            assert r['through_noun']==s['through_noun']
            for k in ('weight_own','weight_other','shift_norm'):
                assert np.isclose(r[k],s[k],atol=2.e-6)
    print('Tiny causal prefix and native edit passed on 64 forms; 1 history, 1024 responses.',flush=True)

def run(bs):
    assert bs%8==0 and (N*8)%bs==0
    m=Decoder('q3',bs)
    meta=validate_tags(m)
    assert meta['winner']==[21,6] and meta['position']=='noun'
    x=list(inputs());out=[]
    for offset in range(0,len(x),bs):
        out+=batch(m,x[offset:offset+bs],meta['winner'],meta['reader'])
        if (offset+bs)%(4*N*8)==0:print('q3 early', (offset+bs)//(N*8),'/ 64 forms',round(time.time()-m.start,1),flush=True)
    assert len(out)==2*64*N*8
    save(OUT/'q3_wording_early.csv',out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if a.execute:run(a.bs)
    else:check()
