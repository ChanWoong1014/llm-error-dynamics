"""Check replay alignment without ever replacing the original Korean bookings experiment.

One GPU at a time. --probe tests the original loading contexts and the order of
reference forward passes on the first batch of each form. --paired performs
the complete, single-process replay for a checkpoint that failed the lookup.
"""
import argparse,time
from itertools import product
import torch
import korean as ko
from korean_reference import BS,REFS,sets,vector,signature
from scope_run import Decoder
from granite_context import freeze,EARLIER,LATER
from scope_data import OUT,save,read
from head_test import load_spec

TAG='g2'
def key(r):
    return r['split'],*(int(r[k]) for k in ('story','a','b','q'))

def snapshot(m,b,site,native,ids):
    values=ko.batch(m,b,site,native,'base',ids,spot=True)
    assert len(values)==BS
    return values

@torch.inference_mode()
def probe_loaded(m,reference_first,label):
    tag=m.tag
    data=ko.pairs()
    refs=sets(data)
    site=load_spec(tag)['other_top1'][0]
    ids=[m.t.encode(v,add_special_tokens=False)[0] for v in ko.DIGITS]
    if reference_first:
        for items in refs.values():vector(m,site,items)
    native=ko.calibration(m,site)
    old={key(r):r for r in read(OUT/f'{tag}_korean.csv') if r['mode']=='base'}
    new={key(r):r for r in read(OUT/f'{tag}_kref.csv') if r['reference']=='en_color'}
    meta=dict(load=label,references_first=reference_first,device=torch.cuda.get_device_name(0),
              torch=str(torch.__version__),native=signature(native))
    out=[]
    for sp in ko.SPLITS:
        data_rows=list(ko.inputs(data,split=sp))
        for offset in [0,len(data_rows)-BS]:
            b=data_rows[offset:offset+BS]
            x,_=ko.encode(m,b)
            xhash=signature(x['input_ids'])
            first=snapshot(m,b,site,native,ids)
            again=snapshot(m,b,site,native,ids)
            for origin,ref in [('original',old),('extension',new),('immediate',{key(r):r for r in again})]:
                a=[ref[key(r)] for r in first]
                assert all(int(p['ntok'])==int(q['ntok']) for p,q in zip(a,first))
                dm=max(abs(float(p['mass'])-q['mass']) for p,q in zip(a,first))
                dr=max(abs(float(p['raw'])-q['raw']) for p,q in zip(a,first))
                out.append(dict(**meta,split=sp,start=offset,input_sha=xhash,source=origin,
                                max_mass=dm,max_ratio=dr,n=BS))
        print(label,reference_first,sp,'maximum mass deviation',
              *(f"{r['source']} {r['max_mass']:.7f}" for r in out[-6:]),flush=True)
    return out

def probe():
    # Sequential loads. Avoid any inference mode interaction across model loads.
    import gc
    out=[]
    for inside,first in product((True,False),repeat=2):
        with torch.inference_mode(inside):
            model=Decoder(TAG,BS,granite_day=14)
        out.extend(probe_loaded(model,first,'inside' if inside else 'outside'))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for sp,i in product(ko.SPLITS,(0,512-BS)):
        assert len({r['input_sha'] for r in out if r['split']==sp and r['start']==i})==1
    assert all(r['max_mass']==r['max_ratio']==0. for r in out if r['source']=='immediate')
    save(OUT/f'{TAG}_kref_probe.csv',out)

@torch.inference_mode()
def paired():
    m=Decoder(TAG,BS,granite_day=14)
    for prefix,date in [('',LATER),('prior_',EARLIER)]:
        print('Controlled date of the system message',date,freeze(m.t,date),flush=True)
        collect(m,prefix)

def collect(m,prefix):
    tag=TAG
    data=ko.pairs()
    refs=sets(data)
    assert m.tag==tag
    site=load_spec(tag)['other_top1'][0]
    ids=[m.t.encode(v,add_special_tokens=False) for v in ko.DIGITS]
    assert len({a[0] for a in ids})==8 and all(len(a)==1 for a in ids)
    ids=[a[0] for a in ids]
    native=ko.calibration(m,site)
    vectors={k:vector(m,site,b) for k,b in refs.items()}
    norms={k:dict(reference=k,ref_hash=signature(v),ref_norm=float(v.norm()),
                  english_hash=signature(native),english_norm=float(native.norm()),
                  cosine=float(torch.cosine_similarity(native,v,dim=0))) for k,v in vectors.items()}
    rows=[];extras=[]
    for sp in ko.SPLITS:
        full=list(ko.inputs(data,split=sp))
        alone=list(ko.inputs(data,split=sp,focus=True))
        for i in range(0,len(full),BS):
            b=full[i:i+BS]
            for mode in ko.ALL:
                batch=alone[i:i+BS] if mode=='focus' else b
                rows.extend(ko.batch(m,batch,site,native,mode,ids,spot=i==0))
            for name,mode in REFS.items():
                values=ko.batch(m,b,site,vectors[name],mode,ids)
                extras.extend(dict(**r,**norms[name]) for r in values)
            if (i+BS)%128==0:
                print(tag,sp,i+BS,len(rows),len(extras),round(time.time()-m.start,1),flush=True)
                for name,result in [('control',rows),('extra',extras)]:
                    save(OUT/f'{tag}_kref_{prefix}{name}.partial',result)
    assert (len(rows),len(extras))==(13312,3072)
    for name in ('control','extra'):
        path=OUT/f'{tag}_kref_{prefix}{name}.partial'
        path.replace(path.with_suffix('.csv'))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required.')
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--probe',action='store_true')
    g.add_argument('--paired',action='store_true')
    if p.parse_args().probe:probe()
    else:paired()
