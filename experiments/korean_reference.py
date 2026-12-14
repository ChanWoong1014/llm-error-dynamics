"""Post hoc reference-vector controls for experiments/korean.py.

No new evaluation cases. Record native in-model choices for all three
references so the CPU scorer can verify the matched-endpoint lookup.
"""
from itertools import islice
from collections import Counter
import argparse,hashlib,time
import torch
import korean as ko
from dialogue import service_pairs,combined,DIGITS
from scope_data import OUT,save
from scope_run import Decoder
from head_test import load_spec

TAGS=['g2','q15','k21']
REFS={'en_color':'meanq','en_book':'meanq','ko_book':'up_meanq'}
BS=16
def sets(ev):
    originals=list(islice(ko.english(),384))
    eng=[x for x in originals if x[0]['score']==1]
    d={'en_color':eng,'en_book':list(combined('en',24)),'ko_book':list(combined('ko',24))}
    uids={a for group,_ in ev for a,t,v in group}
    texts={t for group,_ in ev for a,t,v in group}
    assert len(uids)==len(texts)==128
    for lang in ('en','ko'):
        svc=service_pairs(lang,24)
        ids={a for g in svc for a,t,v in g}
        phrases={t for g in svc for a,t,v in g}
        assert len(ids)==48 and ids.isdisjoint(uids) and phrases.isdisjoint(texts)
    for name,z in d.items():
        assert len(z)==192 and Counter(x[0]['story'] for x in z)=={i:8 for i in range(24)}
        assert all((v['a'],v['b'],v['q'])==((j//4)%2,(j//2)%2,j%2) for j,(v,*_) in enumerate(z))
    # Same response prefix throughout the target data and Korean references.
    assert all(x[2]=='답: ' for x in d['ko_book'])
    return d

def vector(m,site,items):
    l,h=site
    att=m.layers[l].self_attn
    d=att.head_dim
    cache=[]
    def hook(mod,args,kw):
        hidden=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        cache.append(mod.q_proj(hidden)[:,-1,h*d:(h+1)*d].float().clone())
    handler=att.register_forward_pre_hook(hook,with_kwargs=True)
    try:
        for i in range(0,len(items),BS):
            x,_=ko.encode(m,items[i:i+BS])
            m.m.model(**x,use_cache=False)
    finally:handler.remove()
    vals=torch.cat(cache,dim=0)
    assert vals.shape==(len(items),d) and vals.isfinite().all()
    return vals.mean(0)

def signature(x):return hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()

@torch.inference_mode()
def run(tag,m,site,data,refs,check=False):
    ids=[m.t.encode(v,add_special_tokens=False) for v in DIGITS]
    assert len(set(v[0] for v in ids))==len(ids)==8 and all(len(v)==1 for v in ids)
    ids=[v[0] for v in ids]
    vectors={k:vector(m,site,v) for k,v in refs.items()}
    native=ko.calibration(m,site)
    norm=float(native.norm())
    assert norm>0
    out=[]
    for key,v in vectors.items():
        print(tag,key,'norm',round(float(v.norm()),5),'cosine/color',round(float(torch.cosine_similarity(native,v,dim=0)),5),
              'sha',signature(v)[:16],flush=True)
    if check:
        alt=vector(m,site,list(islice(ko.english(),384)))
        assert torch.equal(alt,native)
    for sp in ko.SPLITS:
        x=list(ko.inputs(data,split=sp))
        assert len(x)==ko.N*8
        for i in range(0,BS if check else len(x),BS):
            b=x[i:i+BS]
            for key,mode in REFS.items():
                v=vectors[key]
                calculated=ko.batch(m,b,site,v,mode,ids)
                stats=dict(reference=key,ref_hash=signature(v),ref_norm=float(v.norm()),
                           english_hash=signature(native),english_norm=norm,
                           cosine=float(torch.cosine_similarity(native,v,dim=0)))
                out.extend(dict(**row,**stats) for row in calculated)
                if check:
                    # Independent lookup without changing the assigned amount.
                    prefix='up_' if mode.startswith('up_') else ''
                    controls={k:ko.batch(m,b,site,v,prefix+k,ids) for k in ('route','reverse','uniform')}
                    for j,r in enumerate(calculated):
                        c='uniform' if r['share']==.5 else 'route' if r['share']==int(r['order']==r['q']) else 'reverse'
                        needle=controls[c][j]
                        assert all(r[k]==needle[k] for k in ['token','closed','choice','share','budget','mass'])
            if not check and (i+BS)%256==0:print(tag,sp,i+BS,len(out),round(time.time()-m.start,1),flush=True)
    if not check:
        assert len(out)==3072
        path=OUT/f'{tag}_kref.csv'
        save(path.with_suffix('.partial'),out)
        path.with_suffix('.partial').replace(path)

def main():
    if not __debug__:raise RuntimeError('Use assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',choices=TAGS)
    a=p.parse_args()
    data=ko.pairs()
    ref=sets(data)
    if a.tag:
        site=load_spec(a.tag)['other_top1'][0]
        run(a.tag,Decoder(a.tag,BS,granite_day=14),site,data,ref)
    else:
        from mechanism_checks import tiny
        torch.set_num_threads(2);torch.manual_seed(141)
        for t in TAGS:run(t,tiny(t),(1,1),data,ref,True)
        print('Passed disjoint reference sets, width controls, identity and direct/endpoint checks.')

if __name__=='__main__':main()
