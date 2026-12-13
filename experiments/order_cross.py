"""Cross fact and verdict order within the same two-object records, Qwen 3B.

--execute runs the real checkpoint. Default is a CPU structural/miniature check.
Only two end-point interventions are run. Ownership-blind positional policies
can be recovered exactly by choosing between the two end points before scoring.
"""
from __future__ import annotations
from collections import Counter
from itertools import product
from pathlib import Path
import argparse,hashlib,json,re,time
import torch
from scope_run import Decoder,response
from scope_data import OUT,save
from early_path import parts,array_pos,validate_tags
from edge import verify,run_site
from relay import population,NEW
from free_calibration import layouts
from wording import render

AREAS=('reused','plain','shop')
N={'reused':640,'plain':128,'shop':128}
CACHE=OUT.parents[1]/'runs'/'order_cross'
MODES=('base','delimiter','anti')

def permute(x,f,o):
    r,p,s,v=x
    l=p.splitlines()
    assert len(l)==8 and s=='The final color is'
    # The fact grouping and order of old/proposed values stay unchanged.
    if f:
        first=l[1:5]
        l[1:5]=[first[t] for t in ([2,3,0,1] if r['frame'][1]=='1' else [1,0,3,2])]
    if r['order']!=o:l[5],l[6]=l[6],l[5]
    return dict(r,order=o),'\n'.join(l),s,v

def materialize():
    ref=population(NEW)
    data=list(layouts())
    for area in AREAS:
        items=[]
        if area=='reused':source=[x for x in ref if x[0]['a']==x[0]['b']==0]
        else:
            source=[]
            for i,(nm,c),_,layout in data:
                source+=list(render((i,[nm,nm],c,layout),0 if area=='plain' else 30))
        for x in source:
            r,p,s,v=x
            for f,o in product(range(2),repeat=2):
                m,t,s,y=permute(x,f,o)
                items.append((dict(m,split=area,fact=f,initial=r['order']),t,s,y))
        yield area,items

def validate(data):
    seen=set()
    for name,items in data:
        n=N[name];size=8 if name=='reused' else 32
        assert len(items)==n*size and set(Counter(r['story'] for r,*_ in items).values())=={size}
        for i in range(0,len(items),4):
            group=items[i:i+4]
            assert [(r['fact'],r['order']) for r,*_ in group]==list(product(range(2),repeat=2))
            for r,p,s,v in group:
                assert p not in seen;seen.add(p)
                lines=p.splitlines()
                q=r['q']
                assert r['own']==(r['a'],r['b'])[q] and v==[r[k] for k in ('old','new','other_old','other_new')]
                assert re.search(r'\b'+r['obj']+r'\?',lines[7])
                assert len(re.findall(r'\b'+r['obj']+r'\b',' '.join(lines[1:5])))==2
                assert bool(re.search(r'\b'+r['obj']+r'\b',lines[1]))==(q==r['fact'])
                for j in (q,1-q):
                    obj=r['obj'] if j==q else r['second']
                    w=(r['a'],r['b'])[j]
                    tail=lines[5+(j^r['order'])]
                    assert re.search(r'\b'+obj+r'\b',tail) and tail.endswith([': rejected.',': accepted.'][w])
                    vals=[l.rsplit(' ',1)[1][:-1] for l in lines[1:5] if re.search(r'\b'+obj+r'\b',l)]
                    assert sorted(vals)==sorted(v[:2] if q==j else v[2:])
                canonical=group[0][1].splitlines()
                assert canonical[0]==lines[0] and canonical[-1]==lines[-1]
                assert sorted(canonical[1:5])==sorted(lines[1:5])
                assert sorted(canonical[5:7])==sorted(lines[5:7])
                if r['fact']==0 and r['order']==r['initial'] and name=='reused':
                    assert r['a']==r['b']==0
                    assert r['story']==i//8 and r['q']==(i//4)%2
    assert len(seen)==13312

@torch.inference_mode()
def batch(m,items,source):
    seq=verify(m,items)
    idx={'noun':array_pos(m,parts(m,items)['noun'])}
    z={};err=0.;aux=None
    for k in MODES:
        action=run_site(m,items,source,None,idx,k)
        z[k]=action.run()
        if k=='base':continue
        e=float(torch.stack(action.match).max());err=max(err,e)
        assert err<.075
        _,seg=action.tmp[source[0]]
        a,left=seg['own'];b,right=seg['other']
        assert (a>1.e-14).all() and (b>1.e-14).all()
        dv=(left/a-right/b).norm(dim=-1,keepdim=True)
        obs=torch.cat((a,b,dv,dv*b),dim=-1)[:,0]
        if aux is None:aux=obs
        else:torch.testing.assert_close(obs,aux,rtol=0,atol=1.e-6)
    rows=[]
    for i,(item,(a,b,dv,shift)) in enumerate(zip(items,aux.cpu().tolist(),strict=True)):
        r=item[0]
        meta=dict(fact=r['fact'],initial=r['initial'],mass_own=a,mass_other=b,distance=dv,
                  move=shift,prompt_sha=hashlib.sha256(item[1].encode()).hexdigest()[:16])
        for k in MODES:
            scores,ids,ok=z[k]
            rows.append(dict(**response(m.tag,item,k,scores[i],int(ids[i]),ok[i],len(seq[i])),**meta))
    return dict(rows=rows,error=err)

@torch.inference_mode()
def run(data,bs,resume):
    assert bs in (4,8,16)
    m=Decoder('q3',bs);site=validate_tags(m)['winner']
    assert site==[21,6]
    setup=hashlib.sha256(json.dumps([bs,torch.__version__,site]).encode())
    for name in ['order_cross','scope_run','engine','early_path','route_eval','routing','edge']:
        setup.update(Path(__file__).with_name(name+'.py').read_bytes())
    setup.update((OUT.parent/'q3_model.json').read_bytes())
    CACHE.mkdir(exist_ok=True,parents=True)
    allrows=[];checks=[]
    for area,items in data:
        for start in range(0,len(items),bs):
            x=items[start:start+bs]
            cache=CACHE/f'{area}_{bs}_{start:05}.json'
            key=setup.copy();key.update(json.dumps(x).encode())
            part=json.loads(cache.read_bytes()) if resume and cache.is_file() else {}
            if part.get('sha')!=key.hexdigest():
                part=dict(sha=key.hexdigest(),**batch(m,x,site))
                tmp=cache.with_suffix('.tmp')
                tmp.write_text(json.dumps(part,allow_nan=False),encoding='utf8')
                tmp.replace(cache)
            assert len(part['rows'])==3*bs
            allrows+=part['rows']
            checks.append(dict(split=area,start=start,n=len(x),max_error=part['error']))
            if (start+bs)%256==0:print(area,start+bs,'/',len(items),round(time.time()-m.start,1),flush=True)
    assert len(allrows)==39936
    save(OUT/'q3_order_cross.csv',allrows)
    save(OUT/'q3_order_cross_checks.csv',checks)

def small(data):
    from mechanism_checks import tiny
    torch.manual_seed(712)
    torch.set_num_threads(2)
    m=tiny('q3')
    for area,items in data:
        for x in [items[:16],items[-16:]]:
            a=batch(m,x,[2,1])
            assert len(a['rows'])==48 and a['error']<.0001
            assert all(len(set(len(seq) for seq in verify(m,x[i:i+4])))==1 for i in range(0,16,4))
        print(area,len(items),'distinct matched records, synthetic-weight checks passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--execute',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--bs',type=int,default=16)
    a=p.parse_args()
    data=list(materialize())
    validate(data)
    if a.execute:run(data,a.bs,a.resume)
    else:small(data)
