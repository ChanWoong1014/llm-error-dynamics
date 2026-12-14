"""Repeat only the four inner views, forcing each row in turn.

The choice of row is made later by a metadata-free function of the four
early score vectors. No new samples here. See notes/role_projection.md.
"""
from itertools import product
from pathlib import Path
import argparse,csv,hashlib,json,time
import torch

import role_data as rd
from role_contrast import STYLES
from role_swap import (Decoder,BASE,OUT,save,encode,carry,positions,freeze,LATER,
                       FrozenPrefix,tensorize,native,token_hash,digest,atomic)
CACHE=BASE/'runs'/'role_projection'


@torch.inference_mode()
def replay(m,data,sites,control):
    b=FrozenPrefix(m,data)
    b.original()
    seq,_,_=encode(m,data)
    tid,mask,last=tensorize(seq,m.device)
    pos=positions(m,data,4)
    assert b.n==16 and (last==last[0]).all() and (pos==pos[0]).all()
    f=carry.fixed_site(b,pos,sites[0],None)
    l=carry.fixed_site(b,pos,sites[1],None)
    k,h=sites[1]
    z=b.clean[k][:,None].expand(-1,4,-1,-1).clone()
    for j in range(4):
        a=carry.bit(torch.full((16,),j,device=m.device,dtype=torch.long))
        z[:,j,h]=z[:,j,h].float()+l.shift(a)
    logits=b.later(k,b.inputs[k].expand(-1,4,-1),z)
    assert logits.shape==(16,4,8) and torch.isfinite(logits).all()
    meta=data[0][0]
    def header():
        return dict(tag=m.tag,story=meta['story'],q=meta['q'],style=meta['style'])
    checks=[]
    if control:
        for j in range(4):
            ref=native(m,b,tid,mask,sites[1],z[:,j,h])
            val=logits[:,j]
            d=(val-ref).abs()
            checks.append(dict(**header(),slot=j,n=16,peak=float(d.max()),mean=float(d.mean()),
                               different=int((ref.argmax(1)!=val.argmax(1)).sum())))
    rows=[]
    for i,(scores,x) in enumerate(zip(logits.tolist(),f.score.tolist(),strict=True)):
        assert data[i][0]['status']==format(i,'04b')
        r=dict(**header(),status=data[i][0]['status'],input_sha=token_hash(seq[i]))
        r.update({'e'+str(j):x[j] for j in range(4)})
        r.update({f'row{j}_{v}':scores[j][v] for j,v in product(range(4),range(8))})
        rows.append(r)
    return dict(rows=rows,checks=checks)


def run(tag,resume):
    cfg=json.loads((OUT/(tag+'_role_swap_config.json')).read_bytes())
    sig=cfg.pop('signature')
    assert digest(cfg)==sig and cfg['tag']==tag
    stories=rd.validate()
    assert cfg['model']==hashlib.sha256((OUT.parent/(tag+'_model.json')).read_bytes()).hexdigest()
    sites=carry.SITES[tag]
    assert digest(cfg['histories'])==digest(stories) and digest(sites)==digest(cfg['sites'])
    assert cfg['day']==(14 if tag=='g2' else None)
    src={f:hashlib.sha256(Path(__file__).with_name(f+'.py').read_bytes()).hexdigest()
         for f in [*cfg['source'],'role_projection','role_contrast']}
    assert all(src[k]==v for k,v in cfg['source'].items())
    conf=dict(tag=tag,reference=sig,batch=16,styles=STYLES,day=cfg['day'],
              sites=sites,torch=torch.__version__,source=src)
    stamp=digest(conf)
    with (OUT/(tag+'_role_swap.csv')).open('r',encoding='utf-8-sig',newline='') as f:
        paired={(int(r['story']),int(r['q']),r['style'],r['status']):r['input_sha']
                for r in csv.DictReader(f) if r['style'] in STYLES}
    assert len(paired)==12288
    name=tag+'_role_projection'
    CACHE.mkdir(exist_ok=True,parents=True)
    m=Decoder(tag,16,granite_day=14)
    rows=[];checks=[];start=time.monotonic()
    for h in stories:
        s=h['story'];path=CACHE/f'{name}_{s:02d}.json'
        key=digest((stamp,s))
        if resume and path.exists() and (r:=json.loads(path.read_bytes()))['key']==key:
            result=r['data']
            assert digest(result)==r['hash']
        else:
            result=dict(rows=[],checks=[])
            for q,style in product(range(4),STYLES):
                part=replay(m,rd.block(h,q,style),sites,q==s%4)
                for k in result:result[k]+=part[k]
            atomic(path,dict(key=key,hash=digest(result),data=result))
        for r in result['rows']:
            assert paired.pop((s,r['q'],r['style'],r['status']))==r['input_sha']
        rows.extend(result['rows']);checks.extend(result['checks'])
        if (s+1)%4==0:
            print(tag,s+1,'/48 histories, seconds',round(time.monotonic()-start,1),
                  'peak',max(z['peak'] for z in checks),'disagreements',sum(z['different'] for z in checks),flush=True)
    assert not paired and (len(rows),len(checks))==(12288,768)
    for suffix,records in [('',rows),('_checks',checks)]:
        path=OUT/(name+suffix+'.csv')
        temp=path.with_suffix('.partial')
        save(temp,records);temp.replace(path)
    atomic(OUT/(name+'_config.json'),dict(**conf,signature=stamp))
    print(tag,'complete',len(rows),len(checks))


def check():
    from mechanism_checks import tiny
    import role_swap
    torch.set_num_threads(2)
    torch.manual_seed(rd.SEED)
    stories=list(rd.histories())
    for tag in ('g2','q15'):
        m=tiny(tag)
        if tag=='g2':freeze(m.t,LATER)
        sites=((0,1),(2,1))
        for s,dtype in enumerate((torch.float32,torch.float16)):
            m.m.to(dtype=dtype)
            for style in STYLES:
                data=rd.block(stories[s],s,style)
                ref=role_swap.replay(m,data,sites,rd.order_for(stories[s],style))
                part=replay(m,data,sites,True)
                assert len(part['checks'])==4
                worst=max(r['peak'] for r in part['checks'])
                assert worst<(.00005 if dtype==torch.float32 else .03),worst
                for a,b in zip(ref['rows'],part['rows'],strict=True):
                    assert a['input_sha']==b['input_sha']
                    assert all(a['e'+str(k)]==b['e'+str(k)] for k in range(4))
                    for t,j in [('carry',a['early']),('route',a['owner'])]:
                        assert all(a[t+str(v)]==b[f'row{j}_{v}'] for v in range(8))
        print(tag,'four forced positions match both previous choices and full-forward controls.')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=['q15','g2'])
    p.add_argument('--resume',action='store_true')
    opt=p.parse_args()
    if opt.tag:run(opt.tag,opt.resume)
    else:check()
