"""Trace a question swap through the native late query and an imposed index.

See notes/natural_path.md. Four questions differ in exactly one name token.
At the input to the early attention output projection, build the entire
factorial of source and destination activations at the final position.
For nonadjacent layers, previous-position K,V form one additional factor.
"""
import argparse,csv,hashlib,json,time
from pathlib import Path
import torch
from role_swap import (Decoder,BASE,OUT,save,encode,carry,positions,freeze,LATER,
                       FrozenPrefix,tensorize,native,token_hash,digest,atomic)
import role_data as rd

CACHE=BASE/'runs'/'natural_path'
METHODS=('base','early_a','early_all','identity','late_a','late_e','late_rest','late_all','own_index','donor_index')
FACTORS=('residual','verdict','rest_e','other','prefix')


def make(h,k):
    assert k in (0,4,8,12)
    data=[rd.block(h,q,'single') for q in range(4)]
    return [data[q][x] for x in range(k,k+4) for q in range(4)]


def align(m,h,data):
    seq,_,_=encode(m,data)
    tid,mask,last=tensorize(seq,m.device)
    pos=positions(m,data,4)
    assert len(data)==16 and (last==last[0]).all() and (pos==pos[0]).all()
    assert (mask==1).all()
    words=[m.t.encode(' '+w,add_special_tokens=False) for w in h['names']]
    assert all(len(a)==1 for a in words) and len(set(a[0] for a in words))==4
    qindex=torch.arange(16,device=m.device)%4
    for jump in (1,2,3):
        partner=torch.arange(16,device=m.device)-qindex+(qindex+jump)%4
        changed=tid!=tid[partner]
        assert (changed.sum(1)==1).all()
        at=changed.long().argmax(1)
        assert (at==at[0]).all() and (at>pos.max()).all() and (at<last).all()
        assert tid[torch.arange(16,device=m.device),at].tolist()==[a[0] for a in words]*4
    return seq,tid,mask,pos


def step(b,layer,x,sender):
    # The first half reads the original prefix, the second half the donor.
    # In either half the final token K,V are recomputed from the mixed state.
    q,k,v=b.qkv(layer,x)
    d=x.shape[1]//2
    kp,vp=b.cache[layer]
    own=b.attend(layer,q[:,:d],k[:,:d],v[:,:d])
    alt=b.attend(layer,q[:,d:],k[:,d:],v[:,d:],kp[sender,:,:-1],vp[sender,:,:-1])
    return b.output(layer,x,torch.cat((own,alt),1))


def contrast(b,sites,early,late,pos,sender):
    (j,h),(k,g)=sites
    w=16 if k==j+1 else 32
    m=torch.arange(w,device=b.dev)[None,:]
    def use(bit):return (m&bit)!=0
    def choose(bit,t):
        return torch.where(use(bit)[...,None],t[sender,None],t[:,None])
    # A is the attention-weighted sum at just the four decisions.
    a=(early.weights[:,:,None]*early.value).sum(1)
    row=b.clean[j][:,h]
    jump=a[sender]-a
    part=row.float()+jump
    complement=row[sender].float()-jump
    e=torch.where(use(4)[...,None],row[sender,None],row[:,None])
    e=torch.where(((m&6)==2)[...,None],part[:,None].to(e.dtype),e)
    e=torch.where(((m&6)==4)[...,None],complement[:,None].to(e.dtype),e)
    z=torch.where(use(8)[...,None,None],b.clean[j][sender,None],b.clean[j][:,None])
    z[:,:,h]=e
    x=choose(1,b.inputs[j][:,0])
    assert torch.equal(z[:,0],b.clean[j]) and torch.equal(z[:,-1],b.clean[j][sender])
    assert torch.equal(z[:,6,h],row[sender])
    assert torch.equal(x[:,0],b.inputs[j][:,0]) and torch.equal(x[:,-1],b.inputs[j][sender,0])
    after=b.output(j,x,z)
    for layer in range(j+1,k):
        after=step(b,layer,after,sender)
    q=b.qkv(k,after)[0][:,:,g]
    ii=(b.pos[:,None],g//b.r,pos)
    keys=b.cache[k][0][ii]
    # Prompt prefixes before the question have the same token IDs.
    keyerr=(keys.float()-keys[sender].float()).abs().amax((1,2))
    dot=(q[:,:,None].float()*keys[:,None].float()).sum(-1)*b.layers[k].self_attn.scaling
    assert torch.isfinite(dot).all()
    ix=[0,2,6,w-1-6,w-1]
    share=dot[:,ix].softmax(-1)
    change=(late.mass[:,None,None]*share-late.weights[:,None])
    adjust=(change[:,:,:,None]*late.value[:,None]).sum(2)
    end=b.clean[k][:,None].expand(-1,7,-1,-1).clone()
    end[:,:5,g]=end[:,:5,g].float()+adjust
    loc=early.score.argmax(1)
    for dst,source in [(5,loc),(6,loc[sender])]:
        end[:,dst,g]=end[:,dst,g].float()+late.shift(carry.bit(source))
    return dict(z=z[:,[2,6]],last=end,dot=dot,raw_shift=jump.norm(dim=1),
                rounded_shift=(e[:,2].float()-e[:,0].float()).norm(dim=1),
                total_shift=(row[sender].float()-row.float()).norm(dim=1),keyerr=keyerr,
                start=(dot[:,0]-late.score).abs().amax(1),
                finish=(dot[:,-1]-late.score[sender]).abs().amax(1))


@torch.inference_mode()
def replay(m,h,data,sites,control):
    seq,tid,mask,pos=align(m,h,data)
    b=FrozenPrefix(m,data)
    b.original()
    early=carry.fixed_site(b,pos,sites[0],None)
    late=carry.fixed_site(b,pos,sites[1],None)
    (j,eh),(k,lh)=sites
    questions=b.pos%4
    rank=torch.tensor([h['order'].index(i) for i in range(4)],device=m.device)[questions]
    rows=[];checks=[]
    def audit(mode,a,ref):
        er=(a-ref).abs()
        checks.append(dict(tag=m.tag,story=h['story'],block=data[0][0]['status'],kind=mode,n=b.n,
                           mean=float(er.mean()),peak=float(er.max()),
                           different=int((a.argmax(1)!=ref.argmax(1)).sum())))
    audit('hf',b.base,b.hf)
    for jump in (1,2,3):
        sender=b.pos-questions+(questions+jump)%4
        pack=contrast(b,sites,early,late,pos,sender)
        dots=pack['dot']
        w=dots.shape[1]
        assert (pack['keyerr']<.05).all()
        assert (pack['start']<.05).all() and (pack['finish']<.05).all()
        gaps=dots[b.pos,:,rank]-dots[b.pos,:,rank[sender]]
        winner=dots[:,[0,2,6,w-7,w-1]].argmax(2)
        if jump==1:
            # Compare independent reconstructions of intact and patched inputs.
            null=b.later(j,b.inputs[j],b.clean[j][:,None])[:,0]
            audit('replay',null,b.base)
        first=b.later(j,b.inputs[j].expand(-1,2,-1),pack['z'])
        second=b.later(k,b.inputs[k].expand(-1,7,-1),pack['last'])
        full=torch.cat((b.base[:,None],first,second),1)
        assert full.shape==(16,len(METHODS),8) and torch.isfinite(full).all()
        if jump==1:
            audit('identity',second[:,0],b.base)
            if control:
                for i,mode in enumerate(['early_a','early_all']):
                    audit(mode,first[:,i],native(m,b,tid,mask,sites[0],pack['z'][:,i,eh]))
                for i,mode in [(4,'late_all'),(5,'own_index')]:
                    audit(mode,second[:,i],native(m,b,tid,mask,sites[1],pack['last'][:,i,lh]))
        # Late contrast averaged across all replacement orders is computed offline.
        info=torch.stack((rank,rank[sender],early.score.argmax(1),early.score[sender].argmax(1),
            early.mass,late.mass,pack['raw_shift'],pack['rounded_shift'],pack['total_shift'],
            pack['keyerr'],pack['start'],pack['finish'],late.score[b.pos,rank]-late.score[b.pos,rank[sender]],
            late.score[sender,rank]-late.score[sender,rank[sender]]),1).tolist()
        for i,(scores,v,g,locs) in enumerate(zip(full.tolist(),info,gaps.tolist(),winner.tolist(),strict=True)):
            meta=data[i][0]
            assert meta['story']==h['story'] and meta['q']==i%4
            record=dict(tag=m.tag,story=h['story'],q=i%4,donor=(i%4+jump)%4,status=meta['status'],
                     input_sha=token_hash(seq[i]),row=int(v[0]),alt=int(v[1]),pick=int(v[2]),other=int(v[3]))
            record.update(dict(zip(('mass_e','mass_l','norm_a','rounded','norm_e','keyerr','start','finish',
                                     'g_start','g_finish'),v[4:],strict=True)))
            record.update({'g'+str(a):x for a,x in enumerate(g)})
            record.update(dict(zip(('top','top_a','top_e','top_rest','top_all'),locs,strict=True)))
            for label,vals in zip(METHODS,scores,strict=True):
                record.update({label+str(c):f for c,f in enumerate(vals)})
            rows.append(record)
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
         for f in [*cfg['source'],'natural_path']}
    assert all(src[k]==v for k,v in cfg['source'].items())
    conf=dict(tag=tag,reference=sig,batch=16,day=cfg['day'],methods=METHODS,
              factors=FACTORS[:4 if sites[0][0]+1==sites[1][0] else 5],
              sites=sites,torch=torch.__version__,source=src)
    stamp=digest(conf)
    with (OUT/(tag+'_role_swap.csv')).open('r',encoding='utf-8-sig',newline='') as f:
        paired={(int(r['story']),int(r['q']),r['status']):r['input_sha']
                for r in csv.DictReader(f) if r['style']=='single'}
    assert len(paired)==3072
    name=tag+'_natural_path'
    CACHE.mkdir(exist_ok=True,parents=True)
    m=Decoder(tag,16,granite_day=14)
    rows=[];checks=[];start=time.monotonic()
    for h in stories:
        s=h['story']
        for block in (0,4,8,12):
            path=CACHE/f'{name}_{s:02d}_{block:02d}.json'
            key=digest((stamp,s,block))
            if resume and path.exists() and (r:=json.loads(path.read_bytes()))['key']==key:
                result=r['data']
                assert digest(result)==r['hash']
            else:
                result=replay(m,h,make(h,block),sites,block==0)
                atomic(path,dict(key=key,hash=digest(result),data=result))
            for r in result['rows']:
                assert paired[s,r['q'],r['status']]==r['input_sha']
            rows.extend(result['rows']);checks.extend(result['checks'])
        if (s+1)%4==0:
            print(tag,s+1,'/48 histories, seconds',round(time.monotonic()-start,1),
                  'peak',max(z['peak'] for z in checks),'disagreements',sum(z['different'] for z in checks),flush=True)
    assert (len(rows),len(checks))==(9216,768)
    for suffix,records in [('',rows),('_checks',checks)]:
        path=OUT/(name+suffix+'.csv')
        temp=path.with_suffix('.partial')
        save(temp,records);temp.replace(path)
    atomic(OUT/(name+'_config.json'),dict(**conf,signature=stamp))
    print(tag,'complete',len(rows),len(checks))


def check():
    from mechanism_checks import tiny
    torch.set_num_threads(2)
    torch.manual_seed(43197)
    stories=list(rd.histories())
    for tag in ('g2','q15'):
        m=tiny(tag)
        if tag=='g2':freeze(m.t,LATER)
        sites=((0,1),(1 if tag=='g2' else 2,1))
        # Include all noun tokens in the full instruction, not just dictionary entries.
        for h in stories:
            for k in range(0,16,4):align(m,h,make(h,k))
        for s,dtype in enumerate((torch.float32,torch.float16)):
            m.m.to(dtype=dtype)
            h=stories[s]
            part=replay(m,h,make(h,4*s),sites,True)
            assert len(part['checks'])==7 and len(part['rows'])==48
            worst=max(r['peak'] for r in part['checks'])
            assert worst<(.00005 if dtype==torch.float32 else .03),worst
            width=16 if tag=='g2' else 32
            cube={(r['q'],r['donor'],r['status']):r for r in part['rows']}
            for (q,d,x),r in cube.items():
                rev=cube[d,q,x]
                assert abs(r['g0']-r['g_start'])<.015 and abs(r[f'g{width-1}']-r['g_finish'])<.015
                assert max(abs(r[f'g{k}']+rev[f'g{width-1-k}']) for k in range(width))<.015
                assert r['top']==rev['top_all']
                assert r['pick']==rev['other'] and r['row']==rev['alt']
                if r['pick']==r['other']:
                    assert all(r['own_index'+str(k)]==r['donor_index'+str(k)] for k in range(8))
            print(tag,dtype,'matched prompts, full-forward and reversal checks passed.',worst)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=['q15','g2'])
    p.add_argument('--resume',action='store_true')
    opt=p.parse_args()
    if opt.tag:run(opt.tag,opt.resume)
    else:check()
