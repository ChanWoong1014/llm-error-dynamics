"""Granite 19->20 at the final prompt position. See notes/verdict_path.md.

Two single-boundary decompositions of the same contribution; do not sum
across decompositions. Only inference on local files. Output is CPU-readable.
"""
from collections import Counter
from itertools import combinations,permutations,product
from pathlib import Path
import argparse,hashlib,json,random,time
import torch
import natural_path as np
from natural_path import (BASE,OUT,carry,rd,make,align,Decoder,FrozenPrefix,
                           native,atomic,save,digest,token_hash,freeze,LATER)

TAG='g2'
SEED=426781
NAMES='lock clock wheel seat board ring robot bus train fan camera window'.split()
MODES='base word uniform identity late_word late_uniform'.split()
SITES=carry.SITES[TAG]
CACHE=BASE/'runs'/'verdict_path_canonical'
STEM='g2_verdict_path'


def new_bank():
    import word_cross
    previous=set(rd.NAMES+rd.FOILS+word_cross.WORDS+sum(carry.NOUNS,[]))
    for pair in carry.ALIAS+carry.NAMES:previous.update(pair)
    assert len(set(NAMES))==12 and not previous.intersection(NAMES)
    rng=random.Random(SEED)
    def perm(seq):
        s=list(seq);rng.shuffle(s)
        return s
    orders=perm(list(permutations(range(4)))*2)
    frames=perm(list(product((0,1),repeat=2))*12)
    seen=set();bank=[]
    for s in range(48):
        if s%3==0:cycle=perm(NAMES)
        names=cycle[4*(s%3):4*(s%3)+4]
        for _ in range(100):
            colors=rd.digits(perm(range(8)))
            pair={tuple(sorted(t)) for t in combinations([(n,colors[2*i:2*i+2]) for i,n in enumerate(names)],2)}
            if seen.isdisjoint(pair):break
        else:raise ValueError('Repeated pair of facts')
        seen.update(pair)
        bank.append(dict(story=s,names=names,order=orders[s],frame=frames[s],colors=colors))
    assert len(seen)==288 and Counter(x for h in bank for x in h['names'])==Counter({n:16 for n in NAMES})
    return bank


def split(a,v,tokens):
    same=tokens[:,:,None]==tokens[:,None,:]
    a_word=(same.float()*a[:,None,:]).sum(2)/same.sum(2)
    a_all=a.mean(1,keepdim=True).expand_as(a)
    one=same.all(2).all(1)
    a_word=torch.where(one[:,None],a_all,a_word)
    for ar in (a_word,a_all):
        torch.testing.assert_close(ar.sum(1),a.sum(1),atol=1.e-6,rtol=1.e-6)
    for i in range(4):
        torch.testing.assert_close((a_word*same[:,i]).sum(1),(a*same[:,i]).sum(1),atol=1.e-6,rtol=1.e-6)
    def agg(w):return (w[:,:,None]*v).sum(1)
    m,cw,all_a=agg(a_all),agg(a_word),agg(a)
    parts=torch.stack((m,cw-m,all_a-cw),1)
    assert (parts[one,1]==0).all()
    torch.testing.assert_close(parts.sum(1),all_a,atol=1.e-5,rtol=1.e-6)
    return parts,all_a,torch.stack((cw, m),1)


def summed_residual(b,j,x,z):
    l=b.layers[j]
    y=x+l.self_attn.o_proj(z.flatten(-2))*b.rescale
    n=l.mlp(l.post_attention_layernorm(y))*b.rescale
    return y,n


def dot(b,k,head,x,keys):
    q=b.qkv(k,x)[0][:,:,head]
    return (q[:,:,None].float()*keys[:,None].float()).sum(-1)*b.layers[k].self_attn.scaling


def cube(b,sites,sender,rank,parts,all_a,keys,late):
    (j,h),(k,g)=sites
    # Three bits for the context (X, B, O); three for M, C and W inside A.
    ctx=torch.arange(8,device=b.dev)
    select=((ctx[:,None]>>torch.arange(3,device=b.dev))&1).float()
    diff=parts[sender]-parts
    shift=(diff[:,None]*select[None,:,:,None]).sum(2)
    # Align the two exact endpoints with the original 16-entry experiment.
    shift[:,0]=0
    shift[:,7]=all_a[sender]-all_a
    # When the between-token component is exactly zero, its toggle is a
    # duplicate intervention. Reuse the same FP32 shifts for these pairs.
    # In particular the joint M,W endpoint must use the original A delta,
    # not its separately rounded expansion. Both input endpoints stay intact.
    null=(parts[:,1]==0).all(1)
    assert torch.equal(null,null[sender])
    for target,anchor in [(2,0),(3,1),(6,4),(5,7)]:
        shift[:,target]=torch.where(null[:,None],shift[:,anchor],shift[:,target])
        assert torch.equal(shift[null,target],shift[null,anchor])
    ix=torch.arange(64,device=b.dev)//8
    row=b.clean[j][:,h]
    source=row.float()[:,None]+shift
    other=row[sender].float()[:,None]-shift.flip(1)
    e=torch.where((ctx&2)[None,:,None,None].bool(),other[:,None],source[:,None]).to(row.dtype)
    e=e.reshape(b.n,64,-1)
    z=torch.where((ix&4)[None,:,None,None].bool(),b.clean[j][sender,None],b.clean[j][:,None])
    z[:,:,h]=e
    x=torch.where((ix&1)[None,:,None].bool(),b.inputs[j][sender],b.inputs[j])
    assert torch.equal(z[:,0],b.clean[j]) and torch.equal(z[:,-1],b.clean[j][sender])
    # Chunks are the same width as in natural_path.contrast.
    ys=[];ns=[];dots=[]
    for k0 in range(0,64,16):
        y,n=summed_residual(b,j,x[:,k0:k0+16],z[:,k0:k0+16])
        ys.append(y);ns.append(n);dots.append(dot(b,k,g,y+n,keys))
    y=torch.cat(ys,1);n=torch.cat(ns,1)
    cross=torch.stack((y[:,7::8]+n[:,0::8],y[:,0::8]+n[:,7::8]),2).flatten(1,2)
    d=torch.cat([*dots,dot(b,k,g,cross,keys)],1)
    assert d.shape==(16,80,4) and torch.isfinite(d).all()
    start=(d[:,0]-late.score).abs().amax(1)
    end=(d[:,63]-late.score[sender]).abs().amax(1)
    assert max(float(start.max()),float(end.max()))<.05
    gaps=d[b.pos,:,rank]-d[b.pos,:,rank[sender]]
    paired=gaps[null,:64].reshape(-1,8,8)
    assert torch.equal(paired[:,:,[0,1,4,5]],paired[:,:,[2,3,6,7]])
    return gaps,start,end


@torch.inference_mode()
def replay(m,h,data,sites,control):
    seq,tid,mask,pos=align(m,h,data)
    b=FrozenPrefix(m,data)
    b.original()
    early=carry.fixed_site(b,pos,sites[0],None)
    late=carry.fixed_site(b,pos,sites[1],None)
    (j,eh),(k,lh)=sites
    assert j+1==k and float(early.mass.max())<=1.000001
    tokens=tid[b.pos[:,None],pos]
    word=torch.tensor([[int(it[0]['status'][idx]) for idx in h['order']] for it in data],device=m.device)
    assert ((word[:,None]==word[:,:,None])==(tokens[:,None]==tokens[:,:,None])).all()
    parts,all_a,means=split(early.weights,early.value,tokens)
    keys=b.cache[k][0][b.pos[:,None],lh//b.r,pos]
    questions=b.pos%4
    rank=torch.tensor([h['order'].index(i) for i in range(4)],device=m.device)[questions]
    sha=[token_hash(s) for s in seq]
    checks=[];cases=[];answers=[]
    def audit(mode,a,ref):
        er=(a-ref).abs()
        checks.append(dict(story=h['story'],block=data[0][0]['status'],kind=mode,n=b.n,
                  mean=float(er.mean()),peak=float(er.max()),different=int((a.argmax(1)!=ref.argmax(1)).sum())))
    audit('hf',b.base,b.hf)
    z=b.clean[j][:,None].expand(-1,3,-1,-1).clone()
    z[:,1:,eh]=z[:,1:,eh].float()+(means-all_a[:,None])
    x=b.inputs[j].expand(-1,3,-1)
    after=b.output(j,x,z)
    scores=dot(b,k,lh,after,keys)
    change=late.mass[:,None,None]*scores.softmax(-1)-late.weights[:,None]
    adjust=(change[:,:,:,None]*late.value[:,None]).sum(2)
    end=b.clean[k][:,None].expand(-1,3,-1,-1).clone()
    end[:,:,lh]=end[:,:,lh].float()+adjust
    whole=b.later(j,x,z)
    ratio=b.later(k,b.inputs[k].expand(-1,3,-1),end)
    full=torch.cat((b.base[:,None],whole[:,1:],ratio),1)
    assert full.shape==(16,6,8) and torch.isfinite(full).all()
    audit('replay',whole[:,0],b.base)
    audit('identity',ratio[:,0],b.base)
    if control:
        for i in (1,2):
            audit(MODES[i],whole[:,i],native(m,b,tid,mask,sites[0],z[:,i,eh]))
            audit(MODES[i+3],ratio[:,i],native(m,b,tid,mask,sites[1],end[:,i,lh]))
    for i,(logits,u) in enumerate(zip(full.tolist(),scores.tolist(),strict=True)):
        meta=data[i][0]
        assert meta['q']==i%4 and meta['story']==h['story']
        r=dict(story=h['story'],status=meta['status'],q=i%4,input_sha=sha[i])
        for name,vals in zip(MODES,logits,strict=True):
            r.update({name+str(a):x for a,x in enumerate(vals)})
        for name,vals in zip(('g','w','u'),u,strict=True):
            r.update({name+str(a):x for a,x in enumerate(vals)})
        answers.append(r)
    for jump in (1,2,3):
        sender=b.pos-questions+(questions+jump)%4
        assert torch.equal(early.value,early.value[sender]) and torch.equal(keys,keys[sender])
        vals,start,end=cube(b,sites,sender,rank,parts,all_a,keys,late)
        for i,(g,s,f) in enumerate(zip(vals.tolist(),start.tolist(),end.tolist(),strict=True)):
            r=dict(story=h['story'],status=data[i][0]['status'],q=i%4,donor=(i%4+jump)%4,
                     input_sha=sha[i],start=s,finish=f)
            r.update({'z'+str(a):x for a,x in enumerate(g)})
            cases.append(r)
    return dict(rows=cases,checks=checks,answers=answers)


def configuration():
    cfg=json.loads((OUT/'g2_natural_path_config.json').read_bytes())
    sig=cfg.pop('signature')
    assert digest(cfg)==sig and digest(cfg['sites'])==digest(SITES) and cfg['day']==14
    src={f:hashlib.sha256(Path(__file__).with_name(f+'.py').read_bytes()).hexdigest()
             for f in [*cfg['source'],'word_cross','verdict_path']}
    assert all(src[k]==v for k,v in cfg['source'].items())
    original=json.loads((OUT/'g2_role_swap_config.json').read_bytes())
    assert original['signature']==cfg['reference'] and digest(original['histories'])==digest(rd.validate())
    return dict(tag=TAG,reference=sig,batch=16,day=14,sites=SITES,methods=MODES,seed=SEED,
                source=src,torch=torch.__version__,banks={'old':list(rd.histories()),'new':new_bank()})


def run(resume):
    cfg=configuration()
    sig=digest(cfg)
    CACHE.mkdir(exist_ok=True,parents=True)
    m=Decoder(TAG,16,granite_day=14)
    start=time.monotonic()
    records=dict(rows=[],answers=[],checks=[])
    for bank,stories in cfg['banks'].items():
        for h in stories:
            s=h['story']
            for k in (0,4,8,12):
                path=CACHE/f'{bank}_{s:02d}_{k:02d}.json'
                key=digest((sig,bank,s,k))
                if resume and path.exists() and (a:=json.loads(path.read_bytes()))['key']==key:
                    result=a['data']
                    assert digest(result)==a['hash']
                else:
                    result=replay(m,h,make(h,k),SITES,k==0)
                    atomic(path,dict(key=key,hash=digest(result),data=result))
                for name,rows in result.items():
                    records[name].extend(dict(bank=bank,**r) for r in rows)
            if (s+1)%8==0:
                print(TAG,bank,s+1,'/48 histories, seconds',round(time.monotonic()-start,1),
                      'peak',max(z['peak'] for z in records['checks']),flush=True)
    assert [len(x) for x in records.values()]==[18432,6144,1536]
    for name,rows in records.items():
        target=OUT/(STEM+'_'+name+'.csv')
        tmp=target.with_suffix('.partial')
        save(tmp,rows);tmp.replace(target)
    atomic(OUT/(STEM+'_config.json'),dict(**cfg,signature=sig))
    print('Two decompositions saved.')


def check():
    from mechanism_checks import tiny
    torch.set_num_threads(2)
    torch.manual_seed(411183)
    m=tiny(TAG)
    freeze(m.t,LATER)
    sites=((0,1),(1,1))
    # Same-token grouping and equivariance of row permutation.
    aa=torch.rand(16,4)
    v=torch.randn(16,4,36)
    for t in (torch.randint(2,(16,4)),torch.ones(16,4)):
        p=split(aa,v,t)[0]
        for order in permutations(range(4)):
            r=split(aa[:,order],v[:,order],(1-t)[:,order])[0]
            torch.testing.assert_close(p,r,atol=1.e-5,rtol=1.e-6)
    for h in new_bank():
        for k in (0,4,8,12):align(m,h,make(h,k))
    for h,dtype,k in ((new_bank()[0],torch.float32,0),(new_bank()[1],torch.float16,12)):
        m.m.to(dtype=dtype)
        d=make(h,k)
        part=replay(m,h,d,sites,True)
        assert [len(part[l]) for l in ('rows','checks','answers')]==[48,7,16]
        prev=np.replay(m,h,d,sites,False)
        lim=.0001 if dtype==torch.float32 else .035
        err=max(r['peak'] for r in part['checks'])
        assert err<lim,err
        lookup={(r['q'],r['donor'],r['status']):r for r in part['rows']}
        for row in prev['rows']:
            q,r,x=row['q'],row['donor'],row['status']
            u=lookup[q,r,x];w=lookup[r,q,x]
            if len(set(x))==1:
                assert all(u['z'+str(i)]==u['z'+str(i^2)] for i in range(64))
            for i in range(16):
                c=(i&1)+((i>>2)<<1)
                assert abs(row[f'g{i}']-u['z'+str(c*8+(7 if i&2 else 0))])<lim
            for i in range(80):
                j=63-i if i<64 else 143-i
                assert abs(u[f'z{i}']+w[f'z{j}'])<lim
        print(TAG,dtype,'question, position, path and forward controls passed.',err)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--execute',action='store_true')
    p.add_argument('--resume',action='store_true')
    opt=p.parse_args()
    if opt.execute:run(opt.resume)
    else:check()
