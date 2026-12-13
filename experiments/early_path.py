"""Path from a question token to one last-position reader, and full model checks.

Only rows with exactly one differing verdict token can be used for the
diagnostics. Full model fixes need no alternate prompts. See notes/early_path.md.
"""
from copy import copy
from itertools import product
import argparse,random,time,json
import numpy as np
import torch
from head_replay import FrozenPrefix,tensorize,pair_index
from head_scan import gap
from routing import attach,spans,entity
from route_eval import NativeIntervention
from scope_data import OUT,PALETTE,NOUNS,save,read,data,fingerprint
from scope_run import encode,format_input,Decoder,response
from paired import ci
from scope_stats import analyze
from wording import avoid,frames,render

SEED=983617
N=160

def held_out():
    seen=avoid()
    for _,ns,c,_ in frames():
        for n in ns:seen.add(fingerprint(n,c))
    rng=random.Random(SEED)
    layouts=list(product([0,1],repeat=3))
    for s in range(N):
        if s%8==0:rng.shuffle(layouts)
        while True:
            n=rng.sample(sum(NOUNS,[]),2)
            c=rng.sample(PALETTE,4)
            if fingerprint(n,c) not in seen:break
        seen.add(fingerprint(n,c))
        for r,p,suffix,v in render((s,[n,n],c,layouts[s%8]),0):
            yield dict(r,split='bridge'),p,suffix,v

def parts(m,batch):
    """Return positions from raw query text. No gold metadata or target labels."""
    result={'noun':[],'question_mark':[],'noun_all':[],'rest':[]}
    for _,p,s,_ in batch:
        text=format_input(m,p,s)
        line=p.splitlines()[-1]
        name=entity(line)
        ask=text.rindex(line)
        pos=text.index(' '+name+'?',ask)
        mark=text.index('?',pos)
        keys=m.t(text,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
        noun=[k for k,(a,b) in enumerate(keys) if a<mark and b>pos]
        qm=[k for k,(a,b) in enumerate(keys) if a<=mark and b>mark]
        rest=[k for k,(a,b) in enumerate(keys) if a>=ask and b<=pos]
        assert noun and len(qm)==1 and qm[0]==noun[-1]+1 and rest
        for k,values in zip(result,([noun[-1]],qm,noun,rest)):
            result[k].append(values)
    return result

def array_pos(m,ii):
    assert all(len(k)==1 for k in ii)
    return torch.tensor([i[0] for i in ii],device=m.device)

def masked_v(b,j,h,pieces):
    z=b.clean[j][:,h].float()
    _,w=b.attend(j,*b.qkv(j,b.inputs[j]),weights=True)
    val=b.cache[j][1][:,h//b.r,:-1].float()
    weight=w[:,0,h,:-1]
    variants={'base':z}
    for role in ('other','own'):
        delta=weight[...,None]*(val[b.rel[role]]-val)
        for label,indices in pieces.items():
            v=torch.zeros_like(weight)
            for i,a in enumerate(indices):v[i,a]=1
            variants[role+'_'+label]=z+(delta*v[...,None]).sum(1)
    edits=b.clean[j][:,None].expand(-1,len(variants),-1,-1).clone()
    edits[:,:,h]=torch.stack(list(variants.values()),dim=1).to(z.dtype)
    y=b.later(j,b.inputs[j].expand(-1,len(variants),-1),edits)
    assert torch.isfinite(y).all()
    g=gap(y)
    return {name:((g[:,i]-g[:,0])*b.sign(name.split('_')[0])).cpu().numpy()
            for i,name in enumerate(variants) if i}

def truncate(b,pos):
    """Replay just the selected token using unmodified earlier K,V."""
    x=copy(b)
    assert (pos<b.last).all() and (pos>b.changed['own']).all() and (pos>b.changed['other']).all()
    x.last=pos
    x.prefix_mask=x.at[None,:]<pos[:,None]
    tok,_,_=tensorize(encode(x.m,x.items)[0],x.dev)
    model=b.m.m.model
    x.initial=model.embed_tokens(tok[x.pos,pos,None])*getattr(b.c,'embedding_multiplier',1.)
    cos,sin=model.rotary_emb(x.initial,pos[:,None])
    x.cos=cos[:,:,None,:];x.sin=sin[:,:,None,:]
    x.clean=x.inputs=None
    # No need to compute after the receiving layer. Reuse original() for consistency.
    x.original()
    return x

class Feed:
    def __init__(self,b,pos,reader):
        j,h=reader
        self.b=b;self.j=j;self.h=h
        self.t=truncate(b,pos)
        t=self.t
        _,w=b.attend(j,*b.qkv(j,b.inputs[j]),weights=True)
        self.mass=w[b.pos,0,h,pos].reshape(-1,1,1)
        self.current=t.qkv(j,t.inputs[j])[2][:,:,h//b.r,:].float()
        cached=b.cache[j][1][b.pos,h//b.r,pos].float()
        self.err=float((cached-self.current[:,0]).abs().mean())
        assert self.err<.03,self.err
    def out(self,start,x,z):
        t=self.t;b=self.b
        y=t.output(start,x,z)
        for j in range(start+1,self.j):y=t.output(j,y,t.attend(j,*t.qkv(j,y)))
        val=t.qkv(self.j,y)[2][:,:,self.h//b.r,:].float()
        z=b.clean[self.j][:,None].expand(-1,x.shape[1],-1,-1).clone()
        z[:,:,self.h]=(z[:,:,self.h].float()+self.mass*(val-self.current)).to(z.dtype)
        y=b.later(self.j,b.inputs[self.j].expand(-1,x.shape[1],-1),z)
        assert torch.isfinite(y).all()
        return gap(y)
    def scan(self):
        t=self.t
        heads=torch.arange(t.h,device=t.dev)
        layers=[]
        for j in range(self.j):
            z=t.clean[j][:,None].expand(-1,1+2*t.h,-1,-1).clone()
            for i,role in enumerate(('other','own')):
                z[:,1+heads+i*t.h,heads]=t.clean[j][t.rel[role]]
            g=self.out(j,t.inputs[j].expand(-1,z.shape[1],-1),z)
            diffs=(g[:,1:]-g[:,:1]).view(t.n,2,t.h)
            sign=torch.stack([t.sign(k) for k in ('other','own')],1)
            layers.append(diffs*sign[:,:,None])
        return torch.stack(layers,1).cpu().numpy()
    def trace(self,site):
        t=self.t
        j,h=site
        q,k,v=t.qkv(j,t.inputs[j])
        kp,vp=[x[:,:,:-1] for x in t.cache[j]]
        taps={'base':t.clean[j][:,h]}
        for role in ('other','own'):
            donor=t.rel[role]
            taps[role+'_head']=t.clean[j][donor,h]
            taps[role+'_qk']=t.mix(j,role,'qk')[:,0,h]
            taps[role+'_allv']=t.mix(j,role,'v')[:,0,h]
            for label,where in [('before',t.at[None,:]<t.changed[role][:,None]),
                                ('status',t.at[None,:]==t.changed[role][:,None]),
                                ('delimiter',t.at[None,:]==t.changed[role][:,None]+1),
                                ('tail',(t.at[None,:]>t.changed[role][:,None]+1)&t.prefix_mask)]:
                vv=torch.where(where[:,None,:,None],vp[donor],vp)
                taps[role+'_'+label]=t.attend(j,q,k,v,kp,vv)[:,0,h]
        z=t.clean[j][:,None].expand(-1,len(taps),-1,-1).clone()
        z[:,:,h]=torch.stack(list(taps.values()),dim=1)
        g=self.out(j,t.inputs[j].expand(-1,len(taps),-1),z)
        return {name:((g[:,i]-g[:,0])*t.sign(name.split('_')[0])).cpu().numpy() for i,name in enumerate(taps) if i}

class Earlier(NativeIntervention):
    """Apply a full, causal, non-cached intervention at an earlier query position."""
    def __init__(self,m,batch,j,h,pos,kind,location='status'):
        super().__init__(m,batch,[(j,h,'swap' if kind=='swap' else 'span:'+kind)])
        self.diagnostic=kind=='swap'
        self.head=h
        if pos is not None:
            self.last=pos
            self.mask=(torch.arange(self.tid.shape[1],device=m.device)[None,:]<=pos[:,None]).long()
        if self.has_span:
            if location in ('delimiter','both'):
                for key,vec in self.spans.items():
                    assert (vec.sum(1)==1).all()
                    after=vec.roll(1,dims=1)
                    assert not (after&~self.mask.bool()).any()
                    self.spans[key]=after if location=='delimiter' else vec|after
            assert not (self.spans['own']&self.spans['other']).any()
    def modify(self,j):
        if not self.diagnostic:return super().modify(j)
        def f(mod,args):
            v=args[0].clone()
            x=v[self.pos,self.last].view(len(v),self.h,self.d).clone()
            rows=pair_index(len(v),'other',self.m.device)
            x[:,self.head]=x[rows,self.head]
            v[self.pos,self.last]=x.flatten(1)
            return (v,*args[1:])
        return f

def blocks(m,items):
    for offset in range(0,len(items),m.bs):
        batch=items[offset:offset+m.bs]
        b=attach(FrozenPrefix(m,batch));b.original()
        p=parts(m,batch)
        assert b.n%8==0
        p['combined']=[a+c for a,c in zip(p['noun_all'],p['question_mark'])]
        yield b,p

def summary_rows(rows,n):
    return [dict(metric=k,**ci([r[k] for r in rows],n)) for k in list(rows[0])[5:]]

def raw(b,vecs):
    return [dict(story=r['story'],a=r['a'],b=r['b'],q=r['q'],own=r['own'],
                 **{k:v[i] for k,v in vecs.items()}) for i,(r,*_) in enumerate(b.items)]

@torch.inference_mode()
def discover(m):
    scan=read(OUT/'q3_scan.csv')
    reader=[int(scan[-1][x]) for x in ['layer','head']]
    assert reader==[24,0]
    x=list(data(split='dev'))
    rows=[]
    for b,p in blocks(m,x):rows+=raw(b,masked_v(b,*reader,p))
    candidates=summary_rows(rows,24)
    rank={r['metric']:abs(r['mean']) for r in candidates}
    target=max(['noun','question_mark'],key=lambda k:rank['other_'+k])
    save(OUT/'q3_bridge_tokens.csv',candidates)
    print('Location',target,rank,flush=True)
    out=[];errors=[]
    for b,p in blocks(m,x):
        feed=Feed(b,array_pos(m,p[target]),reader)
        out.append(feed.scan());errors.append(feed.err)
        if len(out)%6==0:print('bridge dev',len(out)*m.bs,round(time.time()-m.start,1),flush=True)
        del feed
    v=np.concatenate(out)
    assert v.shape==(192,reader[0],2,m.m.config.num_attention_heads)
    r=v.mean(0)
    rows=[dict(layer=l,head=h,other=float(r[l,0,h]),own=float(r[l,1,h])) for l in range(r.shape[0]) for h in range(r.shape[2])]
    rows.sort(key=lambda d:-d['other'])
    save(OUT/'q3_bridge_scan.csv',rows)
    save(OUT/'q3_bridge_scan_by_story.csv',[dict(story=k,layer=d['layer'],head=d['head'],other=float(w[d['layer'],0,d['head']]))
         for k,w in enumerate(v.reshape(24,8,*v.shape[1:]).mean(1)) for d in rows])
    def node(a):return [a['layer'],a['head']]
    sites=dict(positive=node(rows[0]),negative=node(rows[-1]))
    top=node(max(rows,key=lambda a:abs(a['other'])))
    result=dict(model='q3',split='dev',reader=reader,position=target,winner=top,extremes=sites,
                maximum_v_mae=max(errors))
    (OUT/'q3_bridge_selected.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('dev selected',result,flush=True)

def validate_tags(m):
    meta=json.loads((OUT/'q3_bridge_selected.json').read_bytes())
    assert m.tag==meta['model']=='q3' and meta['split']=='dev'
    return meta

@torch.inference_mode()
def evaluate(m,x):
    meta=validate_tags(m);reader=meta['reader']
    scan=read(OUT/'q3_scan.csv')
    sites=[[int(row[k]) for k in ('layer','head')] for row in scan]
    pos=sites[:3];neg=sites[::-1][:3]
    ops=dict(base=[],pos=pos[:1],neg=neg[:1],pos3=pos,neg3=neg,joint6=pos+neg)
    results=[];vecs=[];checks=[]
    for b,p in blocks(m,x):
        feed=Feed(b,array_pos(m,p[meta['position']]),reader)
        info={'reader_'+k:v for k,v in masked_v(b,*reader,p).items()}
        for label,site in meta['extremes'].items():
            trace=feed.trace(site)
            info.update({label+'_'+k:v for k,v in trace.items()})
        info['weight']=feed.mass[:,0,0].cpu().numpy()
        vecs+=raw(b,info)
        z=b.patch([[(j,h,'swap:other') for j,h in pairs] for pairs in ops.values()])
        assert torch.isfinite(z).all()
        err=abs(gap(z[:,0])-gap(b.hf))
        checks.append(dict(start=b.items[0][0]['story'],n=b.n,v_mae=feed.err,mean_error=float(err.mean()),
                           max_error=float(err.max()),n_diff=int((z[:,0].argmax(-1)!=b.hf.argmax(-1)).sum())))
        for name,y in zip(ops,z.cpu().numpy().transpose(1,0,2)):
            results.extend(response(m.tag,it,name,v) for it,v in zip(b.items,y))
        if len(vecs)%128==0:print('bridge test',len(vecs),round(time.time()-m.start,1),flush=True)
        del feed
    save(OUT/'q3_bridge_checks.csv',checks)
    save(OUT/'q3_bridge_path.csv',vecs)
    save(OUT/'q3_bridge_effects.csv',summary_rows(vecs,N))
    save(OUT/'q3_bridge_diagnostic.csv',results)
    analyze(OUT/'q3_bridge_diagnostic.csv')

@torch.inference_mode()
def full(m,x):
    meta=validate_tags(m)
    j,h=meta['winner'];a,c=meta['reader']
    rows=[];checks=[]
    for mode in ['base','early','delimiter','both','anti','ortho','last','reader','swap']:
        es=[];out=[]
        for i in range(0,len(x),m.bs):
            batch=x[i:i+m.bs]
            if mode=='base':f=NativeIntervention(m,batch,[])
            else:
                pos=None if mode in ('last','reader') else array_pos(m,parts(m,batch)[meta['position']])
                k,l=(a,c) if mode=='reader' else (j,h)
                flag={'anti':'anti-route','ortho':'ortho','swap':'swap'}.get(mode,'route')
                focus=mode if mode in ('delimiter','both') else 'status'
                f=Earlier(m,batch,k,l,pos,flag,focus)
            z,p,ok=f.run()
            es.extend(f.match)
            out.extend(response(m.tag,r,mode,v,int(t),val) for r,v,t,val in zip(batch,z,p,ok))
        maxdiff=float(torch.stack(es).max()) if es else 0.
        checks.append(dict(mode=mode,z_max_error=maxdiff,n=len(out)))
        assert maxdiff<.075
        print('full',mode,len(out),round(time.time()-m.start,1),flush=True)
        rows+=out
        save(OUT/'q3_early.partial',rows)
    (OUT/'q3_early.partial').replace(OUT/'q3_early.csv')
    save(OUT/'q3_early_checks.csv',checks)
    analyze(OUT/'q3_early.csv')

def smoke():
    from mechanism_checks import tiny
    torch.manual_seed(5);torch.set_num_threads(2)
    m=tiny('q3')
    x=list(held_out())
    assert len(x)==len(set(p for _,p,_,_ in x))==N*8
    with torch.inference_mode():
        for i in [0,256,376,len(x)-8]:
            b,p=next(blocks(m,x[i:i+8]))
            ref=masked_v(b,3,1,p)
            for k in ('noun','question_mark'):
                pos=array_pos(m,p[k])
                feed=Feed(b,pos,[3,1])
                s=feed.scan()
                result=feed.trace([2,3])
                np.testing.assert_allclose(s[:,2,0,3],result['other_head'],atol=1e-5)
                assert abs(result['own_before']).max()<1e-5
                # Swapping every component of the truncated representation should
                # agree with replacing that original token's V at the reader.
                t=feed.t
                z=t.clean[2][:,None].expand(-1,2,-1,-1).clone()
                z[:,1]=t.clean[2][t.rel['other']]
                x0=torch.cat((t.inputs[2],t.inputs[2][t.rel['other']]),1)
                y=feed.out(2,x0,z)
                np.testing.assert_allclose(((y[:,1]-y[:,0])*b.sign('other')).numpy(),ref['other_'+k],atol=1e-5)
                for label in ('status','delimiter','both'):
                    f=Earlier(m,b.items,2,1,pos,'route',label)
                    z,_,_=f.run()
                    assert np.isfinite(z).all() and float(f.match[0])<1e-4
    print('Question path and earlier-position hooks verified')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--steps',nargs='+',default=['dev','test','full'],choices=['dev','test','full','check'])
    a=p.parse_args()
    if 'check' in a.steps:smoke()
    else:
        assert a.bs%8==0
        m=Decoder('q3',a.bs)
        if 'dev' in a.steps:discover(m)
        x=list(held_out())
        if 'test' in a.steps:evaluate(m,x)
        if 'full' in a.steps:full(m,x)
