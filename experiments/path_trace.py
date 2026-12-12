"""Trace an upstream edit through one receiving head's current-token V only.

The source location is the last position of each preceding head. After the edit,
recompute intermediate layers on the recipient prefix. At the receiver, reset
everything except that head's V at the current position. Recompute all later
layers. This is an interventional path score, not a fraction of natural mediation.
"""
import argparse,time,json
import torch
import numpy as np
from engine import Decoder
from scope_data import data,save,read,OUT
from head_scan import site,gap
from head_replay import FrozenPrefix
from head_test import load_spec
from paired import ci

class Receiver:
    def __init__(self,b,target):
        self.b=b
        self.j,self.h=target
        j=self.j
        self.q,self.k,self.v=b.qkv(j,b.inputs[j])
    def propagate(self,start,x):
        b=self.b
        for j in range(start,self.j):
            x=b.output(j,x,b.attend(j,*b.qkv(j,x)))
        return x
    def through_v(self,x):
        """Return margin when only current V is allowed to affect the receiver."""
        b=self.b;j=self.j;h=self.h
        z=b.clean[j][:,None].expand(-1,x.shape[1],-1,-1).clone()
        q=self.q.expand(-1,x.shape[1],-1,-1)
        k=self.k.expand(-1,x.shape[1],-1,-1)
        v=b.qkv(j,x)[2]
        z[:,:,h]=b.attend(j,q,k,v)[:,:,h]
        return gap(b.later(j,b.inputs[j].expand(-1,x.shape[1],-1),z))
    def natural(self,x,keep=True):
        """All downstream paths or all except the indicated z at the receiver."""
        b=self.b;j=self.j;h=self.h
        z=b.attend(j,*b.qkv(j,x))
        if not keep:z[:,:,h]=b.clean[j][:,None,h]
        return gap(b.later(j,x,z))
    def dev(self,block=16):
        b=self.b
        rank=[]
        # Each layered batch uses its own no-op to cancel floating-point width effects.
        heads=torch.arange(b.h,device=b.dev)
        for j in range(self.j):
            z=b.clean[j][:,None].expand(-1,1+2*b.h,-1,-1).clone()
            for k,role in enumerate(('own','other')):
                z[:,heads+1+k*b.h,heads]=b.clean[j][b.rel[role]]
            x=b.output(j,b.inputs[j].expand(-1,z.shape[1],-1),z)
            out=self.through_v(self.propagate(j+1,x))
            rank.append((out[:,1:]-out[:,:1]).view(b.n,2,b.h))
        raw=torch.stack(rank,1)
        sg=torch.stack([b.sign(k) for k in ('own','other')],dim=1)
        return (raw*sg[:,None,:,None]).cpu().numpy()
    def trajectory(self):
        """Replace the last residual at boundary L. All earlier-token K,V remain fixed."""
        b=self.b
        values=[]
        for j in range(self.j+1):
            # This is the suffix of clean layers above boundary j, with
            # donor x at j appended to earlier interventions in the same batch.
            start=b.inputs[j]
            change=torch.cat([start[b.rel[role]] for role in ('own','other')],1)
            if j==0:x=torch.cat((start,change),1)
            else:x=torch.cat((x,change),1)
            if j<self.j:x=b.output(j,x,b.attend(j,*b.qkv(j,x)))
        out=self.through_v(x)
        raw=(out[:,1:]-out[:,:1]).view(b.n,self.j+1,2)
        sg=torch.stack([b.sign(k) for k in ('own','other')],dim=1)
        return (raw*sg[:,None,:]).cpu().numpy()
    def test(self,sources):
        b=self.b
        plans=[]
        for label,heads in sources.items():
            for mode in (['full','before_v','direct_v','tail_no_last_v','last_v','all_v','all_qk'] if label in ('pos','neg') else ['full']):
                for role in ('own','other'):
                    plans.append((label,heads,mode,role))
        cut=min(j for _,heads,_,_ in plans for j,h in heads)
        x=b.inputs[cut].expand(-1,len(plans)+1,-1)
        for j in range(cut,self.j):
            z=b.attend(j,*b.qkv(j,x))
            for index,(_,heads,mode,role) in enumerate(plans,1):
                hs=[h for l,h in heads if j==l]
                if not hs:continue
                if mode=='full':replacement=b.clean[j][b.rel[role]]
                else:
                    where,what=mode.rsplit('_',1)
                    replacement=b.mix(j,role,what,where)[:,0]
                z[:,index,hs]=replacement[:,hs]
            x=b.output(j,x,z)
        values={}
        for key,out in [('v_path',self.through_v(x)),('total',self.natural(x)),('blocked',self.natural(x,False))]:
            for idx,(label,heads,mode,role) in enumerate(plans,1):
                name=f'{label}_{role}_{mode}_'
                values[name+key]=((out[:,idx]-out[:,0])*b.sign(role)).cpu().numpy()
                if key=='blocked':values[name+'total_minus_blocked']=values[name+'total']-values[name+'blocked']
        return values

@torch.inference_mode()
def discover(m):
    tag=m.tag
    target=load_spec(tag)['other_top1'][0]
    x=list(data('color','en','dev'))
    rows=[]
    for offset in range(0,len(x),m.bs):
        b=FrozenPrefix(m,x[offset:offset+m.bs])
        b.original()
        r=Receiver(b,target)
        rows.append(r.dev())
        if offset%32==0:print(tag,'path dev',offset,round(time.time()-m.start,1),flush=True)
        del r,b
    v=np.concatenate(rows)
    assert np.isfinite(v).all()
    mean=v.mean(0);absmean=abs(v).mean(0)
    out=[]
    for j in range(mean.shape[0]):
        for h in range(mean.shape[2]):
            out.append(dict(site=site(j,h),layer=j,head=h,own=float(mean[j,0,h]),other=float(mean[j,1,h]),
                            abs_own=float(absmean[j,0,h]),abs_other=float(absmean[j,1,h])))
    out.sort(key=lambda r:-r['other'])
    def first(arr):return [[r['layer'],r['head']] for r in arr]
    focus=first(sorted(out,key=lambda r:-abs(r['other'])))[0]
    candidates=dict(pos=first(out[:1]),neg=first(out[-1:]),
                    pos3=first(out[:3]),neg3=first(out[-3:]),pair=first([out[0],out[-1]]),
                    self1=first(sorted(out,key=lambda r:-r['own'])[:1]))
    j,h=focus
    for k in range(m.m.config.num_attention_heads):
        if k!=h:candidates[f'ctl{k:02d}']=[[j,k]]
    meta=dict(tag=tag,selection='dev',target=target,sources=candidates,focus=focus)
    save(OUT/f'{tag}_path_scan.csv',out)
    (OUT/f'{tag}_path_selected.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print('Dev extremes',out[0],out[-1],flush=True)

@torch.inference_mode()
def evaluate(m,split):
    tag=m.tag
    z=json.loads((OUT/f'{tag}_path_selected.json').read_bytes())
    assert z['selection']=='dev' and z['tag']==tag and z['target']==load_spec(tag)['other_top1'][0]
    x=list(data('color','en',split))
    results=[];trajectory=[]
    for offset in range(0,len(x),m.bs):
        b=FrozenPrefix(m,x[offset:offset+m.bs]);b.original()
        r=Receiver(b,z['target'])
        trajectory.append(r.trajectory())
        results.append(r.test(z['sources']))
        if offset%96==0:print(tag,'path test',offset,round(time.time()-m.start,1),flush=True)
        del r,b
    trend=np.concatenate(trajectory)
    assert np.max(abs(trend[:,0,:]))<.1
    n=len(x)//8
    labels=['own','other']
    traces=[]
    for j in range(trend.shape[1]):
        for k,role in enumerate(labels):
            traces.append(dict(boundary=j,role=role,**ci(trend[:,j,k],n)))
    out={k:np.concatenate([r[k] for r in results]) for k in results[0]}
    for k,role in enumerate(labels):
        out[role+'_receiver_last_v']=trend[:,-1,k]
        ctrl=[v for name,v in out.items() if name.startswith('ctl') and name.endswith(role+'_full_v_path')]
        out[role+'_same_layer']=np.stack(ctrl).mean(0)
        winner='pos' if z['focus']==z['sources']['pos'][0] else 'neg'
        out[role+'_vs_controls']=out[winner+'_'+role+'_full_v_path']-out[role+'_same_layer']
    for k in list(out):
        if k.startswith('pair_'):
            out['interaction_'+k[5:]]=out[k]-out['pos_'+k[5:]]-out['neg_'+k[5:]]
    path=OUT/f'{tag}_{split}_path'
    save(str(path)+'_trajectory.csv',traces)
    save(str(path)+'_effects.csv',[dict(metric=k,**ci(v,n)) for k,v in out.items()])
    save(str(path)+'_by_story.csv',[dict(story=i,**{k:v.reshape(n,8)[i].mean() for k,v in out.items()}) for i in range(n)])
    print('last V',traces[-1],flush=True)
    for k in ['pos_other_full_v_path','neg_other_full_v_path','pos_other_direct_v_v_path','neg_other_direct_v_v_path']:
        print(k,ci(out[k],n),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q3')
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--phase',choices=['dev','test','all'],default='all')
    p.add_argument('--split',choices=['test','confirm'],default='test')
    a=p.parse_args()
    assert a.bs%8==0
    model=Decoder(a.tag,a.bs)
    if a.phase!='test':discover(model)
    if a.phase!='dev':evaluate(model,a.split)
