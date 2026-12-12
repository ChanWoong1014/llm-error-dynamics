"""Split-by-history intervention in the representation at the answer prefix."""
import numpy as np
import torch,sys
from engine import Decoder
from design import write,COLORS
from analyze import read
from reversal import inputs

LAYERS=(14,21)
NAMES=['base']+[f'L{i}_{k}' for i in LAYERS for k in ('other','own','sign')]

def directions(v,rows):
    # Contrast only one bit. Each pair is used once in a given direction estimate.
    a=np.arange(len(rows))
    q=np.asarray([r['q'] for r in rows])
    own=np.asarray([r['own'] for r in rows])
    other=np.asarray([r['b'] if not r['q'] else r['a'] for r in rows])
    rng=np.random.default_rng(245)
    out={}
    for key,bit,mask in [('other',other,np.where(q,4,2)),('own',own,np.where(q,2,4))]:
        start=a[bit==0]
        end=start^mask[start]
        assert (bit[end]==1).all() and len(set(end))==len(rows)//2
        assert ((other if key=='own' else own)[end]==(other if key=='own' else own)[start]).all()
        diff=v[end]-v[start]
        out[key]=diff.mean(0)
        if key=='other':
            signs=torch.tensor(rng.choice([-1.,1.],len(diff)),dtype=v.dtype)
            out['sign']=(diff*signs[:,None]).mean(0)
    return v.mean(0),{k:x/x.norm() for k,x in out.items()}

@torch.inference_mode()
def run():
    m=Decoder('q15',48)
    rows,p=zip(*inputs())
    orig=read('q15_reversal.csv')
    assert all(all(str(v)==r[k] for k,v in x.items()) for x,r in zip(rows,orig))
    seq=m.encode(p)
    ids=[m.token(x) for x in COLORS]
    cols=np.array([[COLORS.index(r[k]) for k in ('old','new','other_old','other_new')] for r in rows])
    act={j:[] for j in LAYERS}
    def compute(which,site=None,dirs=None):
        for b in range(0,len(rows),m.bs):
            batch=seq[b:b+m.bs]
            last=torch.tensor([len(t)-1 for t in batch],device=m.device)
            idx=torch.arange(len(batch),device=m.device)
            def hook(j):
                def call(mod,args):
                    h=args[0]
                    v=h[idx,last].float()
                    if dirs is None:
                        act[j].append(v.cpu())
                        return
                    mu,u=dirs[int(b>=len(rows)//2)]
                    delta=(v-mu)@u
                    w=h.clone()
                    w[idx,last]=(v-delta[:,None]*u).to(w.dtype)
                    for r,z in zip(rows[b:b+m.bs],delta.cpu().tolist()):
                        r[which+'_change_norm']=abs(z)
                    return (w,*args[1:])
                return call
            hooks=[m.layers[j].register_forward_pre_hook(hook(j)) for j in (LAYERS if site is None else (site,))]
            try:
                z=m.batch(batch,ids)['end']
            finally:
                for h in hooks:h.remove()
            z=np.take_along_axis(z,cols[b:b+m.bs],axis=1)
            for i,r in enumerate(rows[b:b+m.bs]):
                r[which+'_choice']=int(z[i].argmax())
                r[which+'_margin']=float(z[i,1]-z[i,0])
        print(which,flush=True)
    compute('base')
    assert all(int(o['choice'])==r['base_choice'] and abs(float(o['margin'])-r['base_margin'])<.001
               for r,o in zip(rows,orig))
    meta=[]
    half=len(rows)//2
    for j in LAYERS:
        v=torch.cat(act[j])
        folds={k:[] for k in ['other','own','sign']}
        for test in [0,1]:
            train=slice(half,None) if test==0 else slice(None,half)
            mu,d=directions(v[train],rows[train])
            for k,u in d.items():folds[k].append((mu.to(m.device),u.to(m.device)))
            meta.append(dict(layer=j,test=test,cos_own_other=float(d['own']@d['other']),
                             cos_other_sign=float(d['other']@d['sign'])))
        for k,dirs in folds.items():
            compute(f'L{j}_{k}',j,dirs)
            write('q15_projection.csv',rows)
    write('q15_direction.csv',meta)

def stats():
    rows=read('q15_projection.csv')
    assert len(rows)==3072
    # Pair by immutable status, varying object, and which item is queried.
    pairs={}
    for i,r in enumerate(rows):
        for change in [0,1]:
            key=tuple(int(r[k]) for k in ('story','grouped','reverse','order'))+(change,int(r['a' if change else 'b']))
            pairs.setdefault(key,{})[int(r['b' if change else 'a']),int(r['q'])==change]=i
    ix=np.array([[p[0,True],p[1,True],p[0,False],p[1,False]] for k,p in sorted(pairs.items())])
    assert ix.shape==(1536,4)
    own=np.array([int(r['own']) for r in rows])
    assert (own[ix[:,0]]==0).all() and (own[ix[:,1]]==1).all()
    out=[]
    draws=np.random.default_rng(254).integers(0,48,(5000,48))
    for name in NAMES:
        c=np.array([int(r[name+'_choice']) for r in rows])
        z=np.array([float(r[name+'_margin']) for r in rows])
        v=c[ix]
        both=(v[:,0]==0)&(v[:,1]==1)
        local=(v[:,2]!=v[:,3])&(v[:,2]<2)&(v[:,3]<2)
        metrics=dict(both=both,local=local,joint=both&local,acc=c==own,copy=c>=2,
                     other_abs=abs(z[ix[:,3]]-z[ix[:,2]]),own_abs=abs(z[ix[:,1]]-z[ix[:,0]]),
                     shift=np.array([float(r.get(name+'_change_norm',0)) for r in rows]))
        m={k:a.reshape(48,-1).mean(1) for k,a in metrics.items()}
        if name=='base':
            ref=m
            assert both.sum()==1091 and local.sum()==149 and (both&local).sum()==123
        for k,a in m.items():
            for key,x in [(k,a),('delta_'+k,a-ref[k])]:
                lo,hi=np.quantile(x[draws].mean(1),[.025,.975])
                out.append(dict(method=name,metric=key,mean=x.mean(),lo=lo,hi=hi))
        print(name,*(f'{k}={v.mean():.4f}' for k,v in m.items()),flush=True)
    write('q15_projection_stats.csv',out)
if __name__=='__main__':
    if '--stats' not in sys.argv:run()
    stats()
