"""Discovery on dev only. All output heads are individually changed and rescored."""
import argparse,json,time,hashlib
import numpy as np
import torch
from engine import Decoder
from scope_data import OUT,data,save,read
from head_replay import FrozenPrefix,effects

def site(j,h):return f'L{j:02d}H{h:02d}'
def gap(z):return z[...,1]-z[...,0]

@torch.no_grad()
def prep(m,items,debug=False):
    b=FrozenPrefix(m,items,check_sites=debug)
    assert all(b.aligned.values())
    base=b.original()
    err=(gap(base)-gap(b.hf)).abs()
    status=dict(n=len(items),different=int((base.argmax(-1)!=b.hf.argmax(-1)).sum()),
                mean_error=err.mean().item(),max_error=err.max().item(),
                corr=np.corrcoef(gap(base).cpu().numpy(),gap(b.hf).cpu().numpy())[0,1])
    if debug:
        status['zmax']=max(float((p-b.hook_z[j]).abs().max()) for j,p in enumerate(b.clean))
        print('replay vs full',status,flush=True)
        for j in (0,m.K//2,m.K-2):
            for k in ('own','other'):
                donor=b.clean[j][b.rel[k]]
                reconstructed=b.mix(j,k,'qkv','all')[:,0]
                assert torch.equal(donor,reconstructed),(j,k,(donor-reconstructed).abs().max().item())
        assert status['mean_error']<.18 and status['corr']>.995
    return b,status

@torch.no_grad()
def scan_batch(m,items,debug=False):
    b,stats=prep(m,items,debug)
    h=b.h
    allz=[]
    for j in range(b.K):
        z=b.single_scan(j)
        allz.append(z)
    z=torch.stack(allz,1)
    diff=(gap(z[:,:,0])-gap(b.base)[:,None]).abs()
    stats['replay_width_error']=float(diff.mean())
    stats['replay_width_max']=float(diff.max())
    raw=gap(z)[:,:,1:]-gap(z)[:,:,:1]
    flip=(z[:,:,1:].argmax(-1)!=z[:,:,:1].argmax(-1))
    def reshape(t):
        return t.view(b.n,b.K,2,h).transpose(2,3)
    raw=reshape(raw)
    signs=torch.stack([b.sign(k) for k in ('own','other')],1)
    signed=raw*signs[:,None,None,:]
    if debug:
        j=m.K//2
        results=b.patch([[],[(j,1,'swap:own')],[(j,1,'swap:other')]])
        ref=z[:,j,[0,2,2+h]]
        print('scan vs patch',float((results-ref).abs().max()),flush=True)
        assert float((results-ref).abs().max())<.18
    return stats,signed.cpu().numpy(),reshape(flip).float().cpu().numpy()

def discover(tag='q15',bs=32,smoke=False):
    m=Decoder(tag,bs)
    assert bs%8==0
    items=list(data('color','en','dev'))
    if smoke:items=items[:8]
    blocks=[];flips=[];quality=[]
    for i in range(0,len(items),bs):
        s,e,f=scan_batch(m,items[i:i+bs],debug=i==0)
        quality.append(dict(batch=i//bs,**s)) if i==0 else quality.append(dict(batch=i//bs,**s,zmax=''))
        blocks.append(e);flips.append(f)
        print('dev',tag,i+e.shape[0],s['mean_error'],s['different'],round(time.time()-m.start,2),flush=True)
    if smoke:return
    x=np.concatenate(blocks)
    fl=np.concatenate(flips)
    n,k,h,_=x.shape
    assert n==192
    deltas=x.reshape(n//8,8,k,h,2).mean(1)
    rows=[];detail=[]
    for j in range(k):
        for a in range(h):
            own,other=x[:,j,a].mean(0)
            rows.append(dict(site=site(j,a),layer=j,head=a,own=float(own),other=float(other),
                             abs_own=float(np.abs(x[:,j,a,0]).mean()),abs_other=float(np.abs(x[:,j,a,1]).mean()),
                             own_flip=float(fl[:,j,a,0].mean()),other_flip=float(fl[:,j,a,1].mean())))
            for i in range(n//8):
                detail.append(dict(site=site(j,a),story=i,own=deltas[i,j,a,0],other=deltas[i,j,a,1]))
    rows.sort(key=lambda x:(-x['other'],x['layer'],x['head']))
    for i,r in enumerate(rows):r['other_rank']=i+1
    own=sorted(rows,key=lambda x:-x['own'])
    for i,r in enumerate(own):r['own_rank']=i+1
    save(OUT/f'{tag}_scan.csv',rows)
    save(OUT/f'{tag}_scan_by_story.csv',detail)
    save(OUT/f'{tag}_scan_checks.csv',quality)
    def sites(y):return [[r['layer'],r['head']] for r in y]
    leader=sites(rows[:3])
    spec={'model':tag,'split':'dev','n_stories':24,'n_rows':n,'head_count':h,'block_count':k,
          'other_top1':leader[:1],'other_top3':leader,'own_top1':sites(own[:1]),'own_top3':sites(own[:3]),
          'same_layer_controls':[[[j,(a+offset)%h] for j,a in leader] for offset in range(1,h)],
          'input_sha256':hashlib.sha256('\n'.join(t[1] for t in items).encode()).hexdigest()}
    (OUT/f'{tag}_selected.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8')
    print('selection',leader,spec['own_top3'],flush=True)
    for r in rows[:5]:print(r['site'],'other',round(r['other'],4),'own',round(r['own'],4))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--bs',type=int,default=32)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    discover(a.tag,a.bs,a.smoke)
