"""Development-only choice of intervention site. Exact downstream recalculation."""
import argparse,time,json
import numpy as np
import torch
from scope_data import OUT,data,save,read
from scope_run import Decoder,response
from head_test import load_spec
from head_scan import gap,site
from head_replay import FrozenPrefix
from routing import attach,weighted_parts,intervention
from scope_stats import analyze

def scan(b,j):
    """Each condition for each head. Never sum individual changes across layers."""
    h=b.h;idx=torch.arange(h,device=b.dev)
    z,alpha=b.attend(j,*b.qkv(j,b.inputs[j]),weights=True)
    p=weighted_parts(b,j,alpha,torch.zeros(h,device=b.dev,dtype=torch.long),idx)
    assert (b.spans['own'].sum(-1)==1).all() and (b.spans['other'].sum(-1)==1).all()
    direct=b.mix(j,'other','v','direct')[:,0]
    own=b.mix(j,'own','v','direct')[:,0]
    routed=intervention('route',z[:,0].float(),p).to(z.dtype)
    expanded=z.expand(-1,1+3*h,-1,-1).clone()
    for k,x in enumerate([direct,own,routed]):expanded[:,1+k*h+idx,idx]=x
    x=b.inputs[j].expand(-1,1+3*h,-1)
    logits=b.later(j,x,expanded)
    y=torch.tensor([r['own'] for r,*_ in b.items],device=b.dev)
    pred=logits.argmax(-1)
    loss=torch.logsumexp(logits,-1)-logits.gather(-1,y[:,None,None].expand(-1,1+3*h,1)).squeeze(-1)
    df=gap(logits)[:,1:]-gap(logits)[:,:1]
    transfer=df[:,:h]*b.sign('other')[:,None]
    self_effect=df[:,h:2*h]*b.sign('own')[:,None]
    performance=(pred==y[:,None]).float()
    return torch.stack((transfer,self_effect,p['other'][0].squeeze(-1),p['own'][0].squeeze(-1),
                        loss[:,:1]-loss[:,1+2*h:],performance[:,1+2*h:]-performance[:,:1]),-1)

@torch.inference_mode()
def discover(m):
    t=m.tag;items=list(data(split='dev'));result=[]
    for i in range(0,len(items),m.bs):
        b=attach(FrozenPrefix(m,items[i:i+m.bs]))
        b.original()
        observations=torch.stack([scan(b,j) for j in range(b.K)],1)
        result.append(observations.cpu().numpy())
        if i%48==0:print(t,'site dev',i,round(time.time()-m.start,1),flush=True)
        del b,observations
    v=np.concatenate(result)
    assert v.shape[0]==192 and np.isfinite(v).all()
    mean=v.mean(0,dtype=float)
    names=['other','own','other_mass','own_mass','ce_gain','acc_gain']
    rows=[dict(site=site(j,h),layer=j,head=h,**dict(zip(names,val))) for j,a in enumerate(mean) for h,val in enumerate(a)]
    def top(label,n=1,sign=1):
        order=sorted(rows,key=lambda r:-sign*r[label])
        return [[r['layer'],r['head']] for r in order[:n]]
    spec=load_spec(t);whole=read(OUT/f'{t}_scan.csv')
    spec2=dict(whole=spec['other_top1'],neg=[[int(whole[-1]['layer']),int(whole[-1]['head'])]],
               direct=top('other'),direct3=top('other',3),opposite=top('other',sign=-1),
               ce=top('ce_gain'),mass=top('other_mass'),needed=top('own'))
    save(OUT/f'{t}_direct_scan.csv',rows)
    (OUT/f'{t}_direct_selected.json').write_text(json.dumps(dict(model=t,split='dev',n=24,sites=spec2),indent=2)+'\n',encoding='utf8')
    print(t,spec2,flush=True)

@torch.inference_mode()
def assess(m):
    from transfer import inventory
    tag=m.tag
    meta=json.loads((OUT/f'{tag}_direct_selected.json').read_bytes())
    assert meta['model']==tag and meta['split']=='dev'
    spec=meta['sites']
    ops={'base':[]}
    for k,s in spec.items():ops[k+'_route']=[(j,h,'span:route') for j,h in s]
    for flag in ('anti-route','ortho','mask','match','boost4','sym1'):
        ops['direct_'+flag]=[(*spec['direct'][0],'span:'+flag)]
    for k in ('whole','neg','direct','opposite','ce'):
        ops[k+'_swap']=[(*spec[k][0],'swap:other')]
        ops[k+'_v']=[(*spec[k][0],'mix:other:v:direct')]
    rows=[];checks=[]
    for items in [list(data(split='blind')),list(inventory())]:
        for i in range(0,len(items),m.bs):
            part=items[i:i+m.bs]
            b=attach(FrozenPrefix(m,part));b.original()
            z=b.patch(list(ops.values())).cpu().numpy()
            err=abs(gap(z[:,0])-gap(b.hf.cpu().numpy()))
            checks.append(dict(start=i,domain=part[0][0]['domain'],n=len(part),mean_error=err.mean(),max_error=err.max(),
                               n_diff=int((z[:,0].argmax(-1)!=b.hf.cpu().numpy().argmax(-1)).sum())))
            for k,values in zip(ops,z.transpose(1,0,2)):
                rows.extend(response(tag,item,k,val) for item,val in zip(part,values))
            del b
        print(tag,'sites',items[0][0]['domain'],len(rows),round(time.time()-m.start,1),flush=True)
    name=OUT/f'{tag}_sites.csv'
    save(name,rows);save(OUT/f'{tag}_sites_checks.csv',checks)
    analyze(name)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q3')
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--phase',choices=('dev','test','all'),default='all')
    a=p.parse_args();assert a.bs%8==0
    m=Decoder(a.tag,a.bs)
    if a.phase!='test':discover(m)
    if a.phase!='dev':assess(m)
