"""Address vs payload: swap exactly two verdict owners, keeping status words fixed."""
import argparse,random,time
from itertools import product
import torch,numpy as np
from scope_data import OUT,read,save,PALETTE,new_color_histories
from design import NOUNS
from cross import fingerprint
from head_replay import FrozenPrefix
from head_test import load_spec
from head_scan import gap
from engine import Decoder
from routing import attach
from paired import ci

WORDS='cup plate box key ball bag hat book cart pen bed'.split()
def counterfactuals():
    seen={fingerprint(n,v) for _,_,n,v,*_ in new_color_histories()}
    rng=random.Random(4761181)
    for i in range(64):
        while True:
            n=rng.sample(WORDS,2)
            v=rng.sample(PALETTE,4)
            if fingerprint(n,v) not in seen:break
        seen.add(fingerprint(n,v))
        g,rev=i%2,i//2%2
        # Keep standard (a,b,q) indexing within every order. Swapping names
        # without moving the two verdict words requires reversing a and b.
        for order,a,b,q in product(range(2),repeat=4):
            intro=('Each object has its own paint decision. An accepted change uses the proposed color. '
                   'A rejected change leaves the original color.')
            lines=[f'The original color of the {obj} was {v[2*j]}.' for j,obj in enumerate(n)]
            lines+=[f'The proposed color of the {obj} is {v[2*j+1]}.' for j,obj in enumerate(n)]
            layout=([0,2,1,3] if g else [0,1,2,3])
            facts=[lines[j^(rev*2)] for j in layout]
            choices=['rejected','accepted']
            tail=[f'Change for the {n[k]}: {choices[(a,b)[k]]}.' for k in (order,1-order)]
            ask=f'What is the final color of the {n[q]}? Give only the color.'
            vals=[v[2*q],v[2*q+1],v[2-2*q],v[3-2*q]]
            r=dict(domain='color',lang='en',split='address',story=i,order=order,a=a,b=b,q=q,
                   own=(a,b)[q],obj=n[q],second=n[1-q],frame=f'g{g}r{rev}')
            yield r,'\n'.join([intro]+facts+tail+[ask]),'The final color is',vals

def donor_address(i):
    j=i%16
    order,a,b,q=j//8,j//4%2,j//2%2,j%2
    return i-j+8*(1-order)+4*b+2*a+q

def batch(m,items,j,h):
    b=attach(FrozenPrefix(m,items))
    b.original()
    ids=torch.tensor([donor_address(i) for i in range(b.n)],device=b.dev)
    query=b.pos^1
    from scope_run import encode
    seq,_,_=encode(m,items)
    for i,s in enumerate(seq):
        assert len(seq[i^1])==len(s)==len(seq[donor_address(i)])
        assert sum(x!=y for x,y in zip(s,seq[donor_address(i)]))==2
        assert sum(x!=y for x,y in zip(s,seq[i^1]))==1
    q,k,v=b.qkv(j,b.inputs[j]);kp,vp=[x[:,:,:-1] for x in b.cache[j]]
    status=b.spans['own']|b.spans['other']
    assert (status.sum(-1)==2).all()
    assert torch.equal(status,status[ids]) and torch.equal(status,status[query])
    where=status[:,None,:-1,None]
    def swap(parts,local=False):
        p,qk,val=q,k,v;keys,values=kp,vp
        if 'q' in parts:p=q[ids]
        if 'k' in parts:
            keys=torch.where(where,kp[ids],kp) if local else kp[ids]
            if not local:qk=k[ids]
        if 'v' in parts:
            values=torch.where(where,vp[ids],vp) if local else vp[ids]
            if not local:val=v[ids]
        return b.attend(j,p,qk,val,keys,values,weights=True)
    zall={};mass={}
    def add(name,za):
        z,att=za
        zall[name]=z[:,0,h]
        w=att[:,0,h]
        ma=(w*b.spans['own']).sum(-1)
        mb=(w*b.spans['other']).sum(-1)
        mass[name+'_mass']=ma+mb
        mass[name+'_share']=ma/(ma+mb).clamp_min(1e-14)
    for part in ('','q','k','v','qk','qv','kv','qkv'):
        add(part or 'base',swap(part))
    for part in ('k','v','kv'):
        add('status_'+part,swap(part,True))
    add('question_q',b.attend(j,q[query],k,v,weights=True))
    z=b.clean[j][:,None].expand(-1,len(zall),-1,-1).clone()
    z[:,:,h]=torch.stack(list(zall.values()),1)
    y=b.later(j,b.inputs[j].expand(-1,len(zall),-1),z)
    assert torch.equal(z[:,list(zall).index('qkv'),h],b.clean[j][ids,h])
    scores=gap(y);top=y.argmax(-1)
    result={k:scores[:,i]-scores[:,0] for i,k in enumerate(zall) if i}
    for c,d,e in [('q','k','v'),('k','q','v'),('v','q','k')]:
        def val(s):return result[''.join(t for t in 'qkv' if t in s)]
        result['phi_'+c]=(val(c)/3+(val(c+d)-val(d)+val(c+e)-val(e))/6+
                          (val('qkv')-val(d+e))/3)
    torch.testing.assert_close(result['phi_q']+result['phi_k']+result['phi_v'],result['qkv'],atol=1e-5,rtol=1e-5)
    result['total']=scores[ids,0]-scores[:,0]
    result['correct']=(top[:,0]==torch.tensor([r['own'] for r,*_ in items],device=b.dev)).long()
    result['flip']=(top[ids,0]!=top[:,0]).long()
    result['both_correct']=result['correct']*result['correct'][ids]
    # Correct orientation points from original answer to the opposite gold status.
    result['base_score']=scores[:,0]
    result.update({k:x for k,x in mass.items() if k.split('_share')[0] in ['base','question_q','status_k','k','q','qkv'] or k=='base_mass'})
    result['query_change']=mass['base_share']-mass['question_q_share']
    result['name_key_change']=mass['base_share']-mass['status_k_share']
    result={k:v.cpu().numpy() for k,v in result.items()}
    return [dict(story=r['story'],frame=r['frame'],order=r['order'],a=r['a'],b=r['b'],query=r['q'],
                 own=r['own'],opposite=int(r['a']!=r['b']),last=int(r['q']!=r['order']),
                 **{k:float(x[i]) for k,x in result.items()}) for i,(r,*_) in enumerate(items)]

def summarize(tag):
    rows=read(OUT/f'{tag}_address.csv')
    cond=[('all',rows),('opposite',[r for r in rows if r['opposite']=='1']),('same',[r for r in rows if r['opposite']=='0']),
          ('first',[r for r in rows if r['last']=='0']),('last',[r for r in rows if r['last']=='1'])]
    out=[]
    for label,z in cond:
        assert len(z)==64*(16 if label=='all' else 8)
        s=np.array([1-2*int(r['own']) for r in z])
        for key in list(rows[0])[9:]:
            u=np.array([float(r[key]) for r in z])
            if key in ['total','q','k','v','qk','qv','kv','qkv','phi_q','phi_k','phi_v','status_k','status_v','status_kv','question_q']:
                if label not in ('same','opposite'):continue
                u=u*s if label=='opposite' else abs(u)
            out.append(dict(group=label,metric=key,**ci(u,64)))
    save(OUT/f'{tag}_address_effects.csv',out)

@torch.inference_mode()
def run(tag,bs):
    assert bs%16==0
    m=Decoder(tag,bs)
    j,h=load_spec(tag)['other_top1'][0]
    rows=[]
    items=list(counterfactuals())
    for i in range(0,len(items),bs):rows+=batch(m,items[i:i+bs],j,h)
    save(OUT/f'{tag}_address.csv',rows)
    summarize(tag)
    print(tag,len(rows),round(time.time()-m.start,1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--bs',type=int,default=16)
    a=p.parse_args()
    run(a.tag,a.bs)
