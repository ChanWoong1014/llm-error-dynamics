"""Train a tiny scalar per last-position head. No original model gradient or update.
Use only dev+fit. CE and paired objectives use identical batches and initial states.
"""
import argparse,json,random,time,gc
from contextlib import contextmanager
import numpy as np
import torch
from torch.nn import functional as F
from engine import Decoder
from scope_data import OUT,save,read,data
from scope_run import encode,response
from head_replay import FrozenPrefix,tensorize
from scope_stats import analyze
from head_test import load_spec
from paired import ci

SEED=30071
EPOCHS=5
BATCH=24
PENALTY=.01
PAIR=.2

def gated_forward(b,gains,final=False):
    """gains has shape [variants, layers, heads]. Only the last token is changed."""
    x=b.initial.expand(-1,gains.shape[0],-1)
    for j in range(b.K):
        z=b.attend(j,*b.qkv(j,x))
        z=(z.float()*gains[None,:,j,:,None]).to(z.dtype)
        x=b.output(j,x,z)
    return b.m.m.model.norm(x) if final else b.predict(x)

def reorder(items):
    x=np.arange(len(items)//8)
    rng=np.random.default_rng(SEED)
    rng.shuffle(x)
    return [items[k*8+i] for k in x for i in range(8)]

@torch.no_grad()
def snapshots(m,bs):
    items=reorder(list(data(split='dev'))+list(data(split='fit')))
    assert len(items)==576 and BATCH%bs==0 and bs%8==0
    blocks=[]
    for i in range(0,len(items),bs):
        batch=items[i:i+bs]
        b=FrozenPrefix(m,batch)
        b.cache=[tuple(v.cpu() for v in b.cache[j]) for j in range(b.K)]
        b.labels=torch.tensor([r['own'] for r,*_ in batch],device=m.device)
        blocks.append(b)
    print('Cached prefixes in RAM',len(blocks),round(time.time()-m.start,1),flush=True)
    return blocks

@contextmanager
def on_device(b):
    cpu=b.cache
    try:
        b.cache=[tuple(v.to(b.dev) for v in xs) for xs in cpu]
        yield b
    finally:b.cache=cpu

def train(m,bs):
    torch.manual_seed(SEED)
    m.m.requires_grad_(False)
    assert not any(w.requires_grad for w in m.m.parameters())
    blocks=snapshots(m,bs)
    h=m.m.config.num_attention_heads
    g=torch.nn.Parameter(torch.ones((2,m.K,h),device=m.device,dtype=torch.float32))
    opt=torch.optim.Adam([g],lr=.025,foreach=False)
    rng=np.random.default_rng(SEED)
    groups=np.arange(len(blocks)).reshape(-1,BATCH//bs)
    rows=[]
    for epoch in range(EPOCHS):
        for step,k in enumerate(rng.permutation(len(groups))):
            opt.zero_grad(set_to_none=True)
            log=[]
            for num in groups[k]:
                with on_device(blocks[num]) as b:
                    z=gated_forward(b,g)
                    if step==0 and epoch==0:
                        e=abs(z[:,0]-b.hf)
                        assert float(e.mean().detach())<.25
                        assert torch.equal(z[:,0],z[:,1])
                    c=F.cross_entropy(z.reshape(-1,4),b.labels.repeat_interleave(2),reduction='none').view(-1,2).mean(0)
                    margin=z[...,1]-z[...,0]
                    diff=F.smooth_l1_loss(margin,margin[b.rel['other']],reduction='none',beta=1).mean(0)
                    acc=(z.argmax(-1)==b.labels[:,None]).float().mean(0)
                    reg=PENALTY*((g-1)**2).sum(dim=(1,2))
                    loss=(c.sum()+reg.sum()+PAIR*diff[1])*(bs/BATCH)
                    loss.backward()
                    log.append(torch.stack([c,diff,reg,acc]).detach())
                    del z,c,diff,reg,acc,margin,loss
            norms=torch.linalg.vector_norm(g.grad.flatten(1),dim=1)
            assert torch.isfinite(norms).all()
            g.grad.div_(norms.clamp_min(1.)[:,None,None])
            opt.step()
            with torch.no_grad():g.clamp_(0,2)
            avg=torch.stack(log).mean(0).cpu().numpy()
            for j,label in enumerate(('ce','pair')):
                rows.append(dict(mode=label,epoch=epoch+1,step=step+1,ce=avg[0,j],smooth=avg[1,j],reg=avg[2,j],acc=avg[3,j],grad=float(norms[j])))
        print(m.tag,'epoch',epoch+1,'last batch',avg.round(3).tolist(),round(time.time()-m.start,1),flush=True)
    assert not any(w.grad is not None for w in m.m.parameters())
    assert torch.isfinite(g).all()
    save(OUT/f'{m.tag}_training.csv',rows)
    result=g.detach().cpu().numpy()
    record=dict(model=m.tag,model_weights_frozen=True,seed=SEED,train=['dev','fit'],batch=BATCH,
                micro_batch=bs,epochs=EPOCHS,penalty=PENALTY,pair_lambda=PAIR,lr=.025,
                ce=result[0].tolist(),pair=result[1].tolist())
    (OUT/f'{m.tag}_gains.json').write_text(json.dumps(record,indent=1)+'\n',encoding='utf8')
    del blocks
    gc.collect()
    torch.cuda.empty_cache()

def get_gains(m):
    record=json.loads((OUT/f'{m.tag}_gains.json').read_bytes())
    assert record['model']==m.tag and record['train']==['dev','fit']
    rng=np.random.default_rng(SEED)
    v=torch.tensor([record['ce'],record['pair']],device=m.device)
    assert v.shape==(2,m.K,m.m.config.num_attention_heads) and v.min()>=0 and v.max()<=2
    sh=torch.tensor(np.stack([rng.permutation(x) for x in record['pair']]),device=m.device,dtype=v.dtype)
    blank=torch.ones_like(sh)
    off=blank.clone()
    for j,h in load_spec(m.tag)['other_top1']:off[j,h]=0
    return dict(base=blank,ce=v[0],pair=v[1],shuffle=sh,one_x0=off)

class GainHooks:
    """Full-model hook. Apply at the final nonpadding position, exactly once per layer."""
    def __init__(self,m,gains,last=None):
        self.gains=gains
        self.m=m;self.last=last;self.handles=[]
        self.reset()
    def reset(self):self.done=set()
    def hook(self,j):
        def edit(mod,args):
            if j in self.done:return None
            self.done.add(j)
            x=args[0].clone()
            if self.last is None:site=(slice(None),-1)
            else:site=(torch.arange(len(x),device=x.device),self.last)
            z=x[site].view(len(x),len(self.gains[j]),-1)
            x[site]=(z.float()*self.gains[j][None,:,None]).to(z.dtype).flatten(1)
            return (x,*args[1:])
        return edit
    def __enter__(self):
        self.handles=[l.self_attn.o_proj.register_forward_pre_hook(self.hook(j)) for j,l in enumerate(self.m.layers)]
        return self
    def __exit__(self,*exc):
        for h in self.handles:h.remove()
        self.handles=[]
        if exc[0] is None:assert len(self.done)==self.m.K

@torch.inference_mode()
def evaluate_batch(m,batch,modes,checks):
    b=FrozenPrefix(m,batch)
    final=gated_forward(b,torch.stack(list(modes.values())),True)
    z=b.scores(final).cpu().numpy()
    assert np.isfinite(z).all()
    all_ids=m.m.lm_head(final).float().argmax(-1).cpu().numpy()
    out=[]
    for i,(name,g) in enumerate(modes.items()):
        greedy=all_ids[:,i]
        ref=[b.ids[int(b.sel[k,r['own']])] for k,(r,*_) in enumerate(batch)]
        out.extend(response(m.tag,batch[k],name,z[k,i],int(greedy[k]),int(greedy[k]==ref[k])) for k in range(len(batch)))
        if checks is None:continue
        seq,ids,sel=encode(m,batch)
        with GainHooks(m,g,b.last):
            full=m.batch(seq,ids,greedy=True)
        native=np.take_along_axis(full['end'],sel,axis=1)/b.scale
        err=abs((z[:,i,1]-z[:,i,0])-(native[:,1]-native[:,0]))
        checks.append(dict(domain=batch[0][0]['domain'],lang=batch[0][0]['lang'],mode=name,n=len(batch),
                           mae=err.mean(),maximum=err.max(),n_diff=int((z[:,i].argmax(-1)!=native.argmax(-1)).sum()),
                           n_greedy_diff=int((greedy!=full['greedy']).sum())))
        assert err.mean()<.20
    return out

def evaluate(m,only=False):
    from transfer import EXTRA,samples
    full=get_gains(m)
    out=[];checks=[]
    tasks=[('color','en')]+([] if only else EXTRA)
    for d,l in tasks:
        x=list(data(split='blind')) if d=='color' else samples(d,l)
        for offset in range(0,len(x),m.bs):
            out+=evaluate_batch(m,x[offset:offset+m.bs],full,checks if offset==0 else None)
        print(m.tag,'eval',d,l,len(x),round(time.time()-m.start,1),flush=True)
    stem=m.tag+('_gates_blind' if only else '_gates')
    path=OUT/(stem+'.csv')
    save(path,out)
    save(OUT/(stem+'_checks.csv'),checks)
    analyze(path)

@torch.inference_mode()
def arc(m):
    from advice import CACHE,get_items
    assert CACHE.exists(),'prepare pinned ARC cache first'
    items=get_items()
    prompts=[r['question']+'\n'+'\n'.join(f'{letter}. {v}' for letter,v in zip('ABCD',r['choices']))+
             '\nChoose the correct answer. Reply with one letter.' for r in items]
    seq=m.encode(prompts,'Answer:')
    ids=[m.token(x) for x in 'ABCD']
    assert all(m.t.encode('Answer: '+x,add_special_tokens=False)==m.t.encode('Answer:',add_special_tokens=False)+[i] for x,i in zip('ABCD',ids))
    out=[];stats=[]
    for mode,g in get_gains(m).items():
        preds=[]
        for i in range(0,len(seq),m.bs):
            x=seq[i:i+m.bs]
            last=torch.tensor([len(v)-1 for v in x],device=m.device)
            with GainHooks(m,g,last):
                vals=m.batch(x,ids)['end']
            preds+=vals.argmax(-1).tolist()
        correct=np.array([x==r['correct'] for x,r in zip(preds,items)],dtype=int)
        if mode=='base':orig=correct
        for x,r in zip(preds,items):out.append(dict(tag=m.tag,mode=mode,id=r['id'],pred=x,gold=r['correct']))
        for name,s in [('acc',correct),('delta',correct-orig),('lost',(orig==1)&(correct==0)),('gained',(orig==0)&(correct==1))]:
            stats.append(dict(mode=mode,metric=name,**ci(s,len(s))))
        print(m.tag,mode,correct.mean(),flush=True)
    save(OUT/f'{m.tag}_gates_arc.csv',out);save(OUT/f'{m.tag}_gates_arc_summary.csv',stats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--train-bs',type=int,default=24)
    p.add_argument('--steps',nargs='+',default=['train','evaluate','arc'])
    a=p.parse_args()
    assert a.bs%8==0
    model=Decoder(a.tag,a.bs)
    if 'train' in a.steps:train(model,a.train_bs)
    if 'evaluate' in a.steps:evaluate(model)
    if 'blind' in a.steps:evaluate(model,True)
    if 'arc' in a.steps:arc(model)
