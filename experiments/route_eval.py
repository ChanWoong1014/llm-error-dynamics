"""Confirmation and control experiments for zeroing, calibration and span routing."""
import argparse,json
from collections import Counter
import math,time
import numpy as np
import torch
from engine import Decoder
from scope_data import OUT,read,save,data,TASKS,donor
from scope_stats import analyze
from scope_run import adapt,response,infer,average,encode
from head_replay import FrozenPrefix,tensorize,rotate
from head_test import load_spec
from routing import attach,locations,intervention
from paired import ci

def candidate_ops(spec,controls=True,compact=False):
    ops={'base':[]}
    for name in ('one','three'):
        targets=spec['other_top1' if name=='one' else 'other_top3']
        ops[name+'_x0']=[(j,a,'scale:0') for j,a in targets]
        routes=['mask','route','anti-route','ortho']
        if not compact:
            routes+=['reverse','subtract','anti-mask','half']
            ops[name+'_x0.5']=[(j,a,'scale:0.5') for j,a in targets]
        for flag in routes:ops[f'{name}_{flag}']=[(j,a,'span:'+flag) for j,a in targets]
    if controls:
        for i,sham in enumerate(spec['same_layer_controls']):
            j,a=sham[0]
            ops[f'ctl{i+1:02d}_x0']=[(j,a,'scale:0')]
            ops[f'ctl{i+1:02d}_route']=[(j,a,'span:route')]
    return ops

class NativeIntervention:
    """Straight-through check for the single pass. Edits o_proj input, last position only.
    Uses full Hugging Face inference. Extracts probabilities at actual positions
    without relying on the cached replay implementation.
    """
    def __init__(self,m,items,ops):
        self.m=m
        self.items=items
        self.ops=ops
        self.handles=[]
        self.edits={}
        self.tmp={}
        self.match=[]
        for j,h,what in ops:self.edits.setdefault(j,[]).append((h,what))
        self.seq,self.ids,self.sel=encode(m,items)
        self.has_span=any(k.startswith('span:') for _,_,k in ops)
        if self.has_span:self.spans=locations(m,items)
        self.tid,self.mask,self.last=tensorize(self.seq,m.device)
        self.pos=torch.arange(len(items),device=m.device)
        self.h=m.m.config.num_attention_heads
        self.kv=m.m.config.num_key_value_heads
        self.r=self.h//self.kv
        self.d=m.layers[0].self_attn.head_dim

    def capture(self,j):
        def collect(att,args,kwargs):
            hidden=kwargs.get('hidden_states')
            if hidden is None:hidden=args[0]
            b,t,_=hidden.shape
            cos,sin=kwargs['position_embeddings']
            if cos.shape[0]==1:
                cos=cos.expand(b,-1,-1)
                sin=sin.expand(b,-1,-1)
            ids=torch.tensor([h for h,_ in self.edits[j]],device=hidden.device)
            q=att.q_proj(hidden[self.pos,self.last]).view(b,self.h,self.d)[:,ids]
            k=att.k_proj(hidden).view(b,t,self.kv,self.d)[:,:,ids//self.r]
            v=att.v_proj(hidden).view(b,t,self.kv,self.d)[:,:,ids//self.r]
            q=rotate(q,cos[self.pos,self.last,None],sin[self.pos,self.last,None]).float()
            k=rotate(k,cos[:,:,None],sin[:,:,None]).float()
            raw=(q[:,None]*k).sum(-1)*att.scaling
            alpha=torch.softmax(raw.masked_fill(~self.mask.bool().unsqueeze(-1),-torch.inf),dim=1)
            total=(alpha.unsqueeze(-1)*v.float()).sum(1)
            parts={}
            for role,r in self.spans.items():
                att_part=alpha*r[:,:,None]
                parts[role]=(att_part.sum(1).unsqueeze(-1),(att_part.unsqueeze(-1)*v.float()).sum(1))
            self.tmp[j]=(total,parts)
        return collect

    def modify(self,j):
        def edit(mod,args):
            y=args[0].clone()
            z=y[self.pos,self.last].view(len(self.items),self.h,self.d)
            for i,(h,flag) in enumerate(self.edits[j]):
                if flag.startswith('scale:'):
                    z[:,h]*=float(flag.split(':')[1])
                else:
                    total,p=self.tmp[j]
                    running=z[:,h].float()
                    self.match.append((total[:,i]-running).abs().amax())
                    fields={name:(a[:,i],b[:,i]) for name,(a,b) in p.items()}
                    z[:,h]=intervention(flag.split(':')[1],running,fields).to(z.dtype)
            y[self.pos,self.last]=z.flatten(-2)
            return (y,*args[1:])
        return edit

    def __enter__(self):
        for j in self.edits:
            att=self.m.layers[j].self_attn
            if self.has_span:
                self.handles.append(att.register_forward_pre_hook(self.capture(j),with_kwargs=True))
            self.handles.append(att.o_proj.register_forward_pre_hook(self.modify(j)))
        return self
    def __exit__(self,*exc):
        for h in self.handles:h.remove()
        self.handles.clear()
    @torch.inference_mode()
    def run(self):
        with self:
            res=self.m.batch(self.seq,self.ids,greedy=True)
        z=np.take_along_axis(res['end'],self.sel,axis=1)/getattr(self.m.m.config,'logits_scaling',1.)
        greedy=res['greedy']
        ok=[int(i==self.ids[ix[r['own']]]) for i,ix,(r,*_) in zip(greedy,self.sel,self.items)]
        return z,greedy,ok

def dev_bias(tag):
    x=read(OUT/f'{tag}_behavior.csv')
    source=[r for r in x if r['split']=='dev' and r['mode']=='base' and r['domain']=='color']
    assert len(source)==192
    z=np.array([float(r['margin']) for r in source])
    # The binary cross-entropy optimum with slope fixed and balanced classes.
    positive=np.mean([int(r['own']) for r in source])
    assert positive==.5
    a,b=-100.,100.
    for _ in range(60):
        center=(a+b)/2
        if np.mean(1/(1+np.exp(np.clip(-z-center,-60,60))))<positive:a=center
        else:b=center
    return {'bias':(a+b)/2,'center':-float(z.mean())}

def calibrate(rows,offset,mode):
    out=[]
    for r in rows:
        v=np.array([r['logit'+str(k)] for k in range(4)],dtype=float)
        v[0]-=offset/2;v[1]+=offset/2
        out.append(dict(r,mode=mode,choice=int(v.argmax()),margin=v[1]-v[0],
                        logit0=v[0],logit1=v[1],free_id='',free_ok=''))
    return out

@torch.inference_mode()
def native(m,items,ops,include_focus=False):
    assert m.bs%8==0
    full=[]
    for mode,edits in ops.items():
        start=time.monotonic()
        errors=[]
        for i in range(0,len(items),m.bs):
            batch=items[i:i+m.bs]
            f=NativeIntervention(m,batch,edits)
            z,g,ok=f.run()
            if f.match:errors.extend(f.match)
            full.extend(response(m.tag,r,mode,val,int(idx),hit,len(s)) for r,val,idx,hit,s in zip(batch,z,g,ok,f.seq))
        e=float(torch.stack(errors).max()) if errors else 0.
        print('full',m.tag,mode,'seconds',round(time.monotonic()-start,1),'z err max',e,flush=True)
        assert e<.075,e
    if include_focus:
        from scope_data import isolate
        full+=infer(m,[(r,isolate(p),s,v) for r,p,s,v in items],'focus')
    return full

def extend(m,items,out,with_bias=True):
    base=[r for r in out if r['mode']=='base']
    other=average(m.tag,items,base)
    out+=other
    if with_bias:
        for mode,value in dev_bias(m.tag).items():
            out+=calibrate(base,value,mode)
            out+=calibrate(other,value,'balanced_'+mode)
            subset=[r for r in out if r['mode']=='one_x0']
            if subset:out+=calibrate(subset,value,'one_x0_'+mode)
    return out

@torch.inference_mode()
def fast(m,items,ops,selected,chunk=24):
    assert m.bs%8==0
    start=time.monotonic()
    full=[];attention=[];errors=[]
    keys=list(ops)[1:]
    for i in range(0,len(items),m.bs):
        batch=items[i:i+m.bs]
        b=attach(FrozenPrefix(m,batch))
        b.original()
        results={}
        for start_id in range(0,len(keys),chunk):
            modes=['base']+keys[start_id:start_id+chunk]
            ys=b.patch([ops[k] for k in modes]).cpu().numpy()
            assert np.isfinite(ys).all()
            for key,values in zip(modes,ys.transpose(1,0,2)):
                if key not in results:results[key]=values
        orig=b.hf.cpu().numpy()
        e=results['base']-orig
        errors.append(dict(start=i,n=b.n,n_diff=int((results['base'].argmax(1)!=orig.argmax(1)).sum()),
                           mean_error=float(abs(e[:,1]-e[:,0]).mean()),max_error=float(abs(e[:,1]-e[:,0]).max())))
        for mode,z in results.items():
            full.extend(response(m.tag,r,mode,val) for r,val in zip(batch,z))
        lengths={role:x.sum(1).cpu().numpy() for role,x in b.spans.items()}
        for j,h in selected:
            z,att=b.attend(j,*b.qkv(j,b.inputs[j]),weights=True)
            info={key:(att[:,0,h,:]*mask.float()).sum(1).cpu().numpy() for key,mask in b.spans.items()}
            for p,(r,*_) in enumerate(batch):
                attention.append(dict(tag=m.tag,domain=r['domain'],lang=r['lang'],split=r['split'],
                                     story=r['story'],frame=r['frame'],order=r['order'],a=r['a'],b=r['b'],q=r['q'],
                                     layer=j,head=h,mass_own=info['own'][p],mass_other=info['other'][p],
                                     own_tokens=int(lengths['own'][p]),other_tokens=int(lengths['other'][p])))
        del b
    print(m.tag,'fast',len(items),len(ops),'time',round(time.monotonic()-start,2),flush=True)
    return full,attention,errors

def run(tag,bs,split='confirm',kind='fast',chunk=24):
    m=Decoder(tag,bs)
    spec=load_spec(tag)
    ops=candidate_ops(spec,controls=True)
    if kind=='native':
        ops={k:ops[k] for k in ['base','one_x0','three_x0','one_route','one_mask','one_anti-route','one_ortho','three_route']}
    if kind in ('compare','core'):
        ops={k:ops[k] for k in ['base','one_x0','one_route','one_mask','one_anti-route','one_ortho']}
        for f in (['match','sink','boost2','boost4','boost10','sym1','sym2','ratio4','ratio10'] if kind=='compare' else ['match']):
            ops['one_'+f]=[(*spec['other_top1'][0],'span:'+f)]
    items=list(data('color','en',split))
    stem=OUT/f'{tag}_{split}_{kind}'
    if kind in ('fast','compare'):
        out,att,err=fast(m,items,ops,spec['other_top3'],chunk)
        save(str(stem)+'_attention.csv',att)
        save(str(stem)+'_checks.csv',err)
    else:out=native(m,items,ops,include_focus=True)
    out=extend(m,items,out)
    path=str(stem)+'.csv'
    save(path,out)
    analyze(path)
    print('saved',path,len(out),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--bs',type=int,default=24)
    p.add_argument('--kind',choices=('fast','native','core','compare'),default='fast')
    p.add_argument('--split',choices=('dev','test','confirm','blind','fit'),default='confirm')
    p.add_argument('--chunk',type=int,default=24)
    a=p.parse_args()
    run(a.tag,a.bs,a.split,a.kind,a.chunk)
