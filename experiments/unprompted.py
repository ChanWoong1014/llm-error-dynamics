"""Full greedy decoding from the empty chat assistant response with a first-step edit.
The only edited position is the last prefill token. Cached later states from this
forward pass naturally affect continuation. Real HF generate, no answer vocabulary gate.
"""
import argparse,re,time,hashlib
import numpy as np
import torch
from transformers import GenerationConfig
from scope_data import OUT,data,FIELDS,PALETTE,save
from scope_run import Decoder,format_input
from generated import metrics
from routing import locations
from route_eval import NativeIntervention,load_spec
from head_replay import tensorize

class GenerationEdit(NativeIntervention):
    """Convert status masks to HF left padding and ignore incremental one-token steps."""
    def __init__(self,m,batch,ops,x):
        self.ops=ops;self.edits={};self.handles=[];self.tmp={};self.match=[]
        self.m=m;self.items=batch
        for j,h,key in ops:self.edits.setdefault(j,[]).append((h,key))
        self.pos=torch.arange(len(batch),device=m.device)
        self.mask=x['attention_mask']
        self.tid=x['input_ids']
        self.last=torch.full_like(self.pos,self.mask.shape[1]-1)
        self.h=m.m.config.num_attention_heads
        self.kv=m.m.config.num_key_value_heads;self.r=self.h//self.kv
        self.d=m.layers[0].self_attn.head_dim
        self.has_span=any(flag.startswith('span:') for j,h,flag in ops)
        self.edited=[]
        if self.has_span:
            roles=locations(m,batch)
            width=self.mask.shape[1]
            offset=width-self.mask.sum(1,keepdim=True)
            indices=(torch.arange(width,device=m.device)[None,:]-offset)%width
            self.spans={k:v.gather(1,indices) for k,v in roles.items()}
            assert all((v.bool()<=self.mask.bool()).all() for v in self.spans.values())
    def capture(self,j):
        parent=super().capture(j)
        def f(mod,args,kw):
            if j not in self.edited:return parent(mod,args,kw)
        return f
    def modify(self,j):
        parent=super().modify(j)
        def f(mod,args):
            if j in self.edited:return None
            assert args[0].shape[:2]==self.tid.shape
            self.edited.append(j)
            return parent(mod,args)
        return f

NAMES='|'.join(PALETTE)
def parse(s):
    text=s.strip().lower()
    pattern=r'\b('+NAMES+r')\b'
    def match(regex):return m.group(1) if (m:=re.search(regex,text)) else ''
    return match('^('+NAMES+')$'),match('^'+pattern),match(pattern)

@torch.inference_mode()
def run(tag,bs,split,limit=12):
    m=Decoder(tag,bs)
    j,h=load_spec(tag)['other_top1'][0]
    t=m.t
    if t.pad_token_id is None:t.pad_token_id=t.eos_token_id
    t.padding_side='left'
    end=m.m.generation_config.eos_token_id or t.eos_token_id
    eos={end} if isinstance(end,int) else set(end)
    cfg=GenerationConfig(max_new_tokens=limit,do_sample=False,num_beams=1,use_cache=True,
                         pad_token_id=t.pad_token_id,eos_token_id=end,bos_token_id=t.bos_token_id)
    items=[(r,p,'',v) for r,p,_,v in data(split=split)]
    methods=dict(base=[],one_route=[(j,h,'span:route')],one_anti=[(j,h,'span:anti-route')])
    rows=[];sanity=[]
    for off in range(0,len(items),bs):
        batch=items[off:off+bs]
        texts=[format_input(m,p,'') for _,p,_,_ in batch]
        x=t(texts,padding=True,add_special_tokens=False,return_tensors='pt').to(m.device)
        for key,ops in methods.items():
            edit=GenerationEdit(m,batch,ops,x)
            with edit:out=m.m.generate(**x,generation_config=cfg)
            assert set(edit.edited)==set(edit.edits)
            diff=float(torch.stack(edit.match).max()) if edit.match else 0
            assert diff<.075,(diff,key)
            first=out[:,x.input_ids.shape[1]:].cpu().tolist()
            sanity.append(dict(offset=off,mode=key,n=len(batch),max_z_error=diff,n_edited_layers=len(edit.edited)))
            for (r,_,_,v),ids in zip(batch,first):
                n=next((k for k,a in enumerate(ids) if a in eos),len(ids))
                s=t.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                exact,lead,anywhere=parse(s)
                def code(a):return v.index(a) if a in v else 4 if a else 5
                rows.append(dict(tag=m.tag,**{k:r[k] for k in FIELDS},mode=key,choice=code(lead),
                           lead=lead,exact=code(exact) if n<len(ids) else 5,first_any=code(anywhere),
                           stopped=int(n<len(ids)),length=n,sha=hashlib.sha256(s.encode()).hexdigest()[:16]))
        if off%96==0:print(tag,off,round(time.time()-m.start,1),flush=True)
    save(OUT/f'{tag}_unprompted.csv',rows)
    save(OUT/f'{tag}_unprompted_stats.csv',metrics(rows))
    save(OUT/f'{tag}_unprompted_checks.csv',sanity)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--split',default='confirm')
    a=p.parse_args()
    assert parse('Blue.')==('','blue','blue') and parse('It is GRAY!')==('','','gray')
    assert parse('Yellowstone')==('','','')
    run(a.tag,a.bs,a.split)
