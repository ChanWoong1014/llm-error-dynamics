"""Secondary robustness of the previously fixed CE and paired scalar gates."""
import argparse,time,json,hashlib,gc
import numpy as np
import torch
from transformers import GenerationConfig
from engine import Decoder
from scope_data import OUT,save,read,data,FIELDS
from scope_stats import analyze
from scope_run import format_input
from transfer import inventory
from head_test import load_spec
from unprompted import parse
from generated import metrics
import gates

REPEATS=[30072,30073]

def extras(m,train_bs,repeat=True):
    baseline_seed,base=gates.SEED,gates.OUT
    assert baseline_seed==30071 and base==OUT
    default=gates.get_gains(m)
    result={k:default[k] for k in ['base','ce','pair','shuffle']}
    spec=load_spec(m.tag)
    j,h=spec['other_top1'][0]
    for name in ['ce','pair']:
        init=default[name]
        order=torch.argsort(abs(init-1).flatten(),descending=True,stable=True)
        for n in [1,3,8,16,32]:
            y=torch.ones_like(init)
            y.flatten()[order[:n]]=init.flatten()[order[:n]]
            result[f'{name}_top{n}']=y
        v=init.clone();v[j,h]=1
        result[name+'_restore']=v
    try:
        for seed in REPEATS:
            gates.SEED=seed
            gates.OUT=base/'repeats'/str(seed)
            gates.OUT.mkdir(parents=True,exist_ok=True)
            if repeat:gates.train(m,train_bs)
            z=gates.get_gains(m)
            check=json.loads((gates.OUT/f'{m.tag}_gains.json').read_bytes())
            assert check['seed']==seed
            for k in ['ce','pair']:result[f'{k}_{seed}']=z[k]
    finally:
        gates.SEED=baseline_seed;gates.OUT=base
    return result

@torch.inference_mode()
def test(m,methods):
    out=[];checks=[]
    for x in [list(data(split='blind')),list(inventory())]:
        for i in range(0,len(x),m.bs):
            batch=x[i:i+m.bs]
            out+=gates.evaluate_batch(m,batch,methods,checks if i==0 else None)
        print(m.tag,'gate replications',x[0][0]['domain'],len(out),round(time.time()-m.start,1),flush=True)
    name=OUT/f'{m.tag}_stability.csv'
    save(name,out);save(OUT/f'{m.tag}_stability_checks.csv',checks)
    analyze(name)

@torch.inference_mode()
def freely(m,bs,limit=12):
    from contextlib import nullcontext
    methods=gates.get_gains(m)
    t=m.t
    if t.pad_token_id is None:t.pad_token_id=t.eos_token_id
    t.padding_side='left'
    end=m.m.generation_config.eos_token_id or t.eos_token_id
    eos={end} if isinstance(end,int) else set(end)
    cfg=GenerationConfig(max_new_tokens=limit,do_sample=False,num_beams=1,use_cache=True,
                         pad_token_id=t.pad_token_id,eos_token_id=end,bos_token_id=t.bos_token_id)
    rows=[];checks=[]
    for xx in [list(data(split='blind')),list(inventory())]:
        for i in range(0,len(xx),bs):
            batch=xx[i:i+bs]
            texts=[format_input(m,p,'') for _,p,_,_ in batch]
            x=t(texts,padding=True,add_special_tokens=False,return_tensors='pt').to(m.device)
            for name in ('base','ce','pair','shuffle'):
                edit=nullcontext() if name=='base' else gates.GainHooks(m,methods[name])
                with edit:
                    out=m.m.generate(**x,generation_config=cfg)
                first=out[:,x.input_ids.shape[1]:].cpu().tolist()
                checks.append(dict(domain=batch[0][0]['domain'],offset=i,mode=name,n=len(first),
                                   n_layers=0 if name=='base' else len(edit.done)))
                for (r,p,_,v),ids in zip(batch,first):
                    n=next((j for j,y in enumerate(ids) if y in eos),len(ids))
                    s=t.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    exact,lead,anywhere=parse(s)
                    def code(a):return v.index(a) if a in v else 4 if a else 5
                    rows.append(dict(tag=m.tag,**{k:r[k] for k in FIELDS},mode=name,choice=code(lead),
                                     lead=lead,exact=code(exact) if n<len(ids) else 5,first_any=code(anywhere),
                                     stopped=int(n<len(ids)),length=n,sha=hashlib.sha256(s.encode()).hexdigest()[:16]))
            if i%192==0:print(m.tag,batch[0][0]['domain'],'generated',i,len(rows),round(time.time()-m.start,1),flush=True)
        save(OUT/f'{m.tag}_gate_text.partial',rows)
    (OUT/f'{m.tag}_gate_text.partial').replace(OUT/f'{m.tag}_gate_text.csv')
    save(OUT/f'{m.tag}_gate_text_stats.csv',metrics(rows))
    save(OUT/f'{m.tag}_gate_text_checks.csv',checks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15',choices=['q15','g2'])
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--gen-bs',type=int,default=16)
    p.add_argument('--steps',nargs='+',choices=['repeat','test','free'],default=['repeat','test','free'])
    a=p.parse_args()
    assert a.bs%8==0
    m=Decoder(a.tag,a.bs)
    if 'repeat' in a.steps or 'test' in a.steps:
        methods=extras(m,24 if a.tag=='q15' else 8,'repeat' in a.steps)
        if 'test' in a.steps:test(m,methods)
    if 'free' in a.steps:freely(m,a.gen_bs)
