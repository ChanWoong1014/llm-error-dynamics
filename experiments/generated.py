"""Free assistant start, deterministic text generation, no candidate restriction.
First-line leading digits and exact-message digits are scored independently.
The intact generated string is hashed, not redistributed. Default limit 12 tokens.
"""
import argparse,hashlib,re,time,json
from collections import defaultdict
from itertools import groupby
import numpy as np
import torch
from transformers import GenerationConfig
from engine import Decoder
from scope_run import format_input
from scope_data import TASKS,OUT,save,read,data,FIELDS
from scope_stats import A0,A1,B0,B1,TARGET
from paired import ci

def parse(text):
    t=text.strip()
    patterns=[r'^([1-8])$',r'^([1-8])(?!\d)',r'(?<!\d)([1-8])(?!\d)']
    return [m.group(1) if (m:=re.search(pattern,t)) else '' for pattern in patterns]

def cases(domain,lang,mode='base'):
    if domain=='sgd_correction':
        from corrections import items,pairs
        assert mode in ('base','focus')
        return list(items(pairs(),mode=='focus'))
    if domain=='dialogue_booking':
        from dialogue import combined
        return list(combined(lang,mode=mode))
    return list(data(domain,lang,'test',mode))

@torch.inference_mode()
def generate(m,items,mode,limit=12,hook=None):
    t=m.t
    if t.pad_token_id is None:t.pad_token_id=t.eos_token_id
    t.padding_side='left'
    end=m.m.generation_config.eos_token_id or t.eos_token_id
    eos={end} if isinstance(end,int) else set(end)
    cfg=GenerationConfig(max_new_tokens=limit,do_sample=False,num_beams=1,use_cache=True,
                         pad_token_id=t.pad_token_id,eos_token_id=end,bos_token_id=t.bos_token_id)
    prompts=defaultdict(list)
    for k,(_,p,_,_) in enumerate(items):prompts[format_input(m,p,'')].append(k)
    unique=sorted(prompts,key=len)
    rows=[None]*len(items)
    i=0;bs=m.bs
    while i<len(unique):
        seq=unique[i:i+bs]
        x=t(seq,padding=True,add_special_tokens=False,return_tensors='pt').to(m.device)
        try:
            if hook is not None:hook.reset()
            output=m.m.generate(**x,generation_config=cfg)
            new=output[:,x.input_ids.shape[1]:].cpu().tolist()
        except torch.cuda.OutOfMemoryError:
            if bs<2:raise
            bs//=2;torch.cuda.empty_cache()
            print('reduced generation batch',bs,flush=True)
            continue
        for p,ids in zip(seq,new):
            n=next((k for k,a in enumerate(ids) if a in eos),len(ids))
            s=t.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            exact,lead,anywhere=parse(s)
            for k in prompts[p]:
                r,_,_,v=items[k]
                def code(c):return v.index(c) if c in v else 4 if c else 5
                rows[k]=dict(tag=m.tag,**{j:r[j] for j in FIELDS},mode=mode,choice=code(lead),
                           digit=lead,exact=code(exact) if n<len(ids) else 5,first_any=code(anywhere),
                           stopped=int(n<len(ids)),length=n,sha=hashlib.sha256(s.encode()).hexdigest()[:16])
        i+=len(seq)
    return rows

def metrics(rows):
    groups=defaultdict(dict)
    for r in rows:
        k=tuple(r[j] for j in ('tag','domain','lang','split','mode'))
        slot=int(r['story'])*8+int(r['a'])*4+int(r['b'])*2+int(r['q'])
        assert slot not in groups[k];groups[k][slot]=r
    result=[];by={}
    for key in sorted(groups,key=lambda k:(k[:4],k[4]!='base',k[4])):
        x=groups[key]; n=len(x)//8
        def arr(name):return np.array([int(x[i][name]) for i in range(len(x))]).reshape(n,8)
        c=arr('choice')
        assert (arr('own')==TARGET).all()
        assert np.isin(c,np.arange(6)).all()
        ok=c==TARGET
        both=ok[:,B0]&ok[:,B1]
        local=(c[:,A0]<2)&(c[:,A1]<2)&(c[:,A0]!=c[:,A1])
        valid=c<4
        stats=dict(acc=ok,coverage=c!=5,candidate_coverage=valid,copy=(c>=2)&valid,
                   exact=arr('exact')==TARGET,any_acc=arr('first_any')==TARGET,stopped=arr('stopped'),
                   local=local,both=both,all8=ok.all(1,keepdims=True),joint=both&local,
                   robust=both&ok[:,A0]&ok[:,A1],harm_all=ok[:,A0]&~ok[:,A1],rescue_all=~ok[:,A0]&ok[:,A1])
        for name,vec in stats.items():
            y=vec.mean(axis=1)
            base=key[:4]+(name,)
            if key[-1]=='base':by[base]=y
            diffs=[(name,y)]
            if key[-1]!='base':diffs+=[('delta_'+name,y-by[base])]
            for metric,z in diffs:
                result.append(dict(zip(('tag','domain','lang','split','mode'),key),metric=metric,**ci(z,n),n_unit=vec.size))
    return result

def run(tag,bs,domains,modes,stem):
    m=Decoder(tag,bs)
    current=[]
    path=OUT/f'{tag}_{stem}.csv'
    for d,l in TASKS[1:]+[('dialogue_booking','en'),('dialogue_booking','ko'),('sgd_correction','en')]:
        if d not in domains:continue
        m.bs=min(8,bs) if tag=='s17' and l=='ko' else bs
        for mode in modes:
            batch=generate(m,cases(d,l,mode),mode)
            current+=batch
            print(tag,d,l,mode,len(batch),round(time.time()-m.start,1),flush=True)
            save(path.with_suffix('.partial'),current)
    path.with_suffix('.partial').replace(path)
    save(path.with_name(path.stem+'_stats.csv'),metrics(current))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--domains',nargs='+',default=['booking','shipping','dialogue_booking','sgd_correction'])
    p.add_argument('--modes',nargs='+',default=['base','focus'])
    p.add_argument('--stem',default='generate')
    a=p.parse_args()
    assert parse(' 3 ')==['3','3','3'] and parse('5명')==['','5','5']
    assert parse('24 guests')==['','',''] and parse('총 4명')==['','','4']
    run(a.tag,a.bs,a.domains,a.modes,a.stem)
