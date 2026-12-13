"""Follow up first-token formatting errors in Qwen2.5 1.5B NF4 only.

Measure continuations from the recorded first token following the existing
response prefix. The table of first-token measurements is never modified.
"""
import argparse,csv,hashlib,json,time
import numpy as np
import torch
from scope_run import Decoder,data,encode,infer,OUT,save

TAG='q15nf4'
LIMIT=12
def key(r):return tuple(int(r[k]) for k in ['story','a','b','q'])

def decode(m,items,starts,colors,eos,bs):
    sequences=[list(x) for x in starts]
    assert len(items)==len(sequences) and all(len(x)==1 for x in sequences)
    for k in range(1,LIMIT):
        todo=[j for j,x in enumerate(sequences) if x[-1] not in eos]
        if not todo:break
        for i in range(0,len(todo),bs):
            idx=todo[i:i+bs]
            ys=m.batch([items[j]+sequences[j] for j in idx],colors,greedy=True)['greedy']
            for j,tok in zip(idx,ys,strict=True):sequences[j].append(int(tok))
    for s in sequences:
        assert not set(s[:-1])&eos and (len(s)==LIMIT or s[-1] in eos)
    return sequences

def prepare(m):
    tasks=list(data('color','en','test'))
    assert len(tasks)==768
    ids,colors,_=encode(m,tasks)
    assert len(colors)==8
    stop=json.loads((OUT.parents[1]/'models'/'q15'/'generation_config.json').read_text())['eos_token_id']
    eos=set(stop if isinstance(stop,list) else [stop])
    return tasks,ids,colors,eos

@torch.inference_mode()
def run(bs):
    m=Decoder(TAG,bs)
    tasks,ids,colors,eos=prepare(m)
    with (OUT/f'{TAG}_precision.csv').open(encoding='utf8',newline='') as f:
        core={key(r):r for r in csv.DictReader(f) if r['domain']=='color' and r['mode']=='base'}
    assert len(core)==768
    replay=infer(m,tasks,'base')
    take=[];starts=[];subset=[]
    for j,(trial,tokens) in enumerate(zip(replay,ids,strict=True)):
        source=core[key(trial)]
        digest=hashlib.sha256(np.asarray(tokens,dtype='<i4').tobytes()).hexdigest()[:16]
        assert source['sha']==digest==trial['sha'] and int(source['tokens'])==len(tokens)
        if int(source['free_id']) in colors:continue
        take.append(j);starts.append([int(source['free_id'])]);subset.append(tokens)
    assert take and all(m.t.decode(z)==' **' for z in starts)
    print('First-token replay',sum(r['free_id']==int(core[key(r)]['free_id']) for r in replay),
          'of',len(tasks),'non-color prefixes',len(take),flush=True)
    a=decode(m,subset,starts,colors,eos,8)
    b=decode(m,subset,starts,colors,eos,1)
    g={item:(x,y) for item,x,y in zip(take,a,b,strict=True)}
    out=[]
    for j,trial in enumerate(replay):
        source=core[key(trial)]
        orig=int(source['free_id'])
        x,y=g.get(j,([orig],[orig]))
        def seq(z):return ' '.join(str(k) for k in z)
        out.append(dict(**{k:source[k] for k in ['story','a','b','q','sha']},first=orig,repeated=int(trial['free_id']),
                        extended=int(j in g),batch=seq(x),alone=seq(y)))
    f=OUT/'q15nf4_after_format.csv'
    save(f.with_suffix('.partial'),out);f.with_suffix('.partial').replace(f)
    print('Identical tails',sum(x==y for x,y in g.values()),'of',len(g),round(time.time()-m.start,2),'s')

@torch.inference_mode()
def check():
    from mechanism_checks import tiny
    torch.set_num_threads(2);torch.manual_seed(4194)
    m=tiny('q15')
    _,ids,colors,eos=prepare(m)
    first=m.t.encode(' **',add_special_tokens=False)
    assert len(first)==1 and m.t.decode(first)==' **'
    starters=[first,[next(iter(eos))],first]
    a=decode(m,ids[:3],starters,colors,eos,3)
    b=decode(m,ids[:3],starters,colors,eos,1)
    assert a==b and len(a[1])==1 and a[0][:1]==first
    print('Passed local tokenizer and CPU continuation tests.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--bs',type=int,default=24)
    a=p.parse_args()
    if a.execute:run(a.bs)
    else:check()
