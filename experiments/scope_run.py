"""Stage 2 inference, metrics and matched two-view alternative. No remote code."""
import argparse,time,hashlib
import numpy as np
import torch
from scope_data import OUT, data, TASKS, FIELDS, PALETTE, save, donor, isolate
from scope_stats import analyze
from engine import Decoder

CONFIG={'q15':48,'s17':32,'q3':12,'g2':20,'q05':64,'k21':16,'q7':6,'q15nf4':24,'q3nf4':12}
def format_input(m,prompt,suffix):
    return m.t.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,
                                    add_generation_prompt=True)+suffix

def encode(m,items):
    prompts=[format_input(m,p,s) for _,p,s,_ in items]
    tokens=m.t(prompts,add_special_tokens=False,return_attention_mask=False)['input_ids']
    vocab=sorted({x for _,_,_,v in items for x in v})
    space=' ' if items[0][0]['domain'] in ('color','inventory','multi','policy') else ''
    ids=[]
    for word in vocab:
        piece=m.t.encode(space+word,add_special_tokens=False)
        assert len(piece)==1,(word,piece)
        ids+=piece
        for j in {0,len(items)//2,len(items)-1}:
            linked=m.t.encode(prompts[j]+space+word,add_special_tokens=False)
            assert linked==tokens[j]+piece,(word,linked[-8:],tokens[j][-8:])
    assert len(set(ids))==len(ids)
    sel=np.array([[vocab.index(x) for x in v] for _,_,_,v in items],dtype=np.int64)
    return tokens,ids,sel

def response(mtag,item,mode,values,greedy_id='',ok='',length='',sig=''):
    meta=item[0]
    z=np.asarray(values,dtype=float)
    assert z.shape==(4,) and np.isfinite(z).all()
    return dict(tag=mtag,**{k:meta[k] for k in FIELDS},mode=mode,
                choice=int(z.argmax()),margin=float(z[1]-z[0]),free_ok=ok,
                logit0=z[0],logit1=z[1],logit2=z[2],logit3=z[3],
                free_id=greedy_id,tokens=length,sha=sig)

@torch.inference_mode()
def infer(m,items,mode,scale=None):
    seq,ids,sel=encode(m,items)
    out=[]
    scale=scale or getattr(m.m.config,'logits_scaling',1.0)
    # Deduplication and fixed sort ensure identical focus prompts get identical outputs.
    unique={}
    for j,ids_in in enumerate(seq):unique.setdefault(tuple(ids_in),[]).append(j)
    labels=sorted(unique,key=len)
    values=[None]*len(items)
    i=0
    bs=m.bs
    while i<len(labels):
        n=min(bs,len(labels)-i)
        if len(labels[i+n-1])>260:n=min(n,max(bs//2,1))
        try:
            z=m.batch(labels[i:i+n],ids,greedy=True)
            for j,sequence in enumerate(labels[i:i+n]):
                for k in unique[sequence]:
                    vals=z['end'][j,sel[k]]/scale
                    own=items[k][0]['own']
                    idx=int(z['greedy'][j])
                    sig=hashlib.sha256(np.asarray(sequence,dtype='<i4').tobytes()).hexdigest()[:16]
                    values[k]=response(m.tag,items[k],mode,vals,idx,int(ids[sel[k][own]]==idx),len(sequence),sig)
            i+=n
        except torch.cuda.OutOfMemoryError:
            if bs==1:raise
            bs=max(1,bs//2)
            torch.cuda.empty_cache()
            print('reduced batch',bs,flush=True)
    return values

def average(tag,items,base,mode='balanced'):
    """Other decision is marginalized. Inputs are in canonical a,b,q order."""
    x=np.array([[r['logit'+str(k)] for k in range(4)] for r in base])
    out=[]
    for j,item in enumerate(items):
        k=donor(j,'other')
        assert items[j][3]==items[k][3] and items[j][0]['own']==items[k][0]['own']
        out.append(response(tag,item,mode,(x[j]+x[k])/2))
    return out

def adapt(items,prefix):
    if prefix=='original':return list(items)
    if prefix=='space':return [(r,p,s+' ',v) for r,p,s,v in items]
    if prefix=='bare':return [(r,p,'',v) for r,p,s,v in items]
    raise KeyError(prefix)

def one(m,d,l,split,prefix='original'):
    start=time.monotonic()
    items=adapt(data(d,l,split),prefix)
    base=infer(m,items,'base')
    out=base+average(m.tag,items,base)
    for mode in ['focus','explicit']:
        more=adapt(data(d,l,split,mode),prefix)
        assert all(x[0]==y[0] for x,y in zip(items,more))
        if mode=='focus':
            filtered=[(r,isolate(p),s,v) for r,p,s,v in items]
            assert more==filtered
            more=filtered
        out+=infer(m,more,mode)
    print(d,l,split,len(items),round(time.monotonic()-start,1),'s',flush=True)
    return out

def run(tag,bs=None,prefix='original'):
    m=Decoder(tag,bs or CONFIG[tag])
    rows=[]
    name=tag+('' if prefix=='original' else '_'+prefix)+'_behavior'
    for d,l in TASKS if prefix=='original' else TASKS[1:]:
        split_names=['dev','test'] if d=='color' else ['test']
        for split in split_names:
            rows+=one(m,d,l,split,prefix)
            save(OUT/f'{name}.partial',rows)
    temp=OUT/f'{name}.partial'
    path=OUT/f'{name}.csv'
    temp.replace(path)
    analyze(path)
    print(path.name,'saved',len(rows),round(time.time()-m.start,2),flush=True)
    del m
    torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--bs',type=int)
    p.add_argument('--prefix',choices=['original','space','bare'],default='original')
    args=p.parse_args()
    for tag in args.tags:run(tag,args.bs,args.prefix)
