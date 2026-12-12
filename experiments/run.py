"""Counterfactual tests, lens and targeted residual interchange."""
import time,argparse,json
import numpy as np
from engine import Decoder,OUT
from design import stimuli,COLORS,write

def condition(model,split,n,mode,patch):
    rows,prompts=stimuli(split,n,mode)
    seq=model.encode(prompts)
    ids=[model.token(x) for x in COLORS]
    K=model.K
    sites=[0,K//4,K//2,3*K//4,K]
    assert model.bs%2==0
    for b in range(0,len(rows),model.bs):
        sub=rows[b:b+model.bs]
        items=seq[b:b+model.bs]
        loc=np.array([[COLORS.index(row[k]) for k in ('old','new','other_old','other_new')] for row in sub])
        core=model.batch(items,ids,trace=sites[1:-1] if patch else (),greedy=True)
        base=core['end']
        output=np.take_along_axis(base,loc,axis=1)
        for i,row in enumerate(sub):
            row.update({k:float(v) for k,v in zip(('z0','z1','d0','d1'),output[i])})
            row['free_id']=int(core['greedy'][i])
            row['free_ok']=int(row['free_id']==ids[loc[i,row['own']]])
            row['free_either']=int(row['free_id'] in [ids[j] for j in loc[i,:2]])
            row['eight_ok']=int(np.argmax(base[i])==loc[i,row['own']])
            row['margin']=float(output[i,1]-output[i,0])
        if not patch:continue
        at=[]
        for j in range(0,len(items),2):
            assert len(items[j])==len(items[j+1])
            diff=np.flatnonzero(np.array(items[j])!=items[j+1])
            assert len(diff)==1,(prompts[b+j],diff)
            at.extend([int(diff[0])]*2)
        for layer in sites:
            if layer in core:
                lens=np.take_along_axis(core[layer],loc[:,:2],axis=1)
                for row,v in zip(sub,lens):row[f'lens_{layer}']=float(v[1]-v[0])
            # Last-block past states cannot change the prediction.
            inter=model.batch(items,ids,swap=(layer,at))['end']
            if layer in [0,K]:
                ideal=base[np.arange(len(base))^1] if layer==0 else base
                assert abs(inter-ideal).max()<.025,abs(inter-ideal).max()
            patched=np.take_along_axis(inter,loc[:,:2],axis=1)
            for row,v in zip(sub,patched):
                row[f'swap_{layer}']=float(v[1]-v[0])
    name=f'{model.tag}_{split}_{mode}.csv'
    write(name,rows)
    print(name,len(rows),'pair',np.mean([(x['margin']>0)==x['own'] for x in rows]),
          'free',np.mean([x['free_ok'] for x in rows]),'elapsed',round(time.time()-model.start),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--n',type=int,default=64)
    p.add_argument('--bs',type=int,default=24)
    p.add_argument('--modes',nargs='+',default=['base','direct','early','neutral'])
    p.add_argument('--splits',nargs='+',type=int,default=[0,1])
    args=p.parse_args()
    model=Decoder(args.tag,args.bs)
    for mode in args.modes:
        if mode=='advice':
            import advice
            advice.evaluate(model.predict,args.tag)
            continue
        for split in args.splits:
            condition(model,split,args.n,mode,mode=='base')
