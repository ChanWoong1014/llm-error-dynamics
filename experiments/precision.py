"""Independent forward-only rescore. FP32 output matmul over the full vocabulary."""
import torch,sys,numpy as np
from cross import stimuli,CITIES
from design import write,COLORS
from analyze import read
from engine import Decoder

@torch.inference_mode()
def run(tag):
    model=Decoder(tag,48)
    full=model.m.lm_head.weight.detach().float()
    for domain in ('color','city'):
        items,p=zip(*stimuli(domain))
        seq=model.encode(p,'The final color is' if domain=='color' else 'The final destination is')
        orig=read(tag+'_'+domain+'.csv')
        result=[]
        for b in range(0,len(seq),48):
            batch=seq[b:b+48]
            length=torch.tensor([len(t) for t in batch],device=model.device)
            arr=torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in batch],batch_first=True).to(model.device)
            mask=(torch.arange(arr.shape[1],device=model.device)[None,:]<length[:,None]).long()
            hidden=model.m.model(input_ids=arr,attention_mask=mask,use_cache=False).last_hidden_state
            vec=hidden[torch.arange(len(batch),device=model.device),length-1]
            scores=vec.float()@full.T
            top=scores.argmax(-1).cpu().numpy()
            ids=[[model.token(r[k]) for k in ('old','new','distract_old','distract_new')] for r in items[b:b+48]]
            z=scores.gather(1,torch.tensor(ids,device=model.device)).cpu().numpy()
            for j,v in enumerate(z):
                row=orig[b+j];ans=int(row['own'])
                assert all(str(row[k])==str(value) for k,value in items[b+j].items())
                result.append(dict(index=b+j,story=row['story'],qid=row['q'],own=ans,
                            max_id=top[j],free=int(top[j]==ids[j][ans]),choice=int(v.argmax()),
                            original_choice=int(row['choice']),original_free=int(row['free']),
                            max_word=model.t.decode([int(top[j])]).strip().replace('\n',' ')[:48],
                            logit_change=abs(float(row['margin'])-float(v[1]-v[0]))))
        write(f'{tag}_{domain}_precision.csv',result)
        pairs=[(a,b) for a,b in zip(result[0::2],result[1::2]) if orig[a['index']]['q']==orig[a['index']]['order']]
        # Re-pair including cases where the unrelated mention is first.
        def lookup(r):
            return tuple(orig[r['index']][k] for k in ('story','order','q','own','other','ow'))
        grouped={}
        for r in result:grouped.setdefault(lookup(r),[]).append(r)
        assert all(len(g)==2 for g in grouped.values()) and len(grouped)==1536
        print(tag,domain,len(pairs),'choice changed',sum(x['choice']!=x['original_choice'] for x in result),
              'free correctness changed',sum(x['free']!=x['original_free'] for x in result),
              'unconstrained flips',sum(a['max_id']!=b['max_id'] for a,b in grouped.values()),
              'unconstrained correctness flips',sum(a['free']!=b['free'] for a,b in grouped.values()),flush=True)
        del scores,hidden
    del full,model
    torch.cuda.empty_cache()
if __name__=='__main__':
    for tag in sys.argv[1:]:run(tag)
