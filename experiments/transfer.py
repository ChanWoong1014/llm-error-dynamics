"""New inventory, query wording and domain transfer. Heads are fixed by color-dev."""
import argparse,random,time
import numpy as np
from scope_data import OUT,TASKS,save,data,new_color_histories,colors,read
from scope_run import Decoder,adapt,infer,average
from scope_stats import analyze
from route_eval import fast,native,candidate_ops,load_spec
from routing import NEW_NOUNS,spans
from dialogue import combined

def inventory(mode='base',split='transfer'):
    """Different nouns and phrasings. The new set is never used for training."""
    rng=random.Random(391725)
    assert mode in ('base','focus','explicit')
    for r,_,_,v in colors(split):
        if (r['a'],r['b'],r['q'])==(0,0,0):names=rng.sample(NEW_NOUNS,2)
        first=r['order'];q=r['q']
        keys=v if q==0 else v[2:]+v[:2]
        lines=['Paint shop log. For each item use the proposed shade only if its request was accepted. Otherwise retain its current shade.']
        fields=['Current shade','Proposed shade']
        pairs=[(0,0),(1,0),(0,1),(1,1)] if r['frame'][1]=='0' else [(0,0),(0,1),(1,0),(1,1)]
        rev=int(r['frame'][3])
        for k,j in pairs:
            if mode=='focus' and k!=q:continue
            j^=rev
            lines.append(f'{fields[j]} ({names[k]}) = {keys[2*k+j]}.')
        for k in (first,1-first):
            if mode=='focus' and k!=q:continue
            a=[r['a'],r['b']][k]
            val=['rejected','accepted'][a]
            if mode=='explicit':lines.append(f'Final shade ({names[k]}) = {keys[2*k+a]}.')
            else:lines.append(f'Review of the {names[k]} request: {val}.')
        lines.append(f'Which shade will be applied to the {names[q]}? Respond with one color.')
        yield dict(r,domain='inventory',obj=names[q],second=names[1-q]),'\n'.join(lines),'The chosen shade is',v

def samples(d,l,mode='base'):
    if d=='inventory':return list(inventory(mode))
    if d=='dialogue_booking':return list(combined(l,mode=mode))
    return adapt(data(d,l,'test',mode),'space')

EXTRA=[('inventory','en')]+TASKS[1:]+[('dialogue_booking','en'),('dialogue_booking','ko')]
def validate():
    for d,l in EXTRA:
        x=samples(d,l)
        y=samples(d,l,'focus')
        for (r,p,s,v),(r1,p1,s1,v1) in zip(x,y):
            assert (r,s,v)==(r1,s1,v1)
            assert set(spans(p))=={'own','other'}
        assert len({p for r,p,s,v in x})==len(x)
        from scope_data import donor
        # Identical single-item prompts can occur across different histories.
        for i,(_,p,s,v) in enumerate(y):
            assert p==y[donor(i,'other')][1] and p!=y[donor(i,'own')][1]
        print(d,l,len(x))

def run(tag,bs,kind,stem,domains):
    m=Decoder(tag,bs)
    spec=load_spec(tag)
    all_ops=candidate_ops(spec,controls=False,compact=True)
    targets=['base','one_x0','one_route','one_mask','one_anti-route','one_ortho','three_route']
    if kind=='native':targets=['base','one_route','one_anti-route']
    ops={k:all_ops[k] for k in targets}
    if kind=='fast':
        for f in ('match','sink','boost2','boost4','boost10','sym1','sym2','ratio4','ratio10'):
            ops['one_'+f]=[(*spec['other_top1'][0],'span:'+f)]
    out=[];att=[];err=[]
    name=OUT/f'{tag}_{stem}.csv'
    for d,l in EXTRA:
        if domains and d not in domains:continue
        # Long byte-tokenized Korean batches can page into shared GPU memory
        # on the 8 GB card. Preserve complete eight-response histories.
        m.bs=min(8,bs) if tag=='s17' and l=='ko' else bs
        items=samples(d,l)
        if kind=='fast':
            rows,weights,ck=fast(m,items,ops,spec['other_top3'])
            att+=weights
            err+=[dict(domain=d,lang=l,**c) for c in ck]
            rows+=average(tag,items,[r for r in rows if r['mode']=='base'])
        else:rows=native(m,items,ops)
        if d=='inventory':
            for mode in ('focus','explicit'):
                rows+=infer(m,samples(d,l,mode),mode)
        out+=rows
        save(name.with_suffix('.partial'),out)
        print(tag,kind,d,l,len(rows),round(time.time()-m.start,2),flush=True)
    if att:
        save(name.with_name(name.stem+'_attention.csv'),att)
        save(name.with_name(name.stem+'_checks.csv'),err)
    name.with_suffix('.partial').replace(name)
    analyze(name)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--kind',default='fast',choices=('fast','native','validate'))
    p.add_argument('--stem',default='transfer')
    p.add_argument('--domains',nargs='+')
    a=p.parse_args()
    if a.kind=='validate':validate()
    else:run(a.tag,a.bs,a.kind,a.stem,a.domains)
