"""Held-out head tests, Q/K/V decomposition, per-site controls and deployment edits."""
import argparse,time,json
from collections import defaultdict
from itertools import permutations
import numpy as np
import torch
from engine import Decoder
from scope_data import OUT,save,read,data,TASKS,donor
from scope_run import response,encode
from scope_stats import analyze
from head_scan import gap,site
from head_replay import FrozenPrefix,tensorize
from paired import ci

def plans(spec):
    ops={'base':[]}
    def put(label,sites,edit):
        ops[label]=[(j,a,edit) for j,a in sites]
    single=spec['other_top1']
    triple=spec['other_top3']
    same=spec['same_layer_controls']
    for k in ('own','other'):
        for label,sites in [('one',single),('three',triple),('self',spec['own_top3']),('self1',spec['own_top1'])]:
            put(f'{k}_{label}',sites,f'swap:{k}')
        for i,sites in enumerate(same):
            put(f'{k}_ctl{i+1:02d}',sites,f'swap:{k}')
            put(f'{k}_alt{i+1:02d}',sites[:1],f'swap:{k}')
        for parts in ('q','k','v','qk','qv','kv','qkv'):
            put(f'{k}_mix_{parts}',single,f'mix:{k}:{parts}:all')
        for where in ('before','direct','after','last','tail_no_last'):
            for parts in ('k','v','kv'):
                put(f'{k}_{where}_{parts}',single,f'mix:{k}:{parts}:{where}')
    for label,sites in [('one',single),('three',triple),('self',spec['own_top3'])]:
        for a in [0,.5]:put(f'{label}_x{a}',sites,f'scale:{a}')
        put(f'{label}_avg',sites,'avg:other')
    for i,sites in enumerate(same):
        put(f'ctl{i+1:02d}_x0',sites,'scale:0')
        put(f'ctl{i+1:02d}_x0.5',sites,'scale:0.5')
    return ops

def load_spec(tag):
    spec=json.loads((OUT/f'{tag}_selected.json').read_text(encoding='utf-8'))
    assert spec['split']=='dev' and spec['model']==tag
    assert (OUT/f'{tag}_scan.csv').exists()
    return spec

@torch.inference_mode()
def verify_full(b,ops,native_targets,all_modes,tolerance=.20):
    """A second computation using HF's full forward and ordinary prehooks."""
    m=b.m
    seq,ids,sel=encode(m,b.items)
    checks=[]
    for mode in native_targets:
        by_layer=defaultdict(list)
        for j,a,k in ops[mode]:by_layer[j].append((a,k))
        def hook(j):
            def edit(mod,args):
                y=args[0].clone()
                z=y[b.pos,b.last].view(b.n,b.h,b.d)
                for head,key in by_layer[j]:
                    if key.startswith('scale:'):
                        z[:,head]*=float(key.split(':')[1])
                    elif key.startswith('swap:'):
                        ind=b.rel[key.split(':')[1]]
                        z[:,head]=b.hook_z[j][ind,head]
                    else:raise ValueError(key)
                y[b.pos,b.last]=z.flatten(-2)
                return (y,*args[1:])
            return edit
        hooks=[m.layers[j].self_attn.o_proj.register_forward_pre_hook(hook(j)) for j in by_layer]
        try:
            v=m.batch(seq,ids)['end']
        finally:
            for h in hooks:h.remove()
        native=np.take_along_axis(v,sel,axis=1)/b.scale
        fast=all_modes[mode]
        err=np.abs(gap(native)-gap(fast))
        check=dict(mode=mode,n=len(native),mae=err.mean(),maximum=err.max(),
                   n_diff=int((fast.argmax(-1)!=native.argmax(-1)).sum()),
                   corr=np.corrcoef(gap(native),gap(fast))[0,1])
        assert check['mae']<tolerance,check
        checks.append(check)
    return checks

@torch.inference_mode()
def run(m,split='test',variant_chunk=48,check=True):
    spec=load_spec(m.tag)
    items=list(data('color','en',split))
    ops=plans(spec)
    native=[];shifts=[];modes=list(ops)
    for i in range(0,len(items),m.bs):
        check_here=check and i in (0,len(items)//2)
        b=FrozenPrefix(m,items[i:i+m.bs],check_sites=check_here)
        assert all(b.aligned.values())
        b.original()
        results={}
        for start in range(1,len(modes),variant_chunk):
            targets=['base']+modes[start:start+variant_chunk]
            block=b.patch([ops[k] for k in targets]).cpu().numpy()
            for key,arr in zip(targets,block.transpose(1,0,2)):
                if key=='base' and key in results:
                    assert np.abs(gap(arr)-gap(results['base'])).mean()<.10
                else:results[key]=arr
        ref=b.hf.cpu().numpy()
        err=np.abs(gap(results['base'])-gap(ref))
        native.append(dict(start=i,mode='hf_base',n=b.n,mae=err.mean(),maximum=err.max(),
                           n_diff=int((ref.argmax(-1)!=results['base'].argmax(-1)).sum()),
                           corr=np.corrcoef(gap(ref),gap(results['base']))[0,1]))
        if check_here:
            obs=verify_full(b,ops,['base','other_one','own_one','other_three','own_three','three_x0','three_x0.5'],results)
            native.extend([dict(start=i,**r) for r in obs])
        for j,(r,*_) in enumerate(b.items):
            entry=dict(story=r['story'],frame=r['frame'],order=r['order'],a=r['a'],b=r['b'],q=r['q'],
                       own=r['own'],other=(r['b'] if not r['q'] else r['a']))
            for name in modes:
                entry[name]=float(gap(results[name][j]))
                entry[name+'_c']=int(results[name][j].argmax())
            shifts.append(entry)
        if (i//m.bs)%4==0:
            print('patch',m.tag,i,b.n,round(float(err.mean()),5),round(time.time()-m.start,1),flush=True)
        del b
    stem=OUT/f'{m.tag}_{split}_patch'
    save(str(stem)+'.csv',shifts);save(str(stem)+'_checks.csv',native)
    stats(m.tag,split)

def stats(tag,split='test'):
    spec=load_spec(tag)
    stem=OUT/f'{tag}_{split}_patch'
    raw=read(str(stem)+'.csv')
    nh=len(raw)//8
    def col(key):return np.array([float(r[key]) for r in raw])
    def choice(key):return col(key+'_c')
    def direction(k):return 1-2*col(k)
    assert np.array_equal(col('q'),np.arange(len(raw))%2)
    op=plans(spec)
    own=col('own'); base=choice('base')
    out=[];per_story=[]
    def rec(name,met,x):
        out.append(dict(mode=name,metric=met,**ci(x,nh)))
    y0=col('base')
    for k in ('own','other'):
        def delta(key):return (col(k+'_'+key)-y0)*direction(k)
        alt=np.array([donor(i,k) for i in range(len(raw))])
        rec(k+'_full','signed',(y0[alt]-y0)*direction(k))
        rec(k+'_full','flip',base[alt]!=base)
        for mode in op:
            if not mode.startswith(k+'_'):continue
            effect=(col(mode)-y0)*direction(k)
            rec(mode,'signed',effect)
            rec(mode,'abs',abs(effect))
            rec(mode,'flip',choice(mode)!=base)
            # Behavior of the patched input compared to the recipient's original answer.
            rec(mode,'damage',(base==own)&(choice(mode)!=own))
            rec(mode,'repair',(base!=own)&(choice(mode)==own))
        for key,control in [('one','alt'),('three','ctl')]:
            e=delta(key)
            others=[delta(f'{control}{i:02d}') for i in range(1,spec['head_count'])]
            rec(k+'_'+key+'_vs_controls','signed',e-np.mean(others,axis=0))
            rec(k+'_'+key+'_vs_controls','abs',abs(e)-np.mean(np.abs(others),axis=0))
        # Shapley attribution of paired effect in the single top other head.
        totals={p:np.zeros_like(y0) for p in 'qkv'}
        for perm in permutations('qkv'):
            prev=np.zeros_like(y0)
            for i,p in enumerate(perm):
                name=''.join([a for a in 'qkv' if a in perm[:i+1]])
                now=delta('mix_'+name)
                totals[p]+=(now-prev)/6
                prev=now
        assert np.max(np.abs(sum(totals.values())-delta('mix_qkv')))<1.e-5
        for p,x in totals.items():
            rec(k+'_shapley_'+p,'signed',x)
            rec(k+'_shapley_'+p,'abs',abs(x))
        rec(k+'_reconstruction','abs',abs(delta('mix_qkv')-delta('one')))
        rec(k+'_three_minus_one','signed',delta('three')-delta('one'))
        for j in range(nh):
            sl=slice(j*8,j*8+8)
            per_story.append(dict(story=j,relation=k,one=delta('one')[sl].mean(),three=delta('three')[sl].mean(),
                                  q=totals['q'][sl].mean(),k=totals['k'][sl].mean(),v=totals['v'][sl].mean()))
    save(str(stem)+'_effects.csv',out)
    save(str(stem)+'_by_story.csv',per_story)
    # Evaluate response quality separately for label-free interventions.
    records=[]
    for mode in [k for k in op if k=='base' or '_x' in k or k.endswith('_avg')]:
        for r in raw:
            records.append(dict(tag=tag,domain='color',lang='en',split=split,mode=mode,
                           **{t:r[t] for t in ['story','frame','order','a','b','q','own']},
                           choice=r[mode+'_c'],margin=r[mode],free_ok=''))
    from scope_stats import summarize
    save(str(stem)+'_behavior.csv',summarize(records))
    for r in out:
        if r['metric']=='signed' and ('shapley' in r['mode'] or r['mode'].split('_')[-1] in ['one','three','full']):
            print(tag,r['mode'],round(r['mean'],4),round(r['lo'],4),round(r['hi'],4),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--bs',type=int,default=24)
    p.add_argument('--variants',type=int,default=48)
    p.add_argument('--split',choices=('dev','test','confirm'),default='test')
    p.add_argument('--stats',action='store_true')
    a=p.parse_args()
    if a.stats:stats(a.tag,a.split)
    else:
        assert a.bs%8==0
        run(Decoder(a.tag,a.bs),a.split,a.variants)
