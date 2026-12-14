"""Role-only crossover with two references per judgment and a length control.

Plan: notes/role_swap.md. Full GPU pass only on --tag; otherwise test local
tokenizers and small random CPU models. A batch holds all 16 states of one
fixed question. Interventions use its own activations, never a second state.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,json,time
import torch
from scope_data import OUT,BASE,PALETTE,save
from scope_run import Decoder,encode
from engine import ROOT,AutoTokenizer
from granite_context import freeze,LATER
from head_replay import FrozenPrefix,tensorize
from assignment import positions
from load_test import prompt
from free_calibration import atomic
from site_swap import token_hash,digest,native
import carry
import role_data as rd

METHODS=('base','uniform','carry','route')
CACHE=BASE/'runs'/'role_swap'


def changes(a,b):
    assert len(a)==len(b)
    return [(k,x,y) for k,(x,y) in enumerate(zip(a,b)) if x!=y]


def preflight(t,stories):
    # Use full templates and suffixes to catch contextual token splits.
    m=SimpleNamespace(t=t)
    ledger={};n=0
    def atomic_id(s):
        x=t.encode(s,add_special_tokens=False)
        assert len(x)==1,(s,x)
        return x[0]
    labels={atomic_id(' '+w) for w in ('Target','Other')}
    start={atomic_id(w) for w in ('Target','Other')}
    objs={atomic_id(' '+w) for w in rd.NAMES}
    foils={atomic_id(' '+w) for w in rd.FOILS}
    verdicts={atomic_id(' '+w) for w in rd.DECISIONS}
    assert list(map(len,[labels,objs,foils,verdicts]))==[2,12,12,2]
    assert len(labels|start|objs|foils|verdicts)==30
    for h in stories:
        for q in range(4):
            s=h['story']
            packets={style:rd.block(h,q,style) for style in rd.STYLES}
            for meta,p,_,_ in packets['single']:
                assert p==prompt(h['names'],[rd.COLORS[int(k)] for k in h['colors']],
                        h['order'],h['frame'],tuple(map(int,meta['status'])),q)
            ids={name:encode(m,records)[0] for name,records in packets.items()}
            for name,block in ids.items():
                assert len(block)==16 and len(set(map(len,block)))==1
                ledger[s,q,name]=[token_hash(x) for x in block]
                for u in range(16):
                    for j in range(4):
                        if u&(1<<j):continue
                        d=changes(block[u],block[u^(1<<j)])
                        assert len(d)==1 and set(d[0][1:])==verdicts
            for v in range(16):
                w=int(rd.flip_owner(format(v,'04b'),h['peers']),2)
                for left,right in [('inside_first','inside_swap_last'),('inside_swap_first','inside_last')]:
                    diff=changes(ids[left][v],ids[right][w])
                    assert len(diff)==8 and all({a,b}==(labels if i%2 else start) for i,(_,a,b) in enumerate(diff))
                for side in ('first','last'):
                    diff=changes(ids['inside_'+side][v],ids['outside_'+side][v])
                    assert len(diff)==4 and all(a in objs and b in foils for _,a,b in diff)
                n+=1
    # Distinct (role, row order, owner labels) specify distinct inputs.
    assert n==3072 and len({x for vs in ledger.values() for x in vs})==21504
    print('Checked',n*7,'templates,',n*2,'role exchanges and',n*2,'noun controls.',flush=True)
    return ledger


@torch.inference_mode()
def replay(m,data,sites,order,control=False):
    b=FrozenPrefix(m,data)
    b.original()
    seq,_,_=encode(m,data)
    tid,mask,last=tensorize(seq,m.device)
    pos=positions(m,data,4)
    assert b.n==16 and (last==last[0]).all() and (pos==pos[0]).all()
    f=carry.fixed_site(b,pos,sites[0],None)
    l=carry.fixed_site(b,pos,sites[1],None)
    m0=data[0][0]
    q=m0['q'];owner=order.index(q)
    loc=f.score.argmax(1)
    k,h=sites[1]
    plans=(l.raw,torch.full_like(l.raw,.25),carry.bit(loc),
           carry.bit(torch.full_like(loc,owner)))
    z=b.clean[k][:,None].expand(-1,4,-1,-1).clone()
    # Leave the first slice bit-identical. Check the formula for identity.
    assert l.shift(plans[0]).abs().max()<2.e-5
    for i in (1,2,3):
        assert (plans[i].sum(1)==1).all()
        z[:,i,h]=z[:,i,h].float()+l.shift(plans[i])
    assert torch.equal(z[loc==owner,2,h],z[loc==owner,3,h])
    scores=b.later(k,b.inputs[k].expand(-1,4,-1),z)
    assert scores.shape==(16,4,8) and torch.isfinite(scores).all()
    checks=[]
    def compare(label,a,ref):
        err=(a-ref).abs()
        checks.append(dict(tag=m.tag,story=m0['story'],q=q,style=m0['style'],method=label,
                peak=float(err.max()),mean=float(err.mean()),n=b.n,
                different=int((a.argmax(1)!=ref.argmax(1)).sum())))
    compare('prefill',b.base,b.hf);compare('base',scores[:,0],b.base)
    if control:
        for i in (1,2,3):
            compare(METHODS[i],scores[:,i],native(m,b,tid,mask,sites[1],z[:,i,h]))
    features=torch.cat((f.score,l.score,f.mass[:,None],l.mass[:,None],loc.float()[:,None],
                       f.score.softmax(1).amax(1)[:,None]),1).tolist()
    rows=[]
    for i,(fs,zs) in enumerate(zip(features,scores.tolist(),strict=True)):
        meta=data[i][0]
        assert meta['status']==format(i,'04b') and meta['q']==q
        record=dict(tag=m.tag,story=m0['story'],q=q,style=m0['style'],status=meta['status'],
                    input_sha=token_hash(seq[i]),order=rd.digits(order),owner=owner,
                    early=int(fs[10]),peak=fs[11],early_mass=fs[8],late_mass=fs[9])
        record.update({n+str(j):fs[a+j] for n,a in [('e',0),('l',4)] for j in range(4)})
        for label,logits in zip(METHODS,zs,strict=True):
            record[label]=logits.index(max(logits))
            record.update({label+str(j):v for j,v in enumerate(logits)})
        rows.append(record)
    return dict(rows=rows,checks=checks)

def tokenizer(tag):
    t=AutoTokenizer.from_pretrained(ROOT/'models'/tag,local_files_only=True)
    if tag=='g2':freeze(t,LATER)
    return t


def run(tag,resume,probe):
    stories=rd.validate()
    ledger=preflight(tokenizer(tag),stories)
    sites=carry.SITES[tag]
    assert tuple(carry.config(tag,'fixed')['late'])==sites[1]
    sources=['role_data','role_swap','site_swap','carry','engine','granite_context',
             'scope_data','scope_run','head_replay','assignment','routing','load_test']
    cfg=dict(tag=tag,seed=rd.SEED,batch=16,methods=METHODS,styles=rd.STYLES,sites=sites,
             day=14 if tag=='g2' else None,torch=torch.__version__,histories=stories,
             input_hash=digest(list(ledger.items())),
             source={f:hashlib.sha256(Path(__file__).with_name(f+'.py').read_bytes()).hexdigest() for f in sources},
             model=hashlib.sha256((OUT.parent/(tag+'_model.json')).read_bytes()).hexdigest())
    sig=digest(cfg)
    name=tag+'_role_swap'
    CACHE.mkdir(exist_ok=True,parents=True)
    m=Decoder(tag,16,granite_day=14)
    rows=[];checks=[];start=time.monotonic()
    for h in stories:
        s=h['story']
        path=CACHE/f'{name}_{s:02d}.json'
        key=digest((sig,s))
        if resume and path.exists() and (r:=json.loads(path.read_bytes()))['key']==key:
            result=r['data']
            assert digest(result)==r['hash']
        else:
            result=dict(rows=[],checks=[])
            for q in range(4):
                for style in rd.STYLES:
                    part=replay(m,rd.block(h,q,style),sites,rd.order_for(h,style),q==s%4)
                    assert [a['input_sha'] for a in part['rows']]==ledger[s,q,style]
                    for k in result:result[k]+=part[k]
            atomic(path,dict(key=key,hash=digest(result),data=result))
        rows.extend(result['rows']);checks.extend(result['checks'])
        if (s+1)%4==0 or probe:
            print(tag,s+1,'/48 histories, seconds',round(time.monotonic()-start,1),
                  'peak',max(z['peak'] for z in checks),'disagreements',sum(z['different'] for z in checks),flush=True)
        if probe:return
    assert (len(rows),len(checks))==(21504,3696)
    for suffix,z in [('',rows),('_checks',checks)]:
        path=OUT/(name+suffix+'.csv')
        temp=path.with_suffix('.partial')
        save(temp,z);temp.replace(path)
    atomic(OUT/(name+'_config.json'),dict(**cfg,signature=sig))
    print(tag,'complete',len(rows),len(checks))


def check():
    from mechanism_checks import tiny
    torch.set_num_threads(2)
    torch.manual_seed(rd.SEED)
    stories=rd.validate()
    for tag in ('g2','q15'):
        m=tiny(tag)
        if tag=='g2':freeze(m.t,LATER)
        ledger=preflight(m.t,stories)
        for s,dtype in enumerate((torch.float32,torch.float16)):
            m.m.to(dtype=dtype)
            for style in rd.STYLES:
                parts=replay(m,rd.block(stories[s],s,style),((0,1),(2,1)),rd.order_for(stories[s],style),True)
                assert [r['input_sha'] for r in parts['rows']]==ledger[s,s,style]
                assert len(parts['checks'])==5
                worst=max(r['peak'] for r in parts['checks'])
                assert worst<(.00005 if dtype==torch.float32 else .03),worst
        print(tag,'preflight and random-model reconstruction passed.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',choices=('g2','q15'))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    assert rd.COLORS==list(PALETTE)
    if a.tag:run(a.tag,a.resume,a.probe)
    else:check()


if __name__=='__main__':main()
