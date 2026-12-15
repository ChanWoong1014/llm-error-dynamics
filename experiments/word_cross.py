"""Single-receiver word crossing with frozen heads. See notes/word_cross.md."""
from pathlib import Path
from itertools import combinations, permutations, product
from collections import Counter
import argparse, hashlib, json, random, time
import torch
import carry, site_swap as site, role_data, withhold
from scope_data import OUT, BASE, PALETTE, save
from scope_run import Decoder
from free_calibration import atomic

SEED=602631
WORDS='vase kettle pillow curtain scarf glove candle helmet blanket towel scooter napkin'.split()
LEVEL={'ar':('accepted','rejected'),'ad':('accepted','denied'),
       'pr':('approved','rejected'),'pd':('approved','denied')}
KEEP=('n000','n001','n110','n111','u00','c00')
CACHE=BASE/'runs'/'word_cross'
SOURCES='word_cross site_swap carry withhold scope_run scope_data engine head_replay assignment load_test routing free_calibration granite_context role_data'.split()

def histories():
    rng=random.Random(SEED)
    def perm(items):return rng.sample(items,len(items))
    orders=perm(list(permutations(range(4)))*2)
    frames=perm(list(product(range(2),repeat=2))*12)
    # Each noun appears once per cycle of three histories.
    seen=set()
    for s in range(48):
        if s%3==0:cycle=perm(WORDS)
        names=cycle[4*(s%3):4*(s%3)+4]
        for _ in range(100):
            colors=perm(PALETTE)
            items=[(name,*colors[2*i:2*i+2]) for i,name in enumerate(names)]
            pairs={tuple(sorted(combo)) for combo in combinations(items,2)}
            if seen.isdisjoint(pairs):break
        else:raise RuntimeError('duplicate fact pair')
        seen.update(pairs)
        yield dict(story=s,names=names,colors=carry.digits([PALETTE.index(c) for c in colors]),
                   order=carry.digits(orders[s]),frame=carry.digits(frames[s]))
    assert len(seen)==288


def inputs(code):
    yes,no=LEVEL[code]
    for h in histories():
        s,names=h['story'],h['names']
        order,frame=[tuple(map(int,h[k])) for k in ('order','frame')]
        cols=[PALETTE[int(j)] for j in h['colors']]
        for q in range(4):
            records=[]
            for b in range(16):
                state=format(b,'04b')
                bits=list(map(int,state))
                p=carry.prompt(names,cols,order,frame,bits,q)
                p=p.replace('accepted',yes).replace('rejected',no)
                lines=p.splitlines()
                assert len(lines)==14 and p.count(yes)==1+sum(bits) and p.count(no)==5-sum(bits)
                assert lines[0]==('Each object has its own paint decision. An '+yes+' change uses the proposed color. '
                                  'A '+no+' change leaves the original color.')
                assert lines[-5:-1]==['Change for the '+names[j]+': '+(no,yes)[bits[j]]+'.' for j in order]
                meta=dict(story=s,q=q,status=state,order=h['order'],colors=h['colors'],own=bits[q],
                          name=names[q],domain='multi',frame=h['frame'],rank=order.index(q),
                          old=int(h['colors'][q*2]),new=int(h['colors'][q*2+1]))
                records.append((meta,p,'The final color is',PALETTE))
            yield s,q,records


def validate():
    old=set(carry.NOUNS[0]+carry.NOUNS[1]+role_data.NAMES+role_data.FOILS)
    old.update(w for entries in withhold.LISTS.values() for ab in entries for w in ab)
    old.update(w for ab in withhold.ALIAS for w in ab)
    assert not old.intersection(WORDS)
    bank=list(histories())
    assert len(bank)==48 and Counter(n for h in bank for n in h['names'])==Counter({w:16 for w in WORDS})
    for col,size,reps in [('order',24,2),('frame',4,12)]:
        t=Counter(h[col] for h in bank)
        assert len(t)==size and set(t.values())=={reps}
    standard=None
    for code,(yes,no) in LEVEL.items():
        clean=[];count=0
        for i,q,records in inputs(code):
            assert len(records)==16
            for r,p,stem,v in records:
                count+=1
                assert stem=='The final color is' and len(set(v))==8
                clean.append((r,p.replace(yes,'accepted').replace(no,'rejected')))
        assert count==3072
        if standard is None:standard=site.digest(clean)
        else:assert standard==site.digest(clean)
    print('Word cross',site.digest(bank),standard,len(bank),'histories',len(LEVEL),'paired displays')
    return bank


def compact(d):
    # Save the eight raw candidate scores. Natural, uniform and carry results
    # repeat verbatim for every j in the replay, including the self slot.
    index={}
    def ix(r):return r['story'],r['q'],r['status'],r['peer']
    for r in d['features']:
        k=ix(r)
        assert k not in index
        index[k]=dict(r)
    for r in d['rows']:
        why=r['variant']
        if why not in KEEP:continue
        row=index[ix(r)]
        scores=[r['z'+str(u)] for u in range(8)]
        assert why+'0' not in row and r['choice']==scores.index(max(scores))
        row.update({why+str(u):x for u,x in enumerate(scores)})
    assert len(index)==64
    packed=[]
    for k,line in sorted(index.items()):
        assert all(k+'7' in line for k in KEEP)
        if line['peer']!=line['q']:packed.append(line)
    assert len(packed)==48
    return dict(input=packed,controls=d['checks'])


def fingerprints(cache,layer,head,sites):
    # The exact cached group read by the later attention head. Do not write
    # to the cache. Canonicalize +/- zero after copying and promoting to F32.
    idx=torch.arange(sites.size(0),device=sites.device)[:,None]
    k,v=cache[layer]
    block=torch.stack([t[idx,head,sites] for t in (k,v)]).float().cpu()
    assert block.shape[:3]==(2,16,4) and torch.isfinite(block).all()
    block.masked_fill_(block==0,0.)
    b=block.numpy().astype('<f4',copy=False)
    return [[[hashlib.sha256(row.tobytes()).hexdigest() for row in group] for group in t] for t in b]


def observed(m,data,sites,check=False):
    layer,head=sites[1]
    cfg=m.m.config
    assert cfg.num_attention_heads%cfg.num_key_value_heads==0
    group=head//(cfg.num_attention_heads//cfg.num_key_value_heads)
    taps=[]
    positions=site.positions(m,data,4)
    assert (positions[:,1:]>positions[:,:-1]).all()
    def snapshot(module,args,result):
        if not taps:
            taps.append(fingerprints(result.past_key_values,layer,group,positions))
    hook=m.m.model.register_forward_hook(snapshot)
    try:
        result=compact(site.replay(m,data,sites,check=check))
    finally:hook.remove()
    ((keys,values),)=taps
    for t in result['input']:
        s=int(t['status'],2);j=int(t['loc'])
        assert data[s][0]['status']==t['status'] and t['order'][j]==str(t['peer'])
        t['key_sha']=keys[s][j]
        t['value_sha']=values[s][j]
    return result


def fixture():
    from mechanism_checks import tiny
    torch.manual_seed(3440)
    torch.set_num_threads(2)
    for tag in ('g2','q15'):
        m=tiny(tag)
        sites=((0,1),(2,3))
        for dtype,code in [(torch.float32,'ar'),(torch.float16,'pd')]:
            m.m.to(dtype=dtype)
            s,q,data=next(inputs(code))
            gold=compact(site.replay(m,data,sites,check=True))
            result=observed(m,data,sites,check=True)
            assert gold['controls']==result['controls']
            b=site.FrozenPrefix(m,data);pos=site.positions(m,data,4)
            k,v=fingerprints(b.cache,2,1,pos)
            assert not m.m.model._forward_hooks
            for t in result['input']:
                i=int(t['status'],2);j=int(t['loc'])
                assert t.pop('key_sha')==k[i][j] and t.pop('value_sha')==v[i][j]
                for d in range(j+1,4):
                    u=i^(1<<(3-int(t['order'][d])))
                    assert k[i][j]==k[u][j] and v[i][j]==v[u][j]
            assert gold==result
            print(tag,dtype,code,'observed cache group, unaltered outputs and later decision flips verified.')


def run(tag,resume,probe):
    bank=validate()
    sites=carry.SITES[tag]
    assert tuple(carry.config(tag,'fixed')['late'])==sites[1]
    src={n:hashlib.sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest() for n in SOURCES}
    CACHE.mkdir(parents=True,exist_ok=True)
    m=Decoder(tag,16,granite_day=14)
    start=time.monotonic()
    for code,lex in LEVEL.items():
        data=list(inputs(code))
        tok={v:m.t.encode(' '+v,add_special_tokens=False) for v in lex}
        assert all(len(x)==1 for x in tok.values()) and len({x[0] for x in tok.values()})==2
        config=dict(tag=tag,batch=16,day=14,sites=sites,seed=SEED,code=code,levels=lex,tokens=tok,
                    kept=KEEP,variants=site.VARIANTS,source=src,torch=torch.__version__,
                    histories=bank,inputs=site.digest(data),
                    model=hashlib.sha256((OUT.parent/f'{tag}_model.json').read_bytes()).hexdigest())
        signature=site.digest(config)
        name=tag+'_word_cross_'+code
        total=[];checks=[]
        for s,q,questions in data:
            key=site.digest((signature,s,q,questions))
            path=CACHE/f'{name}_{s:02d}_{q}.json'
            record=None
            if resume and path.is_file():
                partial=json.loads(path.read_bytes())
                if partial['key']==key:
                    assert partial['sha']==site.digest(partial['data'])
                    record=partial['data']
            if record is None:
                record=observed(m,questions,sites,check=q==s%4)
                atomic(path,dict(key=key,sha=site.digest(record),data=record))
            total.extend(record['input']);checks.extend(record['controls'])
            if (q==3 and (s+1)%8==0) or probe:
                print(tag,code,'history',s+1,'of 48, elapsed',round(time.monotonic()-start,1),
                      's, max score difference',max(r['peak'] for r in checks),flush=True)
            if probe:return
        assert (len(total),len(checks))==(9216,1152)
        hashes={}
        for suff,rows in [('',total),('_checks',checks)]:
            target=OUT/(name+suff+'.csv')
            tmp=target.with_suffix('.partial')
            save(tmp,rows);tmp.replace(target)
            hashes[target.name]=hashlib.sha256(target.read_bytes()).hexdigest()
        atomic(OUT/(name+'_config.json'),dict(**config,signature=signature,files=hashes))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',choices=('g2','q15'))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Keep assertions enabled.')
    if a.tag:run(a.tag,a.resume,a.probe)
    else:validate();fixture()


if __name__=='__main__':main()
