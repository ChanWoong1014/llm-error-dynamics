"""Collect all row interventions on the lexical run's exact inputs.

See notes/one_bit.md. Question-dependent choices are scored without the GPU
in scripts/bit_stats.py. Independent codes checkpoint one history at a time.
"""
from pathlib import Path
import argparse,csv,json,time,hashlib
import torch
import word_cross as wc
import role_projection as rp
from role_swap import Decoder,BASE,OUT,save,encode,carry,positions,token_hash,digest,atomic

CACHE=BASE/'runs'/'bit_rows'
SOURCES=wc.SOURCES+' one_bit role_projection role_swap role_contrast'.split()


def filehash(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def intervene(m,records,sites,code,check):
    coded=[(dict(t,style=code),p,g,c) for t,p,g,c in records]
    seq,_,_=encode(m,coded)
    slots=positions(m,coded,4).tolist()
    assert len(set(map(len,seq)))==1
    assert all(row==sorted(set(row)) and len(row)==4 for row in slots)
    part=rp.replay(m,coded,sites,check)
    for line,ids,loc in zip(part['rows'],seq,slots,strict=True):
        assert line['input_sha']==token_hash(ids)
        line.update({f'id{j}':int(ids[k]) for j,k in enumerate(loc)})
    return part


def run(tag,resume):
    histories=wc.validate()
    sites=carry.SITES[tag]
    src={n:hashlib.sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest() for n in SOURCES}
    CACHE.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    m=Decoder(tag,16,granite_day=14)
    for code in wc.LEVEL:
        stem=tag+'_word_cross_'+code
        cfg=json.loads((OUT/(stem+'_config.json')).read_bytes())
        sig=cfg.pop('signature');hashes=cfg.pop('files')
        assert sig==digest(cfg)
        assert cfg['code']==code and cfg['tag']==tag and cfg['day']==14
        assert cfg['histories']==histories and digest(cfg['sites'])==digest(sites)
        assert all(src[n]==v for n,v in cfg['source'].items())
        assert all(filehash(OUT/k)==v for k,v in hashes.items())
        assert cfg['model']==hashlib.sha256((OUT.parent/f'{tag}_model.json').read_bytes()).hexdigest()
        inputs=list(wc.inputs(code))
        assert cfg['inputs']==digest(inputs)
        with (OUT/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            token={}
            for r in csv.DictReader(f):
                idx=(int(r['story']),int(r['q']),r['status'])
                assert token.setdefault(idx,r['input_sha'])==r['input_sha']
        assert len(token)==3072
        name=tag+'_bit_rows_'+code
        config=dict(tag=tag,code=code,source=src,reference=sig,torch=torch.__version__,
                    batch=16,sites=sites,rows=4,inputs=cfg['inputs'])
        stamp=digest(config)
        records=[];checks=[]
        for s in range(48):
            key=digest((stamp,s))
            path=CACHE/f'{name}_{s:02d}.json'
            if resume and path.is_file() and (part:=json.loads(path.read_bytes()))['key']==key:
                pack=part['data']
                assert digest(pack)==part['hash']
            else:
                pack=dict(rows=[],checks=[])
                for q in range(4):
                    i,j,data=inputs[4*s+q]
                    assert (s,q)==(i,j)
                    result=intervene(m,data,sites,code,q==s%4)
                    for k in pack:pack[k].extend(result[k])
                atomic(path,dict(key=key,hash=digest(pack),data=pack))
            assert len(pack['rows'])==64 and len(pack['checks'])==4
            for r in pack['rows']:
                assert token.pop((s,r['q'],r['status']))==r['input_sha']
            records.extend(pack['rows']);checks.extend(pack['checks'])
            if (s+1)%12==0:
                print(tag,code,s+1,'/48 time',round(time.monotonic()-start,1),'s, full discrepancies',
                      sum(t['different'] for t in checks),'peak',max(t['peak'] for t in checks),flush=True)
        assert not token and len(records)==3072 and len(checks)==192
        out={}
        for suff,rows in [('',records),('_checks',checks)]:
            p=OUT/(name+suff+'.csv');tmp=p.with_suffix('.partial')
            save(tmp,rows);tmp.replace(p)
            out[p.name]=filehash(p)
        atomic(OUT/(name+'_config.json'),dict(**config,signature=stamp,files=out))


def check():
    from mechanism_checks import tiny
    torch.set_num_threads(2);torch.manual_seed(3051)
    for tag in ['g2','q15']:
        m=tiny(tag)
        for code,dtype in [('ar',torch.float32),('pd',torch.float16)]:
            m.m.to(dtype=dtype)
            s,q,examples=next(wc.inputs(code))
            sites=((0,1),(2,1))
            result=intervene(m,examples,sites,code,True)
            reference=wc.compact(wc.site.replay(m,examples,sites))
            assert len(result['checks'])==4
            assert max(t['peak'] for t in result['checks'])<(.03 if dtype==torch.float16 else .00005)
            for r in reference['input']:
                f=result['rows'][int(r['status'],2)];chosen=r['early']
                assert f['input_sha']==r['input_sha']
                scores=torch.tensor([f[f'row{chosen}_{j}'] for j in range(8)])
                score_ref=torch.tensor([r[f'c00{j}'] for j in range(8)])
                torch.testing.assert_close(scores,score_ref,rtol=0.,atol=.03 if dtype==torch.float16 else .00005)
                assert chosen==max(range(4),key=lambda k:f[f'e{k}'])
                for k,i in enumerate(r['order']):
                    word=wc.LEVEL[code][1-int(r['status'][int(i)])]
                    assert [f['id'+str(k)]]==m.t.encode(' '+word,add_special_tokens=False)
            print(tag,code,'token values, forced rows, full and carrier controls passed.')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',choices=['g2','q15'])
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.tag:run(args.tag,args.resume)
    else:check()
