"""Verify all pinned Stage 2 inputs locally, without executing or loading a model."""
import argparse,hashlib,json,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from fetch import MODEL
from advice import CACHE,get_items
from fetch_dialogues import WOS,SGD

def check_files(folder,sums,quick):
    byte_size=0
    for name,wanted in sums.items():
        p=folder/name
        assert p.is_file() and p.resolve().parent==folder.resolve(),p
        assert len(wanted)==64
        byte_size+=p.stat().st_size
        if quick and name.endswith('.safetensors'):continue
        with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted,p
    print(folder.name,len(sums),'files',byte_size,'bytes verified' if not quick else 'bytes, metadata and small-file checks',flush=True)

def run(quick):
    for tag in ['q15','g2','k21','q3','s17','q7']:
        x=json.loads((ROOT/'results'/f'{tag}_model.json').read_bytes())
        assert (x['repo'],x['rev'])==MODEL[tag]
        assert any(k.endswith('.safetensors') for k in x['files'])
        assert {'config.json','tokenizer.json','tokenizer_config.json'}<=set(x['files'])
        check_files(ROOT/'models'/tag,x['files'],quick)
    d=ROOT/'results'/'stage2'
    for label in ['dialogues','corrections']:
        x=json.loads((d/(label+'_source.json')).read_bytes())
        if label=='dialogues':
            assert (x['klue_revision'],x['sgd_revision'])==(WOS,SGD)
        else:assert x['revision']==SGD and x['split']=='test'
        check_files(ROOT/'cache'/label,x['files'],False)
    if not CACHE.is_file():raise FileNotFoundError('The ARC dataset is missing from the local cache')
    raw=get_items()
    assert len(raw)==len(set(k['id'] for k in raw))==300
    print('ARC-Easy',len(raw),'pinned items')
    from scope_data import data,new_color_histories,fingerprint,donor,read
    z=list(new_color_histories())
    assert len({fingerprint(n,v) for _,_,n,v,*_ in z})==len(z)
    for split,n in Counter(k[0] for k in z).items():
        items=list(data(split=split))
        assert len(items)==n*8
        facets=Counter(tuple(k[4:]) for k in z if k[0]==split)
        assert len(facets)==8 and min(facets.values())==max(facets.values())
        for sub in ['own','other']:
            for i,(r,p,s,v) in enumerate(items):
                k=donor(i,sub)
                a,t,_,w=items[k]
                assert k!=i and donor(k,sub)==i and v==w and r['q']==a['q']
                assert (r['own']==a['own'])==(sub=='other')
                assert sum(l!=m for l,m in zip(p.splitlines(),t.splitlines()))==1
        sha=hashlib.sha256('\n'.join(x[1] for x in items).encode()).hexdigest()
        if split=='dev':
            for tag in ('g2','q15','k21','q3','s17'):
                assert json.loads((d/f'{tag}_selected.json').read_bytes())['input_sha256']==sha
        print(split,n,'histories',len(items),'prompts',sha[:12])
    print('All offline checks passed.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--quick',action='store_true',help='skip only the large model weight files')
    run(p.parse_args().quick)
