"""Check every token change between all four spellings, including the rules."""
from types import SimpleNamespace
from transformers import AutoTokenizer
from collections import Counter
import argparse
import csv
import granite_context
from word_cross import LEVEL, inputs, validate, OUT, save, site, BASE
from scope_run import format_input


def check(tag,score):
    t=AutoTokenizer.from_pretrained(BASE/'models'/tag,local_files_only=True)
    if tag=='g2':granite_context.freeze(t,granite_context.LATER)
    m=SimpleNamespace(t=t)
    words={w for pair in LEVEL.values() for w in pair}
    code={w:t.encode(' '+w,add_special_tokens=False) for w in words}
    assert len(set(tuple(v) for v in code.values()))==4
    assert all(len(seq)==1 for seq in code.values())
    code={k:v[0] for k,v in code.items()}
    baseline={};rows=[]
    for label,(y,n) in LEVEL.items():
        matched=set();lengths=[];changes=0
        for s,q,records in inputs(label):
            seq=t([format_input(m,p,x) for _,p,x,_ in records],add_special_tokens=False,
                     return_attention_mask=False)['input_ids']
            assert len(set(map(len,seq)))==1 and len(seq)==16
            for word,(r,*_),ids in zip(range(16),records,seq,strict=True):
                key=(s,q,r['status'])
                times=r['status'].count('1')
                assert ids.count(code[y])==1+times and ids.count(code[n])==5-times
                norm={code[y]:code['accepted'],code[n]:code['rejected']}
                if label=='ar':baseline[key]=ids
                assert [norm.get(i,i) for i in ids]==baseline[key]
                changes+=sum(a!=b for a,b in zip(baseline[key],ids,strict=True))
                for bit in range(4):
                    alt=seq[word^(1<<bit)]
                    assert sum(x!=z for x,z in zip(ids,alt,strict=True))==1
                matched.add((*key,site.token_hash(ids)))
                lengths.append(len(ids))
        assert len(matched)==3072 and changes==3072*3*sum(u!=v for u,v in zip((y,n),LEVEL['ar']))
        if score:
            with (OUT/(tag+'_word_cross_'+label+'.csv')).open(encoding='utf-8-sig',newline='') as f:
                seen=Counter((int(r['story']),int(r['q']),r['status'],r['input_sha']) for r in csv.DictReader(f))
            assert set(seen)==matched and set(seen.values())=={3}
        record=dict(tag=tag,code=label,n=len(matched),positions=changes,short=min(lengths),
                    long=max(lengths),yes=code[y],no=code[n],token_sha=site.digest(sorted(matched)))
        print(tag,label,len(matched),changes,record['token_sha'][:12])
        rows.append(record)
    return rows


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions are required')
    p=argparse.ArgumentParser()
    p.add_argument('--scores',action='store_true')
    opt=p.parse_args()
    validate()
    summary=sum((check(tag,opt.scores) for tag in ('g2','q15')),[])
    if opt.scores:save(OUT/'word_cross_tokens.csv',summary)
