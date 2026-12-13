"""Reconstruct prefix-conditional color answers and grouped scores without a model."""
import argparse,json,re
from itertools import product
from tokenizers import Tokenizer
from stage2_audit import read,save,D

PALETTE=set('blue red green black gray yellow white brown'.split())
MATCH=re.compile(r'\b('+'|'.join(sorted(PALETTE))+r')\b',re.I)
KEYS='story a b q'.split()
N=96
ORDER=list(product(range(N),[0,1],[0,1],[0,1]))
def indexed(rows):
    result={tuple(int(r[k]) for k in KEYS):r for r in rows}
    assert len(rows)==len(result)==len(ORDER) and set(result)==set(ORDER)
    return result

def sets(rows,method):
    singles={k for k,r in rows.items() if r[method]==r['target']}
    packs={(i,f,y) for i,f,y in product(range(N),[0,1],[0,1])
           if all((i,a,b,q) in singles for a,b,q in product([0,1],repeat=3) if (a,b)[f]==y)}
    # Same outcome calculated by holding one decision fixed and toggling the other.
    assert packs=={(i,f,y) for i,f,y in product(range(N),[0,1],[0,1])
                   if all((i,*((z,y) if f else (y,z)),q) in singles for z,q in product([0,1],repeat=2))}
    return singles,packs

def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    ap=argparse.ArgumentParser()
    ap.add_argument('--baseline',action='store_true')
    args=ap.parse_args()
    root=D.parents[1]/'models'/'q15'
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    ends=json.loads((root/'generation_config.json').read_text())['eos_token_id']
    ends=set(ends if isinstance(ends,list) else [ends])
    def dec(seq):return tok.decode(seq,skip_special_tokens=False)
    def word(s):
        match=MATCH.search(s)
        return match.group().lower() if match else ''
    assert [word(t) for t in [' **Green** or red.',' blue-green',' greengray',' *** ']]==['green','blue','','']
    src=indexed([r for r in read('q15nf4_precision.csv') if r['domain']=='color' and r['mode']=='base'])
    rows={}
    tails={} if args.baseline else indexed(read('q15nf4_after_format.csv'))
    for k in ORDER:
        h,a,b,q=k
        r=src[k]
        vals=[r[v] for v in ('old','new','other_old','other_new')]
        assert len(set(vals))==4 and set(vals)<=PALETTE
        t=vals[(a,b)[q]]
        first=int(r['free_id'])
        prefix=dec([first])
        extended=prefix==' **'
        assert extended or prefix in {' '+w for w in vals}
        choice=vals[int(r['choice'])]
        assert word(prefix)==(choice if not extended else '')
        assert (word(prefix)==t)==bool(int(r['free_ok']))
        item=dict(**{s:r[s] for s in KEYS},sha=r['sha'],target=t,choice=choice,
                  initial=word(prefix),extended=int(extended))
        rows[k]=item
        if not tails:continue
        part=tails[k]
        assert r['sha']==part['sha'] and first==int(part['first']) and extended==bool(int(part['extended']))
        item['replays']=int(first==int(part['repeated']))
        for mode in ['batch','alone']:
            seq=[int(u) for u in part[mode].split()]
            assert seq[0]==first and len(seq)<=12 and not ends.intersection(seq[:-1])
            assert (len(seq)==12 or seq[-1] in ends) if extended else len(seq)==1
            text=dec(seq[:-1] if seq[-1] in ends else seq)
            assert text.startswith(prefix)
            item[mode]=word(text)
            item[mode+'_eos']=int(seq[-1] in ends)
            item[mode+'_text']=json.dumps(text,ensure_ascii=False)
        item['same_ids']=int(part['batch']==part['alone'])
        item['same_color']=int(item['batch']==item['alone'])
    sub=[r for r in rows.values() if r['extended']]
    assert len(sub)==61
    pair,=[r for r in read('precision_pairs.csv') if r['tag']=='q15nf4'
           and r['domain']=='color' and r['mode']=='base']
    c,d=sets(rows,'choice')
    u,v=sets(rows,'initial')
    assert (len(c),len(d),len(u),len(v))==tuple(int(pair[k]) for k in ('right','success','full_right','full_success'))
    assert not (u-c or v-d)
    out=[]
    for m in ['choice','initial']+(['batch','alone'] if tails else []):
        hit,ok=sets(rows,m)
        assert not (u-hit or v-ok)
        entry=dict(method=m,questions=len(rows),bundles=4*N,right=len(hit),success=len(ok),extensions=len(sub),
                   extracted=sum(bool(r[m]) for r in sub),correct=sum(r[m]==r['target'] for r in sub),
                   agree=sum(r[m]==r['choice'] for r in sub),new_right=len(hit-c),lost_right=len(c-hit),
                   new_success=len(ok-d),lost_success=len(d-ok),recovered=len(ok-v))
        print(m,'total and grouped',len(hit),len(ok),'among prefixes',entry['extracted'],entry['correct'],
              'change from four-way',entry['new_right'],entry['lost_right'],entry['new_success'],entry['lost_success'])
        if tails:
            entry.update(replays=sum(r['replays'] for r in rows.values()),same_ids=sum(r['same_ids'] for r in sub),
                         same_color=sum(r['same_color'] for r in sub),stopped=sum(r.get(m+'_eos',0) for r in sub))
        out.append(entry)
    if tails:
        print('replay, identical continuations and colors',*[out[-1][k] for k in ('replays','same_ids','same_color')])
        save('precision_format_stats.csv',out)
        save('precision_format_detail.csv',list(rows.values()))
if __name__=='__main__':main()
