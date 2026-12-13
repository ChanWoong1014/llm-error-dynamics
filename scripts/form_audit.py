"""Post-hoc lexical sensitivity from the completed generation run. No model inference.
The different parsers are diagnostics, not semantic judges or new significance tests.
"""
from collections import defaultdict
from itertools import product
from functools import lru_cache
from pathlib import Path
import argparse,csv,hashlib,json,re
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results'/'stage2'
COLORS=set('blue yellow black white red gray green brown'.split())
DAYS=set('monday tuesday wednesday thursday friday saturday sunday'.split())
FIELDS=['strict','period','leading','unique','anywhere']
AREAS=('plain','shop','week')
VARIANTS=[('base','meanq_hard'),('uniform','meanq_hard'),('base','meanq'),('uniform','meanq'),('base','focus')]
def read(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def save(name,rows):
    with (D/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def score(text,stop,opts,goal):
    s=text.lower().strip()
    words=[x for x in re.findall(r'\w+',s) if x in opts]
    first=words[0] if words else ''
    lead=first if first and s.startswith(first) else ''
    special=bool(first and stop and s in (first,first+'.'))
    single=stop and len(set(words))==1
    assert not special or (single and first==lead)
    return dict(strict=stop and s==goal,period=special and first==goal,leading=lead==goal,
                unique=single and first==goal,anywhere=first==goal,one_word=special,
                single=single,multiple=len(set(words))>=2,absent=not first,cut=not stop,
                period_only=special and s.endswith('.'),lead=lead)

def inspect(tag,rows,dictionary=None):
    folder=ROOT/'models'/tag
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    ending=json.loads((folder/'generation_config.json').read_bytes()).get('eos_token_id')
    if ending is None:ending=json.loads((folder/'config.json').read_bytes())['eos_token_id']
    eos={ending} if isinstance(ending,int) else set(ending)
    @lru_cache(maxsize=None)
    def text(seq):
        val=tok.decode(list(seq),skip_special_tokens=True)
        return val,hashlib.sha256(val.encode()).hexdigest()[:16]
    result=defaultdict(dict)
    for r in rows:
        ids=list(map(int,r['ids'].split()))
        assert r['tag']==tag and 0<len(ids)<=12 and not set(ids[:-1])&eos
        stop=ids[-1] in eos
        n=int(r['length'])
        assert len(ids)-stop==n and stop==bool(int(r['stopped'])) and (stop or n==12)
        s,hash_=text(tuple(ids[:n]))
        assert hash_==r['sha']
        if dictionary is not None:assert dictionary.setdefault(hash_,s)==s
        a,b,q=(int(r[k]) for k in ('a','b','q'))
        story=int(r['story']);own=(a,b)[q]
        z=score(s,stop,DAYS if r['split']=='week' else COLORS,r['new' if own else 'old'])
        assert z['lead']==r['lead'] and int(r['own'])==own
        assert all(z[key]==(int(r[field])==own) for key,field in
                   [('strict','exact'),('leading','choice'),('anywhere','first_any')])
        assert z['strict']<=z['period']<=z['leading']<=z['anywhere']
        assert z['period']<=z['unique']<=z['anywhere']
        group=result[r['split'],r['mode']]
        assert (story,a,b,q) not in group
        group[story,a,b,q]=z
    return result

def edges(grid):
    assert len(grid)==1024
    values=[]
    for i,k,x in product(range(128),range(2),range(2)):
        items=[grid[i,a,b,q] for a,b,q in product(range(2),repeat=3) if (a,b)[k]==x]
        assert len(items)==4
        values.append({v:all(r[v] for r in items) for v in FIELDS+['one_word','single']})
    return values

def main_rows(tag,cells,area,verified):
    variants={m:d for (sp,m),d in cells.items() if sp==area}
    assert len(variants)==10
    by_mode={k:edges(v) for k,v in variants.items()}
    fmt=[];contrast=[]
    for m,quads in by_mode.items():
        row=dict(tag=tag,split=area,mode=m,n=512,**{k:sum(x[k] for x in quads) for k in FIELDS},
                 **{k:sum(x[k] for x in variants[m].values()) for k in ['period_only','multiple','absent','cut']})
        if verified:
            z=verified[tag,area,m]
            for key,u in [('strict','strict'),('leading','robust'),('anywhere','first_any')]:
                assert row[key]==round(float(z[u])*512)
        fmt.append(row)
    for ref,trial in VARIANTS:
        a,b=by_mode[ref],by_mode[trial]
        def changes(before,after):
            fixes=[(x,y) for x,y in zip(before,after) if not x['leading'] and y['leading']]
            n=len(fixes)
            direct=sum(x['one_word'] and y['one_word'] for x,y in fixes)
            plain=sum(x['single'] and y['single'] and not x['unique'] for x,y in fixes)
            placed=sum(x['unique'] and y['unique'] for x,y in fixes)
            assert 0<=direct<=plain<=plain+placed<=n
            return n,direct,plain,placed,n-plain-placed
        d=changes(a,b);e=changes(b,a)
        assert d[0]-e[0]==sum(x['leading'] for x in b)-sum(x['leading'] for x in a)
        names=['total','word','unique_change','placement','rest']
        contrast.append(dict(tag=tag,split=area,method=trial,reference=ref,
                     **{'gain_'+k:v for k,v in zip(names,d)},**{'lost_'+k:v for k,v in zip(names,e)}))
    return fmt,contrast

def check():
    for text,stop,bits in [
        (' Blue\n',True,31),('Blue.',True,30),('blue!',True,28),('The color is blue.',True,24),
        ('Blue, then RED.',True,20),('Red, then blue.',True,0),('trueblue',True,0),
        ('blue-green',True,20),('blue blue',True,28),('blue.',False,20),('',True,0)]:
        row=score(text,stop,COLORS,'blue')
        assert sum(2**i*row[k] for i,k in enumerate(FIELDS))==bits,(text,row)
    data=[dict(leading=False,one_word=True,single=True,period=False,strict=False,unique=False,anywhere=False)
          for _ in range(1024)]
    fake={k:x for k,x in zip(product(range(128),range(2),range(2),range(2)),data)}
    assert len(edges(fake))==512 and all(not r['leading'] for r in edges(fake))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',choices=('g2','q15'),help='summarize fully written areas in the local checkpoint directory, no writes')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    check()
    if a.check:
        print('Lexical tests, incomplete tokens and scoring order passed.')
        return
    if a.inspect:
        for area in AREAS:
            paths=sorted((ROOT/'runs/free_calibration').glob(f'{a.inspect}_{area}_16_*.json'))
            if len(paths)!=64:continue
            cells=inspect(a.inspect,(r for f in paths for r in json.loads(f.read_bytes())['rows']))
            results,cmp=main_rows(a.inspect,cells,area,{})
            for r in results:
                if r['mode'] in ('base','meanq_hard','focus'):print(*r.values())
            print(*cmp[0].values())
        return
    verified={(x['tag'],x['split'],x['mode']):x for x in read('free_cal_summary')}
    fmt=[];pairs=[];dictionary={}
    for t in ('g2','q15'):
        groups=inspect(t,read(t+'_free_cal'),dictionary)
        assert len(groups)==30
        for area in AREAS:
            rows,contrast=main_rows(t,groups,area,verified)
            fmt+=rows;pairs+=contrast
    assert len(fmt)==len(verified)==60 and len(pairs)==30
    save('response_text',[dict(sha=key,response=v) for key,v in sorted(dictionary.items())])
    save('response_forms',fmt);save('response_changes',pairs)
    print('61,440 replies. Five scoring conventions. No additional significance tests.')
if __name__=='__main__':main()
