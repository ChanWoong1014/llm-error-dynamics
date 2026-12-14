"""Post-hoc answer audits for two independent sets of 128 English histories.
No new model calls or changes to the registered endpoint. See notes/answer_scope.md.
"""
import argparse
from collections import defaultdict
from itertools import product
from functools import lru_cache
from hashlib import sha256
import json
from form_audit import COLORS, FIELDS, ROOT, read, save, score, check
from tokenizers import Tokenizer

TAGS=('g2','q15')
PLANS={'rewrite':(('old','new'),('base','uniform','meanq_hard'),'mode'),
       'decision_mass':(('plain','shop'),('base','mass','reverse','drop','uniform','meanq','mass_uniform','joint'),'method')}
EXTRA=('literal','ended_literal')
COUNTS=('single','one_word','cut','absent','multiple','recognized','sentence','last_period','incorrect_object','starts')
PATTERNS=('the final color of the {} is {}.', 'the shade that will be applied to the {} is {}.',
          'the shade applied to the {} will be {}.')

@lru_cache(maxsize=8192)
def statements(obj):
    return {p.format(obj,c):c for p,c in product(PATTERNS,COLORS)}

def parse(reply,stop,goal,obj,other):
    z=score(reply,stop,COLORS,goal)
    s=reply.strip().lower()
    x=statements(obj).get(s)
    wrong=s in statements(other)
    candidate=z['lead'] if z['one_word'] else x
    assert not x or (not wrong and not z['lead'] and not z['absent'] and not z['multiple'])
    z.update(literal=candidate==goal,ended_literal=stop and candidate==goal,
             recognized=bool(candidate),sentence=bool(x),last_period=bool(x and not stop),
             incorrect_object=wrong,starts=bool(z['lead']))
    assert z['strict']<=z['period']<=z['leading']<=z['anywhere']
    assert z['period']<=z['ended_literal']<=z['unique']<=z['anywhere']
    assert z['ended_literal']<=z['literal']<=z['anywhere']
    return z

def groups(cells):
    # Pin one decision. Vary the other decision and ask about each object.
    assert len(cells)==1024
    for i,k,v in product(range(128),range(2),range(2)):
        box=[cells[i,*((v,u) if k else (u,v)),q] for u,q in product(range(2),repeat=2)]
        yield {name:all(x[name] for x in box) for name in (*FIELDS,*EXTRA)}

def inspect(study,tag,records):
    splits,modes,method=PLANS[study]
    directory=ROOT/'models'/tag
    tok=Tokenizer.from_file(str(directory/'tokenizer.json'))
    end=json.loads((directory/'generation_config.json').read_bytes()).get('eos_token_id')
    if end is None:end=json.loads((directory/'config.json').read_bytes())['eos_token_id']
    eos={end} if isinstance(end,int) else set(end)
    @lru_cache(maxsize=None)
    def decoded(seq):
        reply=tok.decode(list(seq),skip_special_tokens=True)
        return reply,sha256(reply.encode()).hexdigest()[:16]
    bank=defaultdict(dict)
    for r in read(f'{tag}_{study}_free'):
        assert (r['tag'],r['domain'],r['lang'])==(tag,'color','en')
        s,m=r['split'],r['mode']
        assert s in splits and m in modes
        i,a,b,q=(int(r[k]) for k in ('story','a','b','q'))
        own=(a,b)[q]
        assert int(r['own'])==own and (a,b,q) in set(product(range(2),repeat=3))
        ids=tuple(map(int,r['ids'].split()))
        assert 0<len(ids)<=12 and not eos.intersection(ids[:-1])
        stop=ids[-1] in eos
        n=len(ids)-int(stop)
        assert n==int(r['length']) and stop==bool(int(r['stopped'])) and (stop or n==12)
        reply,digest=decoded(ids[:n])
        assert digest==r['sha']
        labels=[r[k] for k in ('old','new','other_old','other_new')]
        assert len(set(labels))==4 and set(labels)<=COLORS and r['obj']!=r['second']
        z=parse(reply,stop,labels[own],r['obj'],r['second'])
        assert z['lead']==r['lead']
        assert all(z[x]==(int(r[y])==own) for x,y in
                   [('leading','choice'),('strict','exact'),('anywhere','first_any')])
        z['tokens']=ids
        assert (i,a,b,q) not in bank[s,m]
        bank[s,m][i,a,b,q]=z
    for s,m in product(splits,modes):
        c=bank[s,m]
        boxes=list(groups(c))
        assert len(boxes)==512
        meta=dict(study=study,tag=tag,split=s,mode=m)
        bounds=records[tag,s,m]
        ans={key:sum(x[key] for x in c.values()) for key in (*FIELDS,*EXTRA,*COUNTS)}
        bundles={key:sum(x[key] for x in boxes) for key in (*FIELDS,*EXTRA)}
        assert ans['leading']==int(bounds['answers']) and bundles['leading']==int(bounds['bundles'])
        assert ans['starts']+int(bounds['missing'])==1024
        assert bounds[method]==m
        assert ans['sentence']+ans['one_word']==ans['recognized']
        changed=sum(x['tokens']!=bank[s,'base'][j]['tokens'] for j,x in c.items())
        yield dict(**meta,**ans,changed_tokens=changed,**{'box_'+k:v for k,v in bundles.items()})

def tests():
    check()
    phrase='The shade that will be applied to the cup is blue.'
    for reply,stop,result in [('Blue.',True,(1,1)),('blue',False,(0,0)),
        (phrase,False,(1,0)), (phrase,True,(1,1)), (phrase[:-1],False,(0,0)),
        (phrase.replace('cup','book'),True,(0,0)),(phrase+' No.',True,(0,0)),
        ('The original color of the cup was blue.',True,(0,0)),
        ('the final color of the cup is RED.',True,(0,0)),
        ('the shade applied to the cup will be blue.',True,(1,1))]:
        z=parse(reply,stop,'blue','cup','book')
        assert (z['literal'],z['ended_literal'])==result
    fake={key:dict.fromkeys((*FIELDS,*EXTRA),True) for key in product(range(128),range(2),range(2),range(2))}
    fake[0,0,0,0]['leading']=False
    assert sum(box['leading'] for box in groups(fake))==510

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--study',choices=PLANS)
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions required.')
    tests()
    if args.check:
        print('Answer parser and independent four-answer grouping passed.')
        return
    for study in PLANS:
        if args.study and study!=args.study:continue
        _,modes,method=PLANS[study]
        scores={(r['tag'],r['split'],r[method]):r for r in read(study+'_scores') if r['task']=='free'}
        lines=[row for tag in TAGS for row in inspect(study,tag,scores)]
        assert len(lines)==len(scores)==4*len(modes)
        save(study+'_scope',lines)
        print(study,len(lines)*1024,'validated generations without another inference or p-value.')
if __name__=='__main__':main()
