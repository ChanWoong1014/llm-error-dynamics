"""Held-out natural two-turn corrections from SGD test. The pair is constructed.
Each 11 case contains two intact confirmation-correction pairs. Other cases
substitute a different customer's short affirmative turn with a matching act.
"""
from collections import defaultdict
from itertools import product
import json,re,hashlib,argparse,random,time
from fetch_corrections import MANIFEST,FOLDER
from scope_data import OUT,save,read
from scope_run import Decoder,infer,average
from dialogue import meta
from scope_stats import analyze
from route_eval import load_spec,fast,candidate_ops

N_WORDS={'1':'one','2':'two','3':'three','4':'four'}
SERVICES={'Events_3':('number_of_tickets','tickets'),'Restaurants_2':('number_of_seats','guests')}
def word_match(v,s):
    return v in N_WORDS and re.search(r'\b(?:'+v+'|'+N_WORDS[v]+r')\b',s,re.I)

def records():
    seen=set()
    for fname,h in json.loads(MANIFEST.read_bytes())['files'].items():
        raw=(FOLDER/fname).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==h
        for sample in json.loads(raw):
            uid=sample['dialogue_id']
            for i,t in enumerate(sample['turns']):
                if i==0 or t['speaker']!='USER' or uid in seen:continue
                prev=sample['turns'][i-1]
                if prev['speaker']!='SYSTEM':continue
                a=[(fr['service'],x) for fr in t['frames'] for x in fr['actions']]
                b=[(fr['service'],x) for fr in prev['frames'] for x in fr['actions']]
                services={s for s,x in a+b}
                if len(services)!=1 or not services<=set(SERVICES):continue
                s=next(iter(services));slot=SERVICES[s][0]
                if {x['act'] for _,x in b}!={'CONFIRM'}:continue
                acts=sorted(x['act'] for _,x in a)
                text=t['utterance'];ask=prev['utterance']
                if len(ask)>320 or '\n' in ask+text:continue
                obj=dict(service=s,uid=uid,index=i,ask=ask,reply=text)
                if acts==['AFFIRM'] and len(text)<=39 and not re.search(
                    r'\d|\b(?:one|two|three|four|no|not|wrong|but|time|book|reservation|tickets?|people|seats?|restaurant|table|date|that day|person)\b',text,re.I):
                    seen.add(uid)
                    yield dict(obj,kind='agree')
                if acts!=['INFORM','NEGATE'] or 'dollars' in text.lower():continue
                old=[x['canonical_values'][0] for _,x in b if x['slot']==slot and x['canonical_values']]
                new=[x['canonical_values'][0] for _,x in a if x['act']=='INFORM' and x['slot']==slot and x['canonical_values']]
                if len(old)!=1 or len(new)!=1 or old==new:continue
                if not word_match(old[0],ask) or not word_match(new[0],text):continue
                seen.add(uid)
                yield dict(obj,kind='correct',old=old[0],new=new[0])

def pairs():
    rng=random.Random(187054)
    by=defaultdict(list)
    for v in records():
        key='agree' if v['kind']=='agree' else ''.join(sorted([v['old'],v['new']]))
        by[v['service'],key].append(v)
    for items in by.values():rng.shuffle(items)
    out=[]
    for service in SERVICES:
        for x,y in [('12','34'),('13','24'),('14','23')]:
            for a,b in zip(by[service,x],by[service,y]):
                group=[a,b]
                if rng.randrange(2):group.reverse()
                out.append([dict(z,yes=by[service,'agree'].pop()) for z in group])
    rng.shuffle(out)
    return out

def items(examples,focused=False):
    for i,group in enumerate(examples):
        subject=SERVICES[group[0]['service']][1]
        v=[x[k] for x in group for k in ('old','new')]
        assert len(set(v))==4
        names=['A','B'];order=i%2
        for a,b,q in product(range(2),repeat=3):
            head='Each booking is separate. Use the count the customer corrected, or the count the agent suggested if the customer agreed.'
            lines=[head]
            for k,z in enumerate(group):
                if focused and k!=q:continue
                lines.append(f'Booking {names[k]} | agent | '+z['ask'])
            for k in (order,1-order):
                if focused and k!=q:continue
                z=group[k] if (a,b)[k] else group[k]['yes']
                lines.append(f'Booking {names[k]} | customer | '+z['reply'])
            lines.append(f'How many {subject} does the customer want for booking {names[q]}? Reply with just the number.')
            r,candidates=meta(i,'sgd_correction','en',order,a,b,q,names,v,subject)
            yield r,'\n'.join(lines),'Answer: ',candidates

def check(examples):
    from routing import spans
    from collections import Counter
    seen=set();refs=[]
    for i,group in enumerate(examples):
        for j,z in enumerate(group):
            assert z['uid'] not in seen and z['yes']['uid'] not in seen
            seen.update([z['uid'],z['yes']['uid']])
            refs.append(dict(story=i,booking=j,service=z['service'],correction_id=z['uid'],user_index=z['index'],
                             agreement_id=z['yes']['uid'],agreement_index=z['yes']['index'],old=z['old'],new=z['new']))
    assert len(seen)==len(examples)*4
    for r,p,s,v in items(examples):assert len(spans(p))==2
    save(OUT/'corrections_selection.csv',refs)
    print(len(examples),Counter(x[0]['service'] for x in examples),'distinct IDs',len(seen))

def run(tag,bs,examples):
    m=Decoder(tag,bs)
    x=list(items(examples))
    base=infer(m,x,'base')
    rows=base+average(tag,x,base)+infer(m,list(items(examples,True)),'focus')
    path=OUT/f'{tag}_corrections.csv';save(path,rows);analyze(path)
    if (OUT/f'{tag}_selected.json').is_file():
        spec=load_spec(tag)
        ops=candidate_ops(spec,controls=False,compact=True)
        subset={k:ops[k] for k in ('base','one_route','one_mask','one_anti-route','one_ortho','one_x0')}
        pred,att,err=fast(m,x,subset,spec['other_top1'])
        path=OUT/f'{tag}_corrections_route.csv';save(path,pred);analyze(path)
        save(OUT/f'{tag}_corrections_route_attention.csv',att)
        save(OUT/f'{tag}_corrections_route_checks.csv',err)
    print(tag,len(x),round(time.time()-m.start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='check')
    p.add_argument('--bs',type=int,default=8)
    a=p.parse_args()
    examples=pairs()
    if a.tag=='check':check(examples)
    else:run(a.tag,a.bs,examples)
