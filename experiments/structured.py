"""Explicit structured controls. They see only rendered text and the public schema.

The same count regex restricts corpus eligibility. Its accuracy is an in-schema
sanity check, not an independent measurement of natural-language understanding.
"""
import argparse,re,hashlib,time
from collections import Counter
import numpy as np
from scope_data import OUT,TASKS,FIELDS,PALETTE,save,data,read
from scope_run import Decoder,format_input,adapt
from transfer import EXTRA,samples
from routing import entity,VERDICT
from dialogue import COUNT
from generated import metrics
from paired import ci

EN_SIZE=re.compile(r'\b(?:table for |book for |party of |seating for |reserve for |reservation for )([1-8])\b|\b([1-8])\s+(?:people|adults|seats|persons?|of us|guests|diners?)\b',re.I)
COLORS=re.compile(r'\b('+'|'.join(PALETTE)+r')\b')
def single(seq):
    seq=list(seq)
    if len(seq)!=1:raise ValueError('ambiguous or absent field')
    return seq[0]

def fields(p):
    lines=p.splitlines()
    if len(lines) not in (6,8):raise ValueError('Unexpected record layout')
    who=entity(lines[-1])
    status=single(line for line in lines[-3:-1] if entity(line)==who)
    decision=single(VERDICT.findall(status))
    use_new=(decision in ('accepted','approved') or decision.startswith('승인'))
    records=[x for x in lines[1:-3] if entity(x)==who]
    if len(records) not in (1,2):raise ValueError('Missing records')
    return who,records,status,use_new

def quote(line):
    old=single(re.findall(r'\|\s*(?:기존|originally)\s*([1-8])',line))
    content=single(re.findall('“(.*)”',line))
    return old,content

def read_quote(content,lang):
    if lang=='ko':return single(COUNT.findall(content))
    return single(set(a or b for a,b in EN_SIZE.findall(content)))

def parse(p,d,l):
    who,records,status,use_new=fields(p)
    if d in ('color','inventory'):
        vals={}
        for r in records:
            is_new=bool(re.search('proposed',r,re.I))
            if is_new in vals:raise ValueError('duplicate color')
            vals[is_new]=single(COLORS.findall(r))
        return vals[use_new]
    if d in ('booking','shipping'):
        seq=re.findall(r'(?<!\d)[1-8](?!\d)',single(records))
        if len(seq)!=2:raise ValueError('missing or repeated quantity')
        return seq[int(use_new)]
    if d=='dialogue_booking':
        old,content=quote(single(records))
        return read_quote(content,l) if use_new else old
    raise ValueError('unsupported domain')

def score(tag,items,pred,mode):
    out=[]
    for (r,_,_,v),value in zip(items,pred,strict=True):
        c=v.index(value) if value in v else 4 if value else 5
        out.append(dict(tag=tag,**{k:r[k] for k in FIELDS},mode=mode,choice=c,value=value,
                        exact=c,first_any=c,stopped=1))
    return out

def write_results(stem,rows):
    save(OUT/(stem+'.csv'),rows)
    results=[r for r in metrics(rows) if r['metric'].removeprefix('delta_') not in ('exact','any_acc','stopped')]
    save(OUT/(stem+'_stats.csv'),results)

def rule():
    rows=[]
    for d,l in [('color','en')]+EXTRA:
        items=list(data(split='test')) if d=='color' else samples(d,l)
        pred=[];abstain=0
        for _,p,s,v in items:
            try:value=parse(p,d,l)
            except ValueError:value='';abstain+=1
            pred.append(value)
        z=score('rule',items,pred,'base')
        rows+=z
        print(d,l,len(pred),abstain,sum(r['choice']==r['own'] for r in z),flush=True)
    write_results('rule',rows)
    # Explicit failure rather than a silent fallback on missing or ambiguous records.
    _,p,_,_=next(iter(data()))
    for damaged in (p.replace('accepted',''),p.replace('rejected',''),p.splitlines()[-1]):
        if damaged==p or damaged.splitlines()[-3:-1]==p.splitlines()[-3:-1]:continue
        try:parse(damaged,'color','en')
        except ValueError:continue
        raise AssertionError('accepted malformed input')

def digits(m,texts):
    """Score all eight possible digits, independent of any of the four gold-related roles."""
    ids=[m.t.encode(str(i),add_special_tokens=False) for i in range(1,9)]
    assert all(len(x)==1 for x in ids)
    ids=[x[0] for x in ids]
    labels=sorted(set(texts),key=lambda r:(len(r),r))
    seq=m.t(labels,add_special_tokens=False,return_attention_mask=False)['input_ids']
    result={}
    for i in range(0,len(labels),m.bs):
        z=m.batch(seq[i:i+m.bs],ids,greedy=True)
        for k,scores in enumerate(z['end']):
            token=int(z['greedy'][k])
            result[labels[i+k]]=(str(int(scores.argmax())+1),str(ids.index(token)+1) if token in ids else '')
    return [result[x] for x in texts]

def hybrid(m):
    rows=[];details=[];report=[]
    for lang in ('en','ko'):
        items=samples('dialogue_booking',lang)
        modes={k:[] for k in ('base','only_decision','only_record','focus','request','original')}
        known=[]
        for r,p,s,v in items:
            who,records,status,updated=fields(p)
            old,text=quote(single(records))
            lines=p.splitlines()
            specific=[lines[0],*records,status,lines[-1]]
            keep_status=lines[:3]+[status,lines[-1]]
            keep_record=[lines[0],*records,*lines[-3:]]
            req=(f'손님 메시지 “{text}”\n손님이 말한 식당 이용 인원은 몇 명인가요? 숫자만 답해 주세요.' if lang=='ko' else
                 f'Customer message: “{text}”\nHow many guests does this customer request? Reply with just the number.')
            oldq=(f'{single(records)}\n메시지를 받기 전 기존 예약은 몇 명이었나요? 숫자만 답해 주세요.' if lang=='ko' else
                  f'{single(records)}\nHow many guests were originally booked before the message? Reply with just the number.')
            for key,x in zip(modes,[p,'\n'.join(keep_status),'\n'.join(keep_record),'\n'.join(specific),req,oldq]):
                modes[key].append(format_input(m,x,s))
            known.append((old,updated))
        predictions={k:digits(m,x) for k,x in modes.items()}
        checks=[format_input(m,p,s) for _,p,s,_ in samples('dialogue_booking',lang,'focus')]
        assert modes['focus']==checks
        for index,condition in enumerate(['digit8','vocabulary']):
            active=[(dict(r,split=condition),p,s,v) for r,p,s,v in items]
            p={k:[z[index] for z in x] for k,x in predictions.items()}
            for k in ('base','only_decision','only_record','focus'):
                rows+=score(m.tag,active,p[k],k)
            # A single query is required in the accepted branch. Rejection can return
            # the original structured count directly, with no model call.
            hard=[new if updated else old for new,(old,updated) in zip(p['request'],known)]
            readboth=[new if updated else prev for new,prev,(_,updated) in zip(p['request'],p['original'],known)]
            rows+=score(m.tag,active,hard,'rule_then_read')
            rows+=score(m.tag,active,readboth,'rule_then_read_both')
            for key,slot in [('request',1),('original',0)]:
                flags=[]
                for i,item in enumerate(items):
                    if i%8>=2:continue
                    r,_,_,v=item
                    value=p[key][i]
                    flags.append(int(value==v[slot]))
                    details.append(dict(tag=m.tag,lang=lang,split=condition,story=r['story'],q=r['q'],role=key,
                                        gold=v[slot],prediction=value,correct=flags[-1]))
                report.append(dict(tag=m.tag,lang=lang,split=condition,role=key,n=len(flags),**ci(flags,len(flags)//2)))
        print(m.tag,lang,len(rows),round(time.time()-m.start,2),flush=True)
    write_results(m.tag+'_hybrid',rows)
    save(OUT/f'{m.tag}_extraction.csv',details)
    save(OUT/f'{m.tag}_extraction_summary.csv',report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='rule')
    p.add_argument('--bs',type=int,default=12)
    a=p.parse_args()
    if a.tag=='rule':rule()
    else:hybrid(Decoder(a.tag,a.bs))
