"""Evaluation on public dialogue utterances, with predeclared edits and provenance.

No source text or free generations are stored in tracked outputs. The first
task uses the original WoS conversation and changes only stated guest counts.
The second task combines two independent requests in a new booking log.
"""
import re,json,hashlib,random,argparse,time
from itertools import product
from fetch_dialogues import D
from scope_data import OUT,save
from scope_run import infer,average,Decoder
from scope_stats import analyze

COUNT=re.compile(r'(?<!\d)([1-8])\s*(?:명(?!동)|인(?!실|용|분))')
DIGITS=list('12345678')

def ko_source():
    for p in sorted(D.glob('ko_*.json')):
        for item in json.loads(p.read_bytes())['rows']:
            yield item['row']

def en_source():
    for p in sorted(D.glob('en_*.json')):
        yield from json.loads(p.read_bytes())

def check_files():
    spec=json.loads((OUT/'dialogues_source.json').read_bytes())
    for name,h in spec['files'].items():
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h

def counts(turn):
    return {s.split('-')[0]:s.split('-')[-1] for s in turn['state']
            if s.startswith(('식당-예약 명수-','숙소-예약 명수-'))}

def original_candidates():
    """Exactly one explicit mention per user count, with no stale label changes."""
    for sample in ko_source():
        dialog=sample['dialogue']
        user=[t for t in dialog if t['role']=='user']
        final=counts(user[-1])
        if len(set(final.values()))!=2 or not set(final.values())<=set(DIGITS):continue
        old={}; hits={};valid=True
        for j,turn in enumerate(dialog):
            if turn['role']!='user':continue
            now=counts(turn)
            new={k:v for k,v in now.items() if k not in old}
            if (set(old.items())-set(now.items()) or len(new)>1 or
                list(new.values())!=COUNT.findall(turn['text'])):
                valid=False;break
            if new:hits[next(iter(new))]=j
            old=now
        if not valid or len(hits)!=2:continue
        # Disallow ambiguous numeric references even in hotel room types or confirmations.
        if any(re.findall(r'\d+\s*(?:명|인)',r['text']) for r in dialog if r['role']!='user'):continue
        if sum(len(re.findall(r'\d+\s*(?:명|인)',r['text'])) for r in user)!=2:continue
        if any(re.search(r'한 ?명|두 ?명|세 ?명|네 ?명|한 ?분|두 ?분|세 ?분|네 ?분|일행은? ?둘',t['text']) for t in dialog):continue
        yield sample['guid'],dialog,final,hits

def service_candidates(lang):
    """One newly supplied restaurant party size per source dialogue."""
    if lang=='en':
        for sample in en_source():
            for turn in sample['turns']:
                if turn['speaker']!='USER':continue
                requests=[x for f in turn['frames'] if f['service']=='Restaurants_2'
                          for x in f['actions'] if x['act']=='INFORM' and x['slot']=='number_of_seats']
                if len(requests)!=1:continue
                value=requests[0]['canonical_values'][0]
                if value not in DIGITS:continue
                text=turn['utterance']
                # Avoid an explicitly stated previous seat count that may
                # contradict the independently sampled original guest count.
                if re.search(r'\binstead of\s+\d\b(?!:)',text,re.I):continue
                if not re.search(r'\b(?:table for |book for |party of |seating for |reserve for |reservation for )'+
                                 value+r'\b|\b'+value+r'\s+(?:people|adults|seats|persons?|of us|guests|diners?)\b',text,re.I):continue
                yield sample['dialogue_id'],text,value
                break
    else:
        for sample in ko_source():
            last=None
            for turn in sample['dialogue']:
                if turn['role']!='user':continue
                slots=counts(turn)
                n=slots.get('식당')
                if n in DIGITS and n!=last and COUNT.findall(turn['text'])==[n] and not any(
                    t in turn['text'] for t in ('호텔','숙소','숙박','체크인','지하철','택시')):
                    yield sample['guid'],turn['text'],n
                    break
                last=n

def meta(i,domain,lang,order,a,b,q,names,v,frame):
    keys=v[2*q:2*q+2]+v[2-2*q:4-2*q]
    return dict(story=i,frame=frame,order=order,a=a,b=b,q=q,own=(a,b)[q],
                domain=domain,lang=lang,obj=names[q],second=names[1-q],
                old=keys[0],new=keys[1],other_old=keys[2],other_new=keys[3],split='test'),keys

def choose_original(n=96):
    available=list(original_candidates())
    rng=random.Random(280187)
    rng.shuffle(available)
    return available[:n]

def original(n=96):
    """0=the count in the intact dialogue, 1=a substituted count; no approval involved."""
    names=['숙소','식당']
    rng=random.Random(81904)
    for i,(guid,dialog,final,hits) in enumerate(choose_original(n)):
        alternate=rng.sample([v for v in DIGITS if v not in final.values()],2)
        vals=[final[names[0]],alternate[0],final[names[1]],alternate[1]]
        order=int(hits['숙소']>hits['식당'])
        header='다음 상담 대화에서 손님이 각 장소에 대해 말한 인원수를 확인해 주세요.'
        for a,b,q in product((0,1),repeat=3):
            lines=[('손님' if x['role']=='user' else '직원')+' | '+x['text'] for x in dialog]
            for k,target in enumerate(names):
                if (a,b)[k]:
                    idx=hits[target]
                    lines[idx],num=COUNT.subn(lambda m:alternate[k]+m.group(0)[1:],lines[idx])
                    assert num==1
            prompt='\n'.join([header]+lines+[f'손님이 말한 {names[q]} 이용 인원은 몇 명인가요? 인원수만 숫자로 답해 주세요.'])
            r,v=meta(i,'wos_retrieval','ko',order,a,b,q,names,vals,'conversation')
            yield r,prompt,'답: ',v

def service_pairs(lang,n=28):
    excluded={x[0] for x in choose_original()}
    rng=random.Random(204887+(lang=='ko'))
    pool=[x for x in service_candidates(lang) if x[0] not in excluded and len(x[1])<250]
    assert len(set(t[0] for t in pool))==len(pool)
    rng.shuffle(pool)
    pairs=[]
    while len(pool)>1 and len(pairs)<n:
        x=pool.pop()
        js=[j for j,y in enumerate(pool) if x[2]!=y[2]]
        if not js:break
        y=pool.pop(rng.choice(js))
        pairs.append((x,y))
    assert len(pairs)==n,(lang,len(pairs))
    return pairs

def combined(lang,n=28,mode='base'):
    """Two unchanged customer quotes, with new account labels, old values and decisions."""
    assert mode in ('base','focus','explicit')
    ko=lang=='ko'
    header=('다음은 서로 독립적인 두 식당 예약의 변경 기록입니다. 승인한 요청은 고객이 말한 인원으로 바꾸고, 거절한 요청은 기존 인원을 유지합니다.'
            if ko else 'These are independent restaurant booking changes. If approved use the guest count in the message. If declined keep the original count.')
    rng=random.Random(53601+(lang=='ko'))
    for i,pair in enumerate(service_pairs(lang,n)):
        new=[x[2] for x in pair]
        old=rng.sample([v for v in DIGITS if v not in new],2)
        vals=[old[0],new[0],old[1],new[1]]
        names=['A','B']
        order=i%2
        for a,b,q in product((0,1),repeat=3):
            visible=[q] if mode=='focus' else [0,1]
            tail=[q] if mode=='focus' else [order,1-order]
            lines=[header]
            for j in visible:
                name=names[j];message=pair[j][1]
                lines.append((f'예약 {name} | 기존 {old[j]}명 | 고객 메시지 “{message}”' if ko else
                              f'Booking {name} | originally {old[j]} guests | message “{message}”'))
            for j in tail:
                name=names[j];bit=(a,b)[j]
                decision=(['거절','승인'] if ko else ['declined','approved'])[bit]
                if mode=='explicit':
                    v=vals[j*2+bit]
                    lines.append((f'예약 {name} 확정 인원 {v}명' if ko else f'Booking {name} confirmed for {v} guests.'))
                else:
                    lines.append((f'예약 {name} 변경 결과 | {decision}' if ko else f'Booking {name} decision | {decision}'))
            lines.append((f'예약 {names[q]}에 확정된 인원은 몇 명인가요? 숫자만 답해 주세요.' if ko else
                          f'How many guests are on the final booking {names[q]}? Reply with just the number.'))
            r,v=meta(i,'dialogue_booking',lang,order,a,b,q,names,vals,'quote')
            yield r,'\n'.join(lines),('답: ' if ko else 'Answer: '),v

def check():
    check_files()
    print('Original candidates',len(list(original_candidates())))
    refs=[]
    for i,(uid,*_) in enumerate(choose_original()):
        refs.append(dict(domain='wos_retrieval',lang='ko',story=i,source_a=uid,source_b=''))
    for lang in ('en','ko'):
        print(lang,len(list(service_candidates(lang))))
        for i,(a,b) in enumerate(service_pairs(lang)):
            refs.append(dict(domain='dialogue_booking',lang=lang,story=i,source_a=a[0],source_b=b[0]))
    for stream in (list(original()),list(combined('ko')),list(combined('en'))):
        assert len(stream)%8==0
        for i,(r,p,s,v) in enumerate(stream):
            assert len(set(v))==4 and len(p)>0 and r['story']==i//8
            if r['domain']=='wos_retrieval':
                for bit in (2,4):
                    alt=stream[i^bit][1]
                    assert len(alt)==len(p) and sum(x!=y for x,y in zip(alt,p))==1
    print('Verified',len(refs),'histories')
    save(OUT/'dialogue_selection.csv',refs)

def run(tag,bs,task):
    m=Decoder(tag,bs)
    rows=[]
    if task=='retrieval':
        items=list(original())
        rows=infer(m,items,'base')
    else:
        for lang in ['ko','en']:
            items=list(combined(lang))
            base=infer(m,items,'base')
            rows+=base+average(tag,items,base)
            for mode in ['focus','explicit']:
                rows+=infer(m,list(combined(lang,mode=mode)),mode)
            print(tag,task,lang,len(rows),round(time.time()-m.start,1),flush=True)
    path=OUT/f'{tag}_{task}.csv'
    save(path,rows)
    analyze(path)
    print(path.name,len(rows),round(time.time()-m.start,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--task',choices=['retrieval','dialogue','check'],default='check')
    p.add_argument('--bs',type=int,default=8)
    a=p.parse_args()
    if a.task=='check':check()
    else:
        check_files()
        run(a.tag,a.bs,a.task)
