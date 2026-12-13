"""Independent aggregation of eight-answer edits. No checkpoint inference."""
import argparse,csv,json,math,hashlib,re,random
from collections import Counter,defaultdict
from itertools import product,combinations,permutations
import numpy as np
from stage2_audit import D,ROOT,read,save,ci,exact_sign,holm
from edit_scope import score,edges,statuses

TAGS=('g2','q15')
TASKS=('fixed','free')
GROUPS=('same','alias')
MODES=('base','uniform','late','meanq','here','carry','roll','route')
EXTRA=('here_roll','early_plus','early_minus','late_plus','late_minus')
FIELDS=('choice','first','strict')
WORDS='red blue green yellow black white brown gray'.split()
PATS=re.compile(r'\b('+'|'.join(WORDS)+r')\b',re.I)
SITES={'g2':([19,24],[20,18]),'q15':([14,6],[16,7])}
COMPS=('base','uniform','late','meanq','here','roll')
METRICS='correct states all_edits pairs updates new_loss perfect'.split()

def identity(r):
    return r['group'],int(r['story']),r['status'],int(r['q'])

def vector(r,name,n=4):
    v=[float(r[name+str(i)]) for i in range(n)]
    assert all(map(math.isfinite,v))
    return v

def gold(r):return int(r['new'] if int(r['own']) else r['old'])
def wrong(r):return int(r['old'] if int(r['own']) else r['new'])
def top(x):return x.index(max(x))
def probability(v,j):
    return math.exp(v[j]-max(v))/sum(math.exp(a-max(v)) for a in v)

def location(r,method):
    if method in ('here','carry'):return int(r['early_pick'])
    if method=='route':return int(r['rank'])
    if method=='roll':return int(r['next_pick'])
    if method=='meanq':return int(r['corrected_pick'])
    if method=='late':return int(r['late_pick'])
    raise ValueError(method)

def verify_trace(tag,task,traces):
    assert len(traces)==6144
    layout={};pair={};tok={};seen=set()
    for (group,s,x,q),r in traces.items():
        assert r['tag']==tag and group in GROUPS and 0<=s<48 and x in set(statuses(4))
        assert q in range(4) and r['domain']=='multi' and len(x)==4 and x[q]==r['own']
        rank=int(r['rank']);colors=r['colors'];order=r['order']
        assert sorted(order)==list('0123') and sorted(colors)==list('01234567')
        assert r['frame'] in ('00','01','10','11')
        assert order[rank]==str(q) and [r['old'],r['new']]==list(colors[2*q:2*q+2])
        values=order,colors,r['frame']
        assert values==layout.setdefault(s,values) and r['name']==pair.setdefault((s,q),r['name'])
        assert r['input_sha'] not in seen and len(r['input_sha'])==24
        seen.add(r['input_sha'])
        pos=vector(r,'pos')
        assert 0<min(pos) and pos==sorted(set(pos)) and max(pos)<int(r['n_input'])-1
        for i,t in enumerate(vector(r,'tok')):assert t==tok.setdefault(x[int(order[i])],t)
        e=vector(r,'early');l=vector(r,'late')
        c=[a-b for a,b in zip(l,vector(r,'bias'))]
        assert int(r['next_pick'])==(top(e)+1)%4
        for d,key,vals in [('e','early',e),('l','late',l),('c','corrected',c)]:
            if d=='c':vals=[float(np.float32(val)) for val in vals]
            assert int(r[key+'_pick'])==top(vals) and int(r[d+'_tie'])==vals.count(max(vals))
        for k,v in zip('EL',(e,l)):
            mass=float(r['mass'+k])
            assert 0<mass<=1.000002
            if task!='fixed':continue
            moved=mass*(1-probability(v,top(e)))
            assert abs(float(r['moved'+k])-moved)<1.e-5
            d=float(r['d'+k]);small=min(float(r['dE']),float(r['dL']))
            assert d>=0 and math.isfinite(d) and abs((small/d if d else 0)-float(r['r'+k]))<1.e-6
            for field in ('full','match'):
                z=float(r[field+k]);assert z>=0 and math.isfinite(z)
    assert len(tok)==len(set(tok.values()))==2 and len(layout)==48 and len(pair)==192
    assert set(Counter(v[0] for v in layout.values()).values())=={2}
    assert set(Counter(v[2] for v in layout.values()).values())=={12}
    parts=set()
    for s,(order,cols,frame) in layout.items():
        assert len({pair[s,q] for q in range(4)})==4
        for j,k in combinations(range(4),2):
            unit=tuple(sorted((pair[s,u],cols[2*u:2*u+2]) for u in (j,k)))
            assert unit not in parts
            parts.add(unit)
    assert len(parts)==288 and len(set(pair.values()))==12

def free_answer(r):
    text=json.loads(r['reply'])
    assert hashlib.sha256(text.encode()).hexdigest()[:16]==r['sha']
    value=text.strip().lower()
    hit=PATS.search(value)
    first=WORDS.index(hit.group()) if hit else -1
    choice=first if hit and not hit.start() else -1
    n=int(r['length']);stop=int(r['stopped'])
    assert stop in (0,1) and 0<=n<=12 and (n==12)==(stop==0)
    ids=list(map(int,r['ids'].split()))
    assert len(ids)==n+stop and all(i>=0 for i in ids)
    strict=choice if choice>=0 and value in (WORDS[choice],WORDS[choice]+'.') and stop else -1
    assert (choice,first,strict)==tuple(int(r[k]) for k in FIELDS)
    return ids,text

def answers(tag,task,traces,codec=None):
    modes=MODES+EXTRA if task=='fixed' else MODES
    values=defaultdict(dict)
    cache={}
    with (D/f'{tag}_carry_{task}.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            key=identity(r)
            t=traces[key];m=r['mode'];c=int(r['choice'])
            assert tag==r['tag'] and m in modes and m not in values[key]
            if task=='free':
                ids,text=free_answer(r)
                if codec:
                    ids=tuple(ids[:int(r['length'])])
                    if ids not in cache:cache[ids]=codec.decode(list(ids),skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    assert cache[ids]==text
                values[key][m]=[int(r[k]) for k in FIELDS]
            else:
                z=vector(r,'z',8)
                assert c==top(z)
                values[key][m]=[c,z[gold(t)]-z[wrong(t)]]
    assert set(values)==set(traces) and all(len(v)==len(modes) for v in values.values())
    return values

def verify_native(tag,task,name,traces):
    cfg=json.loads((D/(name+'_config.json')).read_bytes())
    assert cfg['seed']==9253017 and cfg['tag']==tag and cfg['task']==task
    assert (cfg['early'],cfg['late'])==SITES[tag] and len(cfg['digest'])==64
    fit,field=('free_cal_fit','average') if task=='free' else ('writer_fit','meanq')
    assert cfg['average']==json.loads((D/f'{tag}_{fit}.json').read_bytes())[field]
    bs=cfg['bs'];assert bs in (8,16,32)
    checks=read(name+'_checks.csv')
    assert all(int(r['n'])==bs and identity(r) in traces and r['tag']==tag and 0<=float(r['error'])<.075 for r in checks)
    output=[]
    for mode in (('base','here','carry') if task=='fixed' else ['free']):
        rows=[r for r in checks if r.get('mode','free')==mode]
        assert len(rows)==len({identity(r) for r in rows})
        n=len(rows)*bs
        assert n==(6144 if mode in ('base','free') else 48*bs)
        if mode=='free':assert sum(int(r['check']) for r in rows)==48
        output.append(dict(tag=tag,task=task,mode=mode,n=n,max_error=max(float(r['error']) for r in rows),
                           mean_diff=np.mean([float(r['avg_diff']) for r in rows]) if mode!='free' else '',
                           max_diff=max(float(r['max_diff']) for r in rows) if mode!='free' else '',
                           changed=sum(int(r['changed']) for r in rows) if mode!='free' else '',
                           clean_repeat=bs*48 if mode=='free' else ''))
    return output

def construct(tag,task,codec=None):
    name=f'{tag}_carry_{task}'
    raw=read(name+'_trace.csv')
    tr={identity(r):r for r in raw}
    assert len(tr)==len(raw)
    verify_trace(tag,task,tr)
    checks=verify_native(tag,task,name,tr)
    return tr,answers(tag,task,tr,codec),checks

def outcomes(trial):
    summary=score(trial,4)
    good={x for x in statuses(4) if all(trial[x,q] for q in range(4))}
    success={(x,y) for x in good for y in good if x<y and sum(a!=b for a,b in zip(x,y))==1}
    assert len(success)==summary['all_edits']
    return summary,success

def story(tag,task,group,s,records,tr,method,field):
    ix=FIELDS.index(field)
    trial={};initial={};c=Counter()
    for x in statuses(4):
        for q in range(4):
            key=group,s,x,q
            r=tr[key];v=records[key]
            y=gold(r);opp=wrong(r);guess=v[method][ix]
            ok=trial[x,q]=guess==y
            was=initial[x,q]=v['base'][ix]==y
            c['missing']+=int(guess<0)
            c['foreign']+=int(guess>=0 and guess not in (y,opp))
            c['opposite']+=int(guess==opp)
            c['fix']+=int(ok and not was)
            c['harm']+=int(was and not ok)
            if method not in ('base','uniform'):
                good=location(r,method)==int(r['rank'])
                c['hits']+=int(good)
                c['bad_location_wrong']+=int(not good and not ok)
                c['bad_location_harm']+=int(not good and was and not ok)
                c['good_location_harm']+=int(good and was and not ok)
                c['good_location_wrong']+=int(good and not ok)
                c['bad_location_fix']+=int(not good and ok and not was)
                c['good_location_fix']+=int(good and ok and not was)
    a,ok=outcomes(trial);b,was=outcomes(initial)
    assert a['correct']+c['missing']+c['foreign']+c['opposite']==64
    assert a['correct']-b['correct']==c['fix']-c['harm']
    fields='missing foreign opposite fix harm'.split()
    active=method not in ('base','uniform')
    if active:
        assert c['bad_location_wrong']+c['good_location_wrong']==64-a['correct']
        assert c['bad_location_harm']+c['good_location_harm']==c['harm']
    other='hits good_location_wrong bad_location_wrong good_location_fix bad_location_fix good_location_harm bad_location_harm'.split()
    return dict(tag=tag,task=task,group=group,story=s,method=method,metric=field,
                **{m:a[m] for m in METRICS},**{m:c[m] for m in fields},
                added=len(ok-was),lost=len(was-ok),retained=len(was&ok),
                **{m:c[m] if active else '' for m in other})

def aggregate(tag,task,tr,answers_):
    stories=[];summary=[];tests=[];lookup=[]
    for group in GROUPS:
        subset=[r for (g,*_),r in tr.items() if group==g]
        assert len(subset)==3072
        key=dict(tag=tag,task=task,group=group)
        cols={}
        # Count ties and ownership independent of output quality.
        for k,x in [('e','early'),('l','late'),('c','corrected')]:
            cols[k+'_ties']=sum(int(r[k+'_tie'])>1 for r in subset)
            cols[k+'_hits']=sum(r[x+'_pick']==r['rank'] for r in subset)
        for k in 'EL':cols['mass'+k]=np.mean([float(r['mass'+k]) for r in subset])
        lookup.append(dict(**key,n=len(subset),**cols))
        for field in FIELDS if task=='free' else ('choice',):
            compare={}
            for method in MODES:
                rows=[story(tag,task,group,i,answers_,tr,method,field) for i in range(48)]
                stories+=rows
                v=np.array([r['all_edits'] for r in rows])
                compare[method]=v
                info={k:(sum(r[k] for r in rows) if rows[0][k]!='' else '') for k in rows[0]
                      if k not in ('tag','task','group','method','metric','story')}
                lo,hi=ci(v/32)
                assert info['all_edits']==info['added']+info['retained']
                assert sum(compare['base'])==info['lost']+info['retained']
                assert method!='route' or info['hits']==3072
                summary.append(dict(**key,method=method,metric=field,**info,mean=v.mean()/32,lo=lo,hi=hi))
            if field!='choice':continue
            for ref in COMPS:
                delta=compare['carry']-compare[ref]
                lo,hi=ci(delta/32)
                tests.append(dict(tag=tag,split=task+'_'+group,method='carry',reference=ref,metric='all_edits',
                                  n=48,net=int(delta.sum()),up=int((delta>0).sum()),tie=int((delta==0).sum()),
                                  down=int((delta<0).sum()),mean=delta.mean()/32,lo=lo,hi=hi,p=exact_sign(delta)))
    return summary,stories,tests,lookup

def projection(tag,tr,answers_):
    result=defaultdict(list)
    for key,r in tr.items():
        group,s,x,q=key
        i=int(r['early_pick']);j=(i+1)%4
        owner=int(r['order'][j])
        subset=i==int(r['rank']) and x[owner]!=x[q]
        me,ml=[float(r['match'+t]) for t in 'EL']
        within=min(me,ml)>0 and max(me,ml)<=1.10*min(me,ml)
        record=dict(n=1,within=int(within),zero=int(min(me,ml)==0))
        for layer,full,pair in [('E',('here','here_roll'),('early_plus','early_minus')),
                                ('L',('carry','roll'),('late_plus','late_minus'))]:
            for k in ('match','full','d','r','moved','mass'):record[k+layer]=float(r[k+layer])
            for name,(a,b) in [('full',full),('match',pair)]:
                one,two=answers_[key][a],answers_[key][b]
                gap=one[1]-two[1]
                record[name+'_absolute'+layer]=abs(gap)
                record[name+'_signed'+layer]=gap
                record[name+'_flips'+layer]=int(one[0]!=two[0])
                record[name+'_benefit'+layer]=int(one[0]==gold(r))-int(two[0]==gold(r))
        for specific in ('all','opposite') if subset else ('all',):
            for part in ('any','matched') if within else ('any',):
                result[group,specific,part].append(record)
    out=[]
    for (group,which,part),rows in sorted(result.items()):
        row=dict(tag=tag,group=group,subset=which,distances=part)
        for k in rows[0]:
            vals=[r[k] for r in rows]
            row[k]=sum(vals) if k in ('n','within','zero') or '_flips' in k or '_benefit' in k else float(np.mean(vals))
            if '_absolute' in k or k in ('matchE','matchL'):
                row[k+'_median']=float(np.median(vals))
        assert part!='matched' or row['n']==row['within']
        out.append(row)
    return out

def verify_all(records,flags):
    for tag in TAGS:
        by=records[tag,'fixed']
        for t,task in records:
            other=records[t,task]
            for k,r in by.items():
                assert all(other[k][c]==r[c] for c in ['name','order','colors','frame','old','new','own','rank'])
    tests=flags['tests']
    assert len(tests)==48
    for r,p in zip(tests,holm([r['p'] for r in tests])):r['holm48']=p
    assert len(flags['summary'])==128 and len(flags['stories'])==6144 and len(flags['lookup'])==8
    assert len(flags['projection'])==16 and len(flags['audit'])==8

def check():
    for bad in (set(),{('0000',2)},{('0010',0),('0011',2)}):
        trial={(x,j):(x,j) not in bad for x in statuses(4) for j in range(4)}
        a,z=outcomes(trial)
        assert a['all_edits']==32-[0,4,7][len(bad)]
    for text,stop,c,any_,strict in [('Red.',1,0,0,0),('  Red  ',0,0,0,-1),('Answer: gray',1,-1,7,-1),
                                    ('gray. More',1,7,7,-1),('grayish',1,-1,-1,-1),('',1,-1,-1,-1)]:
        n=1 if stop else 12
        r=dict(reply=json.dumps(text),sha=hashlib.sha256(text.encode()).hexdigest()[:16],
               ids=' '.join(['1']*(n+stop)),length=n,stopped=stop,choice=c,first=any_,strict=strict)
        free_answer(r)
    assert exact_sign([1]*48)==2.**-47
    print('Edits, output definitions and sign randomization checked.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inspect',nargs=2,metavar=('TAG','TASK'))
    p.add_argument('--decode',action='store_true',help='requires both original local tokenizers')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    check()
    if a.check:return
    tables=defaultdict(list);records={}
    for tag,task in [a.inspect] if a.inspect else product(TAGS,TASKS):
        assert tag in TAGS and task in TASKS
        codec=None
        if a.decode and task=='free':
            from transformers import AutoTokenizer
            codec=AutoTokenizer.from_pretrained(ROOT/'models'/tag,local_files_only=True)
        tr,ar,tests=construct(tag,task,codec)
        records[tag,task]=tr
        tables['audit']+=tests
        sets=aggregate(tag,task,tr,ar)
        for k,values in zip(('summary','stories','tests','lookup'),sets):tables[k]+=values
        if task=='fixed':tables['projection']+=projection(tag,tr,ar)
        for g in GROUPS:
            print(tag,task,g,{r['method']:r['all_edits'] for r in sets[0] if r['metric']=='choice' and r['group']==g})
        if a.inspect:
            print(tests)
            print(sets[-1])
            return
    verify_all(records,tables)
    for k,rows in tables.items():save('carry_'+k+'.csv',rows)
    print('Verified',len(records)*6144,'prompts and',len(tables['tests']),'paired contrasts.')

if __name__=='__main__':main()
