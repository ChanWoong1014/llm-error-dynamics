"""Small, verified data for the four-object browser. No checkpoint or external API."""
import csv,json,math,re
from itertools import product
from stage2_audit import D,read
from carry_stats import TAGS,GROUPS,TASKS,MODES,WORDS,gold,identity,probability,vector,top,free_answer
from edit_scope import score

def index(k):
    _,s,x,q=k
    return 64*s+4*int(x,2)+q

def pack_four():
    if not (D/'carry_summary.csv').exists():return None
    prior={(r['tag'],r['task'],r['group'],r['method']):r for r in read('carry_summary.csv') if r['metric']=='choice'}
    texts={};runs={};stories=[[None,None,None,[None]*4] for _ in range(48)]
    for tag,task in product(TAGS,TASKS):
        name=f'{tag}_carry_{task}'
        tr={identity(r):r for r in read(name+'_trace.csv')}
        assert len(tr)==6144
        chk=json.loads((D/(name+'_config.json')).read_bytes())
        def head(n):
            a,b=chk[n]
            return f'L{a}H{b:02d}'
        # Store each answer once. Indices in all runs are 64*story+4*bits+question.
        mode=task=='free'
        options={g:{m:[None]*3072 for m in MODES} for g in GROUPS}
        reply={g:{m:[None]*3072 for m in MODES} for g in GROUPS} if mode else None
        trace={g:[None]*3072 for g in GROUPS}
        for k,r in tr.items():
            g,s,x,q=k
            z=stories[s]
            for j,c in enumerate(['frame','order','colors']):
                assert z[j] in (None,r[c])
                z[j]=r[c]
            assert re.fullmatch('[a-z ]+',r['name']) and z[3][q] in (None,r['name'])
            z[3][q]=r['name']
            assert int(z[2][2*q+int(x[q])])==gold(r)
            assert z[1].index(str(q))==int(r['rank'])
            v=[int(r[k+'_pick']) for k in ['early','late','corrected']]
            # Literal winners are stored separately. Ties cannot be created by display rounding.
            for prefix in 'early','late':
                u=vector(r,prefix)
                assert top(u)==int(r[prefix+'_pick'])
                v.extend(round(100000*probability(u,j)) for j in range(4))
                v.append(round(float(r['massE' if prefix=='early' else 'massL'])*1.e9))
            trace[g][index(k)]=v
        with (D/(name+'.csv')).open(encoding='utf8',newline='') as f:
            for row in csv.DictReader(f):
                m=row['mode']
                if m not in MODES:continue
                k=identity(row);g=k[0];i=index(k)
                assert k in tr and options[g][m][i] is None
                y=int(row['choice'])
                if mode:
                    _,text=free_answer(row)
                    reply[g][m][i]=texts.setdefault(text,len(texts))
                else:assert y==top(vector(row,'z',8))
                assert -1<=y<8
                options[g][m][i]=str(y if y>=0 else 8)
        for g in GROUPS:
            assert all(trace[g])
            methods={};totals={}
            for m in MODES:
                assert None not in options[g][m]
                code=methods[m]=''.join(options[g][m])
                if mode:assert None not in reply[g][m]
                expected=prior[tag,task,g,m]
                tests=[]
                for s in range(48):
                    state={(x,q):int(code[index((g,s,x,q))])==gold(r) for (group,j,x,q),r in tr.items() if group==g and s==j}
                    tests.append(score(state,4))
                totals[m]=[sum(c[k] for c in tests) for k in ['correct','pairs','all_edits']]
                assert totals[m]==[int(expected[k]) for k in ('correct','pairs','all_edits')]
                totals[m].extend([int(expected[k]) for k in ('added','lost')])
            runs[tag+'_'+task+'_'+g]=dict(heads=[head('early'),head('late')],picks=trace[g],answers=methods,
                                         reply=reply[g] if mode else None,count=totals)
    assert len(runs)==8 and len(prior)==64
    synonyms=dict(zip(['taxi','backpack','sweater','trash can','pants','cell phone','sneakers','flashlight','faucet','purse','mailbox','suitcase'],
                      ['cab','rucksack','jumper','rubbish bin','trousers','mobile phone','trainers','torch','tap','handbag','postbox','valise']))
    assert {n for s in stories for n in s[3]}==set(synonyms)
    return dict(stories=stories,words=WORDS,lex=synonyms,text=list(texts),runs=runs)

if __name__=='__main__':
    p=pack_four()
    if p:print('Verified',len(p['runs']),'runs and 64 score groups.',len(json.dumps(p)),'bytes before compression.')
