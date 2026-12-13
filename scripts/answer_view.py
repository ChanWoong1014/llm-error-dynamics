"""Local decoding for the offline reader. Only the synthetic prompt runs are eligible."""
from pathlib import Path
from functools import lru_cache
import csv,hashlib,re

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results/stage2'
AREAS=('plain','shop','week')
COLORS='red blue green yellow white black gray brown'.split()
WEEK='monday tuesday wednesday thursday friday saturday sunday'.split()
FREE='base uniform meanq meanq_hard lexicon_hard paired_hard route focus'.split()
LATE='base early_d late_d late_a late_u late_s early_h late_h old_h after_d'.split()
def rows(name):
    with (D/name).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)

def pack():
    if not (D/'free_cal_summary.csv').is_file():return {}
    from tokenizers import Tokenizer
    result={}
    outputs={}
    def store(s):
        if s not in outputs:outputs[s]=len(outputs)
        return outputs[s]
    for tag in ('g2','q15'):
        tokenizer=Tokenizer.from_file(str(ROOT/'models'/tag/'tokenizer.json'))
        @lru_cache(maxsize=None)
        def decode(ids):
            return tokenizer.decode(list(ids),skip_special_tokens=True)
        for stem in (['free_cal','timing'] if tag=='q15' and (D/'timing_tests.csv').is_file() else ['free_cal']):
            late=stem=='timing'
            modes=LATE if late else FREE
            key=tag+'_'+stem
            frames={s:[None]*128 for s in AREAS}
            views={s:{m:[None]*1024 for m in modes} for s in AREAS}
            def address(r):
                i,a,b,q=(int(r[k]) for k in ['story','a','b','q'])
                return r['split'],r['mode'],i*8+4*a+2*b+q
            if not late:
                trace={address(r):r for r in rows(key+'_trace.csv') if r['mode'] in modes}
                assert len(trace)==3*1024*(len(modes)-1)
            for r in rows(key+'.csv'):
                s,m,idx=address(r)
                if m not in modes:continue
                assert r['tag']==tag and r['domain']==('weekday' if s=='week' else 'color')
                sink=views[s][m]
                assert sink[idx] is None
                q=idx%2;i=idx//8;own=int(r['own']);o=int(r['order'])
                assert own==((idx>>(2-q))&1)
                a,b=([r[k] for k in fields] for fields in [('obj','old','new'),('second','other_old','other_new')])
                frame=[b,a,o] if q else [a,b,o]
                if frames[s][i] is None:frames[s][i]=frame
                assert frames[s][i]==frame
                ids=tuple(map(int,r['ids'].split()))[:int(r['length'])]
                out=decode(ids)
                assert hashlib.sha256(out.encode()).hexdigest()[:16]==r['sha']
                pattern=r'\b(?:'+'|'.join(WEEK if s=='week' else COLORS)+r')\b'
                actual=out.strip().lower();first=re.search(pattern,actual)
                y=a[1+own].lower()
                valid=int(first is not None and first[0]==y)
                lead=int(valid and first.start()==0)
                stopped=int(r['stopped'])
                exact=int(stopped and actual==y)
                assert (lead,exact,valid)==tuple(int(r[f])==own for f in ['choice','exact','first_any'])
                at=-1 if m=='focus' else int(r['at']) if late else 0
                mass=share=None
                if at>=0:
                    z=r if late else trace[s,m,idx]
                    mass=round(float(z['mass']),8)
                    share=float(z['share'])
                    assert 0<=share<=1 and 0<=mass<=1 and at<=len(ids)
                    share=round(share if o==q else 1-share,7)
                prefix=decode(ids[:at]) if at>0 else ''
                assert out.startswith(prefix)
                sink[idx]=[store(out),lead+2*exact+4*valid,stopped,at,store(prefix),mass,share]
            for s in AREAS:
                assert all(frames[s]) and all(all(part) for part in views[s].values())
                if not late:
                    checks={r['mode']:r for r in rows('free_cal_summary.csv') if r['split']==s and r['tag']==tag}
                    for m,seq in views[s].items():
                        flags=[v[1]&1 for v in seq]
                        assert sum(flags)==round(1024*float(checks[m]['acc']))
                        wins=sum(all(flags[k+j] for j in ids) for k in range(0,1024,8)
                            for ids in [(0,1,2,3),(4,5,6,7),(0,1,4,5),(2,3,6,7)])
                        assert wins==int(checks[m]['quads'])
            result[key]={'frames':frames,'answers':views}
    return {'runs':result,'text':list(outputs)}

if __name__=='__main__':
    values=pack()
    print('Decoded sources',list(values.get('runs',{})),len(values.get('text',[])))
