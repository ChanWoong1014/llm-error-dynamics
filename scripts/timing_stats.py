"""Independent timing audit from actual generation IDs and stored prefill runs."""
import re,itertools,hashlib,json
from collections import Counter
import numpy as np
from transformers import AutoTokenizer
from stage2_audit import D,read,save,ci,holm,exact_sign
from study_audit import summary
from free_calibration_stats import text_checks,COLOR,DAYS,cell
from joint_geometry import matrix,Q,Y

AREAS=['plain','shop','week']
MODES='base early_d early_h late_d late_a late_u late_s late_h old_h after_d'.split()
PAIRS=[('late_d','early_d'),('late_d','late_a'),('late_d','after_d'),
       ('late_h','base'),('late_h','early_h'),('late_h','old_h')]
EARLY={'base':'base','early_h':'meanq_hard','early_d':'route'}

def original():
    reports=[]
    for tag in ['q15','g2','s17','k21','q3']:
        rows=read(tag+'_unprompted.csv')
        for mode in ['base','one_route','one_anti']:
            raw=[r for r in rows if r['mode']==mode]
            if not raw:continue
            assert len(raw)==768
            template=0;first=0;hit=0
            a=np.full((96,8),-1,dtype=int)
            for r in raw:
                x=int(r['first_any']);first+=int(r['choice'])<5
                hit+=x==int(r['own'])
                if x<4:
                    word=r[['old','new','other_old','other_new'][x]]
                    guess='The final color of the '+r['obj']+' is '+word+'.'
                    template+=hashlib.sha256(guess.encode()).hexdigest()[:16]==r['sha']
                index=int(r['story']),sum(int(r[k])*w for k,w in zip(('a','b','q'),(4,2,1)))
                assert a[index]<0;a[index]=x
            assert (a>=0).all()
            if tag=='q15':assert template==768 and first==0
            reports.append(dict(tag=tag,mode=mode,n=len(raw),sentence_match=template,starts=first,contents=hit,
                                robust=matrix(a)['robust'].mean()))
    return reports

def align(tag,source,pre,tokenizer,marker):
    hist={cell(r):r for r in source}
    assert len(hist)==len(source)==30720
    other={cell(r):r for r in pre}
    outs=[];matches=[];trials={}
    lookup={}
    def unpack(ids):
        if ids not in lookup:lookup[ids]=tokenizer.decode(list(ids),skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False).strip().lower()
        return lookup[ids]
    for area in AREAS:
        opts=COLOR if area!='week' else DAYS
        pat=re.compile(r'\b('+'|'.join(opts)+r')\b')
        for mode in MODES:
            x=np.zeros((128,8,4),dtype=int)
            count=Counter();ma=[];addr=[];pick=[];ts=[]
            for i,a,b,q in itertools.product(range(128),range(2),range(2),range(2)):
                item=area,i,a,b,q
                r=hist[*item,mode];no=hist[*item,'base']
                assert (r['domain'],r['lang'])==('weekday' if area=='week' else 'color','en')
                assert int(r['own'])==(a,b)[q] and int(r['order'])==int(no['order'])
                assert all(no[k]==r[k] for k in ['old','new','other_old','other_new','obj','second'])
                z=tuple(map(int,r['ids'].split()));base=tuple(map(int,no['ids'].split()))
                ids=z[:int(r['length'])]
                at=int(r['at'])
                first=ids.index(marker)+1 if marker in ids[:11] else -1
                assert first==int(r['marker'])
                expected=0 if mode.startswith('early') else first
                if mode=='after_d' and first>0:
                    expected=first+1 if first+1<=min(11,len(ids)) else -1
                assert expected==at
                if at<0:assert base==z
                else:assert z[:at]==base[:at]
                if mode in EARLY:
                    comp=other[*item,EARLY[mode]]
                    count['same']+=int(z==tuple(map(int,comp['ids'].split())))
                    count['same_word']+=int(comp['first_any']==r['first_any'])
                txt=unpack(ids)
                words=list(pat.finditer(txt))
                if words:count['value']+=1
                if re.search(r'\b'+re.escape(r['second'])+r'\b',txt):count['other_name']+=1
                c=int(r['first_any'])
                only=c if len(words)==1 and int(r['stopped']) else 5
                x[i,4*a+2*b+q]=c,int(r['choice']),int(r['exact']),only
                if at<0:continue
                lead=unpack(ids[:at])
                avail=unpack(ids[:at+1])
                if not pat.search(lead):
                    count['before_value']+=1
                    if pat.search(avail):count['next_value']+=1
                ts.append(at)
                t,mass,orig,bias,share=map(float,[r[k] for k in ('log_ratio','mass','share_old','sub','share')])
                assert 0<mass<1 and abs(orig-1./(1+np.exp(-t)))<2.e-6
                own=float(int(r['order'])==q)
                implied=dict(base=orig,early_d=own,late_d=own,late_a=1.-own,late_u=.5,
                             late_s=1./(1+np.exp(bias-t)),after_d=own)
                expected=implied[mode] if mode in implied else (np.sign(t-bias)+1.)*.5
                assert abs(share-expected)<2.e-6
                if mode.startswith('late') or mode=='old_h':
                    assert all(abs(float(no[k])-float(r[k]))<1.e-5 for k in ('log_ratio','mass','share_old'))
                if mode=='late_s':assert abs(bias-float(hist[*item,'late_h']['sub']))<1.e-6
                if mode in implied and mode!='late_s':assert not bias
                ma.append(mass);addr.append(share if own else 1.-share);pick.append((np.sign(addr[-1]-.5)+1)*.5)
            if mode in EARLY:matches.append(dict(area=area,mode=mode,n=1024,identical=count['same'],
                                    same_value=count['same_word']))
            alt=[matrix(x[:,:,j]) for j in range(4)]
            actual=alt[0];trials[area,mode]=(actual['robust'],(x[:,:,0]==Y)[:,Q].all(2))
            def av(v):return np.mean(v) if len(v)>0 else ''
            outs.append(dict(area=area,mode=mode,n=1024,observed=len(ts),
                first_before=count['before_value'],next_value=count['next_value'],found=count['value'],
                other_name=count['other_name'],avg_step=av(ts),mass=av(ma),chosen=av(addr),position=av(pick),
                acc=actual['acc'].mean(),update=actual['both'].mean(),local=actual['local'].mean(),
                robust=actual['robust'].mean(),lead=alt[1]['robust'].mean(),strict=alt[2]['robust'].mean(),
                only=alt[3]['robust'].mean()))
    return outs,matches,trials
def comparisons(trials):
    tests=[]
    for area in AREAS:
        for mode,other in PAIRS:
            a,x=trials[area,mode];b,y=trials[area,other]
            d=a-b
            assert np.array_equal(4.*d,x.sum(1)-y.sum(1))
            l,h=ci(d.reshape(-1,8).mean(1))
            tests.append(dict(area=area,method=mode,reference=other,**summary(d),gain=int((x&~y).sum()),
                              loss=int((~x&y).sum()),block_lo=l,block_hi=h,p=exact_sign(d*4)))
    assert len(tests)==18
    for r,p in zip(tests,holm([z['p'] for z in tests]),strict=True):r['holm_18']=p
    return tests

def overlap(source,tok):
    """Post hoc split by a baseline property, with no deployment/oracle rule."""
    hist={cell(r):r for r in source}
    seen={};suffix={}
    matched=[]
    for area in AREAS:
        by_trigger={k:[] for k in (0,1)}
        for i,a,b,q in itertools.product(range(128),range(2),range(2),range(2)):
            k=(area,i,a,b,q)
            base=hist[(*k,'base')]
            step=int(base['marker'])
            observed=int(step>0)
            by_trigger[observed].append(k)
            ids=tuple(map(int,base['ids'].split()))[:int(base['length'])]
            after=''
            if observed:
                if ids not in seen:seen[ids]=tok.decode(list(ids[step:]),skip_special_tokens=True,clean_up_tokenization_spaces=False).strip().lower()
                after=seen[ids]
            if area=='week' and observed:
                assert re.fullmatch(r'(scheduled for|scheduled on|on) ('+'|'.join(DAYS)+r')\.?',after.replace('**','')),after
            suffix[k]=after
        assert sum(map(len,by_trigger.values()))==1024
        for method,reference in PAIRS:
            for observed,keys in by_trigger.items():
                if not keys:continue
                n=len(keys)
                cs=Counter((hist[(*k,reference)]['first_any']==hist[(*k,reference)]['own'],
                            hist[(*k,method)]['first_any']==hist[(*k,method)]['own']) for k in keys)
                prefix=[suffix[k] for k in keys]
                gain,loss=cs[False,True],cs[True,False]
                assert gain-loss==sum(int(hist[(*k,m)]['first_any']==hist[(*k,m)]['own'])*(1 if m==method else -1)
                                      for k in keys for m in [method,reference])
                matched.append(dict(area=area,method=method,reference=reference,observed=observed,n=n,
                                    scheduled_for=sum(w.startswith('scheduled for ') for w in prefix),
                                    scheduled_on=sum(w.startswith('scheduled on ') for w in prefix),
                                    on=sum(w.startswith('on ') for w in prefix),gain=gain,loss=loss,net=gain-loss))
    return matched

def main():
    src=read('q15_timing.csv')
    fit=json.loads((D/'q15_timing_fit.json').read_bytes())
    assert fit['n']==384 and fit['used']==sum(k>0 for k in fit['steps'])
    tok=AutoTokenizer.from_pretrained(D.parents[1]/'models'/'q15',local_files_only=True)
    assert tok.encode(' is',add_special_tokens=False)==[fit['marker']]
    checked=read('q15_timing_checks.csv')
    assert sum(int(r['n']) for r in checked)==30720 and max(float(r['error']) for r in checked)<.075
    assert max(float(r['check_t']) for r in src)<.0002
    print('Unique decoded strings',text_checks('q15',src))
    results,matched,trials=align('q15',src,read('q15_free_cal.csv'),tok,fit['marker'])
    for k,z in [('text',original()),('summary',results),('overlap',overlap(src,tok)),('repeated',matched),('tests',comparisons(trials))]:
        save('timing_'+k+'.csv',z);print(k,len(z))
    print('Matched reply tokens',sum(r['identical'] for r in matched),'/',sum(r['n'] for r in matched))
if __name__=='__main__':main()
