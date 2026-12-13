"""Rescore the saved token IDs and weights for the two held-out generation tests."""
import json,hashlib,re
from collections import Counter,defaultdict
import numpy as np
from transformers import AutoTokenizer,GenerationConfig
from stage2_audit import D,read,save,records,keyed,ci,exact_sign,holm
from study_audit import summary,close,match,rows,stats_of,file
from output_checks import free_runs

N=128
PRIMARY='meanq_hard'
REFS=['base','raw_hard','meanq','lexicon_hard','null_hard','paired_hard']
MODES=REFS+[PRIMARY,'focus','route','uniform']
AREAS=['plain','shop','week']
COLOR='gray blue green yellow black white brown red'.split()
DAYS='monday tuesday wednesday thursday friday saturday sunday'.split()
def key(r):return r['split'],int(r['story']),int(r['a']),int(r['b']),int(r['q'])
def cell(r):return (*key(r),r['mode'])

def text_checks(tag,data):
    path=D.parents[1]/'models'/tag
    t=AutoTokenizer.from_pretrained(path,local_files_only=True)
    eos=GenerationConfig.from_pretrained(path,local_files_only=True).eos_token_id or t.eos_token_id
    if isinstance(eos,int):eos=[eos]
    # Parse independently from the generation procedure.
    decoded={}
    for r in data:
        ids=tuple(map(int,r['ids'].split()))
        assert 0<len(ids)<=12
        has_stop=ids[-1] in eos
        assert not any(i in eos for i in ids[:-1])
        seq=ids[:-1] if has_stop else ids
        assert has_stop or len(seq)==12
        assert len(seq)==int(r['length']) and int(r['stopped'])==int(has_stop)
        if seq not in decoded:
            val=t.decode(list(seq),skip_special_tokens=True,clean_up_tokenization_spaces=False)
            decoded[seq]=(hashlib.sha256(val.encode()).hexdigest()[:16],val.strip().lower())
        sha,txt=decoded[seq]
        assert r['sha']==sha
        opts=DAYS if r['split']=='week' else COLOR
        vals=[r[f] for f in ('old','new','other_old','other_new')]
        assert set(vals)<=set(opts) and len(set(vals))==4
        words=[(m[0],m.start()) for m in re.finditer(r'\w+',txt) if m[0] in opts]
        first=words[0][0] if words else ''
        lead=first if words and words[0][1]==0 else ''
        def code(w):return vals.index(w) if w in vals else 4 if w else 5
        assert r['lead']==lead and int(r['choice'])==code(lead)
        assert int(r['first_any'])==code(first)
        assert int(r['exact'])==(code(txt) if has_stop and txt in opts else 5)
    return len(decoded)

def batch_audit(audit):
    # The runner records the index of the first STORY but the batch length and
    # the clean-run sampling interval count PROMPTS (eight per story).
    sizes={int(r['n']) for r in audit}
    assert len(sizes)==1
    bs=sizes.pop()
    assert bs>0 and bs%8==0 and (N*8)%bs==0
    expected={(sp,i//8,bs,m,int(i%128==0))
              for sp in AREAS for i in range(0,N*8,bs) for m in MODES if m!='focus'}
    actual={(r['split'],int(r['start']),int(r['n']),r['mode'],int(r['checked'])) for r in audit}
    assert len(actual)==len(audit) and actual==expected
    assert max(float(r['max_error']) for r in audit)<.075
    assert sum(int(r['n']) for r in audit)==N*8*len(AREAS)*(len(MODES)-1)

def check_routes(tag,data):
    traces=rows(tag,'free_cal_trace')
    lookup={cell(r):r for r in traces}
    assert len(lookup)==len(traces)==N*8*3*9
    audit=rows(tag,'free_cal_checks')
    batch_audit(audit)
    info=json.loads((D/f'{tag}_free_cal_fit.json').read_bytes())
    assert (info['tag'],info['n'],info['seed'])==(tag,384,1507321)
    assert (info['layer'],info['head'])=={'g2':(20,18),'q15':(16,7)}[tag]
    table={(int(r['first']),int(r['second'])):float(r['t']) for r in info['pairs']}
    assert len(table)==4
    close(np.mean(list(table.values())),info['intercept'])
    for r in data:
        m=r['mode']
        if m=='focus':continue
        sp,i,a,b,q=key(r)
        f=lookup[cell(r)]
        g=lookup[sp,i,a,b,q,'base']
        partner=lookup[sp,i,a,b,1-q,m]
        assert f['id1']==partner['id1'] and f['id2']==partner['id2']
        t=float(f['log_ratio']);v=float(f['raw']);off=float(f['shift'])
        assert 0<float(f['mass'])<=1.00001
        for k in ('mass','log_ratio','raw','id1','id2'):assert f[k]==g[k]
        assert abs(1/(1+np.exp(-t))-v)<.0001
        if m in ('base','uniform','route','raw_hard'):assert off==0.
        elif m.startswith('meanq'):assert f['shift']==lookup[sp,i,a,b,q,'meanq']['shift']
        elif m=='null_hard':assert off==float(partner['shift'])
        elif m=='paired_hard':assert abs(off-(t+float(partner['log_ratio']))/2)<1.e-5
        elif m=='lexicon_hard':
            pair=int(f['id1']),int(f['id2'])
            assert abs(off-table.get(pair,info['intercept']))<1.e-5
        else:raise AssertionError(m)
        expected_share={'base':v,'route':float(int(r['order'])==q),'uniform':.5,'meanq':1/(1+np.exp(off-t))}
        share=expected_share.get(m,(1+np.sign(t-off))*.5)
        assert abs(share-float(f['share']))<1.e-5,(m,share,f['share'])
    return lookup

def analyze(tag):
    data=rows(tag,'free_cal')
    assert len({cell(r) for r in data})==len(data)==N*8*3*10
    nt=text_checks(tag,data)
    index={cell(r):r for r in data}
    for r in data:
        k=key(r);ref=index[(*k,'base')]
        assert all(ref[x]==r[x] for x in ('old','new','other_old','other_new','obj','second','order','frame','own'))
        assert all(index[(sp,*k[1:],'base')][f]==r[f] for f in ['order','frame','own'] for sp in AREAS)
        if r['split']=='shop':
            v=index[('plain',*k[1:],'base')]
            assert all(v[f]==r[f] for f in ['old','new','other_old','other_new','obj','second'])
    lookup=check_routes(tag,data)
    grouped=keyed(file(tag,'free_cal'))
    results=stats_of(rows(tag,'free_cal_stats'),'domain','lang','split','mode','metric')
    scored=free_runs(tag,'free_cal')
    out=[];tests=[]
    for sp in AREAS:
        domain='weekday' if sp=='week' else 'color'
        raw=grouped[tag,domain,'en',sp]
        assert set(raw)==set(MODES)
        b={m:records(r) for m,r in raw.items()}
        for m,a in b.items():
            assert len(a['story'])==N
            v=a['robust']-b['base']['robust']
            for lab,x in [('delta_robust',v)]+[(f,a[f]) for f in ['acc','robust','both','local','joint','copy']]:
                if m=='base' and lab=='delta_robust':
                    assert not x.any()
                    continue
                match(x,results[domain,'en',sp,m,lab])
            details=next(r for r in scored if r['mode']==m and r['split']==sp)
            count=int((a['_quad']).sum())
            gain=a['_quad'].astype(int)-b['base']['_quad'].astype(int)
            z=[r for r in data if r['split']==sp and r['mode']==m]
            addresses=[];mass=[]
            if m!='focus':
                for r in z:
                    x=lookup[cell(r)];mass.append(float(x['mass']))
                    ww=float(x['share'])
                    if r['order']!=r['q']:ww=1.-ww
                    addresses.append((1+np.sign(ww-.5))/2)
            out.append(dict(tag=tag,split=sp,mode=m,quads=count,
                            fixed=(gain==1).sum(),lost=(gain==-1).sum(),
                            acc=a['acc'].mean(),robust=a['robust'].mean(),both=a['both'].mean(),
                            local=a['local'].mean(),copy=a['copy'].mean(),strict=details['strict_robust'],
                            first_any=details['any_robust'],invalid=details['n_invalid'],
                            address=np.mean(addresses) if addresses else '',mass=np.mean(mass) if mass else '',**summary(v)))
        for ref in REFS:
            m=PRIMARY
            d=b[m]['robust']-b[ref]['robust']
            g=b[m]['_quad'].astype(int)-b[ref]['_quad'].astype(int)
            lo,hi=ci(d.reshape(-1,8).mean(1))
            tests.append(dict(tag=tag,split=sp,method=m,reference=ref,**summary(d),block_lo=lo,block_hi=hi,
                        fixed=(g==1).sum(),lost=(g==-1).sum(),exact_p=exact_sign(d*4),
                        delta_both=(b[m]['both']-b[ref]['both']).mean(),delta_local=(b[m]['local']-b[ref]['local']).mean()))
    print(tag,'decoded',nt,'unique answers from',len(data),'rows, all hooks and scores cross-checked.')
    return out,tests

if __name__=='__main__':
    scores=[];tests=[]
    for tag in ('g2','q15'):
        a,b=analyze(tag)
        scores+=a;tests+=b
    assert len(tests)==36 and len(scores)==60
    for r,p in zip(tests,holm([x['exact_p'] for x in tests])):r['holm_36']=p
    save('free_cal_summary.csv',scores)
    save('free_cal_tests.csv',tests)
