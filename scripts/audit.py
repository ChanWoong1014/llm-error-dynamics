"""Independent key-based audit. Uses archived rows only. No model or network needed."""
import csv,sys,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results'
def read(file):
    with (D/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(x,y):
    assert abs(x-y)<1e-7,(x,y)
def dump(name,rows):
    with (D/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def history(table,t,method):
    groups=defaultdict(dict)
    for r in table:
        k=tuple(int(r[x]) for x in ('story','grouped','reverse','order'))
        key=tuple(int(r[x]) for x in ('a','b','q'))
        assert key not in groups[k]
        assert len(set(r[x] for x in ('old','new','other_old','other_new')))==4
        groups[k][key]=int(r['choice' if method=='observed' else method+'_choice'])
    assert len(groups)==384 and all(len(d)==8 for d in groups.values())
    stats=Counter()
    full=np.zeros(48)
    patterns=Counter()
    ids=set()
    for (s,g,f,o),d in groups.items():
        correct=sum(choice==(a,b)[q] for (a,b,q),choice in d.items())
        stats['right']+=correct
        stats['all8']+=int(correct==8)
        stats['seven']+=int(correct==7)
        full[s]+=int(correct==8)/8
        for j in [0,1]:
            def get(x,y,q):
                return d[(x,y,q) if j==0 else (y,x,q)]
            mode=''.join(str(get(x,y,j)) for x in [0,1] for y in [0,1])
            patterns[mode]+=1
            for x in [0,1]:
                a,b=[get(x,y,j) for y in [0,1]]
                own=[get(x,y,1-j) for y in [0,1]]==[0,1]
                local={a,b}=={0,1}
                stats['both']+=own
                stats['local']+=local
                if own and local:
                    ids.add(s)
                    stats['joint']+=1
                    stats['harm' if a==x else 'rescue']+=1
                    stats['toward_new']+=int(a==0)
                    stats['like_or']+=int(mode=='0111')
                    stats['like_and']+=int(mode=='0001')
                    stats['like_copy_bit']+=int(mode=='0101')
                    stats['near_perfect']+=int(correct==7)
    samples=np.random.default_rng(27192).integers(0,48,size=(5000,48))
    lo,hi=np.quantile(full[samples].mean(1),[.025,.975])
    if method=='observed':
        ref={r['metric']:r for r in read(t+'_reversal_stats.csv') if r['scope']=='all'}
        for key in ('both','local','joint','harm','rescue'):
            assert stats[key]==int(ref[key]['events'])
        assert int(ref['conditional']['total'])==stats['both']
        check(float(ref['conditional']['mean']),stats['joint']/stats['both'])
        check(float(ref['acc']['mean']),stats['right']/3072)
    else:
        ref={r['metric']:float(r['mean']) for r in read('q15_projection_stats.csv') if r['method']==method}
        for key in ('both','local','joint'):check(stats[key]/1536,ref[key])
        check(stats['right']/3072,ref['acc'])
    values={k:stats[k] for k in ('right','both','local','joint','harm','rescue','toward_new','like_or',
                                  'like_and','like_copy_bit','near_perfect','seven','all8')}
    return dict(tag=t,method=method,**values,histories_with_joint=len(ids),
                full_rate=full.mean(),lo=lo,hi=hi),patterns

def audit_precision(tag,domain):
    base=read(tag+'_'+domain+'.csv')
    audit=read(tag+'_'+domain+'_precision.csv')
    assert len(base)==len(audit)==3072
    groups=defaultdict(dict)
    for i,(r,a) in enumerate(zip(base,audit)):
        assert int(a['index'])==i and r['choice']==a['original_choice'] and r['free']==a['original_free']
        k=tuple(r[x] for x in ('story','order','q','own','other','ow'))
        groups[k][int(r['iw'])]=(a['original_choice'],a['choice'],a['max_id'])
    assert len(groups)==1536
    counts=[sum(d[0][j]!=d[1][j] for d in groups.values()) for j in range(3)]
    check(counts[0]/1536,next(float(r['mean']) for r in read(tag+'_cross.csv')
                              if r['domain']==domain and r['metric']=='other_word_flip'))
    return dict(tag=tag,domain=domain,original=counts[0],fp32_four=counts[1],fp32_vocab=counts[2],
                four_changes=sum(r['choice']!=r['original_choice'] for r in audit),
                free_changes=sum(r['free']!=r['original_free'] for r in audit))

def audit_control(t):
    rows=read(t+'_control.csv')
    assert len(rows)==4608
    g=defaultdict(dict)
    for r in rows:
        key=tuple(r[k] for k in ('story','grouped','q','qlast','own'))
        g[key][int(r['ix'])]=int(r['choice'])
    assert len(g)==768 and all(len(d)==6 for d in g.values())
    stats={r['metric']:float(r['mean']) for r in read(t+'_control_stats.csv') if r['scope']=='both'}
    for k,tests in [('four_null',[(4,5)]),('four_syn',[(0,1),(2,3)]),('four_polarity',[(0,2),(1,3)])]:
        check(sum(d[a]!=d[b] for a,b in tests for d in g.values())/(len(g)*len(tests)),stats[k])

def main():
    overall=[]; bypattern=[]; precision=[]
    for t in ['q05','q15','s17']:
        for mode in ['base','direct','early','neutral']:
            for i in range(2):
                assert len(read(f'{t}_{i}_{mode}.csv'))==1024
        assert len(read(t+'_grid.csv'))==6144
        assert len(read(t+'_advice.csv'))==600
        assert json.loads((D/f'{t}_model.json').read_text())['files']['model.safetensors']
        audit_control(t)
        for d in ('color','city'):precision.append(audit_precision(t,d))
        base=read(t+'_reversal.csv')
        if t=='q15':
            assert [[r['obj'],r['choice'],r['free']] for r in base[56:60]]==[
                ['chair','0','1'],['plate','0','1'],['chair','1','0'],['plate','1','1']]
        methods=['observed']
        if t=='q15':
            proj=read('q15_projection.csv')
            assert len(proj)==len(base)
            assert all(b['choice']==p['base_choice'] and all(p[k]==b[k] for k in ('a','b','q','story','grouped','reverse','order'))
                       for b,p in zip(base,proj))
            methods+=['base']+[f'L{l}_{k}' for l in [14,21] for k in ['other','own','sign']]
        for m in methods:
            rec,freq=history(base if m=='observed' else proj,t,m)
            overall.append(rec)
            for k,v in sorted(freq.items()):
                bypattern.append(dict(tag=t,method=m,responses='bits_'+k,count=v))
    dump('joint_audit.csv',overall)
    dump('four_states.csv',bypattern)
    dump('precision_audit.csv',precision)
    print('Verified joint events, controls, projection pairs and precision for all models.')
    if '--pdf' in sys.argv:
        from pypdf import PdfReader
        doc=PdfReader(str(ROOT/'output/pdf/research-selection.pdf'))
        texts=[p.extract_text() for p in doc.pages]
        assert len(texts)==11 and all(len(z)>450 and '\ufffd' not in z and '\x00' not in z for z in texts)
        assert '123/1,091' in texts[0] and '-1.43' in texts[6] and '-0.091' in texts[8]
        urls=[a.get_object()['/A']['/URI'] for p in doc.pages for a in p.get('/Annots',[])]
        assert len(urls)>=14 and all(u.startswith('https://') for u in urls)
        print('Verified PDF extraction, signs and links',len(texts),len(urls))
if __name__=='__main__':main()
