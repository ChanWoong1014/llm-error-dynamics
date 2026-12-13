"""Minimal verified data for the three intervention switches in the HTML companion."""
from collections import defaultdict
from pathlib import Path
import json
from source_cases import D,RUN,read

def case_key(r,a,b):
    return 8*int(r['story'])+4*int(r[a])+2*int(r[b])+int(r['q'])

def pack_source():
    if not (D/'source_cases.csv').is_file():return {}
    reports=read('source_overlap')
    out={}
    frames={}
    for tag,loc in [('g2',[0,20,18]),('q15',[2,16,7])]:
        assert json.loads((D/f'{tag}_selected.json').read_bytes())['other_top1'][0]==loc[1:]
        assert [r['component'] for r in read(tag+'_writer_dev') if r['selected']=='1']==['mlp'+str(loc[0])]
        data=defaultdict(dict)
        for r in read(tag+'_source'):
            if r['mode'] not in RUN:continue
            ix=case_key(r,'a','b')
            assert r['mode'] not in data[ix]
            data[ix][r['mode']]=r
        answers=[r for r in read('source_cases') if r['tag']==tag and r['unit']=='answer']
        assert len(data)==len(answers)==1024
        rows=[]
        for ix,r in enumerate(answers):
            assert ix==case_key(r,'u','v')
            y=data[ix]
            base=y['base']
            labels=[base[k] for k in ['old','new','other_old','other_new']]
            assert len(set(labels))==4 and all(w.isalpha() and w.isascii() for w in labels)
            nums=[base['obj'],base['second'],*labels,int(base['order']),int(base['own'])]
            assert all(v.isalpha() and v.isascii() for v in nums[:2])
            assert frames.setdefault(ix,nums)==nums
            assert nums[7]==int(r['v' if ix&1 else 'u'])
            own=int(base['order'])^(ix&1)
            assert labels[nums[7]]==r['target']
            codes='';pred='';margin=[];share=[];mass=[]
            for m in RUN:
                v=y[m]
                sc=[float(v['logit'+str(j)]) for j in range(4)]
                c=sc.index(max(sc))
                assert c==int(v['choice']) and abs(sc[1]-sc[0]-float(v['margin']))<.00001
                codes+=str(int(c==nums[7]));pred+=str(c)
                a,b=float(v['first']),float(v['second_weight'])
                assert 0<a+b<=1.00001 and min(a,b)>0
                share.append(round(100*(a,b)[own]/(a+b),5));mass.append(round(100*(a+b),5))
                margin.append(round(sc[1]-sc[0],6))
            assert codes==r['pattern'] and len(pred)==8
            rows.append(dict(pred=pred,ok=codes,gap=round(float(r['gap']),5),native=int(r['native']),
                             margin=margin,share=share,mass=mass))
        n=[sum(int(v['ok'][i]) for v in rows) for i in range(8)]
        counts={}
        for path,idx in [('K',1),('V',2),('R',4),('KV',3)]:
            r,=[r for r in reports if r['tag']==tag and r['path']==path and r['unit']=='answer'
                and r['group']=='fix' and r['subset']=='all']
            subset=[x['ok'] for x in rows if x['ok'][0]=='0' and x['ok'][7]=='1']
            both=sum(y[idx]=='1' and y[7-idx]=='0' for y in subset)
            assert both==int(r['both']) and len(subset)==int(r['count'])
            counts[path]=both
        out[tag]=dict(site=loc,rows=rows,correct=n,overlap=counts)
    return dict(frames=[frames[i] for i in range(1024)],runs=out)
