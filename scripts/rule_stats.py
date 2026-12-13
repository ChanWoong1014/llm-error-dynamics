"""Validate factorial writer/readout traces, plane controls and locked contrasts."""
import argparse,json
from collections import defaultdict
import numpy as np
from stage2_audit import D,keyed,records,ci,exact_sign,holm,save
from study_audit import file,rows,group,v,summary,by_story,close

FRAMES=[n+'_'+s for n in ['word','syn','code'] for s in ['change','keep']]
def analyze(t):
    d=json.loads((D/f'{t}_rule_axis.json').read_bytes())
    assert d['split']=='dev' and d['seed']==956312
    ax={k:np.array(x) for k,x in d['axes'].items()}
    noise=np.array(d['random']);a=ax['word_change'];b=ax['word_keep']
    close([np.linalg.norm(x) for x in ax.values()],1.)
    close(ax['common'],(a+b)/np.linalg.norm(a+b),1.e-4)
    close(ax['literal'],(a-b)/np.linalg.norm(a-b),1.e-4)
    close(noise@np.stack([a,b],1),0.)
    close(np.linalg.norm(noise,axis=1),1.)
    raw=group(rows(t,'rule_cross'),'split')
    placebo=group(rows(t,'rule_random'),'split')
    actual=keyed(file(t,'rules'))
    assert set(raw)==set(placebo)==set(FRAMES)
    summary_rows=[];transfer=[];draws=[];tests=[];effect=[];cross=[]
    for name in FRAMES:
        x=raw[name];y=placebo[name]
        def key(r):return tuple(int(r[k]) for k in ['story','a','b','q'])
        x.sort(key=key);y.sort(key=key)
        assert len(x)==len(y)==96*8 and list(map(key,x))==list(map(key,y))
        assert np.all(v(x,'plane_norm')<=v(x,'delta_norm')+.00001)
        close(v(x,'scale'),v(x,'atten')*v(x,'v_norm'))
        methods=actual[t,'policy','en',name]
        scores={m:records(z) for m,z in methods.items()}
        assert len(scores)==10
        for m,z in scores.items():
            assert len(z['story'])==96
            delta=z['robust']-scores['base']['robust']
            summary_rows.append(dict(tag=t,split=name,mode=m,acc=z['acc'].mean(),robust=z['robust'].mean(),
                                    local=z['local'].mean(),both=z['both'].mean(),**summary(delta)))
        if name.startswith('word_'):
            for alt in ['original','base','residual']:
                delta=scores['plane']['robust']-scores[alt]['robust']
                lo,hi=ci(delta.reshape(-1,8).mean(1))
                tests.append(dict(tag=t,split=name,method='plane',reference=alt,**summary(delta),
                                  block_lo=lo,block_hi=hi,exact_p=exact_sign(4*delta),holm_p=''))
        focus=scores['focus']['acc'].mean()
        own=v(x,'own_head').mean()
        for src in FRAMES:
            w=v(x,src);fixed=v(x,'fixed_'+src);cos=v(x,'cos_'+src)
            assert np.abs(cos).max()<=1.00001
            if src==name:close(cos,1.)
            r=by_story(x,w);cs=by_story(x,cos);f=by_story(x,fixed)
            l,h=ci(f)
            transfer.append(dict(tag=t,receiver=name,sender=src,focus=focus,own=own,
                                  eligible=int(focus>=.80 and own>0),cos=cs.mean(),fixed=f.mean(),fixed_lo=l,
                                  fixed_hi=h,**summary(r)))
        for field in ['original','own_head','atten','scale','v_norm','plane_norm','delta_norm']:
            effect.append(dict(tag=t,receiver=name,metric=field,**summary(by_story(x,v(x,field)))))
        effect.append(dict(tag=t,receiver=name,metric='same_source_numerical_check',
                           **summary(by_story(x,abs(v(x,name)-v(x,'original'))))))
        for i in range(24):
            pred=defaultdict(dict)
            for item in y:
                s,a0,b0,q=key(item)
                pred[s][a0,b0,q]=(int(item['r'+str(i)]),None,None,'')
            z=records(pred)
            draws.append(dict(tag=t,split=name,draw=i,acc=z['acc'].mean(),robust=z['robust'].mean(),
                              local=z['local'].mean(),both=z['both'].mean()))
    for r,p in zip(tests,holm([r['exact_p'] for r in tests])):r['holm_p']=p
    assert len(tests)==6
    for name in ('word','syn','code'):
        plus,minus=name+'_change',name+'_keep'
        x,y=raw[plus],raw[minus]
        assert list(map(key,x))==list(map(key,y))
        close(v(x,'cos_'+minus),v(y,'cos_'+plus))
        A,B,C,E=[by_story(z,v(z,'fixed_'+f)) for z,f in [(x,plus),(x,minus),(y,plus),(y,minus)]]
        # Recipient rows x source columns. Within each pair, the input is the
        # same story and the two donor norms and attention factors are held fixed.
        for k,vec in [('writer_change',A-B),('writer_keep',E-C),('reader_change',A-C),('reader_keep',E-B),
                      ('diagonal_contrast',(A+E-B-C)/2),('mean',(A+B+C+E)/4)]:
            cross.append(dict(tag=t,form=name,metric=k,**summary(vec)))
    geometry=[dict(tag=t,change_keep_cos=a@b,change_original_cos=a@ax['original'],keep_original_cos=b@ax['original'],
                   sum_norm=np.linalg.norm(a+b),diff_norm=np.linalg.norm(a-b),reference_norm=d['length'])]
    return summary_rows,tests,transfer,effect,draws,cross,geometry

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tags',nargs='+',default=['g2','k21','q15'])
    result=[analyze(t) for t in p.parse_args().tags]
    for name,values in zip(['summary','tests','transfer','effects','controls','contrasts','geometry'],zip(*result)):
        out=sum(values,[]);save('rule_'+name+'.csv',out);print(name,len(out))
