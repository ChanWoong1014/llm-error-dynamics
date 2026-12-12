"""Analyze fully crossed design. All intervals resample whole histories."""
import sys
import numpy as np
from design import write
from analyze import read

def stats(tag,domain):
    grid=domain=='grid'
    rows=read(f'{tag}_{domain}.csv')
    n=48
    # axes: history, object, whether target was named last, target and other status,
    # then header/layout/lexicon (grid) or target and other vocabulary (mixed).
    shape=(n,2,2,2,2)+((2,2,2) if grid else (2,2))
    inds=[]
    for r in rows:
        s,q,o,own,other,ow,iw,h,l=[int(r[k]) for k in ['story','q','order','own','other','ow','iw','header','layout']]
        inds.append((s,q,int(q!=o),own,other)+((h,l,ow) if grid else (ow,iw)))
    assert len(set(inds))==len(rows)==np.prod(shape)
    def arr(k):
        a=np.full(shape,np.nan)
        for r,idx in zip(rows,inds):
            if r[k]!='':a[idx]=float(r[k])
        return a
    out=[]; draws={}
    def add(name,vals):
        m=len(vals)
        if m not in draws:draws[m]=np.random.default_rng(7132).integers(0,m,(5000,m))
        h=vals.reshape(m,-1).mean(1)
        assert np.isfinite(h).all()
        lo,hi=np.quantile(h[draws[m]].mean(1),[.025,.975])
        out.append(dict(tag=tag,domain=domain,metric=name,n_story=m,mean=h.mean(),lo=lo,hi=hi))
    choice=arr('choice')
    ok=(choice==arr('own')).astype(float)
    free=arr('free')
    margin=arr('margin')
    if grid:
        for key,measure in [('acc',ok),('free',free),('signed_margin',margin*(2*arr('own')-1))]:
            for h in (0,1):
                for l in (0,1):
                    for w in (0,1):
                        add(f'{key}_{h}{l}{w}',measure[...,h,l,w])
            add(key+'_header',measure[...,1,:,:]-measure[...,0,:,:])
            add(key+'_layout',measure[...,1,:]-measure[...,0,:])
            add(key+'_lex',measure[...,1]-measure[...,0])
            add(key+'_all',measure[...,1,1,1]-measure[...,0,0,0])
        return out
    for key,x in [('acc',ok),('free',free),('signed_margin',margin*(2*arr('own')-1))]:
        for a,b in [(0,0),(0,1),(1,0),(1,1)]:
            add(f'{key}_{a}{b}',x[...,a,b])
        add(key+'_own_word',x[...,1,:]-x[...,0,:])
        add(key+'_other_word',x[...,1]-x[...,0])
        add(key+'_own_word_cancel',x[:,:,:,0,:,1,:]-x[:,:,:,0,:,0,:])
        add(key+'_own_word_keep',x[:,:,:,1,:,1,:]-x[:,:,:,1,:,0,:])
        add(key+'_other_word_cancel',x[:,:,:,:,0,:,1]-x[:,:,:,:,0,:,0])
        add(key+'_other_word_keep',x[:,:,:,:,1,:,1]-x[:,:,:,:,1,:,0])
    add('own_word_flip',choice[...,1,:]!=choice[...,0,:])
    add('other_word_flip',choice[...,1]!=choice[...,0])
    add('other_word_net',ok[...,1]-ok[...,0])
    add('other_word_harm',ok[...,1]<ok[...,0])
    add('other_word_rescue',ok[...,1]>ok[...,0])
    add('other_word_flip_last',choice[:,:,0,...,1]!=choice[:,:,0,...,0])
    add('other_word_flip_first',choice[:,:,1,...,1]!=choice[:,:,1,...,0])
    add('other_word_flip_local',((choice[...,1]!=choice[...,0])&(choice[...,1]<2)&(choice[...,0]<2)))
    add('other_word_binary_flip',margin[...,1]*margin[...,0]<0)
    add('other_word_absolute',abs(margin[...,1]-margin[...,0]))
    add('copy',choice>=2)
    for w in [0,1]:
        x=margin[...,w,w]
        add(f'status_self_{w}',x[:,:,:,1,:]-x[:,:,:,0,:])
        add(f'status_other_{w}',x[...,1]-x[...,0])
    if domain=='color':
        for k in rows[0]:
            if not k.endswith('_choice'):continue
            name=k.split('_')[0]
            # Exchange the last mention across two expressions with the SAME meaning.
            sw=arr(k)[:24]
            assert np.isfinite(sw).all()
            switch=(sw==arr('own')[:24]).astype(float)-ok[:24]
            swm=arr(name+'_margin')[:24]-margin[:24]
            for relation,ix in [('own',1),('other',0)]:
                # Slice receiver (original 'keep/cancel') before patch, donor is 'accepted/rejected'.
                def directed(t,w):
                    part=t[:,:,ix]
                    return part[...,w,:] if ix==1 else part[...,w]
                for w in (0,1):
                    add(f'{name}_{relation}_gain_{w}',directed(switch,w))
                    add(f'{name}_{relation}_flip_{w}',directed(sw!=choice[:24],w))
                    add(f'{name}_{relation}_abs_{w}',abs(directed(swm,w)))
            if name=='L0':
                assert np.array_equal(sw[:,:,1],choice[:24,:,1,...,::-1,:])
                assert np.array_equal(sw[:,:,0],choice[:24,:,0,...,::-1])
    return out

if __name__=='__main__':
    for tag in sys.argv[1:]:
        out=[]
        for domain in ('grid','color','city'):
            rows=stats(tag,domain)
            out+=rows
            print(tag,domain, ' '.join(f"{x['metric']}={x['mean']:.3f}" for x in rows if x['metric'].startswith('acc_') or x['metric'] in {'copy','own_word_flip','other_word_flip','other_word_flip_local'}))
        write(tag+'_cross.csv',out)
