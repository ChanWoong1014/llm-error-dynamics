"""Descriptive post-hoc split of paired mass and share changes. No new tests."""
import argparse,math
from itertools import product
from statistics import fmean
from stage2_audit import read,save
import rewrite_stats as rw

def run(tag):
    meta={}
    bank,_=rw.parse(tag,'fixed',meta,False)
    key=lambda r:(r['split'],*rw.row(r))
    raw=read(tag+'_rewrite_fixed.csv')
    tr=read(tag+'_rewrite_fixed_trace.csv')
    z={(*key(r),r['mode']):r for r in raw}
    w={key(r):r for r in tr}
    assert len(w)==2048 and len(z)==20480
    output=[]
    for own,peer in product((0,1),repeat=2):
        pairs=[(s,j) for s in range(128) for j,(a,b,q) in enumerate(rw.CASES)
               if (a,b)[q]==own and (a,b)[1-q]==peer]
        assert len(pairs)==256
        for split,other in [('old','new'),('new','old')]:
            stats={};v=[];h=[];m=[];slot=[];apart=[]
            for i,j in pairs:
                r=w[split,i,j];t=w[other,i,j];base=z[split,i,j,'base']
                want=int(base['order'])==int(r['q'])
                assert int(base['own'])==own and meta[i][-2]==int(base['order'])
                mass=float(r['mass']);s=float(r['share'])
                assert math.isclose(math.log(s/(1-s)),float(r['log_ratio']),abs_tol=.001)
                q=s if want else 1-s
                u=float(t['share']) if want else 1-float(t['share'])
                m.append(mass);slot.append(q)
                v.append(mass*q);h.append(mass*(1-q))
                apart.append((mass>float(t['mass']),q>u,mass*(1-q)>float(t['mass'])*(1-u)))
            assert abs(fmean(v)+fmean(h)-fmean(m))<1.e-9
            for mode in rw.FIXED:
                correct=foreign=fix=harm=0
                margin=[]
                for i,j in pairs:
                    r=z[split,i,j,mode]
                    logits=[float(r['logit'+str(b)]) for b in range(4)]
                    choice=logits.index(max(logits))
                    assert choice==int(bank[split,mode][i,j])
                    margin.append(logits[own]-logits[1-own])
                    was=bank[split,'base'][i,j]==own
                    correct+=int(choice==own)
                    fix+=int(choice==own and not was)
                    harm+=int(choice!=own and was)
                    foreign+=int(choice>1)
                stats[mode]=(correct,fix,harm,foreign,fmean(margin))
                assert correct==stats['base'][0]+fix-harm
                output.append(dict(tag=tag,split=split,own=own,other=peer,n=len(pairs),mode=mode,
                  mass=fmean(m),share=fmean(slot),target=fmean(v),distractor=fmean(h),
                  greater_mass=sum(k[0] for k in apart),greater_share=sum(k[1] for k in apart),
                  greater_other=sum(k[2] for k in apart),correct=correct,fix=fix,harm=harm,foreign=foreign,
                  signed_margin=fmean(margin)))
    for (s,m),trial in bank.items():
        assert sum(r['correct'] for r in output if r['split']==s and r['mode']==m)==(trial==rw.Y).sum()
    print('own other split M own-share own-weight other-weight M-higher correct R M M+R U head meanq')
    for r in output:
        if r['mode']!='base':continue
        print(*[r[x] for x in ('own','other','split')],
              *[round(r[x],4) for x in ('mass','share','target','distractor')],r['greater_mass'],
              *[v['correct'] for v in output if all(v[k]==r[k] for k in ('own','other','split'))
                  and v['mode'] in ('base','ratio','mass','pair','rest','head','meanq')])
    return output

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--inspect',choices=rw.FAMILIES)
    args=p.parse_args()
    if args.inspect:run(args.inspect)
    else:save('rewrite_contrast.csv',[r for tag in rw.FAMILIES for r in run(tag)])
