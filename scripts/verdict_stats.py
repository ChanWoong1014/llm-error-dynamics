"""Rebuild both decompositions of the early verdict contribution, Python 3.10+."""
import argparse,csv,hashlib,io,json,math,random,sys
from collections import Counter,defaultdict
from itertools import permutations,product
from math import fsum,comb,isfinite
from pathlib import Path
from statistics import fmean
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review_routing import DIR,N,Q,STATES,EDGES,rows,readmax
from natural_stats import terms

STEM='g2_verdict_path'
BANKS=['old','new']
MODES=['base','word','uniform','identity','late_word','late_uniform']
PATHS=['all','a','mass','class','within','direct','mlp']
CONTEXT=[1/(4*comb(3,c.bit_count())) for c in range(8)]
SIZES={'all':192,'different':96,'same':96,'same0':24,'same1':48,'same2':24,'different1':48,'different2':48}


def digest(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True,ensure_ascii=False,allow_nan=False,
                                     separators=(',',':')).encode()).hexdigest()


def old16(z):
    return [z[8*((i&1)+2*(i>>2))+(7 if i&2 else 0)] for i in range(16)]


def split(z):
    assert len(z)==80 and all(map(isfinite,z))
    outer=old16(z)
    a=terms(outer)[1]
    small=[];direct=[];mlp=[]
    for c,w in enumerate(CONTEXT):
        t=z[8*c:8*c+8]
        s,r=z[64+2*c:66+2*c]
        small.append([w*f for f in terms(t)])
        direct.append(.5*w*((t[0]-s)+(r-t[7])))
        mlp.append(.5*w*((t[0]-r)+(s-t[7])))
    m,v,i=map(fsum,zip(*small))
    y,n=fsum(direct),fsum(mlp)
    assert abs(m+v+i-a)<1.e-9 and abs(y+n-a)<1.e-9
    return [z[0]-z[63],a,m,v,i,y,n]


def plain(z):
    # Independently expand all 24 outer orders and 6 within-block orders.
    contrib=[[] for _ in range(5)]
    for outer in permutations((-1,1,2,4)):
        c=sum(outer[:outer.index(-1)])
        for order in permutations((1,2,4)):
            p=c*8
            for i in order:
                contrib[i.bit_length()-1].append(z[p]-z[p+i])
                p+=i
        for j in (0,1):
            v=z[64+c*2+j]
            contrib[3+j].append(z[8*c]-v)
            contrib[4-j].append(v-z[8*c+7])
    return [fmean(x) for x in contrib]


def check():
    rand=random.Random(240113)
    for i in range(120):
        z=[rand.uniform(-8,8) for _ in range(80)]
        a=split(z);b=plain(z);c=split([-x for x in z[63::-1]]+[-x for x in z[79:63:-1]])
        assert max(abs(f-g) for f,g in zip(a[2:],b,strict=True))<1.e-9
        assert max(abs(f-g) for f,g in zip(a,c,strict=True))<1.e-9
    for t in range(3):
        for p in range(2):
            x=[-3.*((i>>t)&1) for i in range(64)]+[-3.*(i%2==p) for i in range(16)]
            assert all(abs(u-v)<1.e-9 for u,v in zip(split(x),[3,3]+[3*(i==t) for i in range(3)]+[3*(i==p) for i in range(2)],strict=True))
    print('Nested orders, two exchange paths, exact sum, single-factor and reversal controls passed.')


def load():
    cfg=json.loads((DIR/(STEM+'_config.json')).read_bytes())
    sig=cfg.pop('signature')
    assert digest(cfg)==sig and cfg['tag']=='g2' and cfg['day']==14 and cfg['seed']==426781
    assert cfg['sites']==[[19,24],[20,18]] and cfg['methods']==MODES
    prev=json.loads((DIR/'g2_natural_path_config.json').read_bytes())
    old=json.loads((DIR/'g2_role_swap_config.json').read_bytes())
    assert cfg['reference']==prev['signature'] and prev['reference']==old['signature']
    assert cfg['banks']['old']==old['histories'] and all(cfg['source'][k]==v for k,v in prev['source'].items())
    banks=cfg['banks']
    nouns=[]
    for bank in BANKS:
        h=banks[bank]
        assert [a['story'] for a in h]==list(N)
        assert Counter(tuple(a['order']) for a in h)==Counter({q:2 for q in permutations(Q)})
        assert set(Counter(tuple(a['frame']) for a in h).values())=={12}
        names=Counter(v for a in h for v in a['names'])
        assert len(names)==12 and set(names.values())=={16}
        nouns.append(set(names))
        assert all(''.join(sorted(a['colors']))=='01234567' for a in h)
        assert all({v for a in h[j:j+3] for v in a['names']}==set(names) for j in range(0,48,3))
    assert nouns[0].isdisjoint(nouns[1])
    end={};links={};qa=defaultdict(list)
    ref={}
    for r in rows('g2_natural_path'):
        s=int(r['story']);x=r['status'];q=int(r['q']);d=int(r['donor'])
        ref[s,x,q,d]=(r['input_sha'],[float(r['g'+str(i)]) for i in range(16)],readmax(r,'base')[0])
    assert len(ref)==9216
    for r in rows(STEM+'_answers'):
        bank=r['bank'];s=int(r['story']);x=r['status'];q=int(r['q'])
        p=bank,s,x,q
        assert s in N and x in STATES and q in Q and p not in end
        h=banks[bank][s]
        i=h['order'].index(q)
        gold=int(h['colors'][2*q+int(x[q])])
        alt=int(h['colors'][2*q+1-int(x[q])])
        y={m:readmax(r,m) for m in MODES}
        g=[readmax(r,key,4)[1] for key in 'gwu']
        if bank=='old':
            a,_,pred=ref[s,x,q,(q+1)%4]
            assert a==r['input_sha']
            qa[bank,'base_replay'].append((1,int(pred!=y['base'][0]),0.,0.))
        if len(set(x))==1:
            assert y['word']==y['uniform'] and y['late_word']==y['late_uniform'] and g[1]==g[2]
        dist={k:v[1][gold]-max(v[1][:gold]+v[1][gold+1:]) for k,v in y.items()}
        end[p]=dict(index=i,distance=dist,sha=r['input_sha'],g=g,choice={k:v[0] for k,v in y.items()},
             margin={k:v[1][gold]-v[1][alt] for k,v in y.items()},gold=gold)
    assert len(end)==6144
    for r in rows(STEM+'_rows'):
        bank=r['bank'];s=int(r['story']);x=r['status'];q=int(r['q']);d=int(r['donor'])
        p=bank,s,x,q,d
        assert p not in links and q!=d and d in Q
        assert r['input_sha']==end[p[:4]]['sha']
        z=[float(r['z'+str(i)]) for i in range(80)]
        if bank=='old':
            h,f,_=ref[s,x,q,d]
            assert h==r['input_sha']
            v=[abs(u-w) for u,w in zip(old16(z),f,strict=True)]
            qa[bank,'previous16'].append((16,sum(a>0 for a in v),fmean(v),max(v)))
        vals=split(z)
        if len(set(x))==1:
            assert all(z[i]==z[i^2] for i in range(64)),(bank,s,x,q,d,'identical token block')
            assert vals[3]==0
        v=[float(r[k]) for k in ['start','finish']]
        assert max(v)<.05 and min(v)>=0
        qa[bank,'ends'].append((2,sum(a>0 for a in v),fmean(v),max(v)))
        links[p]=(vals,z)
    assert len(links)==18432
    cases={}
    for (bank,s,x,q,d),(vals,z) in links.items():
        w=links[bank,s,x,d,q][1]
        v=[abs(z[i]+w[63-i if i<64 else 143-i]) for i in range(80)]
        qa[bank,'reverse'].append((80,sum(a>0 for a in v),fmean(v),max(v)))
        left,right=(end[bank,s,x,k] for k in [q,d])
        i,j=left['index'],right['index']
        diffs=[(a[i]-a[j])-(b[i]-b[j]) for a,b in zip(left['g'],right['g'],strict=True)]
        assert abs(diffs[0]-vals[0])<.20
        cases[bank,s,x,q,d]=vals+diffs
    del links
    seen=set()
    for r in rows(STEM+'_checks'):
        bank=r['bank'];s=int(r['story']);k=int(r['block'],2);name=r['kind']
        p=bank,s,k,name
        assert p not in seen and s in N and k in (0,4,8,12)
        assert name in ['hf','replay','identity'] or (k==0 and name in ('word','uniform','late_word','late_uniform'))
        seen.add(p)
        n=int(r['n']);d=int(r['different']);e=float(r['mean']);a=float(r['peak'])
        assert n==16 and 0<=d<=16 and 0<=e<=a<1
        qa[bank,name].append((n,d,e,a))
    assert len(seen)==1536
    checks=[]
    for (bank,name),v in sorted(qa.items()):
        n=sum(u[0] for u in v)
        checks.append(dict(bank=bank,kind=name,n=n,different=sum(u[1] for u in v),
            mean=fsum(u[0]*u[2] for u in v)/n,peak=max(u[3] for u in v)))
    return end,cases,checks


def summary(end,cases):
    scores=[];by_story=[];jumps=defaultdict(list);set_results=[]
    axes=PATHS+['g_base','g_word','g_uniform']
    for bank in BANKS:
        for s in N:
            successes={};info={};agg=defaultdict(list)
            for x in STATES:
                u=[end[bank,s,x,q] for q in Q]
                for m in MODES:
                    successes[x,m]=all(v['choice'][m]==v['gold'] for v in u)
                for q,d in product(Q,Q):
                    if q==d:continue
                    group='same' if x[q]==x[d] else 'different'
                    size=min(x.count('0'),x.count('1'))
                    for a in ('all',group,group+str(size)):
                        agg[a].append(cases[bank,s,x,q,d])
            assert {k:len(t) for k,t in agg.items()}==SIZES
            for kind,arr in agg.items():
                row=dict(bank=bank,story=s,kind=kind,n=len(arr))
                for key,series in zip(axes,zip(*arr),strict=True):
                    row[key]=fmean(series)
                    row[key+'_abs']=fmean(map(abs,series))
                row['other_two']=row['mass']+row['within']
                row['extra']=row['g_uniform']-row['g_word']
                by_story.append(row)
                jumps[bank,kind].append(row)
            answers=[end[bank,s,x,q] for x,q in product(STATES,Q)]
            for m in MODES:
                z=[r['choice'][m]==r['gold'] for r in answers]
                ok=[successes[x,m] and successes[y,m] for x,y in EDGES]
                info[m]=z,ok
            for base,method in [('base','word'),('base','uniform'),('word','uniform'),
                      ('base','identity'),('identity','late_word'),('identity','late_uniform'),
                      ('late_word','late_uniform')]:
                first,second=info[base],info[method]
                rec=dict(bank=bank,story=s,base=base,method=method)
                for label,pre,post in zip(('answers','edges'),first,second,strict=True):
                    rec[label+'_start']=sum(pre)
                    rec[label+'_end']=sum(post)
                    rec[label+'_gain']=sum(b and not a for a,b in zip(pre,post))
                    rec[label+'_lost']=sum(a and not b for a,b in zip(pre,post))
                    rec[label+'_net']=sum(post)-sum(pre)
                    assert rec[label+'_net']==rec[label+'_gain']-rec[label+'_lost']
                rec['changed']=sum(r['choice'][base]!=r['choice'][method] for r in answers)
                rec['margin']=fmean(r['margin'][method]-r['margin'][base] for r in answers)
                scores.append(rec)
    groups=[]
    for (b,k),pack in jumps.items():
        assert [r['story'] for r in pack]==list(N)
        row=dict(bank=b,kind=k,n=sum(x['n'] for x in pack))
        for key in pack[0]:
            if key in ('bank','story','kind','n'):continue
            series=[v[key] for v in pack]
            row[key]=fmean(series)
            if key.endswith('_abs'):continue
            blocks=[fmean(series[j:j+3]) for j in range(0,48,3)]
            row[key+'_pos']=sum(i>0 for i in series)
            row[key+'_neg']=sum(i<0 for i in series)
            row[key+'_lo']=min(blocks)
            row[key+'_hi']=max(blocks)
        groups.append(row)
    conditions=[]
    for b in BANKS:
        group={r['kind']:r for r in groups if r['bank']==b}
        d=group['different'];s=group['same']
        assert abs(d['a']-d['class']-d['other_two'])<1.e-9
        h=[d['a']<0,d['a']<s['a'],d['class']<0,abs(d['class'])>abs(d['other_two'])]
        conditions.append(dict(bank=b,negative=int(h[0]),more_negative=int(h[1]),between_negative=int(h[2]),
                    against_remainder=int(h[3]),all_met=int(all(h))))
        print(b,'different/same',d['a'],s['a'],'M,C,W,Y,N',*[d[k] for k in PATHS[2:]],'criteria',h)
    blocks=defaultdict(list)
    for r in scores:blocks[r['bank'],r['base'],r['method']].append(r)
    for (b,base,method),recs in blocks.items():
        assert [r['story'] for r in recs]==list(N)
        row=dict(bank=b,base=base,method=method)
        for key in recs[0]:
            if key in ('story','bank','base','method'):continue
            s=[v[key] for v in recs]
            row[key]=sum(s) if key!='margin' else fmean(s)
            if key.endswith('_net'):
                row[key+'_pos']=sum(x>0 for x in s)
                row[key+'_neg']=sum(x<0 for x in s)
        set_results.append(row)
    return dict(terms=groups,conditions=conditions,scores=set_results,term_stories=by_story,score_stories=scores)


def sensitivity(end,scores):
    """Post hoc. No restrictions on the dependence of errors across logits.

    Each mode retains its stored winner at epsilon zero. At positive radii
    equality at the boundary counts in both directions. Distinct computations
    may err differently even when their observed logits agree.
    """
    results=[]
    for ref in scores:
        b=ref['bank'];f=ref['base'];t=ref['method']
        for eps in (.25,.50):
            counts=Counter()
            for s in N:
                policy={}
                for m in (f,t):
                    low=set();high=set();actual=set()
                    for x,q in product(STATES,Q):
                        u=end[b,s,x,q];a=u['distance'][m]
                        if a>2*eps+1.e-12:low.add((x,q))
                        if a>=-2*eps-1.e-12:high.add((x,q))
                        if u['choice'][m]==u['gold']:actual.add((x,q))
                    def edges(items):
                        ok={x for x in STATES if all((x,q) in items for q in Q)}
                        return {(x,y) for x,y in EDGES if x in ok and y in ok}
                    assert low<=actual<=high
                    policy[m]=[(low,actual,high),tuple(edges(i) for i in (low,actual,high))]
                for i,name in enumerate(('answers','edges')):
                    l,c,h=policy[f][i]
                    v,d,w=policy[t][i]
                    assert l<=c<=h and v<=d<=w
                    counts[name+'_gain']+=len(d-c)
                    counts[name+'_lost']+=len(c-d)
                    counts[name+'_certain_gain']+=len(v-h)
                    counts[name+'_certain_lost']+=len(l-w)
                    counts[name+'_low']+=len(v)-len(h)
                    counts[name+'_high']+=len(w)-len(l)
            for name in ('answers','edges'):
                for suffix in ('gain','lost'):
                    k=name+'_'+suffix
                    assert counts[k]==ref[k] and counts[name+'_certain_'+suffix]<=counts[k]
                assert counts[name+'_low']<=ref[name+'_net']<=counts[name+'_high']
            results.append(dict(bank=b,base=f,method=t,eps=eps,**counts))
    assert len(results)==28
    return results


def emit(name,records,verify):
    target=DIR/('verdict_path_'+name+'.csv')
    f=io.StringIO(newline='')
    out=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
    out.writeheader();out.writerows(records)
    blob=f.getvalue().encode()
    if verify:
        assert target.read_bytes().replace(b'\r\n',b'\n')==blob,target
    elif not target.exists() or target.read_bytes()!=blob:
        path=target.with_suffix('.partial')
        path.write_bytes(blob);path.replace(target)


def fixture():
    cases={};end={}
    for b,s,x,q in product(BANKS,N,STATES,Q):
        parity=(s+x.count('1'))%2
        end[b,s,x,q]=dict(choice={m:(0 if 'uniform' in m else parity) for m in MODES},
                           gold=0,margin={m:0. for m in MODES})
        for d in Q:
            if d!=q:
                z=-1 if x[q]!=x[d] else 0
                cases[b,s,x,q,d]=[1,z,0,z,0,z,0,0,0,1]
    out=summary(end,cases)
    for u in end.values():u['distance']={k:(.75 if v==u['gold'] else -.75) for k,v in u['choice'].items()}
    for r in sensitivity(end,out['scores']):
        for name in ('answers','edges'):
            n=name+'_'
            if r['eps']==.25:
                assert r[n+'low']==r[n+'high']==r[n+'gain']-r[n+'lost']
                assert all(r[n+'certain_'+k]==r[n+k] for k in ('gain','lost'))
            else:
                assert r[n+'low']==-r[n+'high']==-(3072 if name=='answers' else 1536)
                assert r[n+'certain_gain']==r[n+'certain_lost']==0
    assert len(out['terms'])==16 and all(v['all_met']==1 for v in out['conditions'])
    assert any(r['answers_gain']==1536 and r['edges_gain']==1536 for r in out['scores'])
    print('Checked both banks of synthetic verdict partitions.')


def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--verify',action='store_true')
    opt=p.parse_args()
    check()
    if opt.check:fixture();return
    end,cases,checks=load()
    out=summary(end,cases)
    out['sensitivity']=sensitivity(end,out['scores'])
    for name,tab in dict(**out,checks=checks).items():emit(name,tab,opt.verify)
    print('Verified',len(end),'questions,',len(cases),'directions and',len(checks),'control rows.')


if __name__=='__main__':main()
