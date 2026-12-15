"""Score response to a value change at two keys on each fixed receiving input.

All calculations can be repeated with Python 3.10+ and the word-cross archive
alone. --verify is read-only. The design is recorded in notes/word_cross.md.
"""
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
from math import exp, isfinite
from pathlib import Path
from statistics import fmean
import argparse, csv, hashlib, io, json

D=Path(__file__).resolve().parents[1]/'results'/'stage2'
CODES=['ar','ad','pr','pd']
LEX=dict(ar=('accepted','rejected'),ad=('accepted','denied'),pr=('approved','rejected'),pd=('approved','denied'))
EPS={'g2':.25,'q15':.06}
HEADS={'g2':[[19,24],[20,18]],'q15':[[14,6],[16,7]]}
STATES=[format(i,'04b') for i in range(16)]
Q=range(4)
S=range(48)
BASE='n000'
MODES=[BASE,'u00','c00']
SCORES=[BASE,'n001','n110','n111','u00','c00']
NOUNS='vase kettle pillow curtain scarf glove candle helmet blanket towel scooter napkin'.split()
TABLES=('terms','episodes','answers','links','factor','audit')

def csvrows(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False,
                           allow_nan=False,separators=(',',':')).encode('utf8')).hexdigest()

def config(tag,label,name):
    data=json.loads((D/(name+'_config.json')).read_bytes())
    sha=data.pop('signature');files=data.pop('files')
    assert sha==digest(data)
    assert (data['tag'],data['code'],data['day'],data['seed'],data['batch'])==(tag,label,14,602631,16)
    assert data['sites']==HEADS[tag] and data['kept']==SCORES and tuple(data['levels'])==LEX[label]
    assert set(files)=={name+'.csv',name+'_checks.csv'}
    for k,v in files.items():
        assert hashlib.sha256((D/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==v,(k,'file changed')
    h=data['histories'];assert len(h)==48 and len(sha)==64
    assert Counter(n for a in h for n in a['names'])==Counter({v:16 for v in NOUNS})
    assert Counter(a['order'] for a in h)==Counter({''.join(m):2 for m in permutations('0123')})
    assert Counter(a['frame'] for a in h)==Counter({t:12 for t in ('00','01','10','11')})
    parts=set()
    for s,a in enumerate(h):
        assert a['story']==s and len(set(a['names']))==4 and sorted(a['colors'])==list('01234567')
        obj=[(n,a['colors'][2*i:2*i+2]) for i,n in enumerate(a['names'])]
        parts.update(tuple(sorted(k)) for k in combinations(obj,2))
    assert len(parts)==288
    return data

def flip(x,j):
    return x[:j]+str(1-int(x[j]))+x[j+1:]

def decision(v):return v.index(max(v))

def distance(z,i):
    return z[i]-max(z[:i]+z[i+1:])

def hit(left,right,old,new,eps):
    """R-value should predict old and A-value should predict new, at the same K."""
    p,q=decision(left),decision(right)
    yes=int((p,q)==(old,new))
    rev=int((p,q)==(new,old))
    margin=min(distance(left,old),distance(right,new))
    guaranteed=int(margin>2*eps+1.e-12)
    possible=int(margin>=-2*eps-1.e-12)
    assert guaranteed<=yes<=possible and yes+rev<=1
    gain=(right[new]-right[old])-(left[new]-left[old])
    return yes,guaranteed,possible,rev,gain,int(p not in (old,new) or q not in (old,new))

def direction(z,peer):
    # n[total][share][value] uses the receiver for 0, opposite donor for 1.
    return ((z['n000'],z['n001'],z['n110'],z['n111']) if peer=='0' else
            (z['n111'],z['n110'],z['n001'],z['n000']))

def percentile(seq):
    """Endpoints of the empirical bootstrap using integer multiplicities."""
    count=Counter(seq);n=len(seq)
    if not n:raise ValueError('No histories')
    hist={0:1}
    for _ in range(n):
        step=defaultdict(int)
        for val,freq in count.items():
            for s,m in hist.items():step[s+val]+=m*freq
        hist=step
    total=n**n
    assert sum(hist.values())==total
    cumulative=0;out=[]
    for s in sorted(hist):
        cumulative+=hist[s]
        while len(out)<2 and 40*cumulative>=(1,39)[len(out)]*total:out.append(s)
    assert len(out)==2
    return out

def read_bank(tag,label,conf):
    name=tag+'_word_cross_'+label
    token={};data={};features={};native={};errors=Counter()
    for r in csvrows(name):
        s,x,q,j=int(r['story']),r['status'],int(r['q']),int(r['peer'])
        key=(s,x,q,j)
        assert key not in data and s in S and x in STATES and q in Q and j in Q and j!=q
        h=conf['histories'][s]
        assert r['tag']==tag and h['colors']==r['colors'] and r['order']==h['order']
        assert r['source']==flip(x,j) and h['order'][int(r['loc'])]==str(j)
        digest_id=r['input_sha']
        assert int(r['early']) in Q and len(digest_id)==24
        k=(s,q,x)
        assert token.setdefault(k,digest_id)==digest_id
        p,alt,m,mt,u,v,d=[float(r[t]) for t in 'p pk mass massk share sharek logchange'.split()]
        assert 0<p<=m<1 and 0<alt<=mt<1 and 0<u<=1 and 0<v<=1
        rate=exp(d);den=1-p+p*rate
        gap=max(abs(p*rate/den-alt),abs((1-m)/den-(1-mt)),abs(p-u*m),abs(alt-v*mt))
        assert gap<5.e-6
        errors['formula']=max(errors['formula'],gap)
        for name_,tol in [('vector',.002),('soft',.00002),('identity',.0002),('rounding',1.)]:
            diff=float(r[name_]);assert 0<=diff<tol
            errors[name_]=max(errors[name_],diff)
        z={mode:tuple(float(r[mode+str(i)]) for i in range(8)) for mode in SCORES}
        assert all(isfinite(v) for a in z.values() for v in a)
        origin=tuple(z[t] for t in MODES)+(int(r['early']),)
        assert native.setdefault(k,origin)==origin
        data[key]=z
        features[key]=(p,alt) if x[j]=='0' else (alt,p)
    assert len(token)==len(set(token.values()))==3072 and len(data)==9216
    sha=digest(sorted((*k,v) for k,v in token.items()))
    return data,features,errors,sha

def control(tag,label,err,sha):
    name=tag+'_word_cross_'+label
    checks=defaultdict(list);seen=set()
    for r in csvrows(name+'_checks'):
        k=(int(r['story']),int(r['q']),r['variant'])
        s,q,v=k
        assert r['tag']==tag and s in S and q in Q and k not in seen and int(r['n'])==16
        seen.add(k)
        group='same' if v in ['same_'+str(i) for i in Q] else v
        if group not in ('prefill','same'):assert q==s%4
        assert 0<=int(r['different'])<=16 and 0<=float(r['mean'])<=float(r['peak'])
        checks[group].append(r)
    lengths=dict(prefill=192,same=768,n111=48,u11=48,c11=48,head=48)
    assert {k:len(v) for k,v in checks.items()}==lengths
    out=[]
    for k in lengths:
        seq=checks[k]
        out.append(dict(tag=tag,code=label,control=k,n=len(seq)*16,
                        changed=sum(int(r['different']) for r in seq),
                        peak=max(float(r['peak']) for r in seq),token_sha=sha,
                        **{field:err[field] for field in ['formula','vector','soft','identity','rounding']}))
    return out

def by_story(tag,code,bank,meta,feature,own):
    unit=[]
    simple='fr fa rev_r rev_a r_only a_only both other_r other_a lower upper'.split()
    continuous='mass_r mass_a v_r v_a interaction'.split()
    for s in S:
        colors=meta[s]['colors']
        acc=Counter()
        for x,q,j in product(STATES,Q,Q):
            if q==j or int(x[q])!=own:continue
            key=s,x,q,j;z=bank[key]
            old,new=map(int,colors[2*q:2*q+2])
            rr,ra,ar,aa=direction(z,x[j])
            r,rlo,rhi,rev_r,gain_r,third_r=hit(rr,ra,old,new,EPS[tag])
            a,alo,ahi,rev_a,gain_a,third_a=hit(ar,aa,old,new,EPS[tag])
            assert (rr if x[j]=='0' else aa)==z[BASE]
            wr,wa=feature[key]
            acc.update(n=1,fr=r,fa=a,rev_r=rev_r,rev_a=rev_a,r_only=r*(1-a),a_only=a*(1-r),
                       both=r*a,other_r=third_r,other_a=third_a,lower=rlo-ahi,upper=rhi-alo,
                       mass_r=wr,mass_a=wa,v_r=gain_r,v_a=gain_a,interaction=gain_r-gain_a)
        assert acc['n']==96
        diff=acc['fr']-acc['fa']
        assert acc['r_only']-acc['a_only']==diff and acc['lower']<=diff<=acc['upper']
        unit.append(dict(tag=tag,code=code,own=own,story=s,n=acc['n'],diff=diff,
                         **{k:acc[k] for k in simple},**{k:acc[k]/96 for k in continuous}))
    ds=[u['diff'] for u in unit]
    a,b=percentile(ds)
    term=dict(tag=tag,code=code,own=own,n=4608,diff=sum(ds),low=a,high=b,
              up=sum(x>0 for x in ds),tie=ds.count(0),down=sum(x<0 for x in ds),
              **{k:sum(v[k] for v in unit) for k in simple},
              **{k:fmean(v[k] for v in unit) for k in continuous})
    assert abs(term['v_r']-term['v_a']-term['interaction'])<1.e-8
    return unit,term


def follow(tag,code,bank,meta,own):
    counts=Counter()
    for s in S:
        for x,q,j in product(STATES,Q,Q):
            if j==q or int(x[q])!=own or x[j]!='0':continue
            colors=meta[s]['colors'];old,new=map(int,colors[2*q:2*q+2])
            l,r=bank[s,x,q,j],bank[s,flip(x,j),q,j]
            counts['total']+=1
            if (decision(l[BASE]),decision(r[BASE]))!=(old,new):continue
            counts['follow']+=1
            w,g=(l,r) if own else (r,l)
            gold,wrong=(new,old) if own else (old,new)
            def solve(m):return int(decision(g[m])==decision(w[m])==gold)
            counts.update(uniform=solve('u00'),carry=solve('c00'))
            def acts(z,target):
                return [int(decision(z[m])==target) for m in ['n110','n001','n111']]
            k,v,joint=acts(w,gold);p,t,rev=acts(g,wrong)
            counts.update(key_fix=k,value_fix=v,joint_fix=joint,need_fix=joint*(1-k)*(1-v),
                          key_copy=p,value_copy=t,joint_copy=rev,need_copy=rev*(1-p)*(1-t),
                          value_not_joint=v*(1-joint),two=joint*rev,
                          two_uniform=joint*rev*solve('u00'),two_carry=joint*rev*solve('c00'),
                          two_value_fix=joint*rev*v,two_need_copy=joint*rev*(1-p)*(1-t))
    assert counts['total']==2304
    fields=('total follow uniform carry key_fix value_fix joint_fix need_fix key_copy value_copy '
            'joint_copy need_copy value_not_joint two two_uniform two_carry two_value_fix two_need_copy').split()
    return dict(tag=tag,code=code,own=own,**{k:counts[k] for k in fields})


def edits(tag,code,bank,meta):
    correct={m:set() for m in MODES}
    full={m:set() for m in MODES}
    edges={m:set() for m in MODES}
    for s in S:
        for x in STATES:
            for q in Q:
                p=(q+1)%4
                v=bank[s,x,q,p]
                gold=int(meta[s]['colors'][2*q+int(x[q])])
                for m in MODES:
                    if decision(v[m])==gold:correct[m].add((s,x,q))
            for m in MODES:
                if all((s,x,q) in correct[m] for q in Q):full[m].add((s,x))
    output=[]
    for m in MODES:
        edges[m]={(s,x,j) for s,x in full[m] for j in Q if x[j]=='0' and (s,flip(x,j)) in full[m]}
        output.append(dict(tag=tag,code=code,method=m,n=1536,correct=len(correct[m]),
            states=len(full[m]),edits=len(edges[m]),fixed=len(edges[m]-edges[BASE]),lost=len(edges[BASE]-edges[m]),
            complete=sum(all((s,x) in full[m] for x in STATES) for s in S)))
    return output


def factorial(tag,own,records):
    """One contrast per 48 corresponding histories, not 192 observations."""
    names=('diff','fr','fa','mass_r','mass_a','v_r','v_a','interaction')
    v={(r['story'],r['code']):r for r in records if r['own']==own and r['tag']==tag}
    assert len(v)==48*4
    out=[]
    for k in names:
        def contrast(s):
            ar,ad,pr,pd=(v[s,c][k] for c in CODES)
            x=(pr-ar+pd-ad)/2
            y=(ad-ar+pd-pr)/2
            z=(pd-pr)-(ad-ar)
            assert abs(x+y-pd+ar)<1.e-9
            return x,y,z
        grouped=list(zip(*(contrast(s) for s in S),strict=True))
        scale=1/96 if k in ('fr','fa','diff') else 1
        for name,vals in zip(('approved_minus_accepted','denied_minus_rejected','interaction'),grouped,strict=True):
            out.append(dict(tag=tag,own=own,metric=k,contrast=name,mean=fmean(vals)*scale,
                            up=sum(x>0 for x in vals),tie=vals.count(0),down=sum(x<0 for x in vals)))
    return out


def synthetic():
    # Two receiver encodings must map to the same four cells.
    z=[(4.,1.,0.),(1.,4.,2.),(2.,3.,0.),(1.,5.,0.)]
    for peer,a in zip('01',(z,z[::-1])):
        assert direction(dict(zip(SCORES[:4],a)),peer)==tuple(z)
    assert hit(z[0],z[1],0,1,.25)==(1,1,1,0,6.,0)
    assert hit(z[1],z[0],0,1,.25)==(0,0,0,1,-6.,0)
    assert hit(z[2],z[3],0,1,.25)[:3]==(0,0,0)
    assert hit((1.1,1.,1.),z[1],0,1,.25)[:3]==(1,0,1)
    assert hit((1.,1.,1.),z[1],0,1,.25)[:3]==(1,0,1)
    assert hit((.8,1.,0.),z[1],0,1,.25)[:3]==(0,0,1)
    assert hit((.5,1.,0.),z[1],0,1,.25)[:3]==(0,0,1)
    assert hit((1.5,1.,0.),z[1],0,1,.25)[:3]==(1,0,1)
    for x in [[1,2,-3,0],[4,4,3],[-3,-3],[0],[0,1,2,3,4]]:
        a=sorted(map(sum,product(x,repeat=len(x))))
        assert percentile(x)==[a[(len(a)*t-1)//40] for t in (1,39)]
    # Perfect, all wrong, and always choosing one specific candidate.
    def peak(j):return tuple(float(i==j) for i in range(8))
    data={}
    for s,x,q,j in product(S,STATES,Q,Q):
        if j==q:continue
        g=2*q+int(x[q])
        data[s,x,q,j]={BASE:peak(g),'u00':peak(g^1),'c00':peak(1)}
    ans=edits('test','ar',data,[dict(colors='01234567')]*48)
    assert [x['correct'] for x in ans]==[3072,0,384]
    assert [x['edits'] for x in ans]==[1536,0,0]
    print('Key orientation, direction, ties, interval endpoints and eight-answer scoring passed.')


def write(name,rows,verify):
    path=D/('word_cross_'+name+'.csv')
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    b=f.getvalue().encode('utf8')
    if verify:assert path.read_bytes().replace(b'\r\n',b'\n')==b,name
    else:
        tmp=path.with_suffix('.part');tmp.write_bytes(b);tmp.replace(path)


def main():
    if not __debug__:raise RuntimeError('Assertions are required.')
    p=argparse.ArgumentParser(description=__doc__)
    opt=p.add_mutually_exclusive_group()
    opt.add_argument('--check',action='store_true')
    opt.add_argument('--verify',action='store_true')
    a=p.parse_args()
    synthetic()
    if a.check:return
    out={k:[] for k in TABLES}
    history=None
    hashes={(r['tag'],r['code']):r['token_sha'] for r in csvrows('word_cross_tokens')}
    assert len(hashes)==8
    for tag in EPS:
        for code in CODES:
            c=config(tag,code,tag+'_word_cross_'+code)
            if history is None:history=c['histories']
            else:assert c['histories']==history
            bank,features,err,sha=read_bank(tag,code,c)
            assert hashes[tag,code]==sha
            out['audit'].extend(control(tag,code,err,sha))
            out['answers'].extend(edits(tag,code,bank,history))
            for x in (1,0):
                records,term=by_story(tag,code,bank,history,features,x)
                out['terms'].append(term);out['episodes'].extend(records)
                out['links'].append(follow(tag,code,bank,history,x))
                print(tag,code,x,'R/A',term['fr'],term['fa'],'contrast',term['diff'],
                      'empirical interval',term['low'],term['high'],'bounds',term['lower'],term['upper'])
            del bank,features
        for own in (1,0):out['factor'].extend(factorial(tag,own,out['episodes']))
    assert [len(out[k]) for k in TABLES]==[16,768,24,16,96,48]
    for key,values in out.items():write(key,values,a.verify)


if __name__=='__main__':main()
