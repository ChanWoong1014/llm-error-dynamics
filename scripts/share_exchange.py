"""Hold each state's assigned multiset of commands fixed and exchange addressees.

Descriptive only. A bundle uses two neighboring states. The same state always
receives the same assignment, including when it belongs to another bundle.
"""
import argparse
from itertools import product
from common_choice import pairs,states,rows,save
from common_view import pack_grid,ORDER,case

def evaluate(outcomes):
    """Each element gives the number correct, before and after exchange."""
    assert len(outcomes)==4 and all(x in (0,1,2) for row in outcomes for x in row)
    joint=[(int(a==2),int(b==2)) for a,b in outcomes]
    def score(v):return sum(v[i]*v[j] for i,j in pairs)
    before=score([v[0] for v in joint])
    opposite=score([v[1] for v in joint])
    q4=score([sum(v) for v in joint])
    # All 16 choices per story. Share the setting for both incident edges.
    brute=[score([v[k] for v,k in zip(joint,bits,strict=True)]) for bits in product((0,1),repeat=4)]
    assert 4*q4==sum(brute) and (before,opposite)==(brute[0],brute[-1])
    return before,opposite,q4

def inspect(tag,sp,z):
    mapping=z['policy']
    n=len(z['frames'])
    def val(j,exchange):
        nm=mapping[j^exchange]
        return int(z['answers'][j][ORDER.index(nm)])
    def test(j,k):return val(j,k)==states[(j//2)%4][j%2]
    if sp=='binding':
        seen=set()
        for r in rows(tag+'_binding'):
            if r['mode']!='query_reverse':continue
            a,j=case(r)
            assert a==sp and int(r['choice'])==val(j,1),(tag,j)
            seen.add(j)
        assert len(seen)==8*n
    hist=[[0]*3 for _ in range(3)]
    different=original=swap=random4=0
    groups=[[0,0] for _ in range(n)]
    for i in range(n):
        counts=[]
        for j in range(8*i,8*i+8,2):
            a,b=[int(test(j,k))+int(test(j+1,k)) for k in (0,1)]
            same=mapping[j]==mapping[j+1]
            assert not same or a==b
            different+=int(not same)
            hist[a][b]+=1
            counts.append((a,b))
        o,x,q4=evaluate(counts)
        original+=o;swap+=x;random4+=q4
        groups[i]=[o,x]
    lim=z['limits'][max(z['limits'])]
    assert original==lim['target'] and sum(map(sum,hist))==4*n
    # If a state was solved, and every common command failed, switching
    # one assignment must break each answer separately.
    assert lim['witness']<=hist[2][0]<=different
    assert 0<=random4<=16*n
    return dict(tag=tag,split=sp,n=n,total=4*n,different=different,unchanged=4*n-different,
                target=original,swap=swap,random_expectation=random4/4,delta=original-random4/4,
                target_states=sum(hist[2]),both_still=hist[2][2],one_breaks=hist[2][1],
                two_break=hist[2][0],reverse_saves=hist[0][2]+hist[1][2],
                other_common_saves=hist[2][0]-lim['witness'],common_fails=lim['witness'],
                wins=sum(a>b for a,b in groups),losses=sum(a<b for a,b in groups),
                **{'s%d%d'%(a,b):hist[a][b] for a,b in product(range(3),repeat=2)})

def selftest():
    assert evaluate([(2,0)]*4)==(4,0,4)
    assert evaluate([(2,2)]*4)==(4,4,16)
    assert evaluate([(2,0),(0,2),(0,2),(2,0)])==(0,0,4)
    assert evaluate([(2,2),(2,1),(1,2),(1,1)])==(1,1,4)
    for xs in product([(0,0),(2,0),(0,2),(2,2)],repeat=4):evaluate(xs)
    print('Checked all 256 patterns of success across four states.')

def main():
    if not __debug__:raise RuntimeError('Use assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',action='store_true')
    opt=p.parse_args()
    selftest()
    if opt.check:return
    cases=pack_grid()
    results=[inspect(t,s,z) for t,d in cases.items() for s,z in d.items()]
    print('tag task normal exchanged random single-error double-error both-newly-correct')
    for r in results:
        print(*(r[k] for k in ['tag','split','target','swap','random_expectation','one_breaks','two_break','reverse_saves']))
    if not opt.inspect:
        assert len(results)==17
        save('share_exchange',results)

if __name__=='__main__':main()
