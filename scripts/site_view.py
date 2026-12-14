"""Pack exact factorial cells, independently mapped from receiver-relative names.

All stored deltas and the eight-way argmax are checked against the primary
summary. The full eight-valued logits remain in the original raw CSV files.
"""
from itertools import product
from collections import Counter
from stage2_audit import D,read

def pack_sites(words):
    if not (D/'site_swap_tests.csv').exists():return None
    from site_swap_stats import read_run
    assert words and len(words['stories']['new'])==48
    refs={(r['tag'],r['method'],r['group']):r for r in read('site_swap_summary.csv')}
    runs={};groups=['held_yes','held_no','self'];ops=['native','uniform','carry']
    for tag in ('g2','q15'):
        items,_,layouts,_,_=read_run(tag)
        out=[];checks={(m,g):Counter() for m,g in product(ops,groups)}
        for s,q,v,j in product(range(48),range(4),range(16),range(4)):
            h=format(v,'04b');at=int(h[j]);rank=int(h[q])
            target=groups[2] if j==q else groups[0] if rank else groups[1]
            f,y,c=items[s,q,h,j]
            assert items[s,q,f['source'],j][0]['source']==h
            assert len(out)==((s*4+q)*16+v)*4+j
            assert list(layouts[s])==words['stories']['new'][s][1::-1]
            early=int(f['early'])
            assert early in range(4)
            # Native key replacement changes global mass AND within-pool share.
            weights=[float(f[k]) for k in ('p','pk','mass','massk')]
            if at:weights=weights[1::-1]+weights[3:1:-1]
            chosen=int(f['loc'])==early
            answers=[];scores=[]
            for name in ops:
                letters=['n000','n001','n110','n111'] if name=='native' else [name[0]+suf for suf in ('00','01','10','11')]
                # R and A are absolute conditions. A recipient uses the reverse code order.
                if at:letters.reverse()
                four=[y[key] for key in letters]
                rr,ra,ar,aa=four
                answers.extend(str(c[key]) for key in letters)
                scores.extend(round(float(a),6) for a in four)
                r=checks[name,target];r['n']+=1
                r['h']+=ra-rr-aa+ar;r['joint']+=aa-rr
                r['chosen']+=int(chosen);r['flips']+=int(c[letters[0]]!=c[letters[-1]])
                for side,k in enumerate(['p_r','p_a']):
                    r[k]+=weights[side] if name=='native' else weights[2+side]*(.25 if name=='uniform' else int(chosen))
            assert len(answers)==len(scores)==12
            out.append([early,*[round(w,9) for w in weights],''.join(answers),*scores])
        summary={}
        for (m,g),seen in checks.items():
            ref=refs[tag,m,g]
            assert all(seen[k]==int(ref[k]) for k in ['chosen','flips','n'])
            assert all(abs(seen[k]/seen['n']-float(ref[k]))<1e-8 for k in ['h','joint','p_r','p_a'])
            summary[m+'_'+g]={k:int(ref[k]) for k in ['n','flips','input_diff','copied','only_patch','chosen']}
            summary[m+'_'+g].update({k:round(float(ref[k]),7) for k in ['h','joint','p_r','p_a','vr','va','native']})
        assert len(out)==12288
        runs[tag]=dict(data=out,summary=summary)
    return runs
