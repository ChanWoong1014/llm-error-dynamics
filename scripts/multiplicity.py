"""Wide multiplicity sensitivity, on the finite inventory in notes/multiplicity.md.
No rescoring or model calls. Decimal arithmetic independently audits the original
step-down values and handles identical p-values as a single level.
"""
from collections import Counter,defaultdict
from decimal import Decimal
from pathlib import Path
import argparse,csv,json,math

D=Path(__file__).resolve().parents[1]/'results'/'stage2'
ONE=Decimal(1)
THRESHOLD=Decimal('0.05')
# (file, raw p, local p, expected scored rows, units for local correction, group size)
SPECS=[
 ('blind_tests','exact_p','holm_p',10,'tag',5),
 ('native_planned','exact_p','holm_p',10,'tag',5),
 ('arc_check','p_two_sided','',8,'',0),
 ('binding_tests','exact_p','holm_p',25,'tag',5),
 ('edge_tests','exact_p','holm_p',7,'',7),
 ('relay_new_tests','exact_p','holm_p',12,'',12),
 ('rule_tests','exact_p','holm_p',18,'tag',6),
 ('preference_tests','exact_p','holm_p',14,'tag',7),
 ('preference_extra','exact_p','holm_48',48,'',48),
 ('writer_tests','p','holm',40,'',40),
 ('source_tests','p','holm24',24,'',24),
 ('order_effects','exact','holm_16',16,'',16),
 ('uniform_tests','p','holm16',16,'',16),
 ('uniform_tests','p_block','holm16_block',16,'',16),
 ('free_cal_tests','exact_p','holm_36',36,'',36),
 ('repair_free_cal_diff','exact','holm_30',30,'',30),
 ('timing_tests','p','holm_18',18,'',18),
 ('korean_tests','p','holm',30,'',30),
 ('assignment_tests','exact_p','holm_p',60,'tag family',6),
 ('q3_wording_early_tests','p','holm7',7,'',7),
 ('carry_tests','p','holm48',48,'',48),
 ('rewrite_tests','p','holm24',24,'',24),
 ('withhold_tests','p','holm40',40,'',40),
 ('decision_mass_tests','p','holm48',48,'',48),
 ('increment_tests','p','holm14',14,'',14),
 ('peer_effect_tests','p','holm4',4,'',4),
 ('site_swap_tests','p','holm10',10,'',10),
 ('role_swap_tests','p','holm8',8,'',8),
]
def correction(vals):
    count=Counter(vals)
    result={};v=Decimal(0);left=len(vals)
    for k in sorted(count):
        assert k.is_finite() and 0<k<=1
        v=min(ONE,max(v,k*left))
        result[k]=v
        left-=count[k]
    assert left==0 and all(result[k]>=k for k in vals)
    return [result[k] for k in vals]

def read(f):
    with (D/(f+'.csv')).open(newline='',encoding='utf-8-sig') as h:
        return list(csv.DictReader(h))

def save(f,rows):
    with (D/(f+'.csv')).open('w',newline='',encoding='utf8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def included(f,key,adj,n,by,size):
    group=defaultdict(list);kept=[]
    for ix,x in enumerate(read(f),1):
        if f=='arc_check' and x['mode']=='base':
            assert Decimal(x[key])==1 and int(x['switches'])==0
            continue
        if f=='order_effects' and x['area']=='reused':
            assert not x[key] and not x[adj]
            continue
        local=Decimal(x[adj]) if adj else ''
        fields=('tag','source','area','split','task','cohort','group','family','k','method','reference','mode','metric','piece','test','comparison','score','contrast')
        meta={z:x[z] for z in fields if z in x}
        row=dict(file=f,probability=key,row=ix,tag=x.get('tag',''),split=x.get('split',x.get('area',x.get('task',''))),
                 method=x.get('method',x.get('comparison',x.get('test',x.get('piece',x.get('mode',''))))),
                 reference=x.get('reference',''),parameters=json.dumps(meta,separators=(',',':')),
                 effect=x.get('mean',''),raw=Decimal(x[key]),family_size=size,local=local)
        group[tuple(x[k] for k in by.split())].append(row)
        kept.append(row)
    assert len(kept)==n,(f,len(kept),n)
    if adj:
        assert all(len(g)==size for g in group.values()),f
        for rs in group.values():
            for row,fresh in zip(rs,correction([r['raw'] for r in rs])):
                assert math.isclose(fresh,row['local'],rel_tol=2e-12),(row,fresh)
    return kept

def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true',help='test available files only without pooling')
    a=p.parse_args()
    assert [int(x*1000) for x in correction([Decimal(v)/1000 for v in (11,2,2,500,900)])]==[33,10,10,1000,1000]
    assert sum(q[3] for q in SPECS)==641
    data={};rows=[]
    for spec in SPECS:
        f,key=spec[:2]
        if a.partial and not (D/(f+'.csv')).exists():continue
        assert (f,key) not in data
        data[f,key]=included(*spec)
        rows+=data[f,key]
    if a.partial:
        print('Checked',len(rows),'raw comparisons and',sum(r['local']!='' for r in rows),
              'local adjustments. Missing sources intentionally not pooled.')
        return
    assert len(rows)==641
    for r,pval in zip(rows,correction([v['raw'] for v in rows])):
        r['wide']=pval
        r['bonferroni']=min(ONE,len(rows)*r['raw'])
        assert pval<=r['bonferroni']
        if r['local']!='':assert pval>=r['local']*Decimal('0.99999999999')
    report=[]
    for (f,k),rs in data.items():
        line=dict(file=f,probability=k,n=len(rs))
        for v in ('raw','local','wide','bonferroni'):
            line[v]=sum(z[v]<THRESHOLD for z in rs) if rs[0][v]!='' else ''
        report.append(line)
    assert len(report)==28
    save('multiplicity_detail',rows);save('multiplicity_by_file',report)
    print('Audited',len(rows),'p-value records, including',sum(r['local']!='' for r in rows),
          'local adjustments. Joint Holm and Bonferroni sensitivity computed.')
if __name__=='__main__':main()
