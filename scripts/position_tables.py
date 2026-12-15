"""Disaggregate the last-token contrasts and render a single matched example."""
import json
from natural_stats import paths,readmax,rows


def supplement(p):
    a=[]
    for tag in ('g2','q15'):
        if a:a.append(None)
        for kind,label in [('different','다름'),('same','같음')]:
            t=[p.only(p.table('natural_path_terms'),tag=tag,kind=kind,part=n)
               for n in ('residual','verdict','rest_e','other','group_e','all')]
            pre=[] if tag=='g2' else [p.only(p.table('natural_path_terms'),tag=tag,kind=kind,part='prefix')]
            assert abs(sum(float(x['phi']) for x in t[:4]+pre)-float(t[5]['phi']))<1e-8
            vals=[p.fmt(x['phi'],6) for x in t[:4]+pre]
            if tag=='g2':vals+=['--']
            a.append([p.NAMES[tag] if kind=='different' else '',label]+vals+
                     [p.fmt(x['phi'],6) for x in t[4:]]+[t[1]['phi_pos'],t[1]['phi_neg']])
    p.tab('np_condition','ll'+'r'*9,['모델','판정','$X$','$A$','$B$','$O$','$P$','묶음','전체','양','음'],a,
          '두 질문의 판정이 다를 때와 같을 때의 평균 기여.',
          '각 행은 4,608방향이다. 양과 음은 판정 부분 A의 평균 기여가 양수와 음수인 이력 수다. 묶음은 A와 B를 하나로 취급했다.',True)
    v=json.loads((p.D/'g2_role_swap_config.json').read_bytes())['histories'][0]
    assert v['order']==[1,2,3,0] and v['names'][:2]==['ticket','bottle'] and v['colors'][:2]=='12'
    data={(x['status'],x['donor']):x for x in rows('g2_natural_path') if x['story']=='0' and x['q']=='0'}
    assert len(data)==48
    body=[]
    for state in ('0000','0100','1000','1100'):
        r=data[state,'1']
        assert r['pick']=='3' and r['other']=='0'
        z=[float(r['g'+str(j)]) for j in range(16)]
        t=paths(z)
        cells=[]
        for m in ('base','early_a','early_all','own_index','donor_index'):
            index,val=readmax(r,m)
            assert index in (1,2)
            cells.append(p.fmt(val[2]-val[1],2))
        body.append([state,*[p.fmt(z[i],3) for i in [0,2,15]],p.fmt(t['verdict'][0],3),*cells])
    p.tab('np_ticket','l'+'r'*9,['판정','처음','$A$만','모두','$\\phi_A$','기본','앞 판정','앞 전체','4행','1행'],body,
          '첫 이력의 입장권 질문에 병 질문의 정보를 넣은 네 사례.',
          '왼쪽 세 값은 뒤 헤드의 G다. 네 번째 수는 A의 순서 평균 기여다. 나머지 다섯 값은 입장권의 초록 점수에서 파랑 점수를 뺀 값으로 양수면 초록이다. 이 표의 선택은 전부 두 색 중 하나였다.',True)
