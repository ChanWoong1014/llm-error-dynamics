"""Post hoc robustness tables for the matched one-slot interventions."""

def margin(p):
    counts=p.table('site_margin_counts')
    effects=p.table('site_margin_effects')
    example=p.table('site_margin_example')
    assert [len(z) for z in [counts,effects,example]]==[100,50,12]
    def count(e,k):
        r=p.only(counts,tag='g2',own=1,eps=e,condition=k)
        return ' / '.join(r[x] for x in ['pairs','wrong_questions','histories'])
    keys=['following','with_carry','also_uniform','carry_only']
    rows=[[p.fmt(e,2),*[count(e,k) for k in keys]] for e in (0,.01,.06,.10,.25)]
    p.tab('sm_pair','lrrrr',[r'$\epsilon$','따라감','양방향과 전달','균등도 성공','균등은 실패'],rows,
          'Granite의 자기 승인 2,304쌍에서 각 조건을 유지하는 최소 건수.',
          r'각 칸은 쌍 / 서로 다른 오답 입력 / 이력 수다. $\epsilon=0$은 관측값이다. 마지막 두 열은 세 번째 열의 하위 집합이다. 오차를 허용하면 균등의 결과가 불확실한 쌍이 남을 수 있다.')
    items=[]
    for i,(tag,e) in enumerate([('g2',.25),('q15',.06)]):
        if i:items.append(None)
        q=p.sel(effects,tag=tag,eps=e)
        assert len(q)==5
        names={'native':'기본','carry':'전달','uniform':'균등','zero':'0'}
        for j,r in enumerate(q):
            key='상대' if r['group']=='held_yes' else '자기'
            key+=' $'+('J' if r['metric']=='joint' else 'H')+'$'
            a=names[r['method']]+' $-$ '+names[r['reference']]
            items.append([p.NAMES[tag] if j==0 else '',key,a,
                        *[p.fmt(r[k],3,True) for k in ['mean','worst_low','worst_high']],
                        *[r[k] for k in ['positive','negative','unresolved']]])
    p.tab('sm_effect','lllrrrrrr',['모델','효과','비교','평균','최저','최고','양','음','미정'],items,
        r'Granite에서 $\epsilon=0.25$, Qwen에서 $\epsilon=0.06$일 때의 범위와 부호별 이력 수.',
        '최저와 최고는 산술적으로 허용한 범위다. 평균의 신뢰구간과 구별한다. 미정에는 오차에 따라 부호가 달라질 수 있는 이력을 모두 포함한다.',True)
    items=[]
    for v,t in [(0,'거절'),(1,'승인')]:
        def pick(n):return p.only(example,peer_value=v,which=n)
        z=pick('RR')
        assert (z['story'],z['q'],z['peer'],z['old'],z['new'])==('36','0','1','7','5')
        def cell(k):
            u=pick(k)
            return p.fmt(u['d'],2,True)+' '+{'7':'회색','5':'흰색'}[u['choice']]
        for key,lab,w in [('R','거절','pk' if v else 'p'),('A','승인','p' if v else 'pk')]:
            u,vv=(pick(key+n) for n in 'RA')
            items.append([t if key=='R' else '',lab,p.pct(z[w],2),cell(key+'R'),cell(key+'A'),
                          p.fmt(float(vv['d'])-float(u['d']),2,True)])
        if not v:items.append(None)
    p.tab('sm_example','llrrrr',['면봉 문장','면봉 키','비중','거절 값','승인 값','변화'],items,
       r'렌치가 승인된 한 이력에서 면봉 판정에 할당한 가중치(\%)와 렌치에 답한 색.',
       '표 안의 수는 흰색에서 회색을 뺀 점수다. 마지막 열은 반올림 전에 구한 승인 값과 거절 값의 차이다. 각 행에서 키와 나머지 문맥을 고정했다.')
