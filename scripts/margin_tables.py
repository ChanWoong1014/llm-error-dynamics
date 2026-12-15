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
    single=p.table('site_margin_single')
    cross=p.table('site_margin_cross')
    policies=p.table('site_margin_policies')
    assert [len(z) for z in [single,cross,policies]]==[64,320,40]
    items=[]
    combos=[(0,0),(0,1),(1,0),(1,1)]
    for side,title in [('repair','오답 복구'),('repeat','오답 재현')]:
        for j in (0,1):
            rr=[p.only(single,tag='g2',own=1,side=side,key=k,value=v,joint=j) for k,v in combos]
            assert all(r['n']=='304' and r['other_choices']=='0' for r in rr)
            vals=[int(r['pairs']) for r in rr]
            items.append([title if not j else '','성공' if j else '실패',*[str(z) for z in vals],str(sum(vals))])
        if side=='repair':items.append(None)
    p.tab('sm_single','llrrrrr',['방향','동시 교체','둘 다 실패','값만 성공','키만 성공','각각 성공','계'],items,
          '자기 승인에서 상대 판정을 따라간 Granite 304쌍을 방향별로 두 번 분류한 결과.',
          '각 방향에서 키와 값을 동시에 바꾼 결과로 행을 정하고, 따로 바꾼 두 결과로 열을 정했다. 둘 다 실패 열은 두 단독 조작이 모두 실패한 수다. 세 조작에서 다른 물건의 색이 나온 경우는 없다.')
    items=[]
    for e in (0,.25):
        for m,title in [('u','균등'),('c','전달')]:
            r=p.only(policies,tag='g2',own=1,eps=e,policy=m)
            items.append([p.fmt(e,2) if m=='u' else '',title,*[r[k] for k in
                          ['base_four','natural','value','key','joint','all_eight']]])
        if not e:items.append(None)
    p.tab('sm_policies','llrrrrrr',[r'$\epsilon$','방식','양방향','그대로','값 교체','키 교체','동시 교체','전부'],items,
          '한 자리 교체로 정답과 오답을 서로 바꿀 수 있던 쌍에서 두 문장의 정답을 함께 지킨 수.',
          '양방향은 기본 두 선택과 동시 교체 두 선택이 모두 유지되는 쌍이다. 뒤의 다섯 열은 이들 중 교정 후 두 답을 맞히는 수다. 전부는 같은 쌍에서 네 조건의 여덟 답이 모두 맞은 수다.')
    for e,expected in [(0,75),(.25,43)]:
        cells=[r for r in cross if (r['tag'],r['own'],r['eps'])==('g2','1',str(e))]
        assert len(cells)==16 and sum(int(r['pairs']) for r in cells)==expected
