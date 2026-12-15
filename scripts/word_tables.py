"""Tables for the additional same-receiver test. All rows load the prespecified CSVs."""
FORM={'ar':'기본','ad':'거절만','pr':'승인만','pd':'둘 다'}
TAGS=('g2','q15')


def interval(p,row,left,right):
    return '['+p.pct(int(row[left])/4608,2)+', '+p.pct(int(row[right])/4608,2)+']'


def outline(p,compact=False):
    terms=p.table('word_cross_terms')
    assert len(terms)==16
    rows=[]
    for i,tag in enumerate(TAGS):
        if i:rows.append(None)
        for key in FORM:
            v=p.only(terms,tag=tag,code=key,own=1)
            assert int(v['n'])==4608 and int(v['diff'])==int(v['fr'])-int(v['fa'])
            a=[p.NAMES[tag] if key=='ar' else '',FORM[key],v['fr'],v['fa'],v['both'],
               p.pct(int(v['diff'])/4608,2,True),interval(p,v,'low','high')]
            if not compact:a+=['/'.join(v[col] for col in ('up','tie','down'))]
            a+=[interval(p,v,'lower','upper')]
            rows.append(a)
    return rows


def generate(p):
    old=p.table('site_margin_toggles')
    cells=[]
    for tag in TAGS:
        for own in [1,0]:
            u=p.only(old,tag=tag,own=own)
            cells.append([p.NAMES[tag] if own else '','승인' if own else '거절',
                          *[u[k] for k in 'fr fa both r_only a_only diff'.split()]])
    p.tab('wc_old','llrrrrrr',['모델','자기','거절 키','승인 키','공통','거절만','승인만','차'],cells,
          '기존 한 자리 실험의 수신 문장과 상대 자리 4,608건에서 센 전환.',
          '거절만과 승인만은 두 키 중 하나에서만 전환한 수다. 이 표를 만든 자료에서 복구와 재현의 비대칭을 먼저 보았다.')
    p.tab('wc_core','llrrrrrrr',['모델','바꾼 말','거절 키','승인 키','공통','차이','재표집','부호','수치 범위'],
          outline(p),'다른 물건의 값에 따라 옛 색에서 새 색으로 바뀐 답. 자기 승인을 고정한 새 48이력.',
          r'각 비교는 4,608건이다. 차이와 양쪽 범위는 \%p다. 재표집은 이력 복원 추출의 두 분위수, 부호는 이력별 양/동점/음, 수치 범위는 각 후보 점수에 허용한 변동에 따른 차이의 하한과 상한이다.',True)
    f=p.table('word_cross_factor');terms=p.table('word_cross_terms')
    g=p.table('word_cross_links');answers=p.table('word_cross_answers')
    checks=p.table('word_cross_audit')
    assert [len(t) for t in (f,g,answers,checks)]==[96,16,24,48]
    mass=[];change=[];ownno=[];links=[];ed=[];audit=[]
    for tag in TAGS:
        if mass:
            for part in [mass,change,ownno,links,ed,audit]:part.append(None)
        for key in FORM:
            label=[p.NAMES[tag] if key=='ar' else '',FORM[key]]
            t=p.only(terms,tag=tag,code=key,own=1)
            mass.append([*label,*[p.pct(t[k],2) for k in ('mass_r','mass_a')],
                         *[p.fmt(t[k],3,True) for k in ('v_r','v_a','interaction')],
                         t['rev_r'],t['rev_a']])
            u=p.only(terms,tag=tag,code=key,own=0)
            ownno.append([*label,u['fr'],u['fa'],p.pct(int(u['diff'])/4608,2,True),
                          interval(p,u,'low','high'),interval(p,u,'lower','upper'),p.fmt(u['interaction'],3,True)])
            v=p.only(g,tag=tag,code=key,own=1)
            links.append([*label,*[v[c] for c in ('follow','value_fix','joint_fix','need_fix','value_copy',
                                          'joint_copy','need_copy','two','two_carry')]])
            a,b,c=[p.only(answers,tag=tag,code=key,method=m) for m in ('n000','u00','c00')]
            ed.append([*label,a['edits'],b['edits'],c['edits'],c['fixed'],c['lost'],a['complete'],c['complete']])
            qa=[v for v in checks if v['tag']==tag and v['code']==key]
            assert len(qa)==6
            audit.append([*label,*[p.only(qa,control=k)['changed'] for k in ('prefill','same','n111','u11','c11','head')],
                          p.fmt(max(float(z['peak']) for z in qa),5),
                          p.fmt(max(float(z['vector']) for z in qa),7)])
        for i,(met,desc) in enumerate([('diff','전환 차이'),('mass_r','거절 비중'),('mass_a','승인 비중'),
                                       ('interaction','점수 교차 차이')]):
            row=[p.NAMES[tag] if i==0 else '',desc]
            for c in ['approved_minus_accepted','denied_minus_rejected','interaction']:
                v=p.only(f,tag=tag,own=1,metric=met,contrast=c)
                val=p.fmt(v['mean'],3,True) if met=='interaction' else p.pct(v['mean'],2,True)
                row.extend([val,'/'.join(v[k] for k in ('up','tie','down'))])
            change.append(row)
    p.tab('wc_scores','llrrrrrrr',['모델','바꾼 말','거절 비중','승인 비중','거절 효과','승인 효과','$H$','역거절','역승인'],
          mass,r'자기 승인에서 상대 판정 한 자리의 가중치(\%), 값 교체의 효과와 역방향 전환.',
          '효과는 해당 키에서 승인 값을 쓴 점수와 거절 값을 쓴 점수의 차이다. 역전환은 값을 거절에서 승인으로 바꾸자 자기 새 색에서 자기 옛 색으로 간 경우다.',True)
    p.tab('wc_factor','llrrrrrr',['모델','지표','승인 교체','부호','거절 교체','부호','교차','부호'],
          change,'같은 이력에서 규칙과 네 줄의 판정 어휘를 바꾼 효과.',
          r'전환 차이와 두 비중은 \%p이며 점수 교차 차이는 로짓 단위다. 부호는 이력별 양/동점/음의 수다.',True)
    p.tab('wc_no','llrrrllr',['모델','바꾼 말','거절 키','승인 키','차이','재표집','수치 범위','$H$'],
          ownno,r'자기 판정을 거절로 고정한 4,608건의 전환 수, 차이(\%p)와 점수의 교차 차이.',
          '행마다 같은 네 표현의 자료를 다시 계산했다. 자기 승인에서 선택한 처리와 헤드를 바꾸지 않았다.',True)
    p.tab('wc_links','ll'+'r'*9,['모델','바꾼 말','따라감','값','동시','필요','값','동시','필요','양방향','전달'],
          links,'자기 승인 상태에서 다른 판정을 따라간 쌍의 복구와 오답 재현.',
          '첫 세 열의 값·동시·필요는 오답 복구, 뒤 세 열은 오답 재현이다. 필요는 키와 값을 동시에 바꿔야만 목표를 달성한 수다. 끝 열은 양방향에 해당하면서 전달로도 고친 수다.',True)
    p.tab('wc_edits','llrrrrrrr',['모델','바꾼 말','기본','균등','전달','복구','손상','완전 전','완전 후'],
          ed,'모델과 표현마다 1,536개 변경의 전후 여덟 답과 48이력의 전체 답을 맞힌 수.',
          '복구와 손상은 기본 대비 전달이다. 완전 전과 후는 해당 이력의 모든 64개 답을 맞힌 이력 수다.')
    p.tab('wc_audit','llrrrrrrrr',['모델','바꾼 말','기본','무변경','동시','균등','전달','헤드','최대','벡터'],
          audit,'같은 입력의 직접 계산과 선택이 다른 횟수, 후보 로짓과 헤드 출력의 최대 차이.',
          '분모는 기본 3,072회, 무변경 12,288회, 나머지 네 교체는 각각 768회다. 벡터는 키와 값 교체를 직접 계산한 헤드 출력과 수식의 차이다.',True)
    if (p.D/'word_cross_order.csv').exists():prefix_order(p)


def prefix_order(p):
    rows=p.table('word_cross_order')
    pair=p.table('word_cross_cache')
    prefix=p.table('word_cross_prefix')
    assert (len(rows),len(pair),len(prefix))==(32,16,8)
    a=[];b=[];c=[]
    def band(z,start,end):
        return '['+', '.join(p.pct(int(z[k])/2304,2,True) for k in (start,end))+']'
    for tag in TAGS:
        if a:a.append(None);b.append(None);c.append(None)
        for code,change in FORM.items():
            info=p.only(prefix,tag=tag,code=code)
            c.append([p.NAMES[tag] if code=='ar' else '', change,
                      *(info[k] for k in ('prefixes','different','key_diff','value_diff')),
                      p.fmt(info['peak'],8)])
            for direction,desc in [('before','먼저'),('after','나중')]:
                key=dict(tag=tag,code=code,order=direction)
                z=p.only(rows,**key,own=1)
                y=p.only(rows,**key,own=0)
                ab=p.only(pair,**key)
                assert z['n']==y['n']==ab['n']=='2304'
                assert abs(float(z['g'])-float(y['g'])-float(ab['delta_qk']))<1.e-8
                assert abs(float(z['interaction'])-float(y['interaction'])-float(ab['delta_h']))<1.e-8
                h=[p.NAMES[tag] if direction=='before' and code=='ar' else '',
                   change if direction=='before' else '',desc]
                a.append(h+[z['fr'],z['fa'],p.pct(int(z['diff'])/2304,2,True),
                            band(z,'cycle_low','cycle_high'),band(z,'lower','upper'),
                            p.fmt(z['g'],3),p.fmt(z['interaction'],3)])
                b.append(h+[ab[k] for k in ('keys','values','both')]+
                    [p.fmt(ab[k],4) for k in ('delta_qk','abs_qk','delta_h','abs_h')])
    p.tab('wc_order','lllrrrrrrr',['모델','변경','상대','거절','승인','차이','세 이력 재표집','점수 범위','$G_K$','$H$'],a,
          '다른 물건의 판정이 앞서거나 뒤따를 때의 전환과 점수.',
          r'자기 승인으로 고정한 2,304건씩이다. 거절 키와 승인 키에서의 전환 수와 그 차이(\%p)를 표시했다. 앞 구간은 세 이력을 함께 뽑을 때 차이의 95\% 구간이다. 뒤는 각 색 점수의 허용 구간에서 계산한 범위다.',True)
    p.tab('wc_cache','lll'+'r'*7,['모델','변경','상대','키','값','둘 다',r'$\Delta G_K$',r'절댓값',r'$\Delta H$','절댓값'],b,
          '자기 판정만 바뀔 때 앞선 또는 뒤따르는 상대 판정의 키와 값.',
          r'2,304건 중 상대 판정이 거절일 때와 승인일 때 모두 같은 지문이 나온 수다. 각 차이는 질문한 물건을 승인했을 때에서 거절했을 때를 뺀 수다. 절댓값은 각 차이의 절댓값을 먼저 구한 뒤 평균했다.',True)
    p.tab('wc_prefix','llrrrrr',['모델','변경','같은 앞부분','불일치','키 불일치','값 불일치','최대 오차'],c,
          '뒤에 놓인 결정과 질문이 달라질 수 있는 모든 조합의 검산.',
          '같은 이력에서 해당 자리까지 같은 글인 경우를 한 묶음으로 세었다. 최대 오차는 두 어텐션 가중치에서 복원한 키 점수 차와 저장한 값의 최대 절대 차다.',True)
