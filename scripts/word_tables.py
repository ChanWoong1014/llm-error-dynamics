"""Tables for the additional same-receiver test. Rows include planned contrasts and post hoc receiver-level diagnostics."""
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
    if (p.D/'word_cross_receivers.csv').exists():receivers(p)
    if (p.D/'word_cross_bit_limits.csv').exists():bits(p)
    if (p.D/'word_cross_controls.csv').exists() and (p.D/'word_cross_stress.csv').exists():more_bits(p)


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


def bit_content(p):
    joins=p.table('word_cross_bit_limits')
    single=p.table('word_cross_bit_checks')
    pair=p.table('word_cross_bit_match')
    assert len(joins)==len(single)==len(pair)==8
    for i,tag in enumerate(TAGS):
        for code,title in FORM.items():
            key=dict(tag=tag,code=code)
            a,b,c=[p.only(seq,**key) for seq in [joins,single,pair]]
            assert a['n']=='1536' and b['n']==b['control_n']=='3072' and c['n']=='1152'
            assert int(a['C'])-int(a['F'])==int(a['c_only'])-int(a['f_only'])
            assert int(a['delta'])==int(a['F'])-int(a['zero'])
            assert int(a['beyond'])-int(a['z_only'])==int(a['delta'])
            assert int(b['C'])-int(b['F'])==int(b['lost_f'])-int(b['fixed_f'])
            head=[p.NAMES[tag] if code=='ar' else '',title]
            yield i==1 and code=='ar',head,a,b,c


def bits(p):
    u=[];v=[];w=[];x=[];y=[]
    def vals(r,keys):return [r[k] for k in keys.split()]
    def pct(k):return p.pct(int(k)/1536,2,True)
    for sep,h,a,b,c in bit_content(p):
        if sep:
            for tab in (u,v,w,x,y):tab.append(None)
        def band(k,l):
            return '['+', '.join(pct(a[j]) for j in (k,l))+']'
        u.append(h+vals(a,'base uniform C F L reverse zero consistent flexible any'))
        v.append(h+[pct(a['delta']),band('low','high'),band('group_low','group_high'),
                    '/'.join(vals(a,'pos tie neg')),a['beyond'],a['z_only'],band('safe','possible')])
        w.append(h+vals(a,'common c_only f_only neither')+vals(b,'moved changed fixed_f lost_f'))
        x.append(h+vals(c,'owner other both owner_only other_only same_answer opposite_first opposite_last'))
        y.append(h+vals(b,'location_delta replay_delta')+[p.fmt(b['peak'],6),b['full_delta'],p.fmt(b['max_control'],5)]+
                 vals(b,'C F bit_true'))
    p.tab('bt_ceil','ll'+'r'*10,['모델','변경','기본','균등','C','F','L','반대','공통','일치','자유','따로'],u,
          '같은 판정어의 위치를 줄여 보낸 경우와 미리 정답을 알고 고를 수 있는 범위.',
          r'앞 여섯 열은 선택을 고정한 방법, 마지막 네 열은 정답을 알고 계산한 상한이다. 한 이력 32개씩 총 1,536개 중 여덟 답에 모두 성공한 수다.',True)
    p.tab('bt_gain','ll'+'r'*7,['모델','변경','차이','재표집','세 이력','양/동/음','F만','Z만','점수 범위'],v,
          r'F와 공통 위치 상한 Z의 성공률 차이(\%p).',
          r'이력 및 세 이력씩 묶어 구한 개별 95\% 구간이다. F만은 F가 성공했지만 질문마다 같은 행으로는 불가능한 변경 수, Z만은 그 반대다. 점수 범위는 색 점수를 흔들 때의 보수적인 차이 구간이다.',True)
    p.tab('bt_loss','ll'+'r'*8,['모델','변경','공통','C만','F만','둘 다 실패','행 변경','답 변경','복구','손실'],w,
          'C와 F가 맞힌 변경의 교집합, 질문에 따라 달라진 위치와 색.',
          '앞 네 수는 1,536개 변경을 분리한 것이다. 뒤 네 수는 3,072질문 중 C에서 F로 전환할 때의 수다. 질문별 복구와 손실은 정답 여부로 구분했다.',True)
    p.tab('bt_match','ll'+'r'*8,['모델','변경','자기','같은 판정','공통','자기만','상대만','답 일치','반대 앞','반대 뒤'],x,
          '판정이 같은 두 물건과 다른 두 물건의 행을 각각 선택한 결과.',
          '1,152질문을 사용했다. 공통은 자기 행과 같은 판정의 상대 행 모두 맞힌 경우다. 답 일치는 두 답이 같은 경우로 둘 다 틀린 경우도 포함한다. 마지막 두 수는 반대 결정을 사용해 정답이 된 경우다.',True)
    p.tab('bt_qa','ll'+'r'*8,['모델','변경','위치 차','색 차','최대 오차','전체 차','전체 최대','C','F','같음'],y,
          '같은 입력을 사용한 두 실행의 차이와 3,072질문의 개별 정답 수.',
          '위치와 색 차이는 종전 전달과 C를 비교했다. 전체 차는 네 행의 개별 개입을 전체 순전파와 비교했다. 최대는 여덟 색 로짓의 최대 절대 차이다. 같음은 선택한 단어와 첫 단어가 같은 횟수다.',True)

def more_bits(p):
    controls=p.table('word_cross_controls')
    stress=p.table('word_cross_stress')
    assert len(controls)==8 and len(stress)==16
    a=[];b=[];c=[];d=[];e=[]
    def vals(u,s):return [u[k] for k in s.split()]
    for sep,h,lim,check,pair in bit_content(p):
        if sep:
            for z in (a,b,c,d,e):z.append(None)
        key=dict(tag=lim['tag'],code=lim['code'])
        x=p.only(controls,**key)
        w,v=[p.only(stress,**key,scale=t) for t in (1,2)]
        assert int(x['exact'])+int(x['matched'])+int(x['wrong'])==3072
        assert int(x['F'])==int(lim['F']) and int(x['zero'])==int(lim['zero'])
        assert int(x['F'])-int(x['row_or_u'])==int(x['F_only'])-int(x['U_only'])
        a.append(h+vals(x,'F zero row_or_u row_u_base F_only U_only F_base_only all_base_only'))
        b.append(h+vals(x,'F')+[p.fmt(int(x['total'])/9,1)]+vals(x,'worst best any_shuffle')+
                 ['/'.join(vals(x,'wins tie loss'))]+vals(x,'owner gold_first'))
        c.append(h+vals(x,'exact matched wrong exact_f matched_f wrong_f')+
                 vals(x,'F_side zero_side F_middle zero_middle'))
        def band(row,l,r):return '['+row[l]+', '+row[r]+']'
        d.append(h+[lim['delta']]+[band(r,u+'_low',u+'_high') for r in (w,v) for u in ('separate','joint')])
        e.append(h+[p.fmt(v['eps'],2)]+[band(v,t+'_lo',t+'_hi') for t in ('own','keep')]+
                 [p.pct(int(v[k])/4608,2,True) for k in ('own_lo','own_hi','keep_lo','keep_hi')])
    p.tab('bt_plus','ll'+'r'*8,['모델','변경','F','Z','Z+균등','+기본','F만','균등쪽만','F만','기본쪽만'],a,
          '같은 한 행 선택 외에 균등과 개입하지 않기도 허용하는 상한.',
          '끝 네 열 중 앞 둘은 F와 Z에 균등을 더한 상한, 뒤 둘은 F와 기본까지 더한 상한에서 한쪽만 성공한 수다. 각 상한은 상태마다 정답을 알고 네 질문에 쓸 방식을 하나 고른다.',True)
    p.tab('bt_other','ll'+'r'*5+'crr',['모델','변경','F','순열 평균','최소','최대','상태별','승/동/패','주인','첫 단어'],b,
          '질문끼리 한 비트를 섞은 경우와 정답을 아는 사람이 행을 골라 준 경우.',
          '최소와 최대는 이력마다 아홉 순열 중 최저와 최고를 골라 합했다. 승·동·패는 F와 그 이력의 최고를 비교한 수다. 상태별은 같은 이력에서도 상태마다 순열을 달리할 수 있다. 첫 단어는 정답인 판정어가 있는 첫 행이다.',True)
    p.tab('bt_who','ll'+'r'*10,['모델','변경','행','단어','반대','행 F','단어 F','반대 F','F1','Z1','F2','Z2'],c,
          '앞 헤드가 고른 행의 성격, F의 개별 정답 수와 판정 구성별 여덟 답 성공.',
          '행은 정확한 주인, 단어는 주인이 다르고 같은 판정, 반대는 판정까지 다른 경우다. 앞 여섯 열은 3,072질문이다. 1은 한쪽이 모두 같은 384변경, 2는 한쪽이 둘씩인 1,152변경이다.',True)
    p.tab('bt_robust','llrcccc',['모델','변경','F−Z','별도','공유','두 배 별도','두 배 공유'],d,
          '같은 점수를 사용하는 두 방법과 같은 상태의 여러 변경을 동시에 고려한 성공 수 차이.',
          '단위는 1,536개 변경 중 개수다. 별도는 F와 Z의 보수적 범위를 따로 산출하고 공유는 두 방법과 모든 변경에서 같은 칸에 같은 정오를 적용했다.',True)
    p.tab('bt_twice','llrccrrrr',['모델','변경','허용','자기 승인','자기 거절','승인 하','승인 상','거절 하','거절 상'],e,
          '키별 값 전환의 점수 오차 허용폭을 두 배로 늘린 사후 진단.',
          r'네 번째와 다섯 번째 열은 거절 키 전환 수에서 승인 키 전환 수를 뺀 차이의 범위다. 끝 네 열은 같은 차이를 4,608로 나누어 \%p로 나타냈다.',True)


def receivers(p):
    rec=p.table('word_cross_receivers')
    assert len(rec)==16
    units=[];direct=[];paired=[]
    def take(x,keys):return [x[k] for k in keys.split()]
    for t in TAGS:
        for j in (1,0):
            if units:units.append(None)
            if direct:direct.append(None)
            for key,label in FORM.items():
                h=p.only(rec,tag=t,code=key,own=j)
                assert int(h['n'])==1536
                for v in ('r','a'):
                    assert int(h['f'+v])==sum(int(h[k+'_'+v]) for k in ('any','multi','all'))
                name=p.NAMES[t] if key=='ar' else ''
                prefix=[name,('승인' if j else '거절') if key=='ar' else '',label]
                units.append(prefix+take(h,'fr any_r multi_r all_r fa any_a overlap wrong wrong_r'))
                direct.append(prefix+take(h,'wrong v text both same same_twice u u_lost c c_lost'))
                if not j:continue
                if t!=TAGS[0] and key=='ar':paired.append(None)
                paired.append([name,label]+take(h,'same many same_u same_c pair_u pair_c same_twice twice_u twice_c'))
    p.tab('wc_unique','lll'+'r'*9,['모델','자기','변경','R건','R질','둘 이상','셋','A건','A질','겹침','오답','R오답'],units,
          '같은 질문의 세 상대 물건을 하나로 합친 사후 비교.',
          'R과 A는 거절 키와 승인 키다. 건은 4,608건 중 전환, 질은 1,536질문 중 한 번 이상 전환이다. 둘 이상과 셋은 R에서 각각 두 곳 이상과 세 곳 모두에서 전환한 수다. 겹침은 R질과 A질의 교집합, R오답은 R질 중 원래 틀린 수다.',True)
    p.tab('wc_direct','lll'+'r'*10,['모델','자기','변경','오답','값','문장','공통','같은 곳','두 배','U복','U손','C복','C손'],direct,
          '원래 오답을 고칠 수 있는 상대 위치와 전체 질문에서의 복구와 손실.',
          '교체할 위치는 세 곳 중 하나라도 성공하면 센다. 공통은 값과 문장 둘 다 복구, 같은 곳은 동일한 상대에서 둘 다 복구, 두 배는 이 중 오차 폭을 두 배로 해도 남은 수다. 뒤 네 열은 전체 1,536질문의 균등 U, 위치 전달 C다.',True)
    p.tab('wc_pairs','ll'+'r'*9,['모델','변경','같은 곳','복수','U전','C전','U쌍','C쌍','두 배','U쌍','C쌍'],paired,
          '같은 자리에서 문장과 값이 모두 고친 오답에 균등과 위치 전달을 적용한 결과.',
          '자기 승인에 한한다. 복수는 조건을 만족하는 상대가 두 곳 이상이다. 전은 원래 문장, 쌍은 적어도 한 상대에서 전후 모두 맞힌 질문이다. 끝 세 열은 원래 로짓 허용폭 두 배에서 각 정오를 보장하는 수다.',True)
