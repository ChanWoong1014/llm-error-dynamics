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


BANKS={'old':'기존','new':'신규'}
COND={'different':'다름','same':'같음','same0':'동일 0','same1':'동일 1','same2':'동일 2',
      'different1':'다름 1','different2':'다름 2'}
PARTS={'a':'판정 전체','mass':'전체 크기','class':'단어 사이','within':'단어 안',
       'other_two':'크기와 안','direct':'잔차','mlp':'신경망'}
QA={'base_replay':'기존 답','previous16':'기존 조합','ends':'양 끝','reverse':'역방향',
    'hf':'모델 기본','replay':'재생','identity':'비율 유지','word':'단어별','uniform':'네 곳',
    'late_word':'비율·단어별','late_uniform':'비율·네 곳'}
LABELS={'base':'기본','word':'단어별','uniform':'네 곳','identity':'유지',
        'late_word':'비율·단어별','late_uniform':'비율·네 곳'}


def verdict(p):
    terms=p.table('verdict_path_terms')
    scores=p.table('verdict_path_scores')
    qc=p.table('verdict_path_checks')
    checks=p.table('verdict_path_conditions')
    assert tuple(map(len,[terms,scores,qc,checks]))==(16,14,20,2)
    a=[];b=[];c=[];d=[];e=[];f=[];g=[];qtab=[]
    for bank,title in BANKS.items():
        if a:
            for rows_ in (a,b,c,d,e,f,g,qtab):rows_.append(None)
        for key,label in COND.items():
            u=p.only(terms,bank=bank,kind=key)
            def fs(names,n=5):return [p.fmt(u[k],n) for k in names.split()]
            assert abs(float(u['class'])+float(u['other_two'])-float(u['a']))<1.e-9
            assert abs(float(u['direct'])+float(u['mlp'])-float(u['a']))<1.e-9
            hd=[title if key=='different' else '',label,u['n']]
            a.append(hd+fs('all a mass class within other_two'))
            b.append(hd+fs('a direct mlp a_abs direct_abs mlp_abs'))
            if key in ('different','same'):
                f.append(hd+fs('g_base g_word g_uniform extra'))
                if bank=='old':
                    r=p.only(p.table('natural_path_terms'),tag='g2',kind=key,part='verdict')
                    # The numerical replay check accompanies this comparison.
                    assert abs(float(u['a'])-float(r['phi']))<.005
                for name,desc in PARTS.items():
                    prefix=[title if name=='a' and key=='different' else '',label if name=='a' else '',desc]
                    c.append(prefix+fs(name+' '+name+'_lo '+name+'_hi')+[u[name+'_pos'],u[name+'_neg']])
        for r in [x for x in scores if x['bank']==bank]:
            h=[title if r['base']=='base' and r['method']=='word' else '',LABELS[r['base']],LABELS[r['method']]]
            for z,unit in [(d,'answers'),(e,'edges')]:
                fields=[r[unit+'_'+k] for k in ['start','end','gain','lost','net','net_pos','net_neg']]
                assert int(fields[1])-int(fields[0])==int(fields[2])-int(fields[3])==int(fields[4])
                z.append(h+fields+([r['changed'],p.fmt(r['margin'],4)] if z is d else []))
        for name,desc in QA.items():
            if bank=='new' and name in ('base_replay','previous16'):continue
            r=p.only(qc,kind=name,bank=bank)
            row=[title if name==('base_replay' if bank=='old' else 'ends') else '',desc,
                 r['n'],r['different'],p.fmt(r['mean'],7),p.fmt(r['peak'],7)]
            if name=='base_replay':row[-2:]=['--','--']
            qtab.append(row)
        r=p.only(checks,bank=bank)
        x=p.only(terms,bank=bank,kind='different')
        y=p.only(terms,bank=bank,kind='same')
        tst=[float(x['a'])<0,float(x['a'])<float(y['a']),float(x['class'])<0,
             abs(float(x['class']))>abs(float(x['other_two']))]
        assert int(r['all_met'])==int(all(tst))
        g.append([title]+['충족' if t else '미충족' for t in tst]+[p.fmt(float(x['a'])-float(y['a']),6),
            p.fmt(abs(float(x['class']))-abs(float(x['other_two'])),6)])
    p.tab('vp_parts','ll'+'r'*7,['이력','판정','방향','전체','$A$','$M$','$D$','$W$','$M+W$'],a,
          '총량, 단어 사이, 같은 단어 안에 해당하는 평균 기여.',
          '다름과 같음은 두 질문이 받은 판정을 비교한다. 뒤 숫자는 네 위치에서 덜 자주 나온 판정어의 수다. 0은 한 단어만, 1은 세 곳과 한 곳, 2는 둘씩이다. 전체는 네 요인을 모두 교체한 효과다.',True)
    p.tab('vp_lanes','ll'+'r'*7,['이력','판정','방향','$A$','잔차','신경망','절대 A','절대 잔차','절대 신경망'],b,
          '판정 부분의 출처가 바뀔 때 19층 잔차와 신경망을 거친 효과.',
          '오른쪽 세 값은 방향별로 기여의 절댓값을 구해 평균했다. 두 경로의 부호가 다를 수 있어 이 두 열은 절대 A로 합쳐지지 않을 수 있다.',True)
    p.tab('vp_blocks','lllrrrrr',['이력','판정','성분','평균','묶음 최소','묶음 최대','양','음'],c,
          '세 이력씩 묶은 평균의 범위와 이력별 기여의 부호.',
          '양과 음은 각각 48이력 안에서의 수다. 크기와 안은 전체 크기와 단어 안 항을 더했다. 각 묶음 안에는 물건 열두 개가 한 번씩 나온다.')
    p.tab('vp_test','lccccrr',['이력','$A<0$','다름이 작음','$D<0$','크기 우세','판정 차이','절댓값 차이'],g,
          '서로 다른 판정에서 나타난 부호와 상대 크기에 대해 정해 둔 조건.',
          '판정 차이는 A의 다름에서 같음을 뺐다. 절댓값 차이는 단어 사이의 크기에서 나머지 두 성분 합의 크기를 뺐다. 기존 이력의 결과를 보고 세운 예상이다.')
    p.tab('vp_questions','lll'+'r'*9,['이력','시작','교체','전','후','복구','손실','순증','양','음','변화','점수차'],d,
          '앞 헤드의 가중치를 바꾼 3,072질문의 여덟 후보 중 정답 수와 점수 차이.',
          '유지는 원래 비율을 다시 넣은 수치 대조다. 양과 음은 순증 부호별 이력 수다. 변화는 선택이 달라진 수, 점수차는 정답과 자기 물건의 오답 간 간격의 평균 증가다.',True)
    p.tab('vp_edges','lll'+'r'*7,['이력','시작','교체','전','후','복구','손실','순증','양','음'],e,
          '판정 하나만 바꾼 1,536개 변경에서 여덟 답이 모두 맞은 수.',
          '복구와 손실은 여덟 답의 공동 성공 여부가 바뀐 변경을 센다. 어떤 질문을 고쳤는지는 앞 표가 보여 준다.',True)
    p.tab('vp_gaps','llrrrrr',['이력','판정','방향','원래','단어별','네 곳','네 곳−단어별'],f,
          '두 질문의 앞 헤드를 같은 방법으로 바꿨을 때 뒤 헤드에서 선호가 이동한 양.',
          'G를 원래 질문과 다른 질문에서 각각 계산해 뺀 값이다. 단어별과 네 곳은 두 질문에 각각 적용한 결과다. 항의 출처를 섞은 계산과 구별한다.')
    p.tab('vp_qa','llrrrr',['이력','대조','개수','차이','평균 오차','최대 오차'],qtab,
          '판정 부분을 나눈 계산에서 이전 실행, 양 끝, 역방향과 순전파를 대조한 결과.',
          '기존 답과 모델 대조는 선택이 달라진 입력 수, 기존 조합·양 끝·역방향은 수치가 하나라도 다른 비교 수다. 기존 답은 선택만 비교하고, 모델 대조 오차는 여덟 색의 로짓을 비교했다.')
    sens=p.table('verdict_path_sensitivity')
    assert len(sens)==28
    band=[]
    for bank,title in BANKS.items():
        if band:band.append(None)
        for r in [row for row in scores if row['bank']==bank]:
            h=[title if r['base']=='base' and r['method']=='word' else '',LABELS[r['base']],LABELS[r['method']]]
            entries=[]
            for eps in (.25,.5):
                w=p.only(sens,bank=bank,base=r['base'],method=r['method'],eps=eps)
                for unit in ('answers','edges'):
                    def get(col):return int(w[unit+'_'+col])
                    assert get('low')<=int(r[unit+'_net'])<=get('high')
                    for k in ('gain','lost'):assert get(k)==int(r[unit+'_'+k])
                def interval_(unit):return '['+w[unit+'_low']+', '+w[unit+'_high']+']'
                entries.extend([w['answers_certain_gain']+'/'+w['answers_certain_lost'],
                                interval_('answers'),interval_('edges')])
            band.append(h+entries)
    p.tab('vp_sense','lllcccccc',['이력','시작','교체','복/손','질문','변경','복/손','질문','변경'],band,
          '색 하나당 허용폭 0.25와 0.50에서, 반드시 성립하는 복구와 손실 및 전체 순증의 보수적 범위.',
          '처음 세 수치 열이 0.25, 뒤 세 열이 0.50이다. 복/손은 확실한 개별 복구와 손실이다. 질문은 3,072개, 변경은 1,536개 중 성공 수의 차이다.',True)
