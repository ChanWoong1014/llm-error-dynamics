"""Illustrated checks for the four-decision study, driven by the saved measurements."""


def axes(g):
    g.top('두 가지 반응','다른 물건에는 덜, 내 물건에는 더 반응할까?',
          '지갑의 변경이 승인됐다. 바지의 결정만 바뀌어도 지갑의 답이 흔들리면 문제다. 반대로 지갑의 결정이 바뀔 때는 원래 색과 제안 색을 분명히 구별해야 한다. 두 변화가 함께 나타난 이력을 찾았다.')
    g.head(174,'오른쪽 위에 있으면 두 변화가 같은 이력에서 나타났다')
    g.body(g.X,198,'가로축은 다른 물건 때문에 흔들리는 정도가 줄어든 양이다. 세로축은 질문한 물건의 거절과 승인을 구별하는 점수 차이가 커진 양이다. 두 축 모두 균등 배분에서 위치 전달로 바꾼 결과다.',z=10)
    source=g.read('four_offsets_scale')
    for j,(grp,name) in enumerate([('same','이름이 같을 때'),('alias','별칭을 쓸 때')]):
        pack=[r for r in source if r['cohort']=='new' and r['group']==grp]
        assert len(pack)==48 and all(float(v['t_u'])>0 for v in pack)
        n=sum(int(r['improved']) for r in pack)
        assert n==(48,25)[j]
        w=(g.U-18)/2
        left=g.X+j*(w+18)
        g.rect(left,245,w,268,g.cloud,5)
        g.txt(left+15,269,name,11.3,'B',g.navy)
        g.txt(left+w-13,269,f'{n} / 48',12,'B',g.teal if j==0 else g.red,'right')
        def x(a):return left+30+(a+2)*(w-44)/5.5
        def y(v):return 468-(v+1.5)*181/6.5
        g.rect(x(-2),y(5),x(3.5)-x(-2),y(-1.5)-y(5),g.white)
        g.rect(x(0),y(5),x(3.5)-x(0),y(0)-y(5),g.mint)
        for a in range(-2,4):
            g.stroke(x(a),y(5),x(a),y(-1.5),g.slate if a==0 else g.rule,.7 if a==0 else .32)
            g.txt(x(a),y(-1.5)+13,a,8.3,'R',g.slate,'center')
        for v in [-1,0,1,2,3,4,5]:
            g.stroke(x(-2),y(v),x(3.5),y(v),g.slate if v==0 else g.rule,.7 if v==0 else .32)
            g.txt(x(-2)-6,y(v)+3,v,8.3,'R',g.slate,'right')
        for r in pack:
            a=float(r['s_u'])-float(r['s_c'])
            v=float(r['t_c'])-float(r['t_u'])
            assert -2<a<3.5 and -1.5<v<5
            assert (a>0 and v>0)==bool(int(r['improved']))
            g.circle(x(a),y(v),2.85,g.teal if v>0 and a>0 else g.red,g.white)
        g.txt(left+w/2,501,'상대 판정의 영향이 줄어든 양',8.7,'B',g.slate,'center')
    g.head(550,'평균만 보면 놓치는 차이')
    g.body(g.X,577,'같은 이름을 쓰면 다른 물건에 반응한 정도는 평균 2.90에서 1.73으로 줄고, 자기 결정에 따른 차이는 18.62에서 20.82로 커졌다. 별칭에서도 두 평균은 같은 방향으로 움직였다. 하지만 48개 이력 중 둘 다 나아진 것은 25개였다.')
    g.box(648,84,'점 하나를 그릴 때 비교한 80쌍',
          '물건 넷과 색 여덟 개를 정한 이력이 점 하나다. 질문한 물건을 승인으로 고정한 뒤 다른 결정만 바꾼 48쌍과, 자기 결정만 바꾼 32쌍을 각각 평균했다. 물건별 효과가 서로 다를 수 있다.')
    g.finish('four_offsets_scale.csv  ·  Granite 2B 구절 조건  ·  신규 어휘 48이력',
             '점수는 제안 색의 로짓에서 원래 색의 로짓을 뺀 값이다. 다른 물건의 영향은 절댓값으로, 자기 결정의 효과는 승인에서 거절을 뺀 방향으로 쟀다. 점이 겹친 곳도 있다.')


def threshold(g):
    g.top('다른 설명의 검증','새 색을 고르는 기준만 낮추면 될까?',
          '공갈젖꼭지의 색을 파랑에서 갈색으로 바꾸려고 한다. 갈색 점수에서 파랑 점수를 뺀 값이 정한 기준을 넘으면 갈색이라고 답하자. 거절 때는 파랑, 승인 때는 갈색을 얻을 수 있을까?')
    s=max((r for r in g.read('four_offsets_single') if r['cohort']=='new' and r['group']=='same'
              and r['method']=='uniform'),key=lambda r:float(r['gap']))
    assert [s[k] for k in ('s','q','negative','positive','old','new')]==['44','1','0001','0101','1','6']
    g.head(172,'같은 물건의 판정 한 단어만 바꾼 두 문장')
    g.circle(g.X+7,200,5,g.aqua)
    g.txt(g.X+19,204,'거절이면 파랑이 정답',10,'B',g.aqua)
    g.circle(g.X+191,200,5,g.colors['brown'])
    g.txt(g.X+203,204,'승인이면 갈색이 정답',10,'B',g.colors['brown'])
    def x(v):return g.X+88+(v+11)*((g.U-106)/17)
    for j,(key,title) in enumerate([('','균등 배분'),('c_','위치 전달')]):
        a,b=[float(s[key+k]) for k in ['reject','accept']]
        assert (b>a)==bool(j)
        cy=259+90*j
        g.txt(g.X,cy+4,title,10.6,'B',g.navy)
        g.stroke(x(-11),cy,x(6),cy,g.rule,1.4)
        g.stroke(x(0),cy-12,x(0),cy+12,g.slate,.85)
        for v,label,dy,col in [(a,'거절',23,g.aqua),(b,'승인',-15,g.colors['brown'])]:
            g.circle(x(v),cy,5.6,col,g.white)
            g.txt(x(v),cy+dy,f'{label}  {v:+.2f}',9.8,'B',col,'center')
        g.txt(x(0),cy+22,'0',9,'R',g.slate,'center')
    g.body(g.X,406,'균등에서는 거절 점수보다 승인 점수가 더 낮다. 어느 한 곳에 기준선을 그어도 승인만 그 오른쪽에 보낼 수 없다. 위치 전달에서는 기준을 0에 두면 두 답이 갈라지고 다른 세 물건의 여섯 답도 맞는다.')
    g.head(482,'전체 점수와 실제로 푼 문제를 따로 비교했다')
    r=g.row('four_offsets',tag='g2',cohort='new',group='same',method='uniform',eps=0)
    assert (r['ceiling'],r['carry'],r['cover'],r['miss'],r['alone'])==('1443','1288','1257','31','3')
    g.table(503,['문턱을 고르는 범위','성공 개수','분모'],[
        ['균등 점수에 문턱 하나를 가장 유리하게 지정','1,072','1,536'],
        ['같은 점수에 이력별로 물건마다 따로 지정','1,443','1,536'],
        ['위치 전달이 맞힌 문제만 남겨 다시 최적화','1,257','1,288']],
        [329,92,92],[2],29,10)
    g.box(646,86,'같은 문제를 모두 맞히지는 못했다',
          '정답을 보고 물건마다 기준을 골라도 위치 전달이 맞힌 문제 가운데 최소 31개를 잃는다. 위 예시처럼 한 변경 안에서부터 점수 순서가 뒤집혀 불가능한 경우는 3개였다.',g.rose,g.red)
    g.finish('four_offsets.csv  ·  four_offsets_single.csv  ·  신규 동일 이름, 이력 44',
             '세 사례 중 거절과 승인의 점수 순서가 가장 크게 뒤집힌 경우를 골랐다. 표의 마지막 두 줄은 각각 다른 목적에 맞게 문턱을 최적화했다. 실제 사용 시에는 이렇게 정답을 미리 볼 수 없다.')


def selective(g):
    g.top('조건부 전달','아는 답을 지키면 총점도 오를까?',
          '앞 헤드가 네 판정 중 한 위치에 95% 넘게 몰릴 때만 위치를 알려 준다. 나머지 질문에는 손대지 않는다. 판정에 별칭을 쓴 새 48이력에서 원래 맞히던 문제를 지킨 대가를 계산했다.')
    meta=dict(cohort='repeat',task='fixed',group='alias')
    rows=[g.row('withhold_scores',method=m,**meta) for m in ['base','carry','selective']]
    y=[tuple(int(r[k]) for k in ('success','add','lose')) for r in rows]
    assert y==[(195,0,0),(332,190,53),(319,145,21)]
    g.head(175,'같은 1,536개 변경에서 여덟 답을 모두 맞힌 수')
    g.table(195,['전달 방법','기본 성공','추가로 고침','새로 틀림','최종 성공'],
            [[s,'195',str(b),str(c),str(a)] for s,(a,b,c) in zip(['기본','항상 전달','조건부 전달'],y)],
            [127,93,103,94,96],[2],27,10.2)
    g.body(g.X,330,'조건을 두면 손상은 32건 줄었다. 그 대신 기본에서 틀린 문제를 45건 덜 고쳤다. 따라서 전체 성공은 13건 줄었다. 손상을 더 중요하게 본다면 어느 지점에서 선택이 달라질까?')
    g.head(391,'손상 한 건을 얼마나 무겁게 볼지 바꿔 보자')
    g.body(g.X,414,'세로축은 고친 수에서 손상 비용을 뺀 점수다. 가로축의 2는 한 건을 망칠 때 두 건을 고친 이득이 사라진다는 뜻이다.',z=10)
    X=lambda x:g.X+42+x*129
    Y=lambda x:612-x*.76
    for num in (50,100,150,200):
        g.stroke(X(0),Y(num),X(3),Y(num),g.rule)
        g.txt(X(0)-10,Y(num)+3,str(num),9,'R',g.slate,'right')
    for num in range(4):
        g.stroke(X(num),Y(0),X(num),Y(200),g.rule)
        g.txt(X(num),Y(0)+16,str(num),9.5,'B',g.slate,'center')
    for label,(_,b,c),col in zip(['항상 전달','조건부 전달'],y[1:],[g.plum,g.teal]):
        g.stroke(X(0),Y(b),X(3),Y(b-3*c),col,2)
        for num in (1,2):g.circle(X(num),Y(b-num*c),4.2,col,g.white)
        g.txt(X(3)+9,Y(b-3*c)+4,label,10,'B',col)
    cross=(190-145)/(53-21)
    g.circle(X(cross),Y(190-53*cross),5,g.navy,g.white)
    g.stroke(X(cross),Y(190-53*cross)-6,X(cross),Y(182),g.navy,.85)
    g.txt(X(cross)+7,Y(180)+3,'약 1.41에서 동점',10.1,'B',g.navy)
    g.box(652,78,'손상을 두 배로 치면 결과가 뒤집힌다',
          '항상 전달은 190 - 2 × 53 = 84점, 조건부는 145 - 2 × 21 = 103점이다. 이 차이는 예시로 정한 비용에서 나온다. 실제 사용자의 손해나 선호를 측정한 적은 없다.')
    g.finish('withhold_scores.csv  ·  기존 어휘의 새 이력, 별칭, Granite 2B, 고정 구절',
             '앞 헤드가 95% 넘게 몰렸다는 말은 네 판정끼리만 비교한 비율이다. 위치를 맞힐 확률이 95%라는 뜻은 아니다. 이 비용 대조는 총점과 손상을 확인한 뒤 추가했다.')


def squares(g):
    g.top('채점 단위','세 상태를 맞혔는데 왜 두 번만 성공일까?',
          '펜과 북을 각각 거절하거나 승인하면 네 상태가 나온다. 각 상태에서 두 물건 모두 정답일 때만 초록 점을 찍는다. 초록 점끼리 선 하나로 연결된 경우만 변경 성공으로 센다.')
    g.head(172,'가로로는 북만, 세로로는 펜만 판정을 바꾼다')
    g.body(g.X,196,'숫자의 앞은 펜, 뒤는 북의 판정이다. 0은 거절, 1은 승인이다. 두 판정을 한꺼번에 바꾼 대각선은 평가하지 않는다.',z=10)
    for n,(mask,cap,want) in enumerate([(3,'나란히 두 상태',1),(9,'대각선 두 상태',0),(7,'세 상태',2)]):
        x=g.X+81+176*n
        g.rect(x-81,233,162,213,g.cloud,6)
        g.txt(x,259,cap,11.5,'B',g.navy,'center')
        pts=[(x+(-39 if i%2==0 else 39),301+71*(i//2)) for i in range(4)]
        valid=[bool(mask&(1<<i)) for i in range(4)]
        e=b=0
        for a,c in [(0,1),(0,2),(1,3),(2,3)]:
            draw=valid[a] and valid[c]
            e+=int(draw)
            b+=int(valid[a]!=valid[c])
            g.stroke(*pts[a],*pts[c],g.teal if draw else '#B1C5CE',3.5 if draw else 1.4)
        assert e==want and 2*e+b==2*sum(valid)
        for i,(u,v) in enumerate(pts):
            g.circle(u,v,17.4,g.teal if valid[i] else g.white,g.teal if valid[i] else '#A2B4BF')
            g.txt(u,v+3.7,f'{i:02b}',10.3,'B',g.white if valid[i] else g.slate,'center')
        g.txt(x,425,f'변경 {e}개 성공',11.5,'B',g.teal if e else g.slate,'center')
    g.body(g.X,474,'왼쪽과 가운데는 두 상태에서 두 물건을 맞혔다. 왼쪽은 펜이 거절된 채로 북 판정만 바뀐 한 선에서 성공한다. 가운데는 두 상태가 서로 대각선에 있어 성공한 선이 없다.')
    g.head(540,'네 변경 중 정확히 세 개를 맞히는 경우는 없다')
    g.body(g.X,565,'오른쪽에서 아직 틀린 점은 11 하나다. 이 점에 닿은 두 선이 한꺼번에 실패한다. 이 상태의 답을 모두 고치면 두 선이 함께 성공해 4개가 된다. 반대로 처음에 세 선을 모두 맞혔다고 가정하면 그 선들의 양 끝이 네 점 전부를 포함해 마지막 선도 맞게 된다.')
    g.box(642,90,'논문에서 변경을 독립 표본으로 세지 않은 이유',
          '한 답이 여러 변경에 들어간다. 같은 이력에 속한 판정 조합을 통째로 묶어서 차이를 비교해야 한다. 네 물건 문제에서는 답 하나가 최대 네 변경에 쓰인다.',g.sky,g.aqua)
    g.finish('review_grid.py  ·  두 물건의 성공과 실패를 배치한 16가지 예 중 세 가지',
             '그림은 점수 계산을 위한 예시다. 상태마다 성공한 물건 수가 한 개이거나 0개이면 둘 다 빈 점으로 표시한다. 실제 실험에서는 개별 정답 수도 별도로 보존했다.')


def site(g):
    g.top('키와 값을 따로 바꾸는 이유','면봉의 거절을 읽자 렌치가 회색이 됐다',
          '렌치는 회색에서 흰색으로 바꾸기로 했다. 면봉을 빨강에서 초록으로 바꾸자는 요청은 거절했다. 모델은 렌치의 색을 물었을 때 회색이라고 답했다. 면봉의 어느 정보가 답을 움직였을까?')
    def record(bit,cell):
        return g.row('site_margin_example',peer_value=bit,which=cell)
    sample=record(0,'RR')
    assert (sample['story'],sample['status'],sample['q'],sample['peer'])==('36','1000','0','1')
    picks=[r for r in g.read('g2_withhold_fixed_trace') if r['cohort']=='new' and r['group']=='same'
           and r['story']=='36' and r['status']=='1000']
    assert {r['q']:r['name'] for r in picks if r['q'] in ('0','1')}=={'0':'wrench','1':'cotton swab'}
    g.head(172,'렌치의 승인과 질문은 계속 그대로 뒀다')
    g.body(g.X,195,'키는 그 자리에서 읽을 양에 관여하고, 값은 그만큼 읽어 올 정보다. 면봉을 승인한 문장도 계산해 두고 한 헤드에서 면봉 판정 한 자리의 키와 값을 각각 가져왔다.',z=10.2)
    g.txt(g.X,248,'면봉 자리를 읽은 비중',10,'B',g.slate)
    for i,s in enumerate(['거절 문장의 값','승인 문장의 값']):
        g.txt(g.X+250+i*171,248,s,10.3,'B',g.navy,'center')
    for i,(a,title,src) in enumerate([('R','거절 키','p'),('A','승인 키','pk')]):
        y=261+77*i
        g.rect(g.X,y,155,68,g.cloud,5)
        g.txt(g.X+12,y+25,title,11.3,'B',g.navy)
        g.txt(g.X+143,y+25,g.pc(sample[src],2),11,'B',g.plum,'right')
        g.rect(g.X+12,y+42,131,7,g.rule,1)
        g.rect(g.X+12,y+42,131*float(sample[src])/.20,7,g.plum,1)
        for j,b in enumerate(['R','A']):
            r=record(0,a+b)
            yes=r['choice']=='5'
            assert yes==(b=='A') and r['choice'] in ('5','7')
            x=g.X+169+171*j
            g.rect(x,y,162,68,g.mint if yes else g.rose,5)
            color=g.teal if yes else g.red
            g.txt(x+81,y+26,'흰색   정답' if yes else '회색   오답',12.5,'B',color,'center')
            g.txt(x+81,y+48,'점수 차이    '+format(float(r['d']),'+.2f'),10.5,'B',color,'center')
    g.body(g.X,431,'점수는 흰색에서 회색을 뺀 값이다. 막대 오른쪽 끝은 전체 가중치의 20%다.',z=9.2,col=g.slate)
    g.head(474,'값 교체의 효과는 어떤 키를 쓰느냐에 따라 달랐다')
    g.body(g.X,498,'첫째 줄에서 면봉의 값만 바꾸면 점수가 22.43 오른다. 둘째 줄에서 같은 두 값을 바꾸면 7.80 오른다. 면봉의 거절 키에서 그 정보를 더 많이 읽었고, 최종 색 점수의 변화도 더 컸다.')
    g.body(g.X,553,'반대로 면봉까지 승인한 문장에서는 렌치를 흰색이라고 맞혔다. 여기에 거절 키만 넣어도 흰색이고 거절 값만 넣어도 흰색이었다. 둘을 한꺼번에 넣었을 때 회색이라는 오답이 돌아왔다.')
    for bit in (0,1):
        assert record(bit,'C')['choice']=='5'
        assert (record(bit,'U')['choice']=='5')==bool(bit)
    g.box(637,94,'면봉의 값을 바꾸지 않고도 고친 방법',
          '앞 헤드가 고른 렌치의 판정 위치에 뒤 헤드의 네 판정 몫을 모으면 면봉의 승인과 거절에서 모두 흰색이라고 답했다. 네 판정에 똑같이 나누면 면봉이 거절된 문장에서는 회색이 남았다.')
    g.finish('site_margin_example.csv  ·  Granite 2B, 신규 동일 이름, 이력 36, 질문 0과 상대 1',
             '양방향 재현과 전달 복구가 되며 균등에서 실패한 12쌍 중 결과가 가장 큰 점수 오차를 견디는 사례다. 각 칸은 여덟 후보 중 1위를 기준으로 채점했다. 두 점수의 차이는 반올림했다.')


def joint_rescue(g):
    g.top('실패 재현과 복구','같은 오답을 양방향으로 확인한 횟수',
          '다른 판정이 바뀌면 렌치처럼 답도 함께 바뀐 경우를 모았다. 실수한 답을 고치는 것과, 맞혔던 문장에 같은 실수를 유발하는 것을 한 쌍에서 모두 확인했다.')
    r=g.row('linked_rescue_paths',tag='g2',own=1,path='both')
    n,fix,replay,two,carry,hit,uniform=(int(r[k]) for k in 'n repair repeat two carry intersection u_intersection'.split())
    assert (n,fix,replay,two,carry,hit,uniform)==(304,185,150,75,275,75,63)
    g.head(170,'승인된 물건의 답이 다른 판정을 따라간 304쌍')
    g.body(g.X,194,'승인된 물건을 묻고 상대의 판정만 바꾼 2,304쌍 중 304쌍이 이 유형이다. 아래 숫자는 상대 한 자리의 키와 값을 함께 바꿔서 어느 방향으로 답을 바꿀 수 있었는지 나타낸다.',z=10.1)
    for j,s in enumerate(['오답을 고쳤다','고치지 못했다']):
        g.txt(g.X+222+186*j,254,s,10.6,'B',g.navy,'center')
    for i,title in enumerate(['오답을 재현했다','재현하지 못했다']):
        y=266+71*i
        g.txt(g.X,y+35,title,10.3,'B',g.slate)
        for j,num in enumerate([[two,replay-two],[fix-two,n-fix-replay+two]][i]):
            x=g.X+136+186*j
            g.rect(x,y,173,61,g.mint if i+j==0 else g.cloud,6)
            g.txt(x+86.5,y+38,str(num)+'쌍',16.5,'B',g.teal if i+j==0 else g.navy,'center')
    g.head(444,'왼쪽 위 75쌍을 어떤 방법이 고쳤을까?')
    g.rect(g.X,465,g.U*uniform/two,29,g.teal,3)
    g.rect(g.X+g.U*uniform/two,465,g.U*(two-uniform)/two,29,g.plum,3)
    g.txt(g.X+13,484,'균등과 위치 전달이 모두 고침    63쌍',10.6,'B',g.white)
    g.txt(g.R-10,484,'전달만 12쌍',10.2,'B',g.white,'right')
    g.body(g.X,519,'위치 전달은 304쌍 중 275쌍을 고쳤다. 양방향 재현까지 된 75쌍도 여기에 모두 들었다. 나머지 200쌍은 한 자리를 양방향으로 바꿔 보는 검사로 같은 결과를 확인하지 못했다.')
    g.body(g.X,576,'75쌍에 해당하는 서로 다른 오답 질문은 73개다. 같은 질문에서 바꿀 수 있는 다른 물건이 세 개라 하나의 오답이 여러 쌍에 포함될 수 있다.')
    u=g.row('site_margin_counts',tag='g2',own=1,condition='with_carry',eps=.25)
    assert (u['pairs'],u['wrong_questions'],u['histories'])==('59','58','29')
    g.box(637,94,'점수 차이가 작아서 우연히 뒤집힌 결과일까?',
          '최종 후보 점수를 각각 최대 0.25까지 불리하게 움직여도 최소 59쌍은 기본 두 답, 한 자리 교체 두 답, 위치 전달 두 답을 전부 유지한다. 실제 실행의 오차가 항상 이 범위에 든다고 보장하지는 않는다.',g.sky,g.aqua)
    g.finish('linked_rescue_paths.csv  ·  site_margin_counts.csv  ·  Granite 2B, 신규 동일 이름',
             '분모는 처음부터 두 답이 갈린 경우 중 상대 결정을 따라간 사례다. 단일 경로의 필요성이나 모든 모델의 동작을 증명하지 않는다. Qwen 1.5B의 자기 승인 51쌍에서는 양방향이 0쌍이었다.')


def toggle(g):
    g.top('값이 답을 바꾼 조건','같은 문장에서 키만 바꿔 보면?',
          '렌치와 면봉이 모두 승인된 쪽에서 시작한다. 렌치의 정답은 흰색이다. 문장을 고정하고 면봉의 키를 두 가지로 둔다. 그 키에서 면봉의 값만 바꾸면 렌치의 답이 뒤집힐까?')
    def get(code):
        return g.row('site_margin_example',peer_value=1,which=code)
    assert [get(v)['choice'] for v in ['RR','RA','AR','AA']]==['7','5','5','5']
    g.head(176,'면봉 자리의 값만 바꿀 때 나오는 렌치의 답')
    for j,lab in enumerate(['면봉 거절 값','면봉 승인 값']):
        g.txt(g.X+206+126*j,208,lab,10.2,'B',g.slate,'center')
    for i,key in enumerate('RA'):
        y=220+74*i
        g.txt(g.X,y+24,'거절 키' if i==0 else '승인 키',11.5,'B',g.navy)
        wt=float(get('RR')['pk' if not i else 'p'])
        g.txt(g.X,y+44,f'해당 자리 {100*wt:.2f}%',10,'R',g.slate)
        for j,value in enumerate('RA'):
            r=get(key+value);x=g.X+154+126*j;old=r['choice']=='7'
            g.rect(x,y,104,56,g.rose if old else g.mint,5)
            g.txt(x+52,y+23,'회색' if old else '흰색',12.4,'B',g.red if old else g.teal,'center')
            g.txt(x+52,y+42,format(float(r['d']),'+.2f'),10.3,'R',g.slate,'center')
        g.arrow(g.X+262,y+28,g.X+276)
        g.txt(g.R-4,y+32,'답이 바뀜' if not i else '같은 정답',11,'B',g.red if not i else g.teal,'right')
    g.body(g.X,375,'아래 숫자는 흰색 점수에서 회색 점수를 뺀 값이다. 승인 키에서도 차이는 커졌지만 선택은 흰색으로 유지됐다. 반면 거절 키에서는 점수 차이가 0을 지나며 답도 바뀌었다.',z=10.1)
    g.head(442,'처음부터 답이 갈린 사례만 고르면 생기는 문제')
    g.body(g.X,470,'렌치처럼 답이 바뀐 예를 먼저 고르면 원래 정답과 오답의 점수 차이가 다를 수 있다. 자기 승인을 고정한 1,536개 질문에서 다른 물건 세 개를 하나씩 바꿔 4,608번을 다시 셌다.',z=10.1)
    r=g.row('site_margin_toggles',tag='g2',own=1)
    assert [int(r[k]) for k in ['r_only','both','a_only']]==[566,87,7]
    colors=[g.plum,g.aqua,g.teal,g.slate]
    for i,(title,n) in enumerate(zip(['거절 키에서만','두 키 모두','승인 키에서만','어느 쪽도 아님'],[566,87,7,3948])):
        x=g.X+i*130
        g.rect(x,520,122,74,g.cloud,6)
        g.txt(x+61,543,title,10,'B',colors[i],'center')
        g.txt(x+61,576,f'{n:,}건',15.9,'B',g.navy,'center')
    g.box(622,101,'653건과 94건을 비교한 이유',
          '거절 키로 읽을 때 답이 옛 색에서 새 색으로 바뀐 653건은 566건과 87건을 더한 수다. 승인 키에서는 87건과 7건을 더한 94건이었다. Qwen 1.5B에서는 30건과 22건이었다. 같은 기준이 두 모델에서 같은 크기의 차이를 만들지는 않았다.',g.sky,g.aqua)
    g.finish('site_margin_example.csv  ·  site_margin_toggles.csv  ·  자기 승인, 고정 구절',
             '무관한 다른 물건의 거절 값에는 내 물건의 옛 색, 승인 값에는 내 물건의 새 색을 답해야 전환으로 센다. 색 이름 자체를 다른 물건에서 복사하는 현상은 따로 구분한다.')


def extra(g):
    g.top('두 판정에 더 줄 몫','Qwen에서 증가분은 어디로 보내야 할까?',
          '두 판정에 쓸 몫이 20%에서 40%로 늘어난다고 하자. 보정한 점수로 두 번째 판정을 골랐다. 새로 얻은 20%p만 그 자리에 줄 수도 있고, 전체를 그곳에 모을 수도 있다.')
    g.head(175,'예시     두 판정의 몫과 나머지 토큰의 몫')
    for j,(lab,col) in enumerate([('첫 번째',g.aqua),('두 번째',g.teal),('나머지',g.slate)]):
        x=g.X+116+j*127
        g.rect(x,192,9,9,col,2);g.txt(x+15,201,lab,9.5,'R',g.slate)
    for i,(title,a,b) in enumerate([('기본',12,8),('비례',24,16),('선택',12,28),('전부',0,40)]):
        y=216+i*37
        g.txt(g.X,y+18,title,10.5,'B',g.navy)
        x=g.X+92
        for v,col in [(a,g.aqua),(b,g.teal),(100-a-b,g.slate)]:
            if v:
                w=v*(g.U-92)/100
                g.rect(x,y,w,25,col)
                g.txt(x+w/2,y+17,str(v)+'%',9.7,'B',g.white,'center',w-2)
                x+=w
    g.body(g.X,380,'실험에서는 원래 합에 따라 증가분을 다르게 계산했다. 비례, 선택, 전부에서 한 질문에 더한 양과 나머지 토큰에 배분하는 규칙은 같다.',z=10.1)
    g.head(448,'512묶음 중 네 답을 모두 맞힌 수')
    for j,lab in enumerate(['기본','비례','선택','전부']):
        g.txt(g.X+191+92*j,479,lab,10.5,'B',g.slate,'center')
    for i,(t,sp,lab) in enumerate([('fixed','plain','구절   ·   원문'),('free','plain','생성   ·   원문'),
                                 ('fixed','shop','구절   ·   작업장'),('free','shop','생성   ·   작업장')]):
        y=488+31*i
        g.txt(g.X,y+19,lab,10.6,'B',g.navy)
        for j,method in enumerate(['base','mass','selected','all']):
            x=g.X+191+92*j
            n=g.row('increment_scores',tag='q15',task=t,split=sp,method=method)['bundles']
            if j==2:g.rect(x-42,y,84,26,g.mint,4)
            g.txt(x,y+18,n,11,'B' if j==2 else 'R',g.teal if j==2 else g.navy,'center')
    g.box(626,99,'늘어난 몫을 고른 곳에 주면 항상 좋을까?',
          '원문에서는 선택이 비례를 앞섰다. 전부를 보낸 결과는 더 높았다. 작업장 구절에서는 선택이 비례보다 3개 적었다. 작업장 생성에서는 1,024개 질문 중 133개만 개입 시점에 도달했다. 문장이 바뀌면 같은 방법도 다르게 작동한다.')
    g.finish('increment_scores.csv  ·  increment_timing.csv  ·  Qwen 1.5B, 두 물건 128이력',
             '구절은 후보 중 한 색, 생성은 열두 토큰 안에 처음 나온 색을 채점했다. 생성은 영어 is를 처음 쓴 직후에만 개입하며, 해당 시점까지 오지 않은 답도 분모에 남긴다.')


def names_twice(g):
    import json
    h=json.loads((g.D/'g2_role_swap_config.json').read_bytes())['histories'][0]
    assert h['names']==['ticket','bottle','basket','cup'] and h['order']==[1,2,3,0]
    assert h['peers']==[2,3,0,1] and h['colors']=='12035647'
    g.top('한 이름이 두 번 나오는 문제','입장권이 두 줄에 있으면 어디를 읽어야 할까?',
          '입장권의 색을 파랑에서 초록으로 바꾸려고 한다. 한 줄에 물건이 둘이다. Target 뒤의 물건만 그 줄의 결정을 따른다. Other 뒤의 물건은 참고로 적은 이름이다.')
    g.head(170,'입장권이 적힌 두 줄만 확대해 보자')
    for i,rev in enumerate((False,True)):
        y=187+i*150
        g.rect(g.X,y,g.U,136,g.cloud,7)
        g.txt(g.X+15,y+24,'A    원래 입력' if not rev else 'B    표지만 교환한 입력',11,'B',g.navy)
        g.txt(g.R-15,y+24,'정답   초록' if not rev else '정답   파랑',11.6,'B',g.teal,'right')
        for j,items in enumerate([('basket','ticket'),('ticket','basket')]):
            a=y+37+j*45;active=i+j==1
            if active:g.rect(g.X+10,a,g.U-20,39,g.mint,5)
            g.txt(g.X+20,a+24,'2행' if j==0 else '4행',10.5,'B',g.slate)
            for k,name in enumerate(items):
                target=k==i
                x=g.X+77+151*k
                g.txt(x,a+24,'Target' if target else 'Other',10.4,'B',g.teal if target else g.slate)
                g.txt(x+48,a+24,name,11.4,'B' if name=='ticket' else 'R',g.navy)
            g.txt(g.R-21,a+24,'거절' if not j else '승인',11,'B',g.red if not j else g.teal,'right')
    g.body(g.X,505,'이름과 승인·거절은 그대로다. 네 줄에서 Target과 Other를 서로 바꾸면 입장권에 적용되는 결정은 네 번째의 승인에서 두 번째의 거절로 바뀐다. 같은 색으로 답하면 둘 중 하나는 틀린다.',z=10.1)
    g.head(571,'두 답을 모두 맞힌 쌍    /    1,536쌍')
    for j,title in enumerate(['기본','균등','위치 전달','주인 제공']):
        g.txt(g.X+200+88*j,604,title,10,'B',g.slate,'center')
    for i,tag in enumerate(('g2','q15')):
        y=617+38*i
        g.txt(g.X,y+19,g.names[tag],11,'B',g.navy)
        for j,mode in enumerate(('base','uniform','original','route')):
            z=g.row('projection_crossover',tag=tag,orientation='main',kind='conflict',method=mode)
            g.txt(g.X+200+88*j,y+19,z['both'],12,'B',g.teal if j==2 else g.navy,'center')
    g.body(g.X,708,'주인 제공은 입장권의 판정이 있는 줄을 미리 알려 준다. 이때도 색을 고르는 일은 모델이 한다.',z=10)
    g.finish('role_data.py  ·  projection_crossover.csv  ·  이력 0, 질문 0, 원래 상태 1000',
             '첫 이력에서 질문한 물건의 요청만 승인한 예다. 1행과 3행에는 병과 컵이 등장한다. 네 줄의 판정이 전부 같은 사례 등 정답이 바뀌지 않는 쌍은 위 표에서 분리했다.')


def role_signal(g):
    from math import fsum
    import csv
    def read(tag):
        need=[('inside_first','1000'),('inside_swap_last','0010'),('inside_last','1000'),('inside_swap_first','0010')]
        with (g.D/(tag+'_role_swap.csv')).open(encoding='utf8') as f:
            rr={(a['style'],a['status']):a for a in csv.DictReader(f) if a['story']==a['q']=='0'}
        bank=[rr[k] for k in need]
        assert [z['owner'] for z in bank]==['3','1','3','1']
        points=[[float(z['e'+str(i)]) for i in range(4)] for z in bank]
        role=[fsum([a,-b,c,-d])/4 for a,b,c,d in zip(*points)]
        return [*points,role]
    g.top('표지와 이름의 조합','두 단서가 함께 있을 때만 남는 점수',
          '앞의 입장권 질문으로 네 문장을 만들었다. 표지 이름만 바꾸거나, 표지와 물건을 묶어 양쪽 순서를 바꾼다. 네 줄 모두에 같은 조작을 한다. 색과 판정 단어는 그대로 둔다.')
    g.head(172,'4행에서 나오는 이름과 표지')
    cases=[('A   원문','Target  ticket','Other  basket'),('B   표지만 바꿈','Other  ticket','Target  basket'),
           ('C   두 칸을 옮김','Other  basket','Target  ticket'),('D   둘 다','Target  basket','Other  ticket')]
    for j,(a,b,c) in enumerate(cases):
        y=187+34*j
        g.rect(g.X,y,g.U,29,g.mint if j in (0,2) else g.cloud,4)
        g.txt(g.X+13,y+19,a,10.4,'B',g.navy)
        for i,name in enumerate((b,c)):
            g.txt(g.X+168+139*i,y+19,name,10.7,'B' if name=='Target  ticket' else 'R',g.navy)
        g.txt(g.R-12,y+19,'승인',10,'B',g.teal,'right')
    g.box(336,90,'각 행에서   (A − B + C − D) ÷ 4   를 계산한다',
          '표지의 순서에만 따라 변하는 부분이나 이름의 순서에만 따라 변하는 부분은 서로 지워진다. 남은 항이 역할의 단서인지 보려면, 실제로 필요한 행을 고르는지 확인해야 한다.',g.sky,g.aqua)
    g.head(462,'입장권을 물었을 때 Granite 앞 헤드의 점수')
    values=read('g2')
    for j in range(4):g.txt(g.X+153+100*j,490,str(j+1)+'행',10.4,'B',g.slate,'center')
    for i,row in enumerate(values):
        y=500+i*29
        g.txt(g.X,y+19,'ABCD'[i] if i<4 else '남은 항',10.6,'B',g.navy)
        for j,n in enumerate(row):
            x=g.X+153+100*j
            peak=j==row.index(max(row))
            if peak:g.rect(x-42,y,84,26,g.mint,4)
            g.txt(x,y+18,f'{n:+.3f}',10.5,'B' if peak else 'R',g.teal if peak else g.navy,'center')
    i=values[-1].index(max(values[-1]))+1;j=values[-1].index(min(values[-1]))+1
    g.body(g.X,675,f'남은 항은 A에서 {i}행을, 부호가 반대인 B에서 {j}행을 선택했다. 정답에 필요한 행은 A에서는 4행, B에서는 2행이다. 이 예에서의 선택과 전체 성과는 따로 봐야 한다.',z=10.2)
    g.finish('g2_role_swap.csv  ·  원래 1000과 주인 교환 0010  ·  첫 이력에서 선택한 입장권 질문',
             '같은 위치에서 소프트맥스를 취하기 전의 점수다. 반올림 전 가장 큰 행을 표시했다. 알려진 문장 구조로 네 입력을 구성하므로 자연 대화의 일반적인 역할 이해를 입증하지 않는다.')


def pages():
    from guide_results import matched,actual,synonyms,receivers,one_bit,sign
    return [axes,threshold,selective,squares,site,joint_rescue,toggle,extra,names_twice,role_signal,matched,actual,synonyms,receivers,one_bit,sign]
