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


def pages():return [axes,threshold]
