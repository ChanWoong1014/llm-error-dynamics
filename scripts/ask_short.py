"""Make the Korean short version from a retained Word-converted ASK 2026 template.

Run with python-docx and lxml. The unmodified reference stays in runs/ask.
Only local aggregate tables are used. No model or remote application is used.
"""
import argparse,csv,copy,hashlib,os
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

from lxml import etree as ET
from docx import Document
from docx.shared import Twips,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE=Path(__file__).resolve().parents[1]
D=BASE/'results'/'stage2'
WORK=BASE/'runs'/'ask'
SOURCE=WORK/'reference.docx'
HASH='522a93b6133782d2ee5e512a04b02ada862c95ae7dcb4a891e54ca77c6ecdb2d'
OUTPUT=BASE/'output'/'ASK-short.docx'
K_TITLE='독립 갱신에서 언어 모델의 판정 간섭과 질문 대조'
E_TITLE='Contrasting Queries for Independent State Updates'
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'

def read(name):
    with (D/f'{name}.csv').open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def find(rs,**cols):
    a=[r for r in rs if all(r[k]==str(v) for k,v in cols.items())]
    assert len(a)==1,cols
    return a[0]
def pct(x,k=1):return f'{100*float(x):.{k}f}'
def elem(tag,**attrs):
    v=OxmlElement('w:'+tag)
    for k,c in attrs.items():v.set(qn('w:'+k),str(c))
    return v
def xml(r):
    return ET.tostring(r,xml_declaration=True,encoding='UTF-8',standalone=True)
def make_par(p,text,*,bold=None,keep=False):
    target=copy.deepcopy(p)
    template=next(target.iter(W+'r'),None)
    fmt=template.find(W+'rPr') if template is not None else None
    for child in list(target):
        if child.tag!=W+'pPr':target.remove(child)
    pr=target.find(W+'pPr')
    if keep and pr.find(W+'keepNext') is None:
        pr.insert(1 if pr.find(W+'pStyle') is not None else 0,elem('keepNext'))
    run=elem('r')
    fmt=copy.deepcopy(fmt) if fmt is not None else elem('rPr')
    if bold is not None:
        for tag in ('b','bCs'):
            old=fmt.find(W+tag)
            if old is not None:fmt.remove(old)
        i=1 if fmt.find(W+'rFonts') is not None else 0
        fmt.insert(i,elem('b',val=int(bold)))
        fmt.insert(i+1,elem('bCs',val=int(bold)))
    run.append(fmt)
    for i,line in enumerate(text.split('\n')):
        if i:run.append(elem('br'))
        n=elem('t')
        n.text=line
        run.append(n)
    target.append(run)
    return target

def native_table(headers,rows,widths):
    assert len(headers)==len(widths) and sum(widths)<=4920
    word=Document()
    t=word.add_table(rows=len(rows)+1,cols=len(headers))
    t.alignment=WD_TABLE_ALIGNMENT.CENTER
    t.autofit=False
    pr=t._tbl.tblPr
    for name in ['tblStyle','tblLook','tblW','tblCellMar','tblBorders']:
        el=pr.find(W+name)
        if el is not None:pr.remove(el)
    pr.insert(0,elem('tblW',type='dxa',w=sum(widths)))
    borders=elem('tblBorders')
    for k in ['top','left','bottom','right','insideH','insideV']:
        size=8 if k in ('top','bottom') else 4
        borders.append(elem(k,val='single' if k in ('top','bottom','insideH') else 'nil',
                            sz=size,color='000000' if size==8 else '888888'))
    pr.insert(2,borders)
    mar=elem('tblCellMar')
    for key,v in [('top',20),('left',20),('bottom',20),('right',20)]:
        mar.append(elem(key,w=v,type='dxa'))
    pr.append(mar)
    for col,width in zip(t.columns,widths):col.width=Twips(width)
    for i,contents in enumerate([headers,*rows]):
        assert len(contents)==len(headers)
        row=t.rows[i]
        rp=row._tr.get_or_add_trPr()
        rp.append(elem('cantSplit'))
        if i==0:rp.append(elem('tblHeader'))
        for j,(cell,s,width) in enumerate(zip(row.cells,contents,widths)):
            cell.width=Twips(width)
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0]
            p.alignment=(WD_ALIGN_PARAGRAPH.RIGHT if i and j and str(s).replace('.','',1).isdigit()
                         else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.keep_with_next=True
            p.paragraph_format.keep_together=True
            p.paragraph_format.space_before=Pt(0)
            p.paragraph_format.space_after=Pt(0)
            p.paragraph_format.line_spacing=1.05
            p.paragraph_format.first_line_indent=Twips(0)
            run=p.add_run(str(s))
            run.font.name='Times New Roman'
            run._r.rPr.rFonts.set(qn('w:eastAsia'),'바탕체')
            run.bold=i==0
            run.font.size=Pt(9)
    return copy.deepcopy(t._tbl)

def write_body(doc):
    b=doc.find(W+'body')
    ps=b.findall(W+'p')
    front=b.find(W+'tbl')
    section=b.find(W+'sectPr')
    rows=front.findall(W+'tr')
    assert len(rows)==10 and ps[0].find('.//'+W+'sectPr') is not None
    summ=read('binding_summary')
    tests=read('binding_tests')
    modes=['base','erase_p','uniform','query_hard','route']
    results=[];address=[]
    for tag,title,short in [('g2','Granite 2B','Granite'),('q15','Qwen 1.5B','Qwen 1.5'),
                             ('k21','Kanana 2.1B','Kanana'),('q3','Qwen 3B','Qwen 3'),
                             ('s17','SmolLM2 1.7B','SmolLM2')]:
        a=read(tag+'_binding_stats')
        def score(k,metric='robust'):
            return pct(find(a,mode=k,metric=metric,split='binding')['mean'])
        def addr(k):return float(find(summ,tag=tag,group='all',metric=k)['mean'])
        assert addr('match_positive')==1.
        results.append([short,*[score(m) for m in modes]])
        address.append([title,f"{addr('m'):.2f}",f"{addr('abs_p'):.2f}",
                        pct(addr('target_beats_other')),pct(addr('query_beats_other'))])
    def test(method,ref):return find(tests,tag='g2',method=method,reference=ref)
    t=test('query_hard','base')
    assert (t['fixed'],t['lost'])==('141','11')
    assert results[0][1:]==['59.4','83.4','77.9','84.8','91.8']
    assert pct(t['mean'],2)=='25.39' and float(t['holm_p'])<.001
    assert round(float(test('base','erase_m')['holm_p']),4)==.0625
    abstract=('소형 언어 모델은 서로 독립인 변경 요청 중 한쪽의 판정만 달라져도 다른 물건의 답까지 바꾼다. '
              '질문한 물건과 첫째 판정을 받은 물건을 교차하여, 특정 어텐션 헤드에서 두 물건의 일치 신호와 질문에 공통인 선호를 분리했다. '
              '다섯 모델에서 모두 일치 신호가 나타났다. 두 질문의 가중치 비율을 대조하자 '
              'Granite 2B의 네 응답 동시 정답률은 59.4%에서 84.8%로 높아졌다. '
              '별도 128개 이력에서 한 질문만 평균 질의로 보정해도 균등 배분보다 7.81%p 높았다. Qwen 1.5B에서는 위치 적중률이 올라도 정답률은 개선되지 않았다.')
    for idx,text in [(0,K_TITLE),(2,'익명'),(4,E_TITLE),(6,'Anonymous'),(8,abstract)]:
        cell=rows[idx].find(W+'tc')
        pp=cell.findall(W+'p')
        first=int(idx==8)
        v=make_par(pp[first],text)
        cell.replace(pp[first],v)
        for p in pp[first+1:]:cell.remove(p)
    for el in list(b):
        if el is not ps[0] and el is not front and el is not section:b.remove(el)
    def insert(el):b.insert(b.index(section),el)
    def head(s):insert(make_par(ps[1],s,keep=True))
    def text(s,keep=False):insert(make_par(ps[2],s,keep=keep))
    def tbl(title,labels,data,widths):
        insert(native_table(labels,data,widths))
        insert(make_par(ps[7],'<'+title+'>',bold=True))
    head('서론')
    text('펜의 색을 파랑에서 회색으로 바꾸는 요청은 승인되었다. 북의 색을 노랑에서 빨강으로 바꾸는 요청은 거절되었다. 이때 Granite 2B는 펜의 최종 색이 파랑이라고 답했다. 같은 기록에서 북의 판정만 승인으로 바꾸면 펜의 답도 회색으로 바뀌었다. 두 경우 모두 북의 색은 맞혔다. 네 색이 서로 다르므로 이 오류는 다른 물건의 색을 그대로 복사한 결과로 설명할 수 없다.')
    text('기존 연구는 상태 변화에 따른 개체 추적[1]과 과거 값의 잘못된 선택[2], 여러 역할에 공유되는 이진 신호의 영향을 분석했다[3]. 특정 구간으로 주의를 유도하는 방법도 제안되었다[4]. 여기서는 한 질문에 무관한 판정이 다른 질문에는 필수라는 조건을 둔다. 질문한 대상의 판정을 올바르게 찾는 신호가 존재하는지, 이 신호를 이용하면 바뀌어야 하는 답과 유지해야 하는 답이 함께 개선되는지 검증한다.')
    head('독립 갱신 평가')
    text('영문 이력 하나에 두 물건, 서로 다른 네 색, 각 물건의 변경 승인 또는 거절을 명시했다. 승인되면 제안 색을, 거절되면 원래 색을 쓴다. 두 판정의 네 조합마다 두 질문을 따로 입력하여 여덟 응답을 얻었다. 모델별 대화 형식에서 응답 시작 구절 “The final color is” 다음 위치의 네 후보 점수 중 최대를 골랐다. 네 색은 모든 모델에서 각각 한 토큰이다.')
    tbl('표 1. 펜은 승인 상태인 관측 사례', ['북 판정','질문','정답','기본','위치 제공'],
        [['거절','펜','회색','파랑','회색'],['거절','북','노랑','노랑','노랑'],
         ['승인','펜','회색','회색','회색'],['승인','북','빨강','빨강','빨강']],[1040,780,860,860,1260])
    text('한 물건의 판정을 고정한 채 다른 판정을 바꾸고, 전후 두 물건에 대한 네 답이 모두 옳을 때만 성공으로 센다. 고정할 물건 두 가지와 판정 두 가지를 조합해 이력당 네 묶음이 생긴다. 이 묶음들은 일부 응답을 공유하므로 통계 분석에서는 이력 단위를 유지한다. 표 1은 별도 사례로, 마지막 열은 질문한 물건의 판정 위치를 지정한 내부 개입이다.')
    text('Qwen2.5 1.5B와 3B, Granite 3.3 2B, Kanana 1.5 2.1B, SmolLM2 1.7B의 지시 학습 모델을 단일 RTX 5060에서 실행했다. 초기 평가 이력 96개에서 다섯 모델의 3,840개 응답 중 다른 물건의 색을 선택한 사례는 없었다. 반면 바꾼 물건에 두 번 모두 맞게 답하면서 고정한 물건의 답까지 바꾼 경우는 Granite에서 384묶음 중 65개였다. 65개 모두 거절을 승인으로 바꾸는 방향에서 오답이 정답이 된 사례다. 따라서 답의 전환을 곧바로 손상으로 간주해서는 안 된다.')
    head('질문 대상과 판정 대상의 교차')
    text('개발 이력 24개에서 마지막 입력 위치의 헤드 출력을 하나씩 교체했다. 교체에는 질문하지 않은 물건의 판정만 바꾼 입력을 썼다. 출력 투영 직전의 헤드 벡터 하나를 교체하고 이후 층을 다시 계산했다. 제안 색과 원래 색의 점수 차가 바뀐 판정 쪽으로 가장 많이 움직인 헤드를 모델별로 고정했다. Granite에서는 0부터 센 20층 18번 헤드가 선택되었다.')
    text('두 판정 단어를 고정하고 질문 대상과 첫째 판정의 주인을 바꿨다. 각 요인을 +1과 −1로 부호화하여 x, y로 표시한다. 두 판정의 주의 가중치를 a₁, a₂라 하면 네 입력의 로그 비율 T는 다음과 같이 정확히 분해된다.',True)
    f=make_par(ps[2],'T = log(a₁/a₂) = P + xJ + yK + xyM',keep=True)
    pr=f.find(W+'pPr')
    pr.insert(len(pr)-1,elem('jc',val='center'))
    insert(f)
    text('P는 네 T의 평균으로, 두 질문과 두 배치에 공통인 선호다. J와 K는 각 요인의 개별 효과다. M은 네 경우에서 xyT를 평균한 값이다. 두 부호가 같으면 첫째가 자기 판정이므로 M이 양수이면 일치할 때 상대적 가중치가 커진다. P에는 단어와 그 앞 문맥의 영향도 포함된다.')
    text('분해에는 네 입력이 필요하다. 같은 기록에서 현재 질문의 T에서 다른 질문의 T를 빼고 2로 나누면 xJ + xyM이 남는다. 이 값이 양수면 첫째, 음수면 둘째 판정에 두 가중치의 합을 모두 주고 동률은 반씩 나눈다. 다른 위치와 값 벡터는 보존한다. 두 판정 위치만 필요하고 어느 쪽이 질문 대상인지는 알려 주지 않는다. 균등 배분, 공통항 제거, 정확한 위치 제공과 비교한다.')
    head('결과와 해석')
    text('이전 이력과 조합이 겹치지 않는 128개 이력에서 이름 11개와 색 8개를 표집했다. 여덟 이력마다 사실의 묶음, 신구 순서, 판정 순서를 균형 있게 배치했다. 분해에는 두 판정 대상 배열을 모두 쓰고 정답률은 미리 배치한 한 배열의 이력당 여덟 응답에서 구했다. 표 2에서 원래 비율과 질문 대조는 각 방법으로 자기 판정 위치를 맞힌 비율이다.',True)
    tbl('표 2. 일치 성분과 판정 위치 적중률(%)',['모델','M','|P|','원래 비율','질문 대조'],address,[1600,540,600,1020,1040])
    text('각 모델에서 128개 이력과 네 단어 조합을 교차한 512개 조건 모두 M이 양수였다. Granite에서는 81.4%의 조건에서 |P|가 |M|보다 컸다. 첫째가 거절이고 둘째가 승인인 경우의 평균 P는 2.55였고 반대 배열에서는 −0.99였다. 어느 위치를 선호하는지는 단어 조합에 따라 달라졌다.',True)
    tbl('표 3. 512묶음의 네 답 동시 정답률(%)',['모델','기본','P 제거','균등','대조','위치'],results,[1100,680,820,700,730,730])
    text('표 3의 ‘대조’는 두 질문의 로그 비율 차이를 쓴다. ‘위치’는 두 판정 중 질문 대상의 판정에 두 몫을 전부 준다. Granite에서 대조는 기존 512묶음 중 141개를 고치고 11개를 손상시켰다. 순증가는 25.39%p였다. 이력을 5,000회 복원 추출한 대응 차이의 95% 구간은 ['+pct(t['lo'],2)+', '+pct(t['hi'],2)+']%p였다. 여덟 이력씩 묶어 추출한 구간은 ['+pct(t['block_lo'],2)+', '+pct(t['block_hi'],2)+']%p였다.')
    text('Granite에서 기본과 M 제거, P 제거와 기본, M만 남긴 경우와 균등, 질문 대조와 원 비율 선택, 질문 대조와 기본의 다섯 비교를 평가 전 고정했다. 이력별 차이의 양측 부호 무작위화 검정에 Holm 보정을 적용했다. 일치 성분만 남기면 균등보다 6.05%p 높았다(보정 p<0.001). 그러나 기본에서 M을 삭제한 감소 폭은 1.95%p로 불확실했다(보정 p=0.0625). 나머지 세 비교는 모두 보정 p<0.001이었다.')
    text('Qwen 3B에서 대조는 판정 위치 적중률을 67.9%에서 97.5%로 높였지만 동시 정답률은 96.5%로 유지되었다. SmolLM2는 위치를 모두 맞혀도 네 답 중 하나 이상을 자주 틀렸다. 두 판정에 주는 총 가중치를 보존했으므로 위치를 정확하게 고르는 일만으로 충분한 정보가 다음 층에 전달된다고 볼 수 없다.')
    head('공통 선호의 출처와 단일 질문 보정')
    text('두 질문에서 함께 나타난 선호는 어디서 왔을까? 앞 자료와 물건 및 색 조합이 겹치지 않는 160개 이력을 만들었다. 질문 대상과 판정 대상의 배치를 고정한 채 판정 단어의 네 조합을 각각 입력했다. 마지막 위치의 질의 벡터를 Q, 두 판정 위치의 키 벡터 차이를 D라 하면 로그 비율은 모델별 상수 c에 대해 cQ·D다.')
    text('네 조합에서 구한 평균을 Q0, D0라 할 때 Q=Q0+q, D=D0+d로 놓았다. 두 벡터의 내적은 공통 기준, 질의 변화, 키 변화, 두 변화의 곱으로 나뉜다. 각 항을 두 질문과 두 배치에 걸쳐 평균하면 앞서 정의한 P의 네 성분을 얻는다. 한 성분씩만 원래 로그 비율에서 빼고 두 판정의 가중치 합을 유지한 채 다시 배분했다.')
    pf=read('preference_summary')
    ptests=read('preference_tests')
    def contrast(tag,method,ref='base'):return find(ptests,tag=tag,method=method,reference=ref)
    def contribution(tag,k):return float(find(pf,tag=tag,split='pref',metric='first_'+k)['mean'])
    def score(tag,mode,sp='pref'):return pct(find(read(tag+'_preference_stats'),split=sp,mode=mode,metric='robust')['mean'])
    def a_line(title,mo):
        return [title,score('g2',mo),score('q15',mo),score('g2',mo,'lexical'),score('g2',mo,'phrasing')]
    r=contrast('g2','meanq')
    assert (r['fixed'],r['lost'])==('170','10') and float(r['holm_p'])<.001
    assert round(contribution('g2','all_p'),3)==-2.679 and round(contribution('g2','drop_k'),3)==-2.788
    assert round(contribution('g2','drop_q'),3)==.071 and round(contribution('g2','mix'),3)==.039
    assert float(contrast('g2','drop_k','drop_q')['holm_p'])<.001
    text('Granite에서 첫째 판정을 거절에서 승인으로 바꿨을 때 P의 평균 변화는 −2.679였다. 키 변화가 −2.788, 질의 변화가 +0.071, 교호가 +0.039였다. 키 성분을 제거하면 질의 성분을 제거했을 때보다 네 답 동시 정답률이 19.38%p 높았다. 모델별 일곱 비교에 Holm 보정한 p는 0.001 미만이었다.')
    text('위 분해는 여러 가상 입력이 필요하다. 검색의 질의 보정[5]과 캐시 압축의 평균 질의[6]를 참고해 앞의 128개 중 처음 24개 이력에서 위치 회전 전 질의 384개를 평균했다. 새 입력에서는 평균 질의를 해당 위치에 맞게 회전해 두 키의 차이와 내적했다. 여기에 c를 곱해 T에서 빼고 다시 두 위치의 비율로 변환했다. 두 판정의 위치만 주고 정답 색이나 판정의 주인은 알려 주지 않았다.',True)
    tbl('표 4. 별도 이력의 네 답 동시 정답률(%)',['방법','G 원문','Q 원문','G 어휘','G 문장'],
        [a_line(*p) for p in [('기본','base'),('키 제거','drop_k'),('질의 제거','drop_q'),('평균 질의','meanq'),('두 질문','paired')]],[1070,920,920,945,945])
    text('G는 Granite 2B, Q는 Qwen 1.5B다. 키와 질의 제거는 각각 P의 해당 변화 성분만 지웠다. 표 4의 두 질문은 표 3의 대조와 달리 비율 차이의 크기도 이용해 두 판정에 연속적으로 배분했다. 어휘와 문장은 첫 64개 이력에서 규칙과 판정에 쓰인 승인·거절 단어를 함께 바꾸거나 판정 단어와 이름을 유지한 채 주변 표현을 바꿨다.')
    extra=find(read('preference_extra'),tag='g2',split='pref',method='meanq',reference='uniform')
    assert pct(extra['mean'],2)=='6.25' and round(float(extra['holm_48']),4)==.0014
    text('Granite 원문에서 평균 질의 보정은 640묶음 중 170개를 고쳤고 10개를 잃었다. 순증가는 25.00%p였고 95% 구간은 ['+pct(r['lo'],2)+', '+pct(r['hi'],2)+']%p였다(보정 p<0.001). 균등 배분('+score('g2','uniform')+'%)보다 6.25%p 높았다(95% 구간 ['+pct(extra['lo'],2)+', '+pct(extra['hi'],2)+']%p). 이 비교는 사후 탐색으로, 48개 비교에서 Holm 보정한 p는 0.0014였다.')
    text('Qwen 1.5B의 평균 질의 보정은 위치 적중률을 58.2%에서 92.4%로 높였지만 동시 정답률은 개선되지 않았다. Granite의 문장 변경 조건에서도 이득은 작았다.')
    def repairs(t):return find(read('repair_preference_summary'),tag=t,split='pref')
    a,b1=repairs('g2'),repairs('q15')
    assert all(tuple(int(z[k]) for k in ('errors','fix_d','d_and_h','d_and_s','lost_s'))==e
               for z,e in [(a,(145,110,98,86,6)),(b1,(183,20,16,2,7))])
    text('어느 단계에서 차이가 생겼는지 개별 오답을 다시 확인했다. 두 판정의 몫을 정확한 위치에 모두 주면 Granite는 145개 중 110개, Qwen 1.5B는 183개 중 20개를 고쳤다. 보정 후 선호한 한쪽에 몰아줘도 이 중 각각 98개와 16개를 고쳤지만, 비율대로 나누면 86개와 2개였다. 비율 배분으로 새로 틀린 6개와 7개는 별도로 셌다.')
    head('새 이력과 자유 생성에서의 검증')
    def uniform_test(stem,sp,m):
        return find(read('uniform_tests'),tag='g2',source=stem,split=sp,method=m)
    u=uniform_test('writer','direct','meanq')
    assert [int(u[k]) for k in ('ref_count','trial_count','fixed','lost')]==[399,439,40,0]
    assert float(u['holm16'])<.001 and pct(u['mean'],2)=='7.81'
    best=find(read('offset_sweep'),tag='g2',split='direct',mode='uniform')
    assert (best['peak_count'],best['original'])==('409','399')
    text('앞의 사후 비교를 본 뒤 균등 대비 16개 비교를 정했다. 별도 128이력에서 Granite의 네 답 성공은 기본 309개, 균등 399개, 평균 질의 439개였다. 균등보다 7.81%p 높았다(95% 구간 ['+pct(u['lo'],2)+', '+pct(u['hi'],2)+']%p, Holm 보정 p<0.001). 사후에 평가 정답으로 균등의 제안 색 점수에 더할 상수를 최적화해도 최대 409개였다.')
    g=uniform_test('free_cal','plain','meanq_hard')
    assert (g['ref_count'],g['trial_count'])==('355','421') and float(g['holm16'])<.001
    z=find(read('response_changes'),tag='g2',split='plain',reference='base',method='meanq_hard')
    assert z['gain_total']=='83' and z['gain_word']=='71' and z['lost_total']=='1'
    def check(sp,m):
        r=find(read('free_cal_summary'),tag='g2',split=sp,mode=m)
        return int(r['quads'])
    assert [check(s,m) for s in ['plain','shop'] for m in ['base','meanq_hard','focus']]==[339,421,512,459,463,512]
    text('또 다른 128이력에서는 응답 구절 없이 최대 12토큰을 탐욕 생성했다. 첫 단어가 맞아야 정답이다. 같은 24이력에서 구절 없이 평균을 다시 구하고 보정 후 한쪽에 몰아줬다. Granite의 512묶음 중 기본 339개, 균등 355개, 보정 421개가 맞았다(균등 대비 보정 p<0.001). 복구한 83개 중 71개는 전후 모두 한 단어와 선택적 마침표만 썼다. 같은 이력을 작업장 표현으로 바꾸면 459개에서 463개로 늘었다. 질문한 물건의 줄만 남기면 두 표현 모두 512개가 맞았다.')
    head('결론 및 한계')
    text('Granite에서는 판정 단어가 키를 통해 읽을 위치까지 바꾸는 효과가 컸다. 평균 질의로 그 영향을 줄이자 실제 정답이 늘었다. Qwen에서는 위치만 정확히 지정해 고칠 수 있는 답이 적었고, 두 위치에 나눠 주는 강도에 따라서도 결과가 달라졌다.')
    text('두 판정 위치를 아는 합성 과제다. 학습된 헤드 배율이나 입력 분리가 더 유리할 수 있다. 문법과 판정 규칙이 주어지면 직접 풀 수도 있다. 다른 문장과 과제로 일반화되는지는 불확실하다.')
    text('연구 지원 도구로 생성형 AI를 실험 코드 작성, 분석 및 원고 초안 작성에 활용했다.')
    insert(make_par(ps[21],'참고문헌',keep=True))
    refs=['Z. Tang et al., “Do Language Models Track Entities Across State Changes?” ICML, 2026.',
          'J. Guo et al., “When Context Changes: Understanding Update Failures in LLMs,” arXiv 2609.38866, 2026.',
          'K. Shu, “Shared relations, specific choices: conditional sensitivity and competing pathways in language models,” arXiv 2611.01809, 2026.',
          'Q. Zhang et al., “Tell Your Model Where to Attend: Post-hoc Attention Steering for LLMs,” arXiv 2311.02262, 2023.',
          'P. Karypis et al., “How Calibration Content Shapes Attention-Based Reranking,” arXiv 2609.17764, 2026.',
          'W. Mao et al., “TriAttention: Efficient Long Reasoning with Trigonometric KV Compression,” arXiv 2604.04921, 2026.']
    for i,ref in enumerate(refs,1):insert(make_par(ps[22],f'[{i}] '+ref))
    assert len(doc.findall('.//'+W+'sectPr'))==2
    clean=''.join(doc.itertext())
    assert not any(s in clean for s in ['에이전트','somewhere','@','홍길동','그림 1','INCLUDEPICTURE'])
    assert len(b.findall(W+'tbl'))==5 and len(b.findall(W+'sectPr'))==1

def build(path,out):
    assert path.resolve()!=out.resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HASH,'Use the retained converted template.'
    with ZipFile(path) as z:original={k:z.read(k) for k in z.namelist()}
    parts=dict(original)
    body=ET.fromstring(parts['word/document.xml'])
    write_body(body)
    parts['word/document.xml']=xml(body)
    for name in ['word/media/image1.png','word/media/image2.png','word/_rels/settings.xml.rels']:
        del parts[name]
    def edit(name,filter_):
        r=ET.fromstring(parts[name])
        for el in list(r):
            if filter_(el):r.remove(el)
        parts[name]=xml(r)
    edit('word/_rels/document.xml.rels',lambda n:n.get('Id') in ('rId12','rId13','rId14'))
    edit('word/settings.xml',lambda n:n.tag==W+'attachedTemplate')
    edit('[Content_Types].xml',lambda n:n.get('Extension')=='png')
    # The legacy header for even pages is inactive in Word. Remove its historical
    # volume label in case a third-party viewer exposes it. Layout is unchanged.
    header=ET.fromstring(parts['word/header1.xml'])
    for r in header.iter(W+'t'):r.text=''
    parts['word/header1.xml']=xml(header)
    cp=ET.fromstring(parts['docProps/core.xml'])
    for el in list(cp):cp.remove(el)
    for k,value in [('title',K_TITLE),('creator','Anonymous')]:
        ET.SubElement(cp,'{http://purl.org/dc/elements/1.1/}'+k).text=value
    parts['docProps/core.xml']=xml(cp)
    edit('docProps/app.xml',lambda e:ET.QName(e).localname not in ('Application','DocSecurity','AppVersion'))
    keep=['styles.xml','numbering.xml','footer1.xml','footer2.xml','header2.xml','fontTable.xml','theme/theme1.xml']
    for k in keep:assert original['word/'+k]==parts['word/'+k]
    for name,x in parts.items():
        if name.endswith('.rels'):assert b'TargetMode="External"' not in x
        if name.endswith('.xml'):ET.fromstring(x)
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=7) as z:
        for k,v in parts.items():z.writestr(k,v)
    with ZipFile(tmp) as z:assert z.testzip() is None
    d=Document(tmp)
    assert len(d.sections)==2 and len(d.tables)==5
    assert d.tables[0].cell(0,0).text==K_TITLE and d.tables[0].cell(4,0).text==E_TITLE
    assert all(len([p for p in d.paragraphs if p.text.startswith('<표 '+str(i)+'.')])==1 for i in range(1,5))
    tmp.replace(out)
    print(out,len(d.paragraphs),'paragraphs',len(d.tables),'tables')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=SOURCE)
    a=p.parse_args()
    build(a.source,OUTPUT)
