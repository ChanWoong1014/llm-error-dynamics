"""Build the review manuscript's numerical tables directly from paired results.

No GPU inference. The example was selected after looking at outcomes. The
information available to each method is described in the text. Run the complete
audit before using --package. Nothing is uploaded.
"""
from pathlib import Path
from collections import Counter
from itertools import product
from hashlib import sha256
import argparse,re,zipfile,io
from paper_results import table,only,sel,fmt,pct,pv,interval

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'article'
TITLE='다른 물건의 판정이 언어 모델의 답을 바꾸는 경로'
TAGS={'g2':'Granite','q15':'Qwen'}
FORMS={'fixed':'구절','free':'생성'}
STYLE={'same':'동일','alias':'별칭'}
OPS={'base':'기본','uniform':'균등','carry':'전달'}
COHORT={'repeat':'기존','new':'신규'}
TEXT=[]
def command(name,body):
    assert re.fullmatch('[A-Za-z]+',name)
    TEXT.append(r'\newcommand{\Fx'+name+'}{'+str(body)+'}')
def tblock(name,cols,head,rows,title,note):
    def row(seq):
        assert len(seq)==len(cols),(head,seq)
        return ' & '.join(map(str,seq))+r' \\'
    h=head.split()
    command(name,'\n'.join([r'\begin{tab}{'+cols+'}',row(h),r'\midrule',
          *(row(v) if v is not None else r'\midrule' for v in rows),
          r'\end{tab}',r'\capline{'+title+'}',r'\hint{'+note+'}']))
def num(x):return format(int(x),',')
def wide(file,rec):
    order=table(file)
    record=only(table('multiplicity_detail'),file=file,row=order.index(rec)+1,probability='p')
    assert abs(float(record['raw'])-float(rec['p']))<1.e-10
    return pv(record['wide'])
def example():
    src=table('purse_example')
    cases=table('format_agreement')
    r=only(cases,tag='g2',cohort='dev',group='same',own=1)
    assert (r['joint'],r['joint_carry'],r['joint_uniform'],r['joint_both'])==('82','62','20','20')
    body=[]
    for t,x in product(FORMS,('1011','0011')):
        v=only(src,q=3,status=x,task=t)
        assert (v['old'],v['new'],v['target'])==('yellow','green','green')
        assert v['carry']=='green' and v['base']==v['uniform']==('yellow' if x[0]=='0' else 'green')
        def bar(k):
            z=float(v[k])
            assert 0<z<1
            return r'\portion{'+fmt(100*z,2)+'}{'+fmt(21*z,3)+'}{'+('rust' if k=='late_pants' else 'teal')+'}'
        body.append([FORMS[t] if x[0]=='1' else '','승인' if x[0]=='1' else '거절',
                     bar('early_target'),bar('late_pants'),bar('late_target'),
                     '노랑' if x[0]=='0' else '초록','초록'])
    tblock('Example','lllllll','형식 바지 앞쪽·지갑 뒤쪽·바지 뒤쪽·지갑 기본 전달',body,
          '지갑의 최종 색을 물은 실제 예시. 바지의 판정 한 단어만 다르다.',
          r'막대는 개입 전의 각 헤드에서 판정 네 개 안의 비율(\%)을 뜻한다. 오른쪽 두 열은 실제 답이다. 지갑은 두 문맥에서 모두 초록이 정답이다.')
    a=[]
    for tag,cohort,label in [('g2','dev','Granite 탐색'),('q15','dev','Qwen 탐색'),
                             ('g2','repeat','Granite 기존'),('g2','new','Granite 신규')]:
        for own in (1,0):
            z=only(cases,tag=tag,cohort=cohort,group='same',own=own)
            assert z['n']=='2304'
            a.append([label if own else '','승인' if own else '거절',
                *[num(z[k]) for k in ['fixed','free','joint','joint_uniform','joint_carry','joint_both','base','uniform','carry']]])
    tblock('Pattern','ll'+'r'*9,'실험 자기 구절 생성 공통 균등 전달 교집합 전체기본 균등 전달',a,
        '다른 판정을 따라간 쌍에서의 복구와 전체 2,304쌍에서의 정답. 같은 이름만 비교했다.',
        '공통은 두 형식 모두 상대 판정을 따라간 쌍이다. 바로 뒤 세 열은 그중 균등과 전달이 복구한 쌍과 두 방법의 교집합이다. 끝 세 열은 전체 중 두 형식의 전후 네 답이 모두 맞은 수다.')
def carry():
    src=table('carry_summary');a=[];look=table('carry_lookup')
    tt=table('carry_tests')
    for tag,t,g in product(TAGS,FORMS,STYLE):
        if (t,g)==('fixed','same') and a:a.append(None)
        meta=dict(tag=tag,task=t,group=g)
        def method(m):return only(src,method=m,metric='choice',**meta)
        r=method('carry')
        assert int(r['added'])-int(r['lost'])==int(r['all_edits'])-int(method('base')['all_edits'])
        u=only(tt,tag=tag,split=t+'_'+g,reference='uniform')
        q=only(look,**meta)
        a.append([TAGS[tag] if (t,g)==('fixed','same') else '',FORMS[t] if g=='same' else '',STYLE[g],
                  pct(int(q['e_hits'])/3072),*[num(method(m)['all_edits']) for m in ['base','uniform','here','carry','route']],
                  r['added']+'/'+r['lost'],fmt(100*float(u['mean']),1,True),pv(u['holm48'])])
    tblock('Eights','lll'+'r'*9,'모델 형식 이름 위치 기본 균등 앞만 전달 주인 획득/손실 차이 조정',a,
          '탐색 48이력에서 여덟 답을 모두 맞힌 변경 수. 한 행의 분모는 1,536이다.',
          r'위치는 앞쪽 헤드가 해당 판정 위치를 맞힌 비율(\%, 3,072질문)이다. 획득과 손실은 전달과 기본 사이의 변경 수다. 차이와 조정은 전달에서 균등을 뺀 성공률 차이(\%p)와 48개 비교에 Holm을 적용한 $p$값이다.')
def withhold():
    src=table('withhold_scores');tt=table('withhold_tests');a=[]
    for c,t,g in product(COHORT,FORMS,STYLE):
        if c=='new' and (t,g)==('fixed','same'):a.append(None)
        meta=dict(cohort=c,task=t,group=g)
        def z(m):return only(src,method=m,**meta)
        sel=z('selective');always=z('carry')
        assert sel['success']==str(int(z('base')['success'])+int(sel['add'])-int(sel['lose']))
        eq=only(tt,metric='success',reference='permuted',**meta)
        a.append([COHORT[c] if (t,g)==('fixed','same') else '',FORMS[t] if g=='same' else '',STYLE[g],
             num(sel['n']),*[num(z(m)['success']) for m in ['base','uniform','carry','selective']],
             always['lose']+'/'+sel['lose'],fmt(100*float(eq['mean']),1,True),pv(eq['holm40'])])
    tblock('Gate','lll'+'r'*8,'어휘 형식 이름 적용 기본 균등 항상 조건부 손실 순열차 조정',a,
          'Granite의 새 96이력. 각 행에서 3,072번의 질문과 1,536번의 변경을 평가했다.',
          r'적용은 조건부로 전달한 질문 수다. 네 방법의 성공과 항상/조건부의 손실은 여덟 답을 기준으로 센다. 순열차는 조건부 성공률에서 같은 횟수로 적용한 순열 평균을 뺀 값(\%p)이다. 조정은 40개 비교의 Holm 값이다.')
def direction(name,rec,n,scale=1):
    return [fmt(float(rec['mean'])*scale,2,True),interval(rec,2,scale),
            '/'.join(rec[k] for k in ['above','equal','below']),
            pv(rec['holm'+str(n)]),wide(name,rec)]
def peer():
    src=table('peer_effects');tests=table('peer_effect_tests')
    assert len(tests)==4
    a=[]
    for cohort,g,name in [('new','same','신규 동일'),('new','alias','신규 별칭'),('repeat','same','기존 동일')]:
        if a:a.append(None)
        for m,label in OPS.items():
            def rec(i,t):return only(src,cohort=cohort,group=g,method=m,task=t,own=i,tag='g2')
            x,y=rec(1,'fixed'),rec(0,'fixed')
            f,h=rec(1,'free'),rec(0,'free')
            assert x['n']==y['n']==h['n']==f['n']=='2304'
            a.append([name if m=='base' else '',label,fmt(x['absolute'],2),fmt(y['absolute'],2),
                      fmt(x['signal'],2),num(x['both']),num(y['both']),num(f['both']),num(h['both'])])
    tblock('Peers','ll'+'r'*7,'자료 처리 $S_1$ $S_0$ $T$ 구절·승인 구절·거절 생성·승인 생성·거절',a,
          'Granite에서 점수의 변화와 고정한 물건의 두 답을 모두 맞힌 횟수.',
          '승인과 거절은 질문한 물건의 판정이다. 성공 수는 2,304쌍 기준이다. 같은 응답은 상대 물건을 바꿔 세 번 사용한다. 신규 동일에서 사전에 정한 비교를 아래에 모았다.')
    a=[]
    for k,label in [('approved',r'$S_1(U)-S_1(C)$'),('interaction',r'위 차이 $-[S_0(U)-S_0(C)]$'),
                    ('signal',r'$T(C)-T(U)$'),('both',r'생성 승인 동시 정답 $C-U$')]:
        a.append([label,*direction('peer_effect_tests',only(tests,metric=k),4,100 if k=='both' else 1)])
    tblock('PeerTests','lrrrrr',r'비교 평균 95\%구간 양/동/음 국소 전체',a,
       '신규 동일 이름 48이력에서 균등(U)과 전달(C)을 비교한 네 가지 검정.',
       r'생성 항목은 \%p다. 구간은 이력 5천 회 재표집으로 구한 평균의 백분위 범위다. 국소와 전체는 방향에 대한 양측 부호검정에 각각 4개와 633개 비교를 묶어 Holm을 적용한 값이다.')
def sites():
    src=table('site_swap_summary');tests=table('site_swap_tests');a=[];b=[]
    methods={'native':'기본','uniform':'균등','carry':'전달'}
    assert len(tests)==10
    for tag,label in TAGS.items():
        if a:a.append(None);b.append(None)
        for g,owner in [('held_yes','상대·승인'),('held_no','상대·거절'),('self','자기')]:
            def v(m):return only(src,tag=tag,group=g,method=m)
            z=v('native'); u=v('uniform');c=v('carry')
            for item in [z,u,c]:
                assert abs(float(item['joint'])-float(item['key'])-float(item['value']))<1e-8
                assert abs(float(item['h'])-float(item['vr'])+float(item['va']))<1e-8
            a.append([label if g=='held_yes' else '',owner,
                      *[pct(z[k],2) for k in ['p_r','p_a']],
                      *[fmt(z[k],2) for k in ['vr','va','h']],
                      *[fmt(t['joint'],2) for t in [z,u,c]],fmt(z['native'],2)])
        for j,r in enumerate(sel(tests,tag=tag)):
            what=r'$H$' if r['metric']=='h' else r'$J$'
            dest='자기' if r['split']=='self' else '상대'
            ref='0' if r['reference']=='zero' else methods[r['reference']]
            b.append([label if not j else '',what,dest,methods[r['method']]+' $-$ '+ref,*direction('site_swap_tests',r,10)])
    tblock('Site','ll'+'r'*9,r'모델 위치 $a_R$ $a_A$ $V_R$ $V_A$ $H$ 기본$J$ 균등$J$ 전달$J$ 입력',a,
       '신규 동일 이름에서 한 자리의 키와 값을 바꾼 결과. 교체 위치가 상대일 때 자기 판정을 표시했다.',
       r'$a_R,a_A$는 기본에서 그 단어가 받는 문장 전체 가중치(\%)다. 두 $V$ 열은 해당 키에서 값만 바꾼 점수 차이다. 입력은 단어를 바꿔 기본 모델을 다시 실행한 점수 차이다.')
    tblock('SiteTests','llll'+'r'*5,r'모델 효과 위치 비교 평균 95\%구간 양/동/음 국소 전체',b,
       '사전에 정한 키와 값의 열 가지 비교. 상대 위치는 질문 물건이 승인된 경우다.',
       r'국소와 전체는 각각 10개, 633개 검정으로 보정했다. 양/동/음은 평균에 앞서 각 이력에서 구한 차이의 부호다. 양쪽 문맥으로 교체한 결과를 이력 안에서 먼저 평균했다.')
def save(path,s):
    raw=(s.strip()+'\n').encode()
    if not path.is_file() or path.read_bytes()!=raw:path.write_bytes(raw)
def build():
    assert len(table('multiplicity_detail'))==633
    example();carry();withhold();peer();sites()
    main=(DIR/'decision-routing.tex').read_text(encoding='utf8')
    keys=list(dict.fromkeys(k for g in re.findall(r'\\cite\{([^}]+)\}',main) for k in g.split(',')))
    src=(ROOT/'paper'/'refs.tex').read_text(encoding='utf8')
    refs={re.match(r'\\bibitem\{(\w+)\}',s)[1]:s for s in src.splitlines() if s.startswith(r'\bibitem{')}
    reftext='\n'.join(refs[k] for k in keys)
    assert keys and len(keys)==len(set(keys))
    a=set(re.findall(r'\\Fx([A-Za-z]+)',main))
    b=Counter(re.findall(r'\\Fx([A-Za-z]+)','\n'.join(TEXT)))
    assert set(b)==a and all(k==1 for k in b.values()),(a-set(b),set(b)-a)
    save(DIR/'measurements.tex','\n'.join(TEXT))
    save(DIR/'references.tex',reftext)
    print('Compiled tables',len(b),'sources',len(keys))
def package():
    from pypdf import PdfReader
    dest=ROOT/'output'/'decision-routing-source.zip'
    files={f.name:f.read_bytes() for f in sorted(DIR.glob('*.tex'))}
    assert set(files)=={'decision-routing.tex','layout.tex','measurements.tex','references.tex'}
    pdf=ROOT/'output'/'pdf'/'decision-routing.pdf'
    doc=PdfReader(pdf)
    log=pdf.with_suffix('.log').read_text(encoding='utf8')
    assert not re.search(r'(?i)Overfull|Missing character|undefined references|multiply defined|unrecoverable error',log)
    assert f'({len(doc.pages)} pages,' in log
    assert len(doc.pages) in range(6,11)
    assert '다른물건의판정이' in ''.join(doc.pages[0].extract_text().split())
    names=set()
    for page in doc.pages:
        text=page.extract_text();assert '??' not in text and len(text)>270
        for item in page.get('/Annots',[]):
            obj=item.get_object()
            action=obj.get('/A',{})
            if action.get('/S')=='/URI':names.add(str(action['/URI']))
    all_text='\n'.join(b.decode() for b in files.values())
    assert not re.search(r'(?i)\\(?:write18|openin|openout|immediate|include|shellescape)\b|[\\/](?:users|home)[\\/]|jcw02|\.venv|\x00',all_text)
    assert names==set(re.findall(r'\\paperlink\{([^}]+)\}',all_text))
    assert all(n.startswith('https://') for n in names)
    files['README.txt']=('비공개 익명 검토용 원고입니다.\n주 파일 decision-routing.tex, XeLaTeX을 두 번 이상 실행합니다.\n'
        '한글 글꼴에 따라 페이지 나눔이 달라질 수 있습니다.\n저자, 소속과 대상 학회 양식은 확정되지 않았습니다.\n').encode()
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for k,v in sorted(files.items()):
            i=zipfile.ZipInfo(k,date_time=(2026,12,14,0,0,0))
            z.writestr(i,v,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(stream) as z:
        assert z.testzip() is None and {k:z.read(k) for k in z.namelist()}==files
    dest.write_bytes(stream.getvalue())
    print('Local article',len(doc.pages),'pages',len(names),'linked sources',sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--package',action='store_true')
    arg=p.parse_args()
    build()
    if arg.package:package()
