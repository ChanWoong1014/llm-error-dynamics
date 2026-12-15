"""Korean four-page manuscript from the same-receiver evaluation, no model calls."""
import argparse,hashlib,io,json,re,zipfile
from pathlib import Path
from word_cross_stats import D,EPS,CODES,decision,config,csvrows,flip
from paper_results import fmt,pct,table,only

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'brief'
TITLE='다른 물건의 판정이 언어 모델의 답을 바꾸는 조건'
NAME='verdict-interference'
TAGS={'g2':'Granite','q15':'Qwen'}
LABELS=['기본','거절','승인','둘 다']


def write(f,text):
    path=P/f
    if path.exists() and path.read_text(encoding='utf8')==text.strip()+'\n':return
    path.write_text(text.strip()+'\n',encoding='utf8',newline='\n')


def layout():
    text=(ROOT/'article'/'layout.tex').read_text(encoding='utf8')
    text=text.split(r'\newcommand{\overviewbar}')[0].replace('다른 물건의 판정이 언어 모델의 답을 바꾸는 경로',TITLE)
    text=text.replace('left=22mm,right=22mm','left=19mm,right=19mm').replace('1.18','1.13')
    text=text.replace('네 요청의 독립 갱신','한 자리의 키와 값').replace('1.05','1.04')
    text+=r'''
\setlength{\columnsep}{8mm}
\setlength{\parskip}{2.8pt}
\setlength{\tabcolsep}{2pt}
\newcommand{\clubbar}[2]{\rlap{\color{pale}\rule{28mm}{6pt}}\makebox[28mm][l]{\color{#1}\rule{#2mm}{6pt}}}
'''
    write('layout.tex',text)


def tab(name,spec,labels,lines,caption,hint):
    def one(r):
        if r is None:return r'\midrule'
        assert len(r)==len(spec),(name,spec,r)
        return ' & '.join(r)+r' \\'
    return '\n'.join([r'\newcommand{\%s}{\begin{tab}{%s}'%(name,spec),one(labels.split()),r'\midrule',
      *map(one,lines),r'\end{tab}',r'\capline{'+caption+'}',r'\hint{'+hint+'}}'])


def blanket():
    cfg=config('g2','ar','g2_word_cross_ar')
    raw={}
    eligible=[]
    for r in csvrows('g2_word_cross_ar'):
        s=int(r['story']);x=r['status'];q=int(r['q']);j=int(r['peer'])
        old,new=map(int,r['colors'][2*q:2*q+2])
        v=[[float(r[k+str(i)]) for i in range(8)] for k in ('n000','n001','n110','n111','u00','c00')]
        raw[s,x,q,j]=[decision(t) for t in v]
        if x[q]!='1' or x[j]!='0' or int(r['loc'])>=r['order'].index(str(q)):continue
        if raw[s,x,q,j]==[old,new,new,new,old,new] and min(sorted(t)[-1]-sorted(t)[-2] for t in v)>.5:
            eligible.append(((s,x,q,j),[t[new]-t[old] for t in v],float(r['p']),float(r['pk'])))
    assert len(eligible)==9
    key,gap,p,pk=min(eligible)
    assert key==(7,'0001',3,0) and raw[7,flip('0001',0),3,0][0]==7
    assert cfg['histories'][7]==dict(story=7,names=['curtain','scarf','napkin','blanket'],
                                     colors='24153607',order='0213',frame='11')
    assert round(100*p,2)==10.29 and round(100*pk,2)==.86
    cells=[['빨강','회색'][int(v>0)]+' ('+fmt(v,2,True)+')' for v in gap]
    assert [round(x,2) for x in gap[4:]]==[-2.39,9.46]
    return tab('ExCells','lrr','커튼 거절값 승인값',[
       ['거절 키',*cells[:2]],['승인 키',*cells[2:4]]],
       '커튼의 한 자리만 바꾸고 물은 담요의 최종 색.',
       '괄호는 회색에서 빨강의 로짓을 뺀 값이다. 담요의 정답은 회색이다. 다른 여섯 색도 함께 비교했다.')


def data():
    terms=table('word_cross_terms')
    edits=table('word_cross_answers')
    sequence=table('word_cross_order')
    cab=table('word_cross_cache')
    a=[];b=[];c=[];d=[];f=[]
    for tag,name in TAGS.items():
        if a:
            for z in (a,b,c,d,f):z.append(None)
        for code,label in zip(CODES,LABELS,strict=True):
            t=only(terms,tag=tag,code=code,own=1)
            assert int(t['diff'])==int(t['fr'])-int(t['fa']) and int(t['n'])==4608
            def band(u,v):return '['+', '.join(pct(int(t[k])/4608,2) for k in (u,v))+']'
            head=[name if label=='기본' else '',label]
            a.append(head+[t['fr'],t['fa'],pct(int(t['diff'])/4608,2,True),band('low','high')])
            b.append(head+[pct(t[k],2) for k in ('mass_r','mass_a')]+[fmt(t[k],2) for k in ('v_r','v_a')])
            w=[only(edits,tag=tag,code=code,method=m) for m in ('n000','u00','c00')]
            c.append(head+[f"{int(x['edits']):,}" for x in w]+[w[-1]['fixed'],w[-1]['lost']])
            if code!='ar':continue
            for s,title in [('before','먼저'),('after','나중')]:
                y=only(sequence,tag=tag,code=code,order=s,own=1)
                ca=only(cab,tag=tag,code=code,order=s)
                d.append([name if s=='before' else '',title,y['fr'],y['fa'],pct(int(y['diff'])/2304,2,True),
                           fmt(y['g'],2,True)])
            for own,lab in [(1,'승인'),(0,'거절')]:
                t=only(terms,tag=tag,code=code,own=own)
                f.append([name if own else '',lab,t['both'],t['rev_r'],t['rev_a'],band('lower','upper')])
    return [
        tab('Switches','llrrrr','모델 변경 R A 차이 재표집',a,'상대 값에 따른 전환 수와 비율 차이.',
        r'R과 A는 거절 키와 승인 키다. 차이와 범위는 \%p로 표시했다. 변경은 기본에서 바꾼 단어다.'),
        tab('Keys','llrrrr','모델 변경 비중R 비중A 효과R 효과A',b,'키별 상대 위치의 가중치와 값 교체 효과.',
        r'비중은 전체 위치에서 차지하는 비율(\%)이다. 효과는 제안 색에서 원래 색을 뺀 로짓 차이의 증가량이다.'),
        tab('Edits','llrrrrr','모델 변경 기본 균등 전달 복구 손실',c,'판정 하나를 바꾸기 전후 여덟 답의 동시 성공.',
        '조건마다 분모는 1,536개다. 복구와 손실은 기본에서 전달로 바꿨을 때 모두 맞힌 변경의 증감 내역이다.'),
        tab('Orders','llrrrr','모델 상대 R A 차이 키차',d,'기본 표현에서 상대 자리의 순서별 비교.',
        r'각 2,304건이다. 차이는 \%p다. 키차는 상대 위치의 거절 키와 승인 키에 매긴 소프트맥스 전 점수 차이다.'),
        tab('Reverse','llrrrr','모델 자기 공통 역R 역A 점수범위',f,'기본 표현의 공통 전환과 반대 방향 전환.',
        r'공통은 두 키 모두에서 전환한 수다. 역은 반대 방향 전환 수다. 마지막 열은 점수 오차에 따른 차이의 범위(\%p)다.')]


def separate():
    r=only(table('word_cross_receivers'),tag='g2',code='ar',own=1)
    assert int(r['n'])==1536 and int(r['pair_c'])<=int(r['same'])<=int(r['wrong'])
    keep=only(table('word_cross_receivers'),tag='g2',code='ar',own=0)
    r=dict(r,keep_c=keep['c'],keep_lost=keep['c_lost'])
    return '\n'.join(r'\newcommand{\%s}{%s}'%(key,r[col]) for key,col in [
         ('KeepFixed','keep_c'),('KeepLost','keep_lost'),
         ('CountR','any_r'),('CountA','any_a'),('NW','wrong'),('NS','same'),
         ('NU','pair_u'),('NC','pair_c')])


def build():
    layout()
    write('numbers.tex','\n'.join([blanket(),*data(),separate()]))
    src=(P/(NAME+'.tex')).read_text(encoding='utf8')
    bib=(ROOT/'paper'/'refs.tex').read_text(encoding='utf8')
    keys=list(dict.fromkeys(k for v in re.findall(r'\\cite\{([^}]+)\}',src) for k in v.split(',')))
    refs={re.match(r'\\bibitem\{(\w+)\}',s)[1]:s for s in bib.splitlines() if s.startswith(r'\bibitem{')}
    write('sources.tex','\n'.join(refs[k] for k in keys))
    print('Short study',len(keys),'linked references.')


def package():
    from check_release import inspect_pdf,SAFE
    pdf=ROOT/'output'/'pdf'/(NAME+'.pdf')
    doc,pages,actions=inspect_pdf(pdf)
    keep=only(table('word_cross_receivers'),tag='g2',code='ar',own=0)
    assert ('오답'+keep['c']+'개를고치고정답'+keep['c_lost']+'개를잃었다.') in ''.join(pages[-1].split())
    assert len(pages)==4 and all(len(''.join(x.split()))>640 for x in pages)
    assert not re.search(r'Overfull|Missing character|undefined|multiply defined',pdf.with_suffix('.log').read_text(encoding='utf8'))
    files={f.name:f.read_bytes() for f in sorted(P.glob('*.tex'))}
    assert set(files)=={'layout.tex','numbers.tex','sources.tex',NAME+'.tex'}
    text='\n'.join(b.decode() for b in files.values())
    assert not SAFE.search(text) and not re.search(r'BR[A-Z]{2,}|\\(?:write18|openin|openout|immediate|include|shellescape)\b',text)
    assert {a[2] for a in actions if a[1]=='web'}==set(re.findall(r'\\paperlink\{([^}]+)\}',text))
    assert set(re.findall(r'\\bibitem\{(\w+)\}',text))=={k for s in re.findall(r'\\cite\{([^}]+)\}',text) for k in s.split(',')}
    files['README.txt']=('비공개 4쪽 검토 원고입니다. 학회 공식 양식과 저자 정보는 확정되지 않았습니다.\n'
        '주 파일 verdict-interference.tex에서 XeLaTeX을 두 번 이상 실행합니다. 한글 폰트에 따라 페이지가 바뀔 수 있습니다.\n'
        '저장된 결과의 재검산은 word-cross-evidence.zip 안의 README.md를 참고하세요.\n').encode()
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w') as z:
        for k,val in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(k,date_time=(2026,12,15,0,0,0)),val,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(mem) as z:
        assert z.testzip() is None and {k:z.read(k) for k in z.namelist()}==files
    (ROOT/'output'/(NAME+'-source.zip')).write_bytes(mem.getvalue())
    print('Verified 4 pages and local source',hashlib.sha256(mem.getvalue()).hexdigest())


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('--package',action='store_true')
    arg=parser.parse_args()
    build()
    if arg.package:package()
