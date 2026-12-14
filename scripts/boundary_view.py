"""A four-slider counterexample to scalar calibration. No models or new samples."""
from itertools import product
import math
from stage2_audit import read,D
from four_offsets import maxima,graph,STATES
from review_routing import EDGES


def optimize(scores,coverage):
    # Keep a concrete witness threshold for each maximal set of correct states.
    # Scores are machine logits. Choose midpoints rather than boundaries.
    masks=[]
    for i,row in enumerate(scores):
        v=sorted(set(row))
        thresholds=[0.,v[0]-1,v[-1]+1]+[(a+b)/2 for a,b in zip(v,v[1:])]
        keep={}
        for t in sorted(thresholds,key=lambda k:(abs(k),k)):
            mask=sum(1<<j for j,s in enumerate(row) if (s>t)==(STATES[j][i]=='1'))
            keep.setdefault(mask,t)
        masks.append({k:keep[k] for k in maxima(keep)})
    rows=[]
    for a,b,c,d in product(*masks):
        active=graph(a&b&c&d)
        values=[z[x] for z,x in zip(masks,[a,b,c,d])]
        rows.append((active.bit_count(),(active&coverage).bit_count(),-sum(map(abs,values)),values))
    return [list(v[:2])+[v[3]] for v in [max(rows),max(rows,key=lambda r:(r[1],r[0],r[2]))]]


def pack():
    if not (D/'four_offsets.csv').exists():return None
    def keep(r):
        return r['cohort']=='new' and r['group']=='same' and r['tag']=='g2'
    def key(r):return int(r['story']),int(r['q']),int(r['status'],2)
    src=[r for r in read('g2_withhold_fixed_trace.csv') if keep(r)]
    info={key(r):r for r in src}
    assert len(info)==3072
    scores={}
    for r in read('g2_withhold_fixed.csv'):
        if not keep(r) or r['mode']=='selective':continue
        k=key(r);story=info[k]
        vs=[float(r['logit'+str(j)]) for j in range(8)]
        assert int(r['choice'])==vs.index(max(vs))
        d=vs[int(story['new'])]-vs[int(story['old'])]
        scores[k,r['mode']]=(d,int(r['choice']))
    assert len(scores)==9216
    limits={(int(r['s']),r['method']):r for r in read('four_offsets_stories.csv')
            if keep(r) and r['eps']=='0'}
    assert len(limits)==144
    data=[]
    for s in range(48):
        names=[info[s,i,0]['name'] for i in range(4)]
        colors=info[s,0,0]['colors']
        def answer(x,i):return int(colors[2*i+int(x[i])])
        def success(m):
            good=[all(scores[(s,i,j),m][1]==answer(x,i) for i in range(4)) for j,x in enumerate(STATES)]
            return graph(sum(1<<j for j,b in enumerate(good) if b))
        mask=success('carry')
        bank=[]
        for m in ['base','uniform','carry']:
            actual=success(m)
            assert actual.bit_count()==int(limits[s,m]['observed'])
            v=[[scores[(s,i,k),m][0] for k in range(16)] for i in range(4)]
            assert all(map(math.isfinite,sum(v,[])))
            opt=optimize(v,mask)
            assert (opt[0][0],opt[1][1])==(int(limits[s,m]['ceiling']),int(limits[s,m]['cover']))
            bank.append(dict(d=v,ok=[int(actual>>j&1) for j in range(32)],fit=opt))
        data.append(dict(names=names,colors=colors,rows=bank))
    return dict(stories=data,changes=[(int(x,2),int(y,2),next(i for i in range(4) if x[i]!=y[i])) for x,y in EDGES])


STYLE="""
#bxMain .group{margin-top:14px}
#bxMain select{max-width:min(100%,calc(100vw - 82px))}
#bxMain .bxrows{display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:start;margin:19px 0 2px}
#bxMain p{margin:9px 0}
#bxMain h3{font-size:16px;line-height:1.5;margin:0 0 10px}
#bxMain .bxPanel{padding:16px;background:var(--bg);border-radius:10px;min-width:0}
#bxMain .bxAdjust{padding:9px;border-radius:8px;border:1px solid transparent}
#bxMain .bxAdjust.active{background:var(--light);border-color:#9fcac6}
.bxAdjust>div,.bxReadout{display:flex;align-items:baseline;flex-wrap:wrap;gap:3px 8px;justify-content:space-between}
#bxMain .bxAdjust output{font-variant-numeric:tabular-nums;font-size:15px}
#bxMain input[type=range]{display:block;width:100%;height:22px;margin:3px 0;accent-color:var(--teal);cursor:pointer;min-width:0;padding:0;background:inherit}
#bxStrip{position:relative;height:118px;margin:7px 39px 6px;font-size:13px}
#bxStrip .line,#bxStrip .zero{position:absolute;background:#9aadba}
#bxStrip .line{left:0;right:0;top:54px;height:2px}
#bxStrip .zero{top:44px;height:23px;width:1px}
#bxStrip .cut{position:absolute;top:18px;height:80px;border-left:2px dashed var(--teal)}
#bxStrip b{position:absolute;top:55px;left:50%;width:14px;height:14px;border-radius:50%;transform:translate(-50%,-50%);border:2px solid white;box-shadow:0 0 0 1px #81929b}
#bxStrip span{position:absolute;left:50%;width:max-content;transform:translateX(-50%);line-height:1.35;text-align:center;white-space:nowrap;padding:1px 4px;border-radius:4px;font-size:12px;color:var(--ink);background:var(--bg)}
#bxRead{margin-top:9px}
#bxMain .bxReadout{border-top:1px solid var(--line);padding:8px 0}
#bxRead strong{color:var(--teal)}
#bxRead strong.err,#bxMain .red{color:var(--rust)}
#bxAll{display:grid;grid-template-columns:repeat(8,1fr);gap:5px;margin-top:12px}
#bxAll button{font-variant-numeric:tabular-nums;font-size:12px;padding:5px 2px;border-radius:5px;line-height:1.32;min-width:0}
#bxAll button[data-pair="11"]{background:var(--light);color:#04524e}
#bxAll button[data-pair="01"]{background:var(--redbg);color:#8b391a}
#bxAll button[data-pair="10"]{background:#e5ecfc;color:#234267}
#bxAll button[aria-pressed=true]{outline:2px solid var(--ink);outline-offset:0;border-color:#fff}
#bxLegend{font-size:13px;color:var(--sub)}
#bxNav{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
@media(max-width:820px){#bxMain .bxrows{grid-template-columns:1fr}}
@media(max-width:410px){#bxAll{grid-template-columns:repeat(4,1fr)}#bxMain .bxPanel{padding:10px}#bxStrip{margin-inline:29px}}
"""

HTML="""
<div id="bxNav" hidden>
 <button id="bxTwo" aria-pressed="true">두 물건 · 공통 점수 조정</button>
 <button id="bxFour" aria-pressed="false">네 물건 · 같은 성공 재현</button>
</div>
<div id="bxMain" hidden>
 <div class="box">
  <h2>물건마다 다른 문턱을 쓰면 같은 문제를 풀 수 있을까?</h2>
  <p>모델은 한 물건의 최종 색을 묻는 질문에 답했습니다. 각 물건에서 <b>제안 색 점수에서 원래 색 점수를 뺀 값</b>이 문턱을 넘으면 새 색을, 그렇지 않으면 원래 색을 고르게 해 보세요. 앞 헤드가 고른 판정 한 줄을 뒤에서 읽게 한 실제 결과와 비교합니다.</p>
  <div class="group">
   <label>사용할 점수<select id="bxMethod"><option value="0">기본 모델</option><option value="1" selected>균등 배분</option><option value="2">위치 전달</option></select></label>
   <label>점수 순서가 뒤집힌 사례<select id="bxCases"></select></label>
   <button id="bxStart">첫 사례로 돌아가기</button>
  </div>
  <p id="bxContext" class="info"></p>
  <div class="bxrows">
   <div class="bxPanel">
     <h3>1. 네 물건의 문턱을 움직여 보세요</h3>
     <div id="bxSliders"></div>
     <div class="group">
       <button id="bxZero">모두 0</button><button id="bxTop">총점 최대</button><button id="bxOverlap">같은 성공 최대</button>
     </div>
   </div>
   <div class="bxPanel">
     <h3 id="bxWord"></h3>
     <p id="bxTask"></p>
     <div id="bxStrip" aria-hidden="true"></div>
     <p class="info">점선보다 오른쪽의 점만 새 색으로 읽습니다.</p>
     <div id="bxRead" aria-live="polite"></div>
     <p id="bxNotice"></p>
   </div>
  </div>
  <div id="bxTotals" class="cards" aria-live="polite"></div>
  <h3>2. 이 이력의 변경 32개 중 하나를 고르세요</h3>
  <div class="group">
   <label>이력<select id="bxStory"></select></label><label>확인할 변경<select id="bxEdit"></select></label>
  </div>
  <p id="bxLegend">각 칸은 한 판정만 바뀐 두 문장의 묶음입니다. 왼쪽은 현재 문턱, 오른쪽은 실제 위치 전달로 여덟 답을 모두 맞혔는지 나타냅니다. ○는 성공, ×는 실패입니다.</p>
  <div id="bxAll"></div>
  <p id="bxDetail"></p>
 </div>
 <div class="box">
   <h2>정답을 미리 알고 맞춘 문턱의 한계</h2>
   <p>Granite 2B에 신규 어휘 48이력의 각 판정 조합을 구절로 물었습니다. 물건마다 문턱을 따로 고를 때에는 다른 여섯 색을 무시하고 정답까지 볼 수 있습니다. 아래 두 최댓값은 서로 다른 목적에 맞춰 구했습니다.</p>
   <p id="bxLimit"></p>
   <p class="info">두 후보에 대한 사후 계산입니다. 여덟 후보를 비교한 실제 위치 전달을 성공 기준으로 삼았습니다. 모든 성적은 저장한 로짓으로 다시 계산하며 모델을 추가 실행하지 않습니다. 이력과 변경은 0부터 셉니다.</p>
 </div>
</div>
"""

SCRIPT=r"""
function initBoundary(){
 const data=D.boundary;
 if(!data)return;
 const e=id=>$('bx'+id);
 const word={truck:'트럭',wrench:'렌치',pacifier:'공갈젖꼭지',diaper:'기저귀',windshield:'앞유리','flash drive':'USB 메모리',thumbtack:'압정',suspenders:'멜빵','cotton swab':'면봉',nightstand:'침대 협탁',bathrobe:'목욕 가운','license plate':'번호판'};
 const pal='red blue green yellow black white brown gray'.split(' ').map(w=>col[w]);
 const {stories,changes}=data,ix=[0,1,2,3],states=Array.from({length:16},(_,s)=>s.toString(2).padStart(4,'0'));
 const fmt=v=>(v>0?'+':'')+v.toFixed(3),bit=(s,i)=>s>>(3-i)&1,sum=a=>a.reduce((p,j)=>p+j,0);
 const sw=(id,x)=>e(id).setAttribute('aria-pressed',String(x));
 const view=v=>{e('Main').hidden=!v;e('Normal').hidden=v;sw('Four',v);sw('Two',!v);if(!v)window.dispatchEvent(new Event('resize'));};
 e('Two').onclick=()=>view(false);e('Four').onclick=()=>view(true);e('Nav').hidden=false;
 let row,m=1,h=0,j=0,lim=[],cut=[];
 const item=q=>word[stories[h].names[q]]||stories[h].names[q];
 const shade=(q,flag)=>pal[Number(stories[h].colors[2*q+flag])];
 const colors=q=>shade(q,0)[0]+' → '+shade(q,1)[0];
 const pred=(x,i)=>Number(row.d[i][x]>cut[i]);
 const matched=(x,i)=>pred(x,i)===bit(x,i);
 const listed=[];
 stories.forEach((s,k)=>{
  const rec=s.rows[1];
  changes.forEach(([a,b,q],idx)=>{
   const gap=rec.d[q][a]-rec.d[q][b];
   if(gap>=0&&s.rows[2].ok[idx])listed.push({s:k,idx,q,gap});
  });
 });
 listed.sort((a,b)=>b.gap-a.gap);
 if(listed.length!==3)throw Error('Incorrect inversion count');
 e('Cases').add(new Option('직접 고른 변경','-1'));
 listed.forEach((a,i)=>e('Cases').add(new Option('이력 '+a.s+' · '+(word[stories[a.s].names[a.q]]||stories[a.s].names[a.q]),i)));
 stories.forEach((s,i)=>e('Story').add(new Option('이력 '+i,i)));
 function configure(reset){
   row=stories[h].rows[m];
   if(reset)cut=[0,0,0,0];
   lim=row.d.map(a=>Math.ceil(Math.max(...a.map(Math.abs)))+2);
   e('Edit').replaceChildren();
   changes.forEach(([a,b,q],i)=>e('Edit').add(new Option(i+' · '+item(q)+' / '+states[a]+' → '+states[b],i)));
   e('Sliders').replaceChildren(...ix.map(i=>{
    const t=document.createElement('div'); t.className='bxAdjust';
    t.innerHTML='<div><label for="bxShift'+i+'">'+item(i)+' · '+colors(i)+'</label><output for="bxShift'+i+'" id="bxOut'+i+'"></output></div><input id="bxShift'+i+'" type="range" min="'+(-lim[i])+'" max="'+lim[i]+'" step="any" value="0">';
    t.querySelector('input').oninput=ev=>{cut[i]=Number(ev.target.value);update()};
    return t;
   }));
   e('All').replaceChildren(...changes.map(([a,b,q],i)=>{
     const button=document.createElement('button');
     button.onclick=()=>{j=i;update()};return button;
   }));
   const ideal=sum(stories.map(s=>s.rows[m].fit[0][0]));
   const shared=sum(stories.map(s=>s.rows[m].fit[1][1]));
   const carry=sum(stories.map(s=>sum(s.rows[2].ok)));
   e('Limit').innerHTML='선택한 점수에 가장 유리한 문턱으로 총 <b>'+ideal.toLocaleString('ko-KR')+' / 1,536개</b>를 맞힐 수 있습니다. 실제 위치 전달이 맞힌 '+carry.toLocaleString('ko-KR')+'개만 남겨 다시 최적화하면 그중 <b>'+shared.toLocaleString('ko-KR')+'개</b>를 맞힐 수 있습니다. '+(shared<carry?'적어도 '+(carry-shared)+'개를 놓칩니다.':'이 조건에서는 같은 성공을 모두 재현할 수 있습니다.');
   update();
 }
 function update(){
   const [a,b,q]=changes[j],name=item(q),values=row.d[q],lo=values[a],hi=values[b];
   e('Story').value=h;e('Edit').value=j;
   e('Cases').value=listed.findIndex(x=>x.s===h&&x.idx===j);
   ix.forEach(i=>{
     e('Shift'+i).value=cut[i];
     e('Out'+i).textContent=fmt(cut[i]);
     e('Sliders').children[i].classList.toggle('active',i===q);
   });
   e('Context').textContent='이력 '+h+' · '+ix.map((i)=>item(i)+' '+(i===q?'거절 → 승인':bit(a,i)?'승인':'거절')).join(' / ');
   e('Word').textContent=name+' · '+colors(q);
   e('Task').textContent='정답은 거절일 때 '+shade(q,0)[0]+', 승인일 때 '+shade(q,1)[0]+'입니다.';
   const pos=v=>(50+50*v/lim[q]).toFixed(5)+'%';
   const mark=(i,v)=>'<b style="left:'+pos(v)+';background:'+shade(q,i)[1]+'"><span style="top:'+(i?20:-38)+'px">'+(i?'승인':'거절')+'<br>'+fmt(v)+'</span></b>';
   e('Strip').innerHTML='<div class="line"></div><div class="zero" style="left:50%"></div><div class="cut" style="left:'+pos(cut[q])+'"></div>'+mark(0,lo)+mark(1,hi);
   e('Read').innerHTML=[a,b].map((x,i)=>'<div class="bxReadout"><span>'+(i?'승인':'거절')+' · '+fmt(values[x])+'</span><strong class="'+(matched(x,q)?'':'err')+'">'+shade(q,pred(x,q))[0]+' / '+(matched(x,q)?'정답':'오답')+'</strong></div>').join('');
   const hit=matched(a,q)&&matched(b,q);
   e('Notice').innerHTML=(lo>=hi?'<b class="red">순서가 뒤집혔습니다.</b> 문턱을 어디에 두어도 이 물건의 두 답을 모두 맞힐 수 없습니다.':(hit?'<b>두 답을 맞혔습니다.</b> ':'')+'문턱이 거절 점수 이상이고 승인 점수보다 작으면 두 답이 맞습니다. 수치는 반올림해 표시합니다.');
   const full=states.map((_,x)=>ix.every(i=>matched(x,i)));
   const result=changes.map(([l,r])=>Number(full[l]&&full[r]));
   const compare=stories[h].rows[2].ok;
   const both=sum(result.map((v,i)=>v*compare[i]));
   const cell=(k,v,n)=>'<div><span>'+k+'</span><b>'+v+'</b><small>'+n+'</small></div>';
   e('Totals').innerHTML=cell('현재 문턱',sum(result)+' / 32','총점 최대 '+row.fit[0][0]+'개')+cell('실제 위치 전달',sum(compare)+' / 32','여덟 후보의 실제 선택')+cell('두 방식 모두 성공',sum(compare)?both+' / '+sum(compare):'해당 없음','같은 성공 최대 '+row.fit[1][1]+'개');
   Array.from(e('All').children).forEach((t,i)=>{
     t.dataset.pair=''+result[i]+compare[i];t.setAttribute('aria-pressed',String(i===j));
     t.setAttribute('aria-label',i+'번 '+item(changes[i][2])+' · 현재 '+(result[i]?'성공':'실패')+' · 전달 '+(compare[i]?'성공':'실패'));
     t.innerHTML='<small>'+i+'</small><br>'+(result[i]?'○':'×')+' / '+(compare[i]?'○':'×');
   });
   const n=sum([a,b].map(x=>ix.filter(i=>matched(x,i)).length));
   e('Detail').textContent='선택한 '+j+'번 변경에서 현재 문턱으로 맞힌 답은 '+n+' / 8개입니다. 실제 위치 전달은 '+(compare[j]?'여덟 답을 모두 맞혔습니다.':'한 답 이상 틀렸습니다.');
 }
 function jump(idx){
   const c=listed[idx];if(!c)return;
   h=c.s;j=c.idx;m=1;e('Method').value=m;configure(true);
 }
 e('Cases').onchange=()=>{if(+e('Cases').value<0)update();else jump(+e('Cases').value)};
 e('Story').onchange=()=>{h=+e('Story').value;j=0;configure(true)};
 e('Edit').onchange=()=>{j=+e('Edit').value;update()};
 e('Start').onclick=()=>jump(0);
 e('Method').onchange=()=>{m=+e('Method').value;configure(true)};
 e('Zero').onclick=()=>{cut=[0,0,0,0];update()};
 e('Top').onclick=()=>{cut=[...row.fit[0][2]];update()};
 e('Overlap').onclick=()=>{cut=[...row.fit[1][2]];update()};
 jump(0);
}
initBoundary();
"""


def include_boundary(text):
    begin='<section id="offset" hidden>'
    assert text.count(begin)==1
    left,tail=text.split(begin)
    current,right=tail.split('</section>',1)
    out=left+begin+HTML+'<div id="bxNormal">'+current+'</div></section>'+right
    marker=" const key=window.location.hash.slice(1);"
    assert out.count(marker)==out.count('initWithholding();')==1
    return out.replace('</style>',STYLE+'\n</style>',1).replace('initWithholding();','initWithholding();\n'+SCRIPT,1).replace(
        marker,marker+"\n if(key==='boundary'&&D.boundary){show('offset');$('bxFour').click();$('bxStart').click();return;}")
