"""One-bit decision experiment. Pack only row indices and forced predictions."""
from itertools import product
import bit_stats as bs


def pack():
    if not (bs.D/'word_cross_bit_limits.csv').exists():return None
    out={tag:[] for tag in bs.EPS}
    for tag,code in product(bs.EPS,bs.CODES):
        limits,=[r for r in bs.csvrows('word_cross_bit_limits') if (r['tag'],r['code'])==(tag,code)]
        conf=bs.config(tag,code,tag+'_word_cross_'+code)
        lookup={}
        for r in bs.csvrows(tag+'_bit_rows_'+code):
            k=int(r['story']),r['status'],int(r['q'])
            assert k not in lookup
            values=[bs.decision([float(r[f'row{p}_{j}']) for j in range(8)]) for p in bs.Q]
            c=bs.decision([float(r['e'+str(j)]) for j in bs.Q])
            lookup[k]=''.join(map(str,[c,*values]))
        assert len(lookup)==3072
        text=''.join(lookup[k] for k in product(bs.S,bs.STATES,bs.Q))
        assert len(text)==15360 and set(text)<=set('01234567')
        out[tag].append(dict(data=text,order=[h['order'] for h in conf['histories']],
                             totals=[int(limits[n]) for n in ['zero','F','C']]))
    return out


HTML="""
<div id="btWork" hidden>
  <h2>몇 번째 줄인지 꼭 알려 줘야 할까?</h2>
  <p>아래 표에서 한 열을 눌러 네 질문이 모두 같은 줄을 읽게 해 보세요. 그다음 ‘한 비트’를 누르면 앞 헤드가 고른 단어와 첫 단어가 같은지만 이용해서 읽을 줄을 정합니다. 모든 칸은 그 자리를 직접 읽게 한 모델의 실제 답입니다.</p>
  <div class="btControls">
    <label>모델<select id="btModel"><option value="g2">Granite 2B</option><option value="q15">Qwen 1.5B</option></select></label>
    <label>승인과 거절에 쓴 단어<select id="btTerms"></select></label>
    <button id="btReset">첫 예시</button>
  </div>
  <h3>한 판정을 바꾸기 전후로 여덟 답을 모두 맞힌 수</h3>
  <div id="btCounts"></div>
  <p class="btNote">각 1,536개 변경에서 셌습니다. 공통 상한은 정답을 미리 보고 네 질문에 한 줄만 지정할 수 있을 때의 최댓값입니다. 바꾸기 전과 후에는 서로 다른 줄을 골라도 됩니다. 나머지 두 방법은 정답을 쓰지 않습니다.</p>
  <div class="btControls">
   <label>어떤 변경을 볼까요?<select id="btType">
    <option value="f">한 비트 성공 · 공통 불가</option>
    <option value="z">공통 가능 · 한 비트 실패</option>
    <option value="cf">줄 번호 성공 · 한 비트 실패</option>
    <option value="fc">한 비트 성공 · 줄 번호 실패</option>
    <option value="all">전체</option>
   </select></label>
   <label>이력과 바꿀 물건<select id="btChoice"></select></label>
   <button id="btPrev">이전</button><button id="btNext">다음</button>
  </div>
  <div id="btTrial" role="status"></div>
  <div id="btMain">
    <div class="btSide" id="btSides"><button>거절일 때</button><button>승인일 때</button></div>
    <div id="btSideInfo"></div>
    <div class="btSide" id="btModes">
       <button>한 줄 고정</button><button>한 비트</button><button>줄 번호</button>
    </div>
    <div id="btHow"></div>
    <div id="btGrid" aria-label="질문과 강제로 읽게 한 판정 위치의 비교"></div>
    <div id="btExplain" aria-live="polite"></div>
    <div id="btFollow"></div>
    <p class="btNote">한 칸의 ✓는 그 질문의 정답, ×는 오답입니다. 굵은 테두리는 현재 방식에서 지정한 줄입니다. 판정이 쓰인 위치와 단어는 미리 알려 줬습니다. 나머지 계산에도 질문 정보가 남아 있습니다. 보낸 비트 수는 이 두 헤드 사이에 추가한 선택 신호의 길이입니다.</p>
  </div>
</div>
"""

STYLE="""
#btWork h3{margin:20px 0 8px}
#btWork .btControls{display:flex;flex-wrap:wrap;align-items:end;gap:10px;margin:12px 0}
#btWork label{flex:1 1 190px;min-width:0;font-size:13px;color:var(--sub)}
#btWork select{width:100%;max-width:100%;min-height:40px;margin-top:4px}
#btWork button{min-width:0;font-size:14px;min-height:40px}
#btCounts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
#btCounts div{padding:10px 14px;border:1px solid var(--line);border-radius:10px;font-size:14px;background:#f7fafb}
#btCounts div:nth-child(2){background:#effaf6;color:#075f51}
#btCounts b{display:block;font-size:24px;margin-top:5px}
#btCounts i{display:block;background:#dae6ea;border-radius:5px;height:7px;margin:6px 0}
#btCounts em{display:block;background:#486d80;border-radius:5px;height:7px}
#btCounts div:nth-child(2) em{background:#0b806a}
#btWork .btNote{font-size:13px;color:var(--sub);line-height:1.6}
#btTrial{font-weight:700;padding:8px 0}
#btWork .btSide{display:flex;gap:6px;flex-wrap:wrap;margin:12px 0}
#btWork button[aria-pressed=true]{color:white;background:#11685f;border-color:#11685f}
#btSideInfo,#btHow,#btFollow{font-size:14px;line-height:1.7}
#btGrid{display:grid;grid-template-columns:1.18fr repeat(4,minmax(0,1fr));gap:5px;margin:14px 0}
#btGrid div,#btGrid button{font-size:14px;text-align:center;padding:9px 3px;line-height:1.6;border-radius:6px;min-width:0}
#btGrid .btAsk{text-align:left;padding-left:6px}
#btGrid strong,#btGrid small{display:block;font-size:inherit}
#btGrid .btAnswer{background:#e5f6ed;color:#0c6244}
#btGrid .btMiss{background:#f7f3f1;color:#854630}
#btGrid .btOn{box-shadow:inset 0 0 0 2px #10465b;font-weight:700}
#btGrid .bubble{vertical-align:middle;margin-right:5px;width:10px;height:10px}
#btExplain{padding:12px 15px;background:#edf4fa;color:#153c57;font-weight:700;line-height:1.65;border-radius:8px;margin-bottom:12px}
#btWork .btLine{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
#btWork .btLine>div{padding:8px 11px;background:#f5f9fa;border-radius:6px}
@media(max-width:740px){
 #btWork .btLine{grid-template-columns:repeat(2,minmax(0,1fr))}
 #btGrid .bubble{display:none}
 #btGrid{gap:3px}
 #btGrid div,#btGrid button{font-size:12px;padding:6px 1px;word-break:keep-all}
 #btGrid .btAsk{padding-left:0}
 #btCounts div{font-size:12px;padding:8px}
 #btCounts b{font-size:20px}
 #btModes button{font-size:12px;padding:6px}
 #btWork .btControls{gap:6px}
}
@media(max-width:370px){
 #btGrid div,#btGrid button{font-size:11px}
 #btGrid .btAsk small{font-size:10px}
 #btWork .btLine>div{font-size:12px;padding:6px}
}
"""

SCRIPT="""
function initBit(){
 const B=D.bits,W=D.words;
 if(!B||!W||!D.four||!D.branches?.runs)return;
 const e=k=>$('bt'+k),v=k=>e(k).value;
 const hide=['ssTab','cbScan','cbExperiment','wcTab'];
 e('Tab').hidden=false;
 e('Tab').onclick=()=>{
   for(let k of hide)$(k).setAttribute('aria-pressed','false');
   for(let k of ['ssWork','cbWork','headMap','wcWork'])$(k).hidden=true;
   e('Work').hidden=false;e('Tab').setAttribute('aria-pressed','true');
 };
 for(let k of hide)$(k).addEventListener('click',()=>{
   e('Work').hidden=true;e('Tab').setAttribute('aria-pressed','false');
 });
 const ko={vase:'꽃병',kettle:'주전자',pillow:'베개',curtain:'커튼',scarf:'목도리',glove:'장갑',
           candle:'양초',helmet:'헬멧',blanket:'담요',towel:'수건',scooter:'스쿠터',napkin:'냅킨'};
 const num=n=>n.toLocaleString('ko-KR');
 const paintId=j=>paint(D.four.words[j]);
 const cols=[0,1,2,3],line=v=>v===1?'승인':'거절';
 const names=['공통 상한','한 비트','줄 번호'];
 e('Terms').innerHTML=W.levels.map((a,j)=>'<option value="'+j+'">'+a.join(' / ')+'</option>').join('');
 const on=(k,i)=>[...e(k).children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
 let states,edges,selected=0,side=0,mode=1,forced=0;
 function state(h,t,s,x){
   const statuses=cols.map(j=>(x>>(3-j))&1),order=Array.from(h.order,Number);
   const words=order.map(q=>statuses[q]),pos=(s*16+x)*20;
   const rows=cols.map(q=>{
     let [c,...a]=Array.from(t.slice(pos+5*q,pos+5*q+5),Number);
     const b=+(words[c]===words[0]),f=words.findIndex(k=>Number(words[0]===k)===b);
     const y=Number(h.colors[2*q+statuses[q]]);
     return {a,c,b,f,y,name:ko[h.names[q]]};
   });
   const shared=cols.filter(j=>rows.every(r=>r.a[j]===r.y));
   const ok=[!!shared.length,rows.every(r=>r.a[r.f]===r.y),rows.every(r=>r.a[r.c]===r.y)];
   return {order,rows,shared,ok,words,statuses};
 }
 function prepare(){
   const pack=B[v('Model')][Number(v('Terms'))],tot=[0,0,0];
   states=[];edges=[];
   W.layout.forEach((h,s)=>{
     if(h.order!==pack.order[s])throw Error('bit-order');
     let group=Array.from({length:16},(_,x)=>state(h,pack.data,s,x));
     states.push(group);
     cols.forEach(i=>{
       const bit=1<<(3-i);
       group.forEach((l,x)=>{
         if(x&bit)return;
         const y=x|bit,r=group[y];
         const win=l.ok.map((a,k)=>a&&r.ok[k]);
         win.forEach((a,k)=>tot[k]+=Number(a));
         edges.push({s,i,x,y,win,title:(s+1)+' · '+ko[h.names[i]]+' · '+l.statuses.join('')+' → '+r.statuses.join('')});
       });
     });
   });
   if(edges.length!==1536||String(tot)!==String(pack.totals))throw Error('bit reconstruction');
   e('Counts').innerHTML=tot.map((n,i)=>'<div>'+names[i]+'<b>'+num(n)+'</b><i><em style="width:'+100*n/1536+'%"></em></i>'+(100*n/1536).toFixed(1)+'%</div>').join('');
   filter();
 }
 function filter(){
   const k=v('Type');
   let matched=[];
   edges.forEach(({win:[z,f,c],title},i)=>{
     if(({all:true,f:f&&!z,z:z&&!f,cf:c&&!f,fc:!c&&f})[k])matched.push([i,title]);
   });
   let el=e('Choice');
   el.innerHTML=matched.map(([i,title])=>'<option value="'+i+'">'+title+'</option>').join('');
   e('Main').hidden=matched.length===0;
   for(let k of ['Choice','Next','Prev'])e(k).disabled=!matched.length;
   if(!matched.length){e('Trial').textContent='이 조건에 맞는 변경이 없습니다.';return}
   if(!matched.some(([i])=>i===selected))selected=matched[0][0];
   el.value=String(selected);choose();
 }
 function choose(){
   selected=Number(v('Choice'));
   const {s,x,y,win:[z,f]}=edges[selected];
   const opts=[states[s][x],states[s][y]];
   const a=opts.findIndex(t=>t.ok[1]&&!t.ok[0]);
   const b=opts.findIndex(t=>t.ok[0]&&!t.ok[1]);
   side=f&&!z&&a>=0?a:z&&!f&&b>=0?b:0;
   mode=1;forced=0;draw();
 }
 function draw(){
   const {s,x,y,i,win}=edges[selected],statesNow=[states[s][x],states[s][y]];
   const u=statesNow[side],p=u.rows[i];
   const choices=u.rows.map(r=>[forced,r.f,r.c][mode]);
   let heads='<div class="btAsk">질문한 물건<small>정답</small></div>';
   e('Trial').textContent=num(e('Choice').length)+'개 중 '+num(e('Choice').selectedIndex+1)+'번째 변경　'+
      win.map((ok,j)=>names[j]+' '+(ok?'성공':'실패')).join(' · ');
   on('Sides',side);on('Modes',mode);
   e('SideInfo').innerHTML='이력 '+(s+1)+'에서 <b>'+p.name+'</b>의 판정만 바꿉니다. 현재는 '+line(side)+'입니다. 첫 숫자부터 '+u.rows.map(r=>r.name).join(', ')+'의 판정입니다. 0은 거절, 1은 승인입니다.';
   e('How').textContent=['선택한 한 줄을 네 질문에서 함께 읽습니다. 아래에서 원하는 줄을 눌러 보세요.',
      '질문마다 앞 헤드가 고른 단어와 같은 단어가 나오는 첫 줄을 읽습니다.',
      '앞 헤드가 가장 크게 본 판정의 줄 번호를 그대로 사용합니다.'][mode];
   heads+=cols.map(j=>'<button data-j="'+j+'" aria-pressed="'+(mode===0&&forced===j)+'">'+(j+1)+'행<strong>'+u.rows[u.order[j]].name+'</strong>'+line(u.words[j])+'</button>').join('');
   let n=0;
   const body=u.rows.map((r,q)=>{
     if(r.a[choices[q]]===r.y)n++;
     return '<div class="btAsk"><strong>'+r.name+'</strong><small>'+paintId(r.y)+'</small></div>'+
       r.a.map((pred,j)=>{
         const hit=pred===r.y;
         return '<div class="'+(hit?'btAnswer':'btMiss')+(choices[q]===j?' btOn':'')+'">'+paintId(pred)+'<strong>'+(hit?'✓':'×')+'</strong></div>';
       }).join('');
   }).join('');
   e('Grid').innerHTML=heads+body;
   for(const btn of e('Grid').querySelectorAll('button'))btn.onclick=()=>{
     forced=Number(btn.dataset.j);mode=0;draw();
     e('Grid').querySelectorAll('button')[forced].focus({preventScroll:true});
   };
   const shared=u.shared.length?'네 답을 함께 맞힐 수 있는 줄은 '+u.shared.map(v=>(v+1)+'행').join(', ')+'입니다.':'네 답을 함께 맞히는 열이 없습니다.';
   e('Explain').textContent='이쪽에서 '+n+'/4 정답. '+shared+' '+line(1-side)+'일 때도 확인해 보세요.';
   e('Follow').innerHTML='<h3>한 비트로 고른 과정</h3><div class="btLine">'+u.rows.map(r=>
     '<div><b>'+r.name+'</b><br>앞에서 '+(1+r.c)+'행 선택<br>1행과 '+(r.b?'같음 (1)':'다름 (0)')+'<br>뒤에서 '+(1+r.f)+'행 읽기</div>').join('')+'</div>';
 }
 for(let k of ['Model','Terms'])e(k).onchange=prepare;
 e('Type').onchange=filter;e('Choice').onchange=choose;
 for(const [k,d] of [['Next',1],['Prev',-1]]){
   e(k).onclick=()=>{let sel=e('Choice');sel.selectedIndex=(sel.selectedIndex+d+sel.length)%sel.length;choose()};
 }
 [...e('Modes').children].forEach((b,i)=>b.onclick=()=>{mode=i;draw()});
 [...e('Sides').children].forEach((b,i)=>b.onclick=()=>{side=i;draw()});
 e('Reset').onclick=()=>{
    e('Model').value='g2';e('Terms').value='0';e('Type').value='f';selected=-1;prepare();
    if(!e('Choice').length){e('Type').value='all';filter()}
 };
 e('Reset').click();
}
initBit();
"""


def include(text):
    button='<button id="btTab" aria-pressed="false" aria-controls="btWork" hidden>한 비트로 읽기</button>'
    anchor='<div id="wcWork" hidden>'
    old='승인과 거절 표현</button>'
    hook=" const key=window.location.hash.slice(1);"
    assert all(text.count(v)==1 for v in [anchor,old,hook,'initWordPairs();'])
    return text.replace(old,old+button).replace(anchor,HTML+anchor).replace(
        '</style>',STYLE+'\n</style>',1).replace('initWordPairs();','initWordPairs();\n'+SCRIPT,1).replace(
        hook,hook+"\n if(key==='bit'&&D.bits){show('paths');$('btTab').click();$('btReset').click();return;}")
