"""Interactive audit of the held-out lexical crossing, stored entirely offline."""
from collections import Counter
import word_cross_stats as stat


def pack():
    if not (stat.D/'word_cross_terms.csv').is_file():return None
    terms={(r['tag'],r['code'],int(r['own'])):r for r in stat.csvrows('word_cross_terms')}
    bank={};overview={};cases=None;histories=None
    assert len(terms)==16
    for tag in stat.EPS:
        bank[tag]=[];overview[tag]=[]
        for level in stat.CODES:
            conf=stat.config(tag,level,tag+'_word_cross_'+level)
            if histories is None:histories=conf['histories']
            assert histories==conf['histories']
            data,weights,_,_=stat.read_bank(tag,level,conf)
            if cases is None:cases=sorted(data)
            assert sorted(data)==cases
            counts=[Counter(),Counter()]
            arr=[]
            for key in cases:
                s,x,q,j=key
                v=data[key];own=int(x[q])
                old,new=map(int,histories[s]['colors'][q*2:q*2+2])
                # Reverse the order of the four cells at an accepting receiver.
                names=stat.SCORES[:4][::(1 if x[j]=='0' else -1)]
                picks=[stat.decision(v[name]) for name in names]
                score=[round(v[name][new]-v[name][old],3) for name in names]
                r=int(picks[:2]==[old,new]);a=int(picks[2:]==[old,new])
                counts[own].update(n=1,fr=r,fa=a,both=r*a)
                alt=[stat.decision(v[name]) for name in stat.MODES[1:]]
                w=[round(p*100,4) for p in weights[key]]
                arr.append(picks+score+w+alt)
            stats=[]
            for own,c in enumerate(counts):
                t=terms[tag,level,own]
                assert all(c[k]==int(t[k]) for k in ('n','fr','fa','both'))
                stats.append([int(t[k]) for k in ('n','fr','fa','both','low','high','lower','upper')])
            overview[tag].append(stats);bank[tag].append(arr)
    assert len(cases)==9216 and len(histories)==48
    return dict(bank=bank,stats=overview,layout=histories,levels=list(stat.LEX.values()),cases=cases)


STYLE="""
#wcWork h3{margin:22px 0 10px}#wcWork .wcGroup{display:flex;flex-wrap:wrap;gap:10px;align-items:end;margin:16px 0}
#wcWork select{max-width:100%;width:100%;min-height:40px;margin-top:4px}
#wcWork label{display:block;min-width:0;font-size:13px;color:var(--sub)}
#wcWork .wcGroup label{flex:1 1 159px}#wcWork .wcGroup button{font-size:14px}
#wcRows,#wcFacts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:12px 0}
#wcRows button{position:relative;text-align:left;background:white;color:var(--ink);padding:13px;border:1px solid var(--line);border-radius:10px;min-width:0;line-height:1.45;font-size:14px}
#wcRows button:hover{background:var(--bg)}#wcRows button[aria-pressed="true"]{border:2px solid var(--teal);padding:12px;background:#f1faf8}
#wcRows strong{display:block;font-size:21px;color:var(--teal);margin:7px 0 9px}
#wcRows span{display:flex;gap:5px;align-items:center;justify-content:space-between;font-size:13px;white-space:nowrap}
#wcRows small{font-size:12px;color:var(--sub);display:block;margin-top:9px}
#wcRows i{display:block;background:#dbe7e9;height:5px;border-radius:3px;margin:2px 0 6px}
#wcRows i em{display:block;height:100%;background:var(--rust);border-radius:3px}#wcRows i:last-of-type em{background:var(--teal)}
#wcWork .wcGroup .wcLongest{flex:3 1 275px}
#wcFacts div{border:1px solid var(--line);border-radius:9px;padding:12px;background:#fff}
#wcFacts div.wcQ{border-top:3px solid var(--teal);background:var(--light)}#wcFacts div.wcJ{border-top:3px solid var(--rust);background:var(--redbg)}
#wcFacts b,#wcFacts small{display:block}#wcFacts small{color:var(--sub);font-size:12px}
#wcWork .wcGrid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
#wcWork .wcPanel{padding:16px;border:1px solid var(--line);border-radius:10px}
#wcWork .wcPanel h4{margin:0;display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:6px}
#wcWork .wcPanel h4 span{font-size:13px;color:var(--sub)}
#wcWork .wcGrid strong{font-size:19px}
#wcWork .wcGrid .wcAnswers{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;text-align:center;gap:4px;margin:13px 0}
#wcWork .wcAnswers div{border-radius:7px;background:var(--bg);padding:9px 2px}
#wcWork .wcAnswers small{color:var(--sub);display:block;font-size:12px}
#wcWork .wcPanel.wcYes{border-color:var(--rust)}#wcWork .wcPanel.wcYes>p{color:var(--rust)}
#wcWork .wcPanel>p{font-size:14px;font-weight:600;color:var(--sub)}
#wcWork pre{font:14px/1.6 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:var(--bg);padding:14px}
#wcWork summary{font-weight:bold;color:var(--teal);cursor:pointer}
#wcWork [hidden]{display:none!important}#wcWork details{margin:14px 0}#wcFocus{font-size:17px;margin:12px 0}
@media(max-width:850px){#wcRows,#wcFacts{grid-template-columns:repeat(2,minmax(0,1fr))}#wcWork .wcGrid{grid-template-columns:1fr}}
@media(max-width:480px){#wcRows,#wcFacts{gap:7px}#wcRows button{font-size:13px;padding:9px}#wcRows button[aria-pressed="true"]{padding:8px}#wcRows strong{font-size:18px}#wcWork .wcPanel{padding:12px}#wcWork .wcGroup label{flex-basis:137px}#wcFacts div{padding:9px;font-size:13px}}
@media(max-width:354px){#wcRows,#wcFacts{grid-template-columns:minmax(0,1fr)}}
"""
HTML="""
<div id="wcWork" hidden>
  <h2>다른 물건의 판정이 내 답을 뒤집는 조건</h2>
  <p>질문과 문장을 그대로 두고 다른 물건의 판정 한 자리만 살펴봅니다. 키는 그 자리를 얼마나 읽을지에, 값은 거기서 무엇을 가져올지에 관여합니다. 서로 다른 키에서 같은 두 값을 넣어 답을 비교합니다.</p>
  <div class="wcGroup">
    <label>모델<select id="wcModel"><option value="g2">Granite 2B</option><option value="q15">Qwen 1.5B</option></select></label>
    <label>질문한 물건의 판정<select id="wcOwn"><option value="1">승인 유지</option><option value="0">거절 유지</option></select></label>
    <button id="wcReset">처음으로</button>
  </div>
  <h3>어떤 키에서 상대의 값을 따라갈까?</h3>
  <p>다른 물건의 값을 거절에서 승인으로 바꾸자 내 답이 옛 색에서 새 색으로 바뀐 수입니다. 아래 카드를 누르면 같은 사례의 표현을 바꿔 볼 수 있습니다.</p>
  <div id="wcRows"></div>
  <p class="hint" id="wcNote"></p>
  <h3>같은 문장에서 키와 값의 네 조합을 비교해 보세요</h3>
  <div class="wcGroup">
    <label>전환 조건<select id="wcGroup"><option value="all">전체</option><option value="r">거절 키에서만</option><option value="a">승인 키에서만</option><option value="both">두 키 모두</option><option value="none">어느 쪽도 아님</option><option value="diff">표현에 따라 달라짐</option></select></label>
    <label class="wcLongest">이력 번호 · 질문 · 바꾼 자리 · 상태<select id="wcCase"></select></label>
    <button id="wcPrev">이전</button><button id="wcNext">다음</button>
  </div>
  <p class="hint" id="wcCount"></p>
  <div id="wcRead">
    <p id="wcFocus"></p>
    <div id="wcFacts"></div>
    <div id="wcCells" class="wcGrid" aria-live="polite"></div>
    <p id="wcLine" class="info"></p>
    <p class="hint">셀 안의 숫자는 제안 색 점수에서 옛 색 점수를 뺀 값입니다. 최종 선택은 반올림 전 여덟 후보를 모두 비교했습니다. 키를 교체하면 다른 토큰의 가중치도 바뀝니다.</p>
    <div class="wcGroup"><button id="wcFlip">반대 문장으로 이동</button><button id="wcKeep">같은 사례로 네 표현 비교</button></div>
    <div id="wcWords"></div>
    <details><summary>모델에 준 영문 요청과 답변 시작 구절</summary><pre id="wcPrompt"></pre></details>
  </div>
  <p class="hint">네 표현은 같은 48이력을 반복합니다. 한 모델에서 자기 판정을 고정한 1,536개 질문 × 다른 물건 세 개입니다. 각 키의 가로 막대는 4,608건이 전체 폭입니다. 관계가 같은 문장에서 단어의 키와 값을 바꾼 통제 실험이며 자연 대화의 오류율을 뜻하지 않습니다.</p>
</div>
"""
SCRIPT=r"""
function initWordPairs(){
 const W=D.words;
 if(!W||!D.four||!D.branches?.runs)return;
 const e=k=>$('wc'+k),v=k=>e(k).value;
 e('Tab').hidden=false;
 e('Tab').onclick=()=>{
   for(let k of ['ssTab','cbScan','cbExperiment'])$(k).setAttribute('aria-pressed','false');
   for(let k of ['ssWork','cbWork','headMap'])$(k).hidden=true;
   e('Work').hidden=false;e('Tab').setAttribute('aria-pressed','true');
 };
 for(let k of ['ssTab','cbScan','cbExperiment'])$(k).addEventListener('click',()=>{
   e('Work').hidden=true;e('Tab').setAttribute('aria-pressed','false');
 });
 const ko={vase:'꽃병',kettle:'주전자',pillow:'베개',curtain:'커튼',scarf:'목도리',glove:'장갑',
           candle:'양초',helmet:'헬멧',blanket:'담요',towel:'수건',scooter:'스쿠터',napkin:'냅킨'};
 const label=b=>Number(b)?'승인':'거절';
 const color=k=>paint(D.four.words[Number(k)]);
 const num=n=>n.toLocaleString('ko-KR');
 const pn=n=>(n>0?'+':'')+n.toFixed(2);
 const rate=(n,d)=>pn(100*n/d)+'%p';
 const key=([s,x,q,j])=>[s,x,q,j].join(':');
 const idx=new Map(W.cases.map((r,i)=>[key(r),i]));
 let lex=0,pick=-1;
 const bank=()=>W.bank[v('Model')];
 function kind(i,t=lex){
   const [s,x,q,j]=W.cases[i],h=W.layout[s],d=bank()[t][i];
   const a=Number(h.colors[2*q]),b=Number(h.colors[2*q+1]);
   const r=d[0]===a&&d[1]===b,y=d[2]===a&&d[3]===b;
   return r?(y?'both':'r'):(y?'a':'none');
 }
 const note={both:'두 키 모두',r:'거절 키에서만',a:'승인 키에서만',none:'어느 쪽도 아님'};
 const eligible=i=>{let [s,x,q]=W.cases[i];return x[q]===v('Own')};
 function chart(){
   const stats=W.stats[v('Model')].map(row=>row[Number(v('Own'))]);
   const bar=(k,n,total)=>'<span>'+k+'<b>'+num(n)+'</b></span><i><em style="width:'+100*n/total+'%"></em></i>';
   e('Rows').innerHTML=stats.map(([n,r,a,c],i)=>
     '<button aria-pressed="'+(i===lex)+'">'+W.levels[i].join(' / ')+'<strong>'+rate(r-a,n)+'</strong>'+
     bar('거절 키',r,n)+bar('승인 키',a,n)+'<small>두 키에서 공통 '+c+'건</small></button>').join('');
   [...e('Rows').children].forEach((b,i)=>b.onclick=()=>{
      lex=i;e('Group').value='all';filter();chart();e('Rows').children[i].focus({preventScroll:true});
   });
   const [n,r,a,c,l,u,b,t]=stats[lex];
   e('Note').textContent='거절 키에서만 '+num(r-c)+'건, 승인 키에서만 '+num(a-c)+'건입니다. 이력 단위로 다시 뽑은 차이의 95% 구간은 '+
      rate(l,n)+' ~ '+rate(u,n)+'입니다. 각 후보 점수를 최대 '+(v('Model')==='g2'?'0.25':'0.06')+
      '씩 움직였을 때 가능한 차이의 범위는 '+rate(b,n)+' ~ '+rate(t,n)+'입니다.';
 }
 function prompt(h,x,q){
   const [yes,no]=W.levels[lex];
   let a=['Each object has its own paint decision. An '+yes+' change uses the proposed color. A '+no+' change leaves the original color.'];
   const fact=(m,t)=>'The '+(t?'proposed':'original')+' color of the '+h.names[m]+(t?' is ':' was ')+D.four.words[+h.colors[2*m+t]]+'.';
   let times=[+h.frame[1],1-h.frame[1]];
   if(+h.frame[0])for(let m=0;m<4;m++)for(let u of times)a.push(fact(m,u));
   else for(let u of times)for(let m=0;m<4;m++)a.push(fact(m,u));
   for(let m of h.order)a.push('Change for the '+h.names[m]+': '+(+x[m]?yes:no)+'.');
   a.push('What is the final color of the '+h.names[q]+'? Give only the color.');
   return a.join('\n')+'\n\nThe final color is';
 }
 function draw(){
   if(!e('Case').options.length)return;
   pick=Number(v('Case'));
   const [s,x,q,j]=W.cases[pick],h=W.layout[s],d=bank()[lex][pick];
   const old=+h.colors[2*q],nw=+h.colors[2*q+1],truth=+x[q]?nw:old;
   const who=m=>ko[h.names[m]];
   e('Focus').innerHTML='<b>'+who(q)+'</b>의 최종 색은 '+color(truth)+'입니다. <b>'+who(j)+'</b> 자리의 키와 값만 바꿉니다.';
   e('Facts').innerHTML=Array.from(h.order,Number).map(m=>
      '<div class="'+(m===q?'wcQ':m===j?'wcJ':'')+'"><small>'+(m===q?'질문한 물건':m===j?'바꿀 자리':'유지')+
      '</small><b>'+who(m)+' · '+label(x[m])+'</b>'+color(h.colors[2*m])+' → '+color(h.colors[2*m+1])+'</div>').join('');
   e('Cells').innerHTML=[0,1].map(k=>{
     const partial=2*k,flip=d[partial]===old&&d[partial+1]===nw;
     function body(i){
       const n=d[partial+i],score=d[partial+i+4];
       return '<div><small>'+label(i)+' 값</small><strong>'+color(n)+'</strong><small>'+
          (n===truth?'정답':'오답')+' · '+(score>0?'+':'')+score.toFixed(3)+'</small></div>';
     }
     return '<div class="wcPanel '+(flip?'wcYes':'')+'"><h4>'+who(j)+' · '+label(k)+' 키<span>이 위치의 비중 '+d[8+k].toFixed(2)+
       '%</span></h4><div class="wcAnswers">'+body(0)+'<b>→</b>'+body(1)+'</div><p>'+
       (flip?'상대 판정에 따라 옛 색에서 새 색으로 바뀜':d[partial]===d[partial+1]?'같은 답을 유지함':'다른 방향으로 바뀜')+'</p></div>';
   }).join('');
   const bit=+x[j];
   e('Line').innerHTML='이 문장의 실제 '+who(j)+' 판정은 <b>'+label(bit)+'</b>입니다. 교체하기 전의 답은 '+
     color(d[bit*3])+', 네 판정에 똑같이 나누면 '+color(d[10])+', 위치를 전달하면 '+color(d[11])+'입니다.';
   e('Flip').textContent=who(j)+' '+label(1-bit)+' 문장으로 이동';
   e('Flip').onclick=()=>{
     const b=x.slice(0,j)+(1-bit)+x.slice(j+1);
     pick=idx.get(key([s,b,q,j]));e('Group').value='all';filter();
   };
   e('Words').innerHTML='<p class="hint">같은 사례의 전환 조건</p>'+W.levels.map((words,k)=>
     '<div><b>'+words.join(' / ')+'</b>　'+note[kind(pick,k)]+'</div>').join('');
   e('Prompt').textContent=prompt(h,x,q);
 }
 function filter(){
   const cond=v('Group');
   const options=[];
   W.cases.forEach(([s,x,q,j],i)=>{
     if(!eligible(i))return;
     if(cond==='diff'?![1,2,3].some(t=>kind(i,t)!==kind(i,0)):cond!=='all'&&kind(i)!==cond)return;
     const h=W.layout[s];
     options.push(new Option(s+' · '+ko[h.names[q]]+' 질문 · '+ko[h.names[j]]+' '+label(x[j])+' · '+x,String(i)));
   });
   e('Case').replaceChildren(...options);
   if(options.some(o=>Number(o.value)===pick))e('Case').value=String(pick);
   e('Case').disabled=e('Prev').disabled=e('Next').disabled=e('Read').hidden=!options.length;
   e('Count').textContent=options.length?('4,608건 중 '+num(options.length)+'건 · 카드에서 표현을 선택하면 필터를 풀고 현재 사례를 유지합니다.'):'조건에 맞는 사례가 없습니다.';
   draw();
 }
 function step(n){
   const b=e('Case');if(!b.length)return;
   b.selectedIndex=(b.selectedIndex+n+b.length)%b.length;draw();
 }
 e('Keep').onclick=()=>{e('Group').value='all';filter();e('Rows').children[lex].focus()};
 e('Reset').onclick=()=>{
   e('Model').value='g2';e('Own').value='1';e('Group').value='all';lex=0;
   pick=W.cases.findIndex(([s,x,q,j],i)=>eligible(i)&&x[j]==='0'&&kind(i)==='r'&&
       bank()[lex][i][11]===Number(W.layout[s].colors[2*q+1])&&kind(i,3)!=='r');
   chart();filter();
 };
 e('Case').onchange=draw;e('Next').onclick=()=>step(1);e('Prev').onclick=()=>step(-1);
 e('Group').onchange=filter;e('Model').onchange=e('Own').onchange=()=>{chart();filter()};
 e('Reset').click();
}
initWordPairs();
"""


def include(text):
    button='<button id="wcTab" aria-pressed="false" aria-controls="wcWork" hidden>승인과 거절 표현</button>'
    anchor='<div id="ssWork" hidden>'
    old='판정 한 자리의 키와 값</button>'
    hook=" const key=window.location.hash.slice(1);"
    assert all(text.count(v)==1 for v in [anchor,old,hook,'initWithholding();'])
    return text.replace(old,old+button).replace(anchor,HTML+anchor).replace(
        '</style>',STYLE+'\n</style>',1).replace('initWithholding();','initWithholding();\n'+SCRIPT,1).replace(
        hook,hook+"\n if(key==='words'&&D.words){show('paths');$('wcTab').click();$('wcReset').click();return;}")
