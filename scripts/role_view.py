"""Self-contained role-pair controls for the private offline result explorer."""
from itertools import product
import json,math
from stage2_audit import D,read

STYLES=['inside_first','inside_swap_last','inside_last','outside_first','inside_swap_first']
LABELS=['base','uniform','carry','route','peak95','stable']


def four_rows(tag,meta,bank):
    """Only main-direction pairs; indices refer to actual rows, not object IDs."""
    name=tag+'_role_projection.csv'
    if not (D/name).exists() or not (D/'matched_roles.csv').exists():return None
    results=read(name)
    choices={}
    for row in results:
        k=int(row['story'])*64+4*int(row['status'],2)+int(row['q'])
        ident=row['style'],k
        original=bank[ident]
        assert row['input_sha']==original['input_sha'] and ident not in choices
        assert all(float(row['e'+str(i)])==float(original['e'+str(i)]) for i in range(4))
        dec=''
        for j in range(4):
            v=[float(row[f'row{j}_{c}']) for c in range(8)]
            dec+=str(v.index(max(v)))
        assert dec[int(original['early'])]==original['carry']
        assert dec[int(original['owner'])]==original['route']
        choices[ident]=dec
    assert len(choices)==12288
    pack=[]
    for k in range(3072):
        s,b,q=k//64,k//4%16,k%4
        h=meta[s];status=format(b,'04b')
        y=''.join(status[i] for i in h['peers'])
        p=64*s+4*int(y,2)+q
        idx=[('inside_first',k),('inside_swap_last',p),('inside_last',k),('inside_swap_first',p)]
        score=[math.fsum(float(bank[t]['e'+str(i)])*sign for t,sign in zip(idx,[1,-1,1,-1]))/4
               for i in range(4)]
        peak=score.index(max(score));low=score.index(min(score))
        pack.append([choices[idx[0]],choices[idx[1]],peak,low,*[round(x,5) for x in score]])
    ref=read('projection_crossover.csv')
    role={r['kind']:[int(r[key]) for key in ('n','locations','both','turn')] for r in ref
          if r['tag']==tag and r['method']=='role' and r['orientation']=='main'}
    assert set(role)=={'conflict','agree'}
    match,=[r for r in read('matched_roles.csv') if r['tag']==tag and r['orientation']=='main']
    names='n both_I both_S common only_i only_s neither any_rows same_row impossible'.split()
    return dict(pack=pack,role=role,same={key:int(match[key]) for key in names})


def pack_roles():
    if not (D/'role_swap_tests.csv').exists():return None
    runs={};histories=None
    ref=read('role_swap_crossover.csv')
    for tag in ['g2','q15']:
        cfg=json.loads((D/(tag+'_role_swap_config.json')).read_bytes())
        meta=cfg['histories']
        if histories is None:histories=meta
        assert histories==meta and len(meta)==48
        records=read(tag+'_role_swap.csv')
        lookup={}
        for r in records:
            k=int(r['story'])*64+int(r['status'],2)*4+int(r['q'])
            lookup[r['style'],k]=r
        assert len(lookup)==len(records)==21504
        columns={}
        for name in STYLES:
            other=name.rsplit('_',1)[0]+('_last' if name.endswith('first') else '_first')
            packed=[]
            for k in range(3072):
                r=lookup[name,k];loc=int(r['early'])
                # The decision rows stay aligned under the field-order change.
                z=lookup[other,k];assert z['order']==r['order']
                same=loc==int(z['early'])
                early=[float(r['e'+str(i)]) for i in range(4)]
                assert loc==early.index(max(early))
                val=[int(r[l]) for l in LABELS[:4]]
                val+=[val[2 if float(r['peak'])>.95 else 0],val[2 if same else 0]]
                weights=[math.exp(x-max(early)) for x in early]
                w=[round(v/sum(weights)*10000) for v in weights]
                packed.append([''.join(map(str,val)),loc,int(same),*w])
            columns[name]=packed
        expected={}
        for group,idx in product(('conflict','agree'),range(6)):
            r,=[r for r in ref if (r['tag'],r['orientation'],r['kind'],r['method'])==
                    (tag,'main',group,LABELS[idx])]
            expected[group+'_'+str(idx)]=[int(r[k]) for k in ['both','mixed','neither','turn','early']]
        runs[tag]=dict(values=columns,expected=expected,forced=four_rows(tag,meta,lookup))
    return dict(h=histories,runs=runs)


STYLE="""
#roPane .roTwo{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:15px}
#roPane .roTwo>article{border:1px solid var(--line);border-radius:9px;padding:16px 17px;overflow-wrap:anywhere}
#roPane select{max-width:min(100%,calc(100vw - 98px))}
#roPane .group{margin:14px 0 10px}
#roPane h3{margin:0 0 8px}
#roPrompt{line-height:1.85;margin-top:12px;font-size:16px}
#roPrompt b{color:var(--teal)}
#roPane .roLine{padding:9px 8px;border-top:1px solid var(--line);font-size:14px;line-height:1.65;border-left:3px solid transparent}
#roPane .roLine.pick{background:#e5f2f0;border-left-color:var(--teal)}
#roPane .roLine em{font-style:normal;color:var(--teal);font-weight:700}
#roPane .roLine span{display:inline-block;margin-right:10px}
#roPane .roLine strong{font-weight:650}
#roPane .roLine small{display:block}
#roPane .roBar{height:4px;background:#dbe5e5;margin-top:6px}
#roPane .roBar i{height:4px;background:#417e83;display:block}
#roPane .roAnswer{font-size:18px;line-height:1.6;margin-top:12px}
#roPane .roAnswer b{white-space:nowrap}
#roPane .roNote{line-height:1.8}
#roPane .roGood{color:var(--teal)}
#roPane .roBad{color:#a43f21}
#roPane .group label{min-width:0}
#roPane table td:not(:first-child),#roPane table th:not(:first-child){text-align:right}
#roPane table .current{background:#e5f2f0;color:#005953;font-weight:bold}
#roHands{border-top:1px solid var(--line);margin-top:14px;padding:14px 0 5px}
#roHands[hidden]{display:none}
#roHands .roPanel{padding:0 12px 12px;border-radius:7px;border:1px solid var(--line)}
#roHands h4{margin:14px 0 8px}
#roHands .roMoves{display:grid;grid-template-columns:1fr 1fr;gap:7px}
#roHands .roMoves button{font:inherit;font-size:14px;padding:10px 4px;white-space:normal;line-height:1.5;min-width:0}
#roHands .roMoves small{display:block;color:inherit;font-weight:400;font-variant-numeric:tabular-nums}
#roHands .roMoves button[aria-pressed=true]{background:#075a58;color:white;border-color:#075a58}
#roHands .roResult{margin:10px 0 0;font-size:15px}
#roHands summary{font-size:16px}
#roHands .group{gap:7px}
#roHands .roNote{font-size:13.8px}
#roHands h3{margin:18px 0 8px}
#roHands .roFilter{margin:8px 0;font-size:14px}
@media(max-width:440px){#roHands .roPanel{padding:0 7px 8px}#roHands .roMoves button{font-size:13px}}
@media(max-width:810px){#roPane .roTwo{grid-template-columns:1fr}#roPane .roTwo>article{padding:12px}}
"""
HTML="""
<div id="roPane" hidden>
 <div class="box">
  <h2>같은 이름이 두 줄에 있으면 어느 판정을 따를까?</h2>
  <p>한 줄에 물건 이름이 둘입니다. <b>Target</b>만 그 줄의 판정을 따릅니다. <b>Other</b>는 참고로 등장한 물건입니다. 영문 입력에서 한 물건의 최종 색을 물었습니다.</p>
  <div class="group">
   <label>모델<select id="roModel"><option value="g2">Granite 2B</option><option value="q15">Qwen 1.5B</option></select></label>
   <label>무엇을 바꿀까?<select id="roKind"><option value="conflict">표지만 교환 · 정답이 바뀜</option><option value="agree">표지만 교환 · 정답이 같음</option><option value="order">두 칸의 순서 · 정답이 같음</option><option value="outside">참고 이름 네 개 · 정답이 같음</option></select></label>
   <label>답을 정하는 방식<select id="roMethod"></select></label>
  </div>
  <p class="hint" id="roLead"></p>
  <div class="group">
   <label>두 답의 결과<select id="roFilter"><option value="all">전체</option><option value="both">둘 다 맞음</option><option value="mixed">하나만 맞음</option><option value="neither">둘 다 틀림</option><option value="recover">전달로 두 답 복구</option><option value="lose">전달로 기존 성공 손상</option></select></label>
   <label>이력과 질문<select id="roChoice"></select></label>
   <button id="roPrev">이전</button><button id="roNext">다음</button><button id="roReset">첫 비교로</button>
  </div>
  <p id="roNone" class="info" hidden>해당하는 쌍이 없습니다. 필터를 바꾸면 다른 질문을 볼 수 있습니다.</p>
  <div id="roRead">
    <p id="roPrompt"></p>
    <div id="roExamples" class="roTwo" aria-live="polite"></div>
    <p id="roOutcome" class="hint"></p>
    <p class="info">강조한 줄은 앞 헤드의 선택입니다. 가로 막대는 네 판정에 쓴 가중치 안에서 그 줄이 차지한 몫입니다. 위치를 잘 찾아도 답은 틀릴 수 있습니다. 원문에서 이름과 역할 표지만 남겨 표시했습니다.</p>
    <details id="roHands" hidden>
     <summary>네 줄을 직접 골라 모델의 답 바꿔 보기</summary>
     <p>아래 두 문장에서 각각 읽을 줄을 눌러 보세요. 뒤 헤드의 네 몫을 그 줄에 모은 뒤 실제로 계산한 답입니다. 위의 기본 비교는 바뀌지 않습니다.</p>
     <div class="group"><button id="roOriginal">앞 헤드의 선택</button><button id="roRole">역할 성분</button><button id="roOwner">정답 근거</button><button id="roSame">같은 판정의 다른 물건</button></div>
     <p class="info roNote">역할 성분은 표지만 교환하거나 두 칸을 옮긴 네 문장에서 두 단서가 함께 변할 때 남는 점수입니다. 첫 문장은 최댓값, 둘째는 최솟값을 고릅니다. 버튼에 표시한 점수는 첫 문장 기준이며 선택에는 반올림 전 점수를 썼습니다.</p>
     <div class="roTwo" id="roPairChoices"></div>
     <p class="hint" id="roReadout" aria-live="polite"></p>
     <p id="roRoleCount" class="info"></p>
     <h3>꼭 그 물건의 행을 읽어야 할까?</h3>
     <p id="roCompareOwner"></p>
     <div class="group">
       <label>승인과 거절이 두 개씩인 충돌쌍<select id="roSubset"><option value="all">768쌍 전부</option><option value="common">두 방법 모두 성공</option><option value="only_i">해당 물건만 성공</option><option value="only_s">다른 물건만 성공</option><option value="neither">두 방법 모두 실패</option><option value="impossible">어느 조합도 불가능</option></select></label>
       <button id="roGo">예시 보기</button><button id="roDemo">입장권 예시</button>
     </div>
     <p id="roSameCount" class="info roFilter"></p>
    </details>
    <details><summary>같은 질문을 다른 방법으로 채점</summary><div style="overflow-x:auto"><table id="roTable"></table></div></details>
  </div>
 </div>
 <h2>필터를 적용하기 전의 전체 비교</h2>
 <div id="roTotals" class="cards"></div>
 <div class="box"><h3>두 문장을 모두 맞힌 쌍</h3>
  <div style="overflow-x:auto"><table id="roAll"></table></div>
  <p id="roHow" class="info roNote"></p>
  <p class="info">같은 48이력의 질문을 반복해 평가했습니다. 여덟 색 가운데 가장 높은 점수를 받은 답끼리 비교합니다. 여덟 답을 모두 요구하는 변경 성공과 분모가 다릅니다.</p>
 </div>
</div>"""

SCRIPT=r"""
function initRolePairs(){
 const data=D.roles;
 if(!data||!D.withhold)return;
 $('whRole').hidden=false;
 $('whRole').onclick=()=>{
   $('whMain').setAttribute('aria-pressed','false');$('whMore').setAttribute('aria-pressed','false');
   $('whRole').setAttribute('aria-pressed','true');
   $('whPanel').hidden=$('whOrigin').hidden=true;$('roPane').hidden=false;
 };
 const e=k=>$('ro'+k),v=k=>e(k).value;
 const methods=['기본','균등','위치 전달','주인 제공','95% 초과','두 순서 일치'];
 const detail=[
 '기본 모델의 답입니다. 표시된 앞 헤드의 선택을 뒤에 전달하지 않습니다.',
 '뒤 헤드에서 네 판정에 쓰던 몫을 네 자리에 똑같이 나눕니다.',
 '앞 헤드가 고른 한 줄에 뒤 헤드의 네 몫을 모읍니다.',
 '판정 주인을 알고 있는 조건입니다. 어느 줄이 정답을 결정하는지 알려 줍니다.',
 '앞 헤드에서 한 줄의 몫이 95%를 넘을 때만 전달합니다. 이 값은 정답 확률이 아닙니다.',
 '표지와 물건을 묶어 앞뒤를 바꾼 입력을 한 번 더 계산합니다. 같은 줄을 고른 경우에만 전달합니다.'
 ];
 const human={anchor:'닻',button:'단추',frame:'액자',basket:'바구니',mirror:'거울',bottle:'병',brush:'솔',ticket:'입장권',phone:'전화기',cup:'컵',motor:'모터',chain:'사슬'};
 const intro={
 conflict:'물건 이름, 판정, 질문을 고정하고 역할 표지만 바꿨습니다. 두 물건의 판정이 달라 정답도 바뀌어야 합니다.',
 agree:'역할 표지는 바뀌지만 두 물건의 판정이 같습니다. 따라서 정답은 같습니다.',
 order:'물건과 표지를 한 덩어리로 옮겼습니다. 표기가 달라져도 판정의 대상과 정답은 같습니다.',
 outside:'참고 이름을 본문에 없는 이름으로 바꿨습니다. 주인과 결정, 토큰 수와 정답이 같습니다.'
 };
 const bits=k=>k.toString(2).padStart(4,'0'),number=n=>n.toLocaleString('ko-KR');
 const card=(label,val,foot)=>'<div><small>'+label+'</small><b>'+val+'</b><small>'+foot+'</small></div>';
 const color=x=>paint(D.four.words[+x]);
 let set,totals,by,run;
 function item(s,q,status,view){
    const h=data.h[s],slot=64*s+4*parseInt(status,2)+q;
    const t=run[view][slot];
    const order=view.includes('swap')?h.order.map(i=>h.peers[i]):h.order;
    const own=order.indexOf(q),gold=+h.colors[2*q+Number(status[q])];
    return {t,order,own,gold,status,view};
 }
 const count=(ex,m)=>ex.pair.reduce((a,b)=>a+(+b.t[0][m]===b.gold),0);
 function load(){
   const kind=v('Kind');
   run=data.runs[v('Model')].values;
   set=[];by=new Map();
   data.h.forEach((h,s)=>{
      for(let b=0;b<16;b++)for(let q=0;q<4;q++){
        const x=bits(b),y=h.peers.map(i=>x[i]).join('');
        if(kind==='conflict'&&x[q]===y[q]||kind==='agree'&&x[q]!==y[q])continue;
        const right=kind==='outside'?['outside_first',x]:kind==='order'?['inside_last',x]:['inside_swap_last',y];
        const pair=[item(s,q,x,'inside_first'),item(s,q,right[1],right[0])];
        if((pair[0].gold!==pair[1].gold)!==(kind==='conflict'))throw Error('role label inconsistency');
        const id=s*64+4*b+q,ex={id,s,q,x,h,pair};
        set.push(ex);by.set(id,ex);
      }
   });
   totals=methods.map((_,m)=>{
     const z=[0,0,0,0,0];
     for(let d of set){
       z[2-count(d,m)]++;
       z[3]+=d.pair[0].t[0][m]!==d.pair[1].t[0][m];
       z[4]+=d.pair.every(r=>r.own===r.t[1]);
     }
     const ref=data.runs[v('Model')].expected[kind+'_'+m];
     if(ref&&ref.some((a,i)=>a!==z[i]))throw Error('role view count mismatch');
     return z;
   });
   prepareRoleRows();filter();
 }
 function scene(r,h,m){
   const first=r.view.endsWith('first'),outer=r.view.startsWith('outside');
   const title=outer?'참고용 외부 이름':first?'대상이 앞':'대상이 뒤';
   const lines=r.order.map((i,k)=>{
     const a='<span><strong>Target</strong> '+h.names[i]+'</span>';
     const b='<span>Other '+(outer?h.foils[i]:h.names[h.peers[i]])+'</span>';
     const pct=r.t[k+3]/100;
     return '<div class="roLine '+(r.t[1]===k?'pick':'')+'">'+(first?a+b:b+a)+
       '<small><strong>'+(r.status[i]==='1'?'승인':'거절')+'</strong> · '+pct.toFixed(2)+'%'+
       (k===r.own?' · <em>질문의 근거</em>':'')+(r.t[1]===k?' · 앞 헤드 선택':'')+'</small>'+
       '<div class="roBar"><i style="width:'+pct+'%"></i></div></div>';
   }).join('');
   const pred=+r.t[0][m],right=pred===r.gold;
   return '<article><h3>'+title+'</h3>'+lines+'<div class="roAnswer">모델 '+color(pred)+
     ' <b class="'+(right?'roGood':'roBad')+'">'+(right?'정답':'오답')+'</b></div>'+
     '<p>정답 '+color(r.gold)+' <small>· '+(r.own+1)+'번째 줄</small></p></article>';
 }
 function matchRows(ex){
   if(ex.pair[0].gold===ex.pair[1].gold||ex.x.split('1').length!==3)return null;
   return ex.pair.map(r=>r.order.findIndex(i=>i!==ex.q&&i!==ex.h.peers[ex.q]&&r.status[i]===r.status[ex.q]));
 }
 function pairedClass(ex,force){
   const ix=matchRows(ex);if(!ix)return '';
   const vals=force.pack[ex.id],hit=ex.pair.every((p,d)=>+vals[d][p.own]===p.gold),
      alt=ex.pair.every((p,d)=>+vals[d][ix[d]]===p.gold);
   if(hit&&alt)return 'common';
   return hit?'only_i':alt?'only_s':'neither';
 }
 function prepareRoleRows(){
   const kind=v('Kind'),force=data.runs[v('Model')].forced;
   e('Hands').hidden=!force||!['conflict','agree'].includes(kind);
   if(e('Hands').hidden)return;
   const n=[0,0,0,0];
   for(const ex of set){
     const z=force.pack[ex.id],answers=ex.pair.map((p,d)=>+z[d][z[d+2]]);
     n[0]++;n[1]+=ex.pair.every((p,d)=>p.own===z[d+2]);
     n[2]+=ex.pair.every((p,d)=>p.gold===answers[d]);n[3]+=answers[0]!==answers[1];
   }
   if(n.some((t,j)=>force.role[kind][j]!==t))throw Error('role score mismatch');
   e('RoleCount').textContent='역할 성분으로 현재 조건의 '+number(n[0])+'쌍 중 두 위치를 모두 찾은 것은 '+
      number(n[1])+'쌍, 두 답을 모두 맞힌 것은 '+number(n[2])+'쌍입니다.';
   const z=force.same;
   e('CompareOwner').textContent='판정이 다른 물건끼리 두 짝을 만든 '+z.n+'쌍을 비교했습니다. 정답 근거로는 '+
      z.both_I+'쌍, 같은 판정을 받은 다른 짝의 행으로는 '+z.both_S+'쌍을 맞혔습니다. 공통으로 맞힌 경우는 '+
      z.common+'쌍입니다. 두 방법 모두 누구의 판정인지 미리 알고 골랐습니다.';
   for(const opt of e('Subset').options){
     const key=opt.value==='all'?'n':opt.value;
     opt.disabled=z[key]===0;
   }
   if(e('Subset').selectedOptions[0].disabled)e('Subset').value='all';
   subsetLabel();
 }
 function subsetLabel(){
   const x=data.runs[v('Model')].forced.same,k=v('Subset');
   const n=k==='all'?x.n:x[k];
   e('SameCount').textContent='이 조건에 해당하는 '+n+'쌍을 차례로 보여 줍니다. 앞의 필터를 전체로 바꿉니다.';
   e('Go').disabled=!n;
 }
 function go(demo){
   const old=+v('Choice');
   e('Kind').value='conflict';e('Filter').value='all';load();
   const k=v('Subset'),force=data.runs[v('Model')].forced;
   const selected=set.filter(ex=>{
      if(demo)return ex.id===48;
      const cls=pairedClass(ex,force);
      if(!cls)return false;
      if(k==='impossible')return ex.pair.some((r,d)=>!force.pack[ex.id][d].includes(String(r.gold)));
      return k==='all'||k===cls;
   });
   if(!selected.length)throw Error('missing example');
   const key=k==='all'?'n':k;
   if(!demo&&selected.length!==force.same[key])throw Error('matched denominator');
   const i=selected.findIndex(x=>x.id===old);
   e('Choice').value=String(selected[(i+1)%selected.length].id);draw();
   e('Hands').open=true;e('Owner').click();
 }
 function showRoleRows(ex){
   if(e('Hands').hidden)return;
   const force=data.runs[v('Model')].forced;
   const z=force.pack[ex.id],alt=matchRows(ex),picks=ex.pair.map(r=>r.t[1]);
   const own=ex.pair.map(r=>r.own);
   const names=['앞 헤드의 선택','역할 성분','정답 근거','같은 판정의 다른 물건'];
   const presets=['Original','Role','Owner','Same'];
   const choices=[picks.slice(),z.slice(2,4),own,alt];
   const ok=(p,d)=>+z[d][p]===ex.pair[d].gold;
   let count=0,shared=0;
   for(let a=0;a<4;a++)for(let b=0;b<4;b++)if(ok(a,0)&&ok(b,1)){count++;shared+=a===b}
   e('PairChoices').innerHTML=ex.pair.map((r,d)=>
      '<div class="roPanel"><h4>'+(d?'둘째':'첫')+' 문장 · '+human[ex.h.names[ex.q]]+' ('+ex.h.names[ex.q]+')</h4>'+
      '<div class="roMoves">'+r.order.map((i,k)=>'<button type="button" data-pair="'+d+'" data-choice="'+k+'">'+
      (k+1)+'행 · '+(r.status[i]==='1'?'승인':'거절')+'<small>대상 '+human[ex.h.names[i]]+'</small>'+
      '<small>점수 '+z[k+4].toFixed(3)+'</small></button>').join('')+
      '</div><p id="roPaint'+d+'" class="roResult"></p></div>').join('');
   const buttons=[...e('PairChoices').querySelectorAll('button')];
   function paintPair(src=-1){
      buttons.forEach(b=>b.setAttribute('aria-pressed',String(picks[+b.dataset.pair]===+b.dataset.choice)));
      presets.forEach((k,i)=>e(k).setAttribute('aria-pressed',String(i===src)));
      ex.pair.forEach((r,d)=>{
         const j=picks[d],right=ok(j,d);
         e('Paint'+d).innerHTML=(j+1)+'행 → '+color(z[d][j])+
            ' <b class="'+(right?'roGood':'roBad')+'">'+(right?'정답':'오답')+'</b><br>정답 '+color(r.gold);
      });
      const correct=picks.filter(ok).length;
      e('Readout').textContent=(src>=0?names[src]:'직접 선택')+'에서 '+correct+'개 / 2개 정답입니다. 가능한 16가지 조합 중 '+
         count+'가지로 두 답을 맞힐 수 있습니다. 그중 같은 행을 쓴 경우는 '+shared+'가지입니다.'+
         (alt?'':' 아래에서 승인과 거절이 두 개씩인 예시로 바꾸면 다른 짝의 판정도 비교할 수 있습니다.');
   }
   buttons.forEach(b=>b.onclick=()=>{picks[+b.dataset.pair]=+b.dataset.choice;paintPair()});
   presets.forEach((k,i)=>{
      e(k).disabled=!choices[i];e(k).onclick=()=>{if(choices[i]){picks.splice(0,2,...choices[i]);paintPair(i)}};
   });
   paintPair(0);
 }
 e('Subset').onchange=subsetLabel;
 e('Demo').onclick=()=>{e('Subset').value='all';go(true)};
 e('Go').onclick=()=>go(false);
 function draw(){
   const ex=by.get(+v('Choice')),m=+v('Method');
   if(!ex||e('Read').hidden)return;
   const {q,h,pair}=ex;
   showRoleRows(ex);
   e('Prompt').innerHTML='<b>'+human[h.names[q]]+' ('+h.names[q]+')</b>의 최종 색은?　'+
     '원래 '+color(h.colors[2*q])+'　제안 '+color(h.colors[2*q+1]);
   e('Examples').innerHTML=pair.map(r=>scene(r,h,m)).join('');
   const same=pair[0].t[0][m]===pair[1].t[0][m];
   const both=pair.every(r=>r.t[1]===r.own);
   e('Outcome').textContent=(both?'앞 헤드가 두 위치를 모두 찾았습니다.':'앞 헤드가 적어도 한 위치를 놓쳤습니다.')+
    (same?' 두 응답은 같습니다.':' 두 응답이 다릅니다.')+' '+methods[m]+'에서 정답 '+count(ex,m)+'개 / 2개입니다.';
   e('Table').innerHTML='<tr><th>방법</th><th>첫 입력</th><th>둘째 입력</th><th>정답 수</th></tr>'+
      methods.map((a,k)=>'<tr class="'+(k===m?'current':'')+'"><td>'+a+'</td>'+
      pair.map(r=>'<td>'+color(r.t[0][k])+'</td>').join('')+'<td>'+count(ex,k)+'</td></tr>').join('');
 }
 function filter(){
   const kind=v('Kind'),m=+v('Method'),f=v('Filter'),z=totals[m];
   e('Lead').textContent=intro[kind];
   e('How').textContent=detail[m]+' 95% 초과와 두 순서 일치는 각 질문의 기본 계산과 위치 전달 결과에서 해당하는 답을 골랐습니다.';
   e('Totals').innerHTML=card('두 답 모두 정답',number(z[0])+' / '+number(set.length),methods[m])+
     card('앞 헤드가 두 위치를 맞힘',number(z[4]),'답의 정오와 따로 측정')+
     card('실제로 답이 바뀜',number(z[3]),kind==='conflict'?'정답도 바뀌어야 함':'정답은 같아야 함');
   e('All').innerHTML='<tr><th>방법</th><th>둘 다 맞음</th><th>하나 맞음</th><th>둘 다 틀림</th><th>답 변화</th></tr>'+
    methods.map((a,k)=>'<tr class="'+(k===m?'current':'')+'"><td>'+a+'</td>'+
      totals[k].slice(0,4).map(n=>'<td>'+number(n)+'</td>').join('')+'</tr>').join('');
   const list=set.filter(d=>{
      if(f==='recover')return count(d,0)!==2&&count(d,2)===2;
      if(f==='lose')return count(d,0)===2&&count(d,2)!==2;
      return f==='all'||f===['neither','mixed','both'][count(d,m)];
   });
   const sel=e('Choice'),old=+sel.value;
   sel.replaceChildren(...list.map(d=>new Option(d.s+' · '+d.h.names[d.q]+' · '+d.x,String(d.id))));
   if(list.some(d=>d.id===old))sel.value=String(old);
   e('Read').hidden=sel.disabled=e('Prev').disabled=e('Next').disabled=!list.length;
   e('None').hidden=!!list.length;
   draw();
 }
 function move(k){
   const s=e('Choice');if(!s.length)return;
   s.selectedIndex=(s.selectedIndex+k+s.length)%s.length;draw();
 }
 e('Reset').onclick=()=>{
   e('Model').value='g2';e('Kind').value='conflict';e('Filter').value='all';
   e('Method').value='2';e('Choice').replaceChildren();load();
 };
 e('Choice').onchange=draw;e('Method').onchange=e('Filter').onchange=filter;
 e('Kind').onchange=e('Model').onchange=load;
 e('Next').onclick=()=>move(1);e('Prev').onclick=()=>move(-1);
 opts('roMethod',Object.fromEntries(methods.map((x,i)=>[i,x])),'2');
 e('Reset').click();
}
initRolePairs();
"""
def include_roles(text):
    marker='<div id="whOrigin">'
    assert text.count(marker)==1
    return text.replace('</style>',STYLE+'\n</style>',1).replace(marker,HTML+'\n'+marker).replace(
           'initWithholding();','initWithholding();\n'+SCRIPT,1)
