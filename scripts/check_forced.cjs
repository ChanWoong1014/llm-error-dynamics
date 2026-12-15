'use strict';
const assert=require('node:assert/strict');
module.exports=async function checkForced(page,screenshot){
  if(!await page.evaluate(()=>Boolean(D.roles?.runs?.g2?.forced)))return;
  const stats=await page.evaluate(()=>{
    const el=k=>document.getElementById('ro'+k);
    const select=(k,v)=>{el(k).value=v;el(k).onchange()};
    const paint=(d,j)=>el('PairChoices').querySelector('button[data-pair="'+d+'"][data-choice="'+j+'"]');
    const check=(f,msg)=>{if(!f)throw Error(msg)};
    let rows=0,buttons=0,subsets=0;
    for(const t of ['g2','q15']){
      const ref=D.roles.runs[t].forced;
      select('Model',t);
      check(ref.pack.length===3072,'forced length');
      const expected=Object.fromEntries(Object.keys(ref.same).map(k=>[k,0]));
      for(let i=0;i<3072;i++){
        const h=D.roles.h[Math.floor(i/64)],q=i%4,code=Math.floor(i/4)%16;
        const x=code.toString(2).padStart(4,'0'),a=h.order.indexOf(q),b=h.order.indexOf(h.peers[q]);
        const z=ref.pack[i];
        check(/^[0-7]{8}$/.test(z[0]+z[1]),'predictions');
        const r=z.slice(4);
        check(r[z[2]]>=Math.max(...r)&&r[z[3]]<=Math.min(...r),'role maximum/minimum');
        rows++;
        const allowed=h.order.map(p=>+x[p]);
        if(allowed[a]===allowed[b]||allowed.reduce((x,y)=>x+y,0)!==2)continue;
        const far=[0,1,2,3].filter(j=>j!==a&&j!==b);
        const answers=[h.colors[2*q+allowed[a]],h.colors[2*q+allowed[b]]];
        const hit=(left,right)=>z[0][left]===answers[0]&&z[1][right]===answers[1];
        const I=hit(a,b),S=hit(...far.sort((l,m)=>Number(allowed[m]===allowed[a])-Number(allowed[l]===allowed[a])));
        expected.n++;expected.both_I+=I;expected.both_S+=S;
        expected[I?(S?'common':'only_i'):(S?'only_s':'neither')]++;
        expected.same_row+=h.order.some((_,j)=>hit(j,j));
        const feasible=z[0].includes(answers[0])&&z[1].includes(answers[1]);
        expected.any_rows+=feasible;expected.impossible+=!feasible;
      }
      for(const k in expected)check(ref.same[k]===expected[k],t+' expected '+k+' '+expected[k]);
      for(const kind of ['conflict','agree','outside','order']){
        select('Kind',kind);
        if(kind==='outside'||kind==='order'){check(el('Hands').hidden,'wrong row choices visible');continue}
        check(!el('Hands').hidden,'hidden row choices');
        el('Hands').open=true;
        for(const j of [0,37,765,1535]){
          el('Choice').selectedIndex=j;el('Choice').onchange();
          const k=+el('Choice').value,record=ref.pack[k];
          el('Role').click();
          for(let u=0;u<2;u++)check(paint(u,record[2+u]).getAttribute('aria-pressed')==='true','role argmax');
          for(let a=0;a<4;a++)for(let b=0;b<4;b++){
            paint(0,a).click();paint(1,b).click();
            const v=el('PairChoices');
            check(v.querySelectorAll('button[aria-pressed=true]').length===2,'button selection');
            check(!/undefined|NaN/.test(v.innerText),'invalid text');
            const ok=v.querySelectorAll('.roGood').length;
            check(el('Readout').textContent.includes(ok+'개 / 2개'),'wrong manual count');
            buttons++;
          }
        }
      }
      el('Demo').click();
      check(+el('Choice').value===48&&el('Prompt').innerText.includes('입장권'),'example');
      check(!el('Same').disabled,'should provide same decision control');
      el('Same').click();
      check([0,2].every((j,u)=>paint(u,j).getAttribute('aria-pressed')==='true'),'bottle positions');
      for(const opt of [...el('Subset').options]){
        if(opt.disabled)continue;
        select('Subset',opt.value);el('Go').click();subsets++;
        check(!el('Same').disabled&&el('Readout').textContent.length>10,'matched example');
      }
    }
    el('Reset').click();el('Demo').click();el('Same').click();
    return {rows,buttons,subsets};
  });
  assert.equal(stats.rows,6144);
  assert.equal(stats.buttons,256);
  for(const width of [1130,810,390,320]){
    await page.setViewportSize({width,height:900});
    const spill=await page.evaluate(()=>Math.max(document.documentElement.scrollWidth-innerWidth,
      ...Array.from(document.querySelectorAll('#roHands button')).map(b=>b.scrollWidth-b.clientWidth)));
    assert.ok(spill<=1,'manual role overflow '+width+' '+spill);
    if(width===1130||width===390)await screenshot(width===390?'forced-mobile':'forced');
  }
  await page.evaluate(()=>{document.getElementById('roHands').open=false;document.getElementById('roReset').click()});
  await page.setViewportSize({width:1150,height:950});
  console.log('Forced rows in matched prompts',stats);
};
