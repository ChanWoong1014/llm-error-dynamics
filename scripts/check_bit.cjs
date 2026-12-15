// Verify all 8 populations independently of the UI and exercise the displayed choices.
const assert=require('node:assert/strict');
module.exports=async function checkBit(page,screenshot){
  if(!await page.evaluate(()=>!!D.bits))return;
  await page.evaluate(()=>{location.hash='bit'});
  await page.waitForSelector('#btWork');
  await screenshot('bit');
  const res=await page.evaluate(()=>{
    const e=k=>document.getElementById('bt'+k);
    const set=(el,v)=>{e(el).value=String(v);e(el).onchange()};
    let reports=0,edges=0,lookups=0;
    const cols=[0,1,2,3];
    for(const tag of ['g2','q15']){
      set('Model',tag);
      for(let t of cols){
        set('Terms',t);
        const b=D.bits[tag][t],records=[],tot=[0,0,0];
        for(let s=0;s<48;s++){
          const h=D.words.layout[s],rank=Array.from(h.order,Number),states=[];
          for(let x=0;x<16;x++){
            const seq=x.toString(2).padStart(4,'0');
            const word=rank.map(k=>seq[k]);
            const each=cols.map(q=>{
              const start=((s*16+x)*4+q)*5;
              const [c,...a]=[...b.data.slice(start,start+5)].map(Number);
              return {c,a,f:word.indexOf(word[c]),gold:+h.colors[2*q+(+seq[q])]};
            });
            lookups+=16;
            states.push({each,ok:[cols.some(j=>each.every(k=>k.a[j]===k.gold)),
                          each.every(k=>k.a[k.f]===k.gold),each.every(k=>k.a[k.c]===k.gold)]});
          }
          for(let i of cols){
            const mask=8>>i;
            for(let x=0;x<16;x++)if(!(x&mask)){
              const l=states[x],r=states[x+mask];
              const ok=l.ok.map((k,j)=>k&&r.ok[j]);
              ok.forEach((k,j)=>tot[j]+=Number(k));
              records.push({ok,pair:[l,r]});
            }
          }
        }
        if(tot.join()!==b.totals.join())throw Error('bit totals');
        if([...e('Counts').querySelectorAll('b')].map(u=>Number(u.innerText.replaceAll(',',''))).join()!==tot.join())throw Error('bit chart');
        edges+=records.length;
        for(const k of ['all','cf','fc','f','z']){
          const pop=records.filter(({ok:[z,f,c]})=>({f:f&&!z,z:z&&!f,cf:c&&!f,fc:f&&!c,all:true})[k]);
          set('Type',k);
          if(e('Choice').length!==pop.length)throw Error('wrong selector count');
          if(!pop.length){if(!e('Main').hidden)throw Error('empty cohort');continue}
          const start=e('Choice').value;
          for(const step of ['Next','Prev'])e(step).click();
          if(e('Choice').value!==start)throw Error('bit arrows');
          for(let side of [0,1]){
            e('Sides').children[side].click();
            const {each}=records[+e('Choice').value].pair[side];
            const inspect=picks=>{
              let hit=0;
              if(e('Grid').querySelectorAll('.btOn').length!==4)throw Error('four picks');
              each.forEach(({a,gold},q)=>{
                const j=picks[q],cell=e('Grid').children[6+q*5+j];
                const ok=a[j]===gold;
                hit+=Number(ok);
                if(!cell.classList.contains('btOn')||!cell.innerText.includes(ok?'✓':'×')||
                   !cell.innerText.includes(col[D.four.words[a[j]]][0]))throw Error('forced answer');
              });
              if(!e('Explain').innerText.includes(hit+'/4')||/undefined|NaN/.test(e('Main').innerText))throw Error('state total');
              reports++;
            };
            for(let j of cols){e('Grid').children[1+j].click();inspect([j,j,j,j])}
            for(let m of ['c','f']){e('Modes').children[m==='f'?1:2].click();inspect(each.map(r=>r[m]))}
          }
        }
      }
    }
    e('Reset').click();
    return {edges,reports,lookups};
  });
  assert.equal(res.edges,12288);assert.equal(res.lookups,98304);
  assert.ok(res.reports>=96);
  for(const width of [1130,740,390,320]){
    await page.setViewportSize({width,height:850});
    const spill=await page.evaluate(()=>Math.max(document.documentElement.scrollWidth-innerWidth,
       ...[...document.querySelectorAll('#btGrid>*')].map(v=>v.scrollWidth-v.clientWidth)));
    assert.ok(spill<=1,'bit overflow '+width+' '+spill);
    if(width===390)await screenshot('bit-mobile');
  }
  await page.evaluate(()=>document.getElementById('wcTab').click());
  assert.ok(await page.evaluate(()=>document.getElementById('btWork').hidden&&!document.getElementById('wcWork').hidden));
  await page.setViewportSize({width:1130,height:900});
  console.log('One bit controls',res);
};
