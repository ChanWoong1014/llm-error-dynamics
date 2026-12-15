// Offline assertions on the held-out word interventions, including paired filters.
const assert = require('node:assert/strict');
module.exports=async function testWordPairs(page,screenshot){
  if(!await page.evaluate(()=>!!D.words))return;
  await page.evaluate(()=>{location.hash='words'});
  await page.waitForSelector('#wcWork');
  await screenshot('words');
  const results=await page.evaluate(()=>{
    const e=k=>document.getElementById('wc'+k),call=(k,v)=>{e(k).value=String(v);e(k).onchange()};
    const d=D.words;
    if(d.cases.length!==9216)throw Error('word population');
    let cases=0,reports=0;
    for(const tag of ['g2','q15']){
      call('Model',tag);
      for(let own of [1,0]){
        call('Own',own);
        for(let lex=0;lex<4;lex++){
          const selected=e('Case').value;
          e('Rows').children[lex].click();
          if(e('Case').value!==selected)throw Error('word case lost at spelling change');
          let r=0,a=0,both=0,n=0,changed=0;
          d.cases.forEach(([s,x,q,j],i)=>{
            if(+x[q]!==own)return;
            if(q===j)throw Error('self slot entered word retrieval');
            n++;cases++;
            const h=d.layout[s],old=+h.colors[2*q],newer=+h.colors[2*q+1];
            const code=l=>{
              let z=d.bank[tag][l][i];
              if(z.length!==12||!z.every(Number.isFinite))throw Error('word cells');
              return Number(z[0]===old&&z[1]===newer)+2*Number(z[2]===old&&z[3]===newer);
            };
            let b=code(lex);r+=b%2;a+=b>>1;both+=Number(b===3);
            changed+=Number(new Set([0,1,2,3].map(code)).size>1);
          });
          if([n,r,a,both].join()!=d.stats[tag][lex][own].slice(0,4).join())throw Error('word population counts');
          for(const [type,size] of Object.entries({r:r-both,a:a-both,both,none:n-r-a+both,diff:changed,all:n})){
            call('Group',type);reports++;
            if(e('Case').length!==size||e('Read').hidden!==!size)throw Error('word filter '+type);
            if(!size)continue;
            e('Next').click();e('Prev').click();
            let [s,x,q,j]=d.cases[+e('Case').value],layout=d.layout[s],input=e('Prompt').textContent;
            if(!(input.includes('What is the final color of the '+layout.names[q]+'?')&&
                 input.includes('Change for the '+layout.names[j]+': '+d.levels[lex][1-Number(x[j])]+'.')))throw Error('word prompt');
            if(e('Cells').children.length!==2||e('Cells').querySelectorAll('strong').length!==4)throw Error('word table');
            if(/undefined|NaN|null/.test(e('Work').innerText))throw Error('invalid word rendering');
          }
          let id=e('Case').value;
          e('Flip').click();
          if(id===e('Case').value)throw Error('missed flip');
          e('Flip').click();
          if(id!==e('Case').value)throw Error('failed flip twice');
        }
      }
    }
    e('Reset').click();
    return {cases,reports};
  });
  assert.deepEqual(results,{cases:73728,reports:96});
  for(const width of [1130,740,390,320]){
    await page.setViewportSize({width,height:900});
    const spill=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
    assert.ok(spill<=1,'word overflow '+width+' '+spill);
    if(width===390)await screenshot('words-mobile');
  }
  await page.evaluate(()=>document.getElementById('ssTab').click());
  assert.ok(await page.evaluate(()=>document.getElementById('wcWork').hidden&&!document.getElementById('ssWork').hidden));
  await page.setViewportSize({width:1130,height:900});
  console.log('Word crossing checks',results);
};
