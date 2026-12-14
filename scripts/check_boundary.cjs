// Exercise the gain, loss and joint-fit controls using the unrounded numbers.
const assert=require('node:assert/strict');
module.exports=async function checkBoundary(page,shot){
 if(!(await page.evaluate(()=>!!D.boundary)))return;
 await page.evaluate(()=>{location.hash='boundary'});
 await page.waitForSelector('#bxSliders input',{state:'visible'});
 assert.equal(await page.inputValue('#bxStory'),'44');
 assert.match(await page.textContent('#bxNotice'),/뒤집혔/);
 assert.match(await page.textContent('#bxLimit'),/1,443.+1,257.+31/);
 await shot('boundary');
 let n=await page.evaluate(()=>{
   const e=k=>$('bx'+k);
   const change=(k,v)=>{e(k).value=v;e(k).dispatchEvent(new Event('change'))};
   const {stories,changes}=D.boundary;
   let checks=0;
   for(let m of [1,0,2]){
    change('Method',m);
    for(let s=0;s<stories.length;s++){
     change('Story',s);
     const story=stories[s],model=story.rows[m];
     for(const [i,b] of ['Top','Overlap','Zero'].entries()){
       e(b).click();
       const cuts=[0,1,2,3].map(q=>+e('Shift'+q).value);
       const ok=x=>cuts.every((cut,k)=>(model.d[k][x]>cut)===!!(+x.toString(2).padStart(4,'0')[k]));
       const pairs=changes.map(([x,y],u)=>[+(ok(x)&&ok(y)),story.rows[2].ok[u]]);
       if(pairs.some((t,u)=>e('All').children[u].dataset.pair!==t.join('')))throw Error('edit mask '+[m,s,b,cuts]);
       if(i<2){
        const tops=pairs.filter(([x,y])=>x&&(!i||y)).length;
        if(tops!==model.fit[i][i])throw Error('maximum '+[m,s,b]);
       }
       checks+=pairs.length;
     }
    }
   }
   for(let i of [2,1,0]){
      change('Cases',i);
      if(!/뒤집혔/.test(e('Notice').textContent))throw Error('counterexample');
      change('Method',2);
      if(!/두 답을 맞혔습니다/.test(e('Notice').textContent))throw Error('repair');
   }
   e('Start').click();
   e('Shift1').value=-20;e('Shift1').dispatchEvent(new Event('input'));
   if(e('Out1').textContent=== '+0.000')throw Error('knob');
   if(/undefined|NaN/.test(e('Main').textContent))throw Error('numbers');
   e('Start').click();
   return checks;
 });
 assert.equal(n,48*3*3*32);
 for(let width of [800,390,320]){
   await page.setViewportSize({width,height:850});
   const overflow=await page.evaluate(()=>document.body.scrollWidth-innerWidth);
   assert.ok(overflow<=1,'boundary overflow '+width+' '+overflow);
   if(width===390)await shot('boundary-mobile');
 }
 await page.setViewportSize({width:1130,height:900});
 await page.click('#bxTwo');
 const attr=await page.getAttribute('#bxTwo','aria-pressed');
 assert.equal(attr,'true');
 console.log('Common thresholds and jointly feasible successes, '+n+' masks, 3 reversals and 3 screen widths.');
};
