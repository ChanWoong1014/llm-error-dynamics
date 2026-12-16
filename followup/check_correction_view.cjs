// Local browser QA for the generated case viewer. No external page is opened.
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const root=path.resolve(__dirname,'..');
const addr=pathToFileURL(path.join(root,'output','correction-review.html')).href;
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:process.env.QA_CHROMIUM||undefined,
            args:['--disable-gpu','--disable-background-networking']});
  const errors=[];
  try {
    const page=await browser.newPage({offline:true,viewport:{width:1220,height:920},deviceScaleFactor:1});
    page.setDefaultTimeout(4500);
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    page.on('request',r=>{if(r.url().split('#')[0]!==addr)errors.push('external request')});
    await page.goto(addr);
    const shot=async k=>{
      const clipped=await page.evaluate(()=>[...document.querySelectorAll('button,h1,h2,.chip,.meter,main,body,header,footer,#facts,.box,.seg')]
                        .filter(e=>e.scrollWidth>e.clientWidth+2).map(e=>[e.className,e.id,e.clientWidth,e.scrollWidth]));
      assert.deepEqual(clipped,[],k);
      if(process.argv.includes('--shots')){
         const folder=path.join(root,'runs','corr-qa');
         fs.mkdirSync(folder,{recursive:true});
         await page.screenshot({path:path.join(folder,'review-'+k+'.png'),fullPage:true});
      }
    };
    assert.deepEqual(errors,[]);
    const state=()=>page.evaluate(()=>({
      question:document.getElementById('question').innerText,mark:document.getElementById('locator').innerText,
      note:document.getElementById('message').innerText,metrics:Array.from(document.querySelectorAll('.meter strong'),a=>a.innerText),
      selected:document.querySelector('#pred [aria-pressed=true]').dataset.key,
      pairs:document.querySelector('#counter').innerText
    }));
    let a=await state();
    console.log('Initial case',a);
    assert.match(a.pairs,/1 \/ 166/);
    assert.equal(a.selected,'M');
    assert.match(a.note,/답이 바뀜/);
    await shot('wide');
    await page.click('[data-key=B]');
    assert.deepEqual((await state()).metrics,['8,701','613','1,321','0']);
    await page.click('#q15');
    let other=await state();
    assert.equal(a.question,other.question);
    assert.equal(a.mark.split(' / H96 ')[1],other.mark.split(' / H96 ')[1]);
    assert.deepEqual(other.metrics,['6,425','58','266','0']);
    await page.selectOption('#kind','split');
    assert.match((await state()).pairs,/1 \/ 3/);
    await page.click('#next');
    let next=await state();
    assert.match(next.pairs,/2 \/ 3/);
    await page.reload();
    assert.deepEqual(await state(),next);
    await page.click('#prev');
    await page.click('#prev');
    assert.match((await state()).pairs,/3 \/ 3/);
    await page.click('#g2');
    await page.selectOption('#kind','back');
    assert.match((await state()).pairs,/1 \/ 147/);
    assert.match((await state()).note,/모두 정답/);
    await page.click('#fulltitle');
    assert.equal(await page.locator('#eight .group').count(),5);
    for(const method of ['B','M','MP','MW','MD','F','T','Unit','J']){
      await page.click('[data-key='+method+']');
      assert.equal((await state()).selected,method);
      const hit=await page.locator('#eight .right').count();
      assert.match(await page.locator('#fulltitle').innerText(),new RegExp(hit+' / 8'));
    }
    assert.equal((await state()).metrics[1],'4,460');
    for(const scope of ['stuck','lost','help','damage','all']){
      await page.selectOption('#kind',scope);
      const s=await state();
      if(scope==='stuck')assert.match(s.note,/같은 오답/);
      if(scope==='lost'||scope==='damage')assert.match(s.note,/[12]개 손상/);
      if(scope==='all')assert.match(s.pairs,/4,608/);
    }
    await page.selectOption('#kind','stuck');
    await page.setViewportSize({width:390,height:845});
    await shot('mobile');
    await page.setViewportSize({width:340,height:740});
    await shot('small');
    await page.setViewportSize({width:940,height:830});
    await shot('compact');
    const stats=await page.evaluate(()=>{
        const src=JSON.parse(document.getElementById('payload').textContent);
        const counts=[];
        for(const model of Object.values(src.models)){
          const a=Object.fromEntries(src.methods.map(k=>[k,{correct:0,lost:0,first_switch:0,edits:0}]));
          model.pred.forEach((z,g)=>{
            const colors=src.stories[Math.floor(g/2)].colors;
            const gold=Array.from({length:64},(_,i)=>+colors[i%4][1-((Math.floor(i/4)>>(3-i%4))&1)]);
            for(const k of src.methods){
              const good=gold.map((n,t)=>+z[k][t]===n);
              a[k].correct+=good.filter(Boolean).length;
              a[k].lost+=good.filter((v,t)=>!v&&+z.B[t]===gold[t]).length;
              for(let x=0;x<16;x++){
                for(let bit of [8,4,2,1])if(!(x&bit)){
                  if([x,x+bit].every(i=>good.slice(i*4,i*4+4).every(Boolean)))a[k].edits++;
                }
                if(x<8)for(let j=1;j<4;j++)a[k].first_switch+=Number(z[k][4*x+j]!==z[k][4*x+32+j]);
              }
            }
          });
          for(const [k,v] of Object.entries(a))for(const [item,n] of Object.entries(v)){
             if(model.stats[k][item]!==n)throw Error(k+' / '+item);
          }
          counts.push(a.B.correct);
        }
        return counts;
    });
    assert.deepEqual(stats,[8701,6425]);
    assert.deepEqual(errors,[]);
    console.log('Offline display verified. Two models, 9 methods, 72 reconstructed counts, 4 widths.');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
