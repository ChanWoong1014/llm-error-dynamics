// Offline local QA of the V96 companion. No user data or websites.
const fs=require('node:fs');
const path=require('node:path');
const crypto=require('node:crypto');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const {createTrace}=require('./transfer_logic.cjs');
const root=path.resolve(__dirname,'..');
const out=path.join(root,'runs','transfer-qa');
const preview=process.argv.includes('--preview');
const filename=preview?path.join(out,'preview.html'):path.join(root,'output','transfer-cases.html');
const html=fs.readFileSync(filename,'utf8');
const read=id=>html.split('id="'+id+'">')[1].split('</script>')[0];
const meta=JSON.parse(read('meta'));
const buffer=Buffer.from(read('data'),'base64');
assert.equal(crypto.createHash('sha256').update(buffer).digest('hex'),meta.digest);
const trace=createTrace(meta,new Float32Array(buffer.buffer,buffer.byteOffset,buffer.length/4));
assert.ok(html.replaceAll('\r','').includes(fs.readFileSync(path.join(__dirname,'transfer_logic.cjs'),'utf8').replaceAll('\r','')));
const prompts=crypto.createHash('sha256');
for(const h of meta.stories)for(const d of meta.tasks){
  for(const order of [0,1])for(let q=0;q<4;q++)for(let x=0;x<16;x++) prompts.update(trace.english(h,d,q,x,order)+'\n','utf8');
}
assert.equal(prompts.digest('hex'),meta.prompts);
function offline(){
  let rows=0,answers=0;
  assert.equal(meta.stories.length,96);
  assert.equal(meta.models.length,preview?1:2);
  assert.equal(meta.tasks.length,2);
  for(const key of ['q15/color/0/0/AAAA/BB','q15/location/0/0/AAAA/BA/BA','g2/color/96/1/BBBB','q15/color/1/1/BBBB/'])assert.equal(trace.parse(key),null);
  for(const model of meta.models){
    const all=fs.readFileSync(path.join(root,'results','followup','cross_'+model+'_predictions.csv'),'utf8').trim().split(/\r?\n/);
    const keys=all.shift().split(',');
    for(const row of all){
      const cells=row.split(',');
      const fields=Object.fromEntries(keys.map((k,j)=>[k,cells[j]]));
      if(fields.rule!=='1'||fields.code!=='ab')continue;
      const domain=fields.domain,i=Number(fields.index);
      for(let q=0;q<4;q++)for(let x=0;x<16;x++){
        const s={model,domain,i,q,x,order:Number(fields.order)};
        assert.deepEqual(trace.parse(trace.key(s)),s);
        const z=trace.trace(s);
        assert.equal(z.gold,Number(fields.gold[16*q+x]));
        for(const [method,ans] of Object.entries(z.answers)){
          assert.equal(ans,Number(fields[method][16*q+x]));answers++;
        }
        const gap=trace.margins(s);
        const other=trace.trace({...s,x:x^(8>>q)});
        assert.equal(gap.both,z.answers.W_X===z.gold&&other.answers.W_X===other.gold);
        if(gap.h!==gap.radius)assert.equal(gap.h>gap.radius,gap.both);
        rows++;
      }
    }
    if(!preview){
      const stats=fs.readFileSync(path.join(root,'results','followup','fact_'+model+'_offset.csv'),'utf8').trim().split(/\r?\n/);
      const header=stats.shift().split(',');
      for(const domain of meta.tasks){
        const row=stats.map(x=>Object.fromEntries(header.map((k,j)=>[k,x.split(',')[j]]))).find(v=>v.operator==='base'&&v.domain===domain);
        const result={units:0,main_8_zero:0,main_8_unit:0,reverse_8_unit:0,both_8_zero:0,both_8_unit:0,separate_8:0,cross:0};
        for(let i=0;i<96;i++)for(let q=0;q<4;q++)for(const order of [0,1]){
          const s={model,domain,i,q,order,x:0};
          const v=trace.calibrate(s);
          const cases=[v.main,v.reverse,v.four];
          assert.deepEqual(trace.calibrate({...s,x:15}),v);
          result.units++;
          result.main_8_zero+=Number(v.main.works);
          result.main_8_unit+=Number(v.main.possible);
          result.reverse_8_unit+=Number(v.reverse.possible);
          result.both_8_zero+=Number(v.four.works);
          result.both_8_unit+=Number(v.four.possible);
          result.separate_8+=Number(v.main.possible&&v.reverse.possible);
          result.cross+=Number(v.items.every(z=>z.truth===z.contrast));
          assert.equal(v.items[1].contrast,trace.trace(s).answers.W_X);
          assert.equal(v.items[0].contrast,trace.trace({...s,x:15}).answers.W_X);
          for(const [j,kind] of ['main','reverse','four'].entries()){
            const q0=cases[j];
            for(const t of [q0.lo,q0.hi,q0.lo-.001,q0.hi+.001,q0.midpoint,0]){
              if(t===null)continue;
              const actual=trace.calibrate(s,t)[kind].works;
              const inside=(q0.lo<t||q0.lo===t&&q0.left)&&(t<q0.hi||t===q0.hi&&q0.right);
              assert.equal(inside,actual);
              if(t===q0.midpoint)assert.ok(actual);
            }
          }
        }
        for(const k of Object.keys(result))assert.equal(result[k],Number(row[k]),k);
        console.log(model,domain,'literal W: verified 768 quartets, all ends;',result.both_8_unit,'possible with one shift');
      }
    }
    const summary=fs.readFileSync(path.join(root,'results','followup','cross_'+model+'_summary.csv'),'utf8').trim().split(/\r?\n/);
    const labels=summary.shift().split(',');
    const cards=summary.map(t=>Object.fromEntries(labels.map((k,i)=>[k,t.split(',')[i]])));
    for(const domain of meta.tasks){
      const a=trace.overview(model,domain,0), b=trace.overview(model,domain,1);
      assert.equal(Object.keys(a).length,10);
      for(const method of Object.keys(a)){
        const selected=cards.filter(r=>r.domain===domain&&r.rule==='1'&&r.code==='ab'&&r.method===method);
        assert.equal(selected.length,1);
        for(const [k,v] of Object.entries({edits:'edits',correct:'correct',harm:'lost',repair:'fixed',switches:'switch'})){
          assert.equal(a[method][k]+b[method][k],Number(selected[0][v]));
        }
      }
    }
  }
  assert.equal(rows,24576*meta.models.length);
  assert.equal(answers,rows*11);
  console.log('Independent JS replay',rows,'questions,',answers,'answers,',meta.models.length*100,'aggregate counts');
}
async function check(){
  const {chromium}=require('playwright');
  fs.mkdirSync(out,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:process.env.QA_CHROMIUM||undefined,
                args:['--disable-gpu','--disable-background-networking','--disable-default-apps']});
  const errors=[];
  const file=pathToFileURL(filename).href;
  try {
    const page=await browser.newPage({offline:true,viewport:{width:1200,height:900},deviceScaleFactor:1});
    page.setDefaultTimeout(5000);
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text());});
    page.on('request',r=>{if(r.url().split('#')[0]!==file) errors.push('unexpected request');});
    await page.goto(file);
    const shot=async(name,fullPage=false)=>{
      const clip=await page.evaluate(()=>[...document.querySelectorAll('main,body,header,footer,button,label,h1,h2,h3,.fact,.entry,.score,td,th,table,pre,.outcomes,.guide,.summary')]
        .filter(x=>x.offsetWidth&&x.scrollWidth>x.clientWidth+2)
        .map(x=>[x.tagName,x.className,x.textContent.slice(0,17),x.clientWidth,x.scrollWidth]));
      assert.deepEqual(clip,[]);
      await page.screenshot({path:path.join(out,'viewer-'+name+'.png'),fullPage});
    };
    const state=()=>trace.parse(new URL(page.url()).hash);
    assert.ok(state());
    const start=trace.trace(state());
    assert.ok(start.answers.J!==start.gold && start.answers.N_X===start.gold &&
              start.answers.N_U!==start.gold && start.answers.R_X!==start.gold);
    assert.equal(await page.locator('#items .fact').count(),4);
    await shot('desktop');
    const before=state(), changed=(before.q+1)%4;
    assert.equal(trace.key(before),'q15/color/0/0/ABBB');
    await page.locator('#calibration summary').click();
    assert.equal(await page.locator('#shift-rows tr').count(),4);
    assert.match(await page.locator('#shift-limit').textContent(),/기본 규칙에서 A와 B를 동시에/);
    assert.ok(await page.locator('#shift-main').isDisabled());
    assert.ok(await page.locator('#shift-all').isDisabled());
    const shotShift=async name=>page.locator('#calibration').screenshot({path:path.join(out,'viewer-shift-'+name+'.png')});
    await shotShift('q15');
    const slider=page.locator('#role-shift');
    await slider.press('End');
    assert.equal(await page.locator('#shift-count').textContent(),'2 / 4 정답');
    await page.locator('#shift-zero').click();
    assert.equal(await slider.inputValue(),'0');
    if(meta.models.includes('g2')){
      await page.selectOption('#model','g2');
      await page.locator('#shift-all').click();
      assert.equal(await page.locator('#shift-count').textContent(),'4 / 4 정답');
      assert.equal(await page.locator('#shift-rows .pass').count(),8);
      await shotShift('g2');
      await page.selectOption('#model','q15');
      assert.equal(await slider.inputValue(),'0');
    }
    await page.locator('#outside').click();
    const competing=state();
    const bad=trace.trace(competing);
    assert.equal(competing.order,1);
    assert.ok(bad.answers.N_X!==bad.gold&&bad.answers.N_mask_X===bad.gold);
    assert.equal(await page.locator('#both-orders tr').count(),4);
    assert.equal(await page.locator('#blend-rows tr').count(),5);
    assert.ok((await page.locator('#source').textContent()).includes('The label B selects the proposed color. The label A selects the original color.'));
    await page.reload();
    assert.deepEqual(state(),competing);
    await page.locator('#competition summary').click();
    assert.equal(await page.locator('#gap-rows tr').count(),2);
    assert.match(await page.locator('#gap-rows').textContent(),/성공.*실패/);
    await page.locator('#calibration summary').click();
    await page.locator('#fusing summary').click();
    await page.locator('#counts summary').click();
    await page.locator('#group-totals tr').first().waitFor();
    assert.equal(await page.locator('#group-totals tr').count(),10);
    assert.equal(await page.locator('#group-changes tr').count(),10);
    assert.ok((await page.locator('#group-totals').textContent()).includes('5,585'));
    await shot('competing',true);
    await page.selectOption('#order','0');
    const repaired=trace.trace(state());
    assert.deepEqual(state(),{...competing,order:0});
    assert.equal(bad.gold,repaired.gold);
    assert.equal(repaired.answers.N_X,repaired.gold);
    await page.locator('#again').click();
    await page.locator('#q'+changed).check();
    assert.equal(state().q,changed);
    const other=trace.flag(before.x,changed)?'B':'A';
    await page.locator('#pick'+changed+other).click();
    assert.equal(state().x,before.x^(8>>changed));
    if(meta.models.length>1)await page.selectOption('#model','g2');
    await page.selectOption('#domain','location');
    await page.selectOption('#order','1');
    await page.selectOption('#story',String(meta.stories.length-1));
    await page.selectOption('#edge-select',String((changed+2)%4));
    const selected=state();
    const obs=trace.trace(selected);
    assert.ok((await page.locator('#answer').textContent()).includes(meta.words.location[obs.gold]));
    assert.ok((await page.locator('#finding').textContent()).length>10);
    await page.locator('#points summary').click();
    await page.selectOption('#toggle-scores','old');
    assert.equal(await page.locator('#contrasts tr').count(),8);
    await page.locator('details').last().locator('summary').click();
    assert.ok((await page.locator('#source').textContent()).includes('location of the '+meta.stories[selected.i].names[changed]+'?'));
    for(const width of [1040,821,705,671,590,395,320]){
      await page.setViewportSize({width,height:840});
      await shot(width,true);
      if(width===320)await shotShift('mobile');
    }
    for(const k of ['need','recover','miss','outside','again']){
      const start=state();
      const next=k==='again'?before:(trace.seek(start,k)||start);
      await page.locator('#'+k).click();
      assert.deepEqual(state(),next);
    }
    const key=trace.key(state());
    await page.reload();
    assert.equal(trace.key(state()),key);
    assert.deepEqual(errors,[]);
    console.log('Browser QA: fixed and changed states, both tasks and orders, fusion, counts, scores, edge comparison, 320 through 1200 px');
  }finally{await browser.close();}
}
offline();
if(process.argv.includes('--browser'))check().catch(e=>{console.error(e);process.exitCode=1;});
