const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
(async()=>{
 const root=path.resolve(__dirname,'..');
 const url=pathToFileURL(path.join(root,'literature','index.html')).href;
 const browser=await chromium.launch({headless:true,executablePath:process.env.QA_CHROMIUM||undefined,args:['--disable-gpu','--disable-background-networking']});
 try {
  const page=await browser.newPage({offline:true,viewport:{width:1150,height:850}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(r.url().split('#')[0]!==url)errors.push('external request '+r.url())});
  await page.goto(url);
  const visible=async()=>page.locator('article:not([hidden])').count();
  const all=await visible();
  assert.equal(all,154);
  await page.locator('button[data-topic="I"]').click();
  assert.equal(await visible(),47);
  await page.fill('#query','calibration content');
  assert.equal(await visible(),1);
  await page.check('#I14 input');
  await page.click('#reset');
  await page.check('#V21 input');
  await page.click('#selected');
  assert.equal(await visible(),2);
  assert.equal(await page.locator('#I14').isVisible(),true);
  assert.equal(await page.locator('#V21').isVisible(),true);
  await page.evaluate(()=>scrollTo(0,0));
  await page.screenshot({path:path.join(root,'runs/literature-index.png')});
  for(let width of [1150,840,390,320]){
    await page.setViewportSize({width,height:855});
    const over=await page.evaluate(()=>document.body.scrollWidth-window.innerWidth);
    assert.ok(over<=1,'width '+width+' overflow '+over);
  }
  await page.click('#clear-picks');
  await page.fill('#query','ZZZ_no_possible_result');
  assert.equal(await visible(),0);
  await page.click('#again');
  assert.equal(await visible(),154);
  assert.equal(await page.locator('article[data-level="body"]').count(),all);
  for(const [key,n] of Object.entries({state:6,path:8,carry:5,score:9,order:6,rewrite:6,withhold:4,consistency:5,decoding:7,positions:6,roles:4,native:4,robot:5})){
    await page.selectOption('#level',key);
    assert.equal(await visible(),n);
    assert.equal(await page.locator('#hint').isVisible(),true);
  }
  await page.click('#reset');
  assert.equal(await visible(),all);
  await page.goto(url+'#withhold');
  await page.reload();
  assert.equal(await visible(),4);
  assert.ok(await page.locator('#I42').isVisible());
  await page.goto(url+'#consistency');
  await page.reload();
  assert.equal(await visible(),5);
  for (const id of ['I43','I44','I45','I46','I47']) assert.ok(await page.locator('#'+id).isVisible());
  await page.goto(url+'#positions');
  await page.reload();
  assert.equal(await visible(),6);
  for (const id of ['M27','M28','M29','M30','M31','S02']) assert.ok(await page.locator('#'+id).isVisible());
  await page.goto(url+'#roles');
  await page.reload();
  assert.equal(await visible(),4);
  for (const id of ['M32','M33','M34','M35']) assert.ok(await page.locator('#'+id).isVisible());
  await page.goto(url+'#score');
  await page.reload();
  assert.equal(await visible(),9);
  assert.ok(await page.locator('#I17').isVisible());
  await page.setViewportSize({width:320,height:775});
  assert.ok(await page.evaluate(()=>document.body.scrollWidth<=window.innerWidth+1));
  assert.deepEqual(errors,[]);
  console.log('Literature',all,'entries offline, filters, selection, reset and 320–1150 widths passed.');
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
