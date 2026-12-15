// Optional check of a locally generated document. No external requests or model.
const assert=require("node:assert/strict")
const fs=require("node:fs")
const path=require("node:path")
const {pathToFileURL}=require("node:url")
const {chromium}=require("playwright")
;(async()=>{
 const root=path.resolve(__dirname,".."),out=path.join(root,"runs")
 fs.mkdirSync(out,{recursive:true})
 const preview=process.argv.includes("--preview")
 const url=pathToFileURL(path.join(root,preview?"runs":"output","pathway.html")).href
 const browser=await chromium.launch({headless:true,executablePath:process.env.QA_CHROMIUM||undefined,
  args:["--disable-gpu","--disable-background-networking"]})
 try{
  const errors=[]
  const page=await browser.newPage({offline:true,viewport:{width:1190,height:878}})
  page.on("pageerror",e=>errors.push(e.message))
  page.on("request",r=>{if(r.url()!==url)errors.push("Unexpected "+r.url())})
  page.on("console",m=>{if(m.type()==="error")errors.push(m.text())})
  const shot=async(name,fullPage=false)=>page.screenshot({path:path.join(out,"pathway-"+name+".png"),fullPage})
  await page.goto(url)
  assert.deepEqual(errors,[])
  const results=await page.evaluate(async()=>{
   const check=(x,label)=>{if(!x)throw new Error(label)}
   const lines=[],idsSeen=new Set()
   let routes=0
   for(const r of D.rows){
    check(!idsSeen.has(r.id)&&r.t.length===16&&r.m.every(Number.isFinite),"structure")
    idsSeen.add(r.id)
    const {V,Y,Z,phi}=margins(r),{i,q,o,c,v,f,h}=fields(r)
    const type=V===0||Y===0?"zero":V<0?(Y>0?"neg_pos":"negative"):(Y>0?"positive":"pos_neg")
    check(type===r.kind&&(q===f)===(r.site==="self"),"class")
    const totals={P:0,S:0,A:0,X:0}
    for(const s of D.orders){
     let k=0,d=0
     for(const letter of s){
      const next=k|({P:1,S:2,A:4,X:8})[letter]
      d+=r.m[next]-r.m[k];totals[letter]+=r.m[next]-r.m[k];k=next
     }
     routes++
     check(k===15&&Math.abs(d-Y)<1e-8&&Number.isFinite(Z),"delta")
    }
    for(const k of "PSAX")check(Math.abs(totals[k]/24-phi[k])<1e-8,"average")
    for(const b of [0,1]){
     const state=v|(b<<(3-f)),line=r.lines[b]
     check(line===2+((((i*2+(c==="ab"?0:1))*2+o)*4+q)*16+state)&&!lines[line-2],"source line")
     lines[line-2]=prompt(r,b).join("\n")
     check(r.gold[b]===+h.colors[2*q+1-((state>>(3-q))&1)],"gold")
    }
   }
   check(idsSeen.size===6144&&lines.length===12288&&new Set(lines).size===12288,"coverage")
   const hash=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(JSON.stringify(lines)+"\n"))
   const digest=Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,"0")).join("")
   check(digest===D.message_hash,"prompt regeneration")
   check($("key").textContent===D.default&&$("mock").hidden===!D.preview,"first case or label")
   for(const k of D.orders){
    $("seq").value=k;drawPath(pool[index])
    check($("corners").querySelectorAll(".on").length===5&&$("path").tBodies[0].rows.length===5,"route length")
    const visited=[...$("path").tBodies[0].rows].slice(1).map(row=>row.cells[0].textContent).join("")
    check(visited===k,"step order")
   }
   for(const s of D.summary){
    const r=D.rows.filter(x=>x.site===s.site&&x.id.startsWith(s.code+"/")&&(s.kind==="all"||x.kind===s.kind))
    const cnt=test=>r.filter(test).length
    const n=(key,b)=>cnt(x=>x[key][b]===x.gold[b])
    check(r.length===s.pairs&&cnt(x=>x.t[0]!==x.t[15])===s.base_flip&&cnt(x=>x.mid[0]!==x.mid[1])===s.mid_flip,"flip")
    check(cnt(x=>x.t[0]===x.gold[0]&&x.t[15]===x.gold[1])===s.base_both&&cnt(x=>x.mid[0]===x.gold[0]&&x.mid[1]===x.gold[1])===s.mid_both,"both")
    check(n("mid",0)+n("mid",1)-n("t",0)-cnt(x=>x.t[15]===x.gold[1])===s.fixed-s.lost,"gain")
   }
   jump(D.default)
   return {preview:D.preview,first:D.default,groups:D.summary.length,inputs:lines.length,paths:routes,digest}
  })
  assert.equal(results.preview,preview)
  const fit=async width=>{
   await page.setViewportSize({width,height:955})
   const bad=await page.evaluate(()=>[...document.querySelectorAll("body,main,.filters,.summary,.box,.value,.parts,.tablewrap,details[open],pre,td,th")]
     .filter(n=>n.clientWidth>0&&(n.scrollWidth>n.clientWidth+2||n.getBoundingClientRect().right>innerWidth+2))
     .map(n=>n.nodeName+" "+n.className+" "+n.scrollWidth+"/"+n.clientWidth))
   assert.deepEqual(bad,[],String(width)+"px "+JSON.stringify(bad))
  }
  await fit(1190);await shot("desktop",true)
  await page.locator("#kind").selectOption("all")
  await page.locator("#next").click()
  await page.locator("#prev").click()
  await page.locator("#code").selectOption("ar")
  await page.locator("#site").selectOption("self")
  await page.locator("#inputs summary").click()
  await page.locator("#grid summary").click()
  for(const width of [1440,1190,950,860,841,840,770,615,541,540,440,375,360,320])await fit(width)
  await page.locator("#kind").selectOption("zero")
  const empty=await page.locator("#empty").isVisible()
  assert.equal(empty,await page.locator("#detail").isHidden())
  if(!empty)await fit(375)
  await page.locator("#reset").click()
  await page.locator("#lookup").fill("ab/0/0/0/15")
  await page.locator("#lookup").press("Enter")
  assert.equal(await page.locator("#message").isVisible(),true)
  await page.locator("#lookup").fill("#"+results.first+"/APXS")
  await page.locator("#lookup").press("Enter")
  assert.equal(await page.locator("#seq").inputValue(),"APXS")
  await page.locator("#seq").selectOption("XASP")
  await page.reload()
  assert.equal(await page.locator("#seq").inputValue(),"XASP")
  assert.equal(await page.locator("#lookup").inputValue(),results.first)
  await page.evaluate(()=>window.scrollTo(0,0))
  await fit(390);await shot("mobile")
  await page.locator("#kind").selectOption("all")
  await page.locator("#code").selectOption("ar")
  await page.locator("#site").selectOption("self")
  await page.locator("#inputs summary").click()
  await page.locator("#grid summary").click()
  await fit(390)
  await page.locator("#grid").screenshot({path:path.join(out,"pathway-grid.png")})
  assert.deepEqual(errors,[])
  const figure=pathToFileURL(path.join(root,preview?"runs":"output","pathway-summary.svg")).href
  const chart=await browser.newPage({offline:true,viewport:{width:1160,height:874}})
  chart.on("pageerror",e=>errors.push(e.message))
  chart.on("request",r=>{if(r.url()!==figure)errors.push("Unexpected "+r.url())})
  await chart.goto(figure)
  const checked=await chart.evaluate(async()=>{
   await document.fonts.ready
   const boxes=[...document.querySelectorAll("text")].map(t=>[t.textContent,t.getBBox()])
   const bad=boxes.filter(([t,b])=>b.x<0||b.y<0||b.x+b.width>1159||b.y+b.height>873).map(([t])=>t)
   for(const [i,[t,x]] of boxes.entries()){
    for(const [u,y] of boxes.slice(i+1)){
     if(x.x<y.x+y.width&&y.x<x.x+x.width&&x.y<y.y+y.height&&y.y<x.y+x.height)bad.push(t+" / "+u)
    }
   }
   return {bad,labels:boxes.length,marks:document.querySelectorAll("circle,path").length,
      mock:boxes.some(([t])=>t.includes("화면 검사용 가상 값"))}
  })
  assert.deepEqual(checked.bad,[]);assert.equal(checked.marks,16);assert.equal(checked.mock,preview)
  await chart.screenshot({path:path.join(out,"pathway-summary.png")})
  assert.deepEqual(errors,[])
  console.log({...results,chartLabels:checked.labels,externalRequests:0})
 }finally{await browser.close()}
})().catch(e=>{console.error(e.stack||e);process.exitCode=1})
