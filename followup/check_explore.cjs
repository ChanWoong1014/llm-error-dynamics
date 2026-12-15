// Offline functional tests. Chromium must be available locally.
const fs=require("node:fs")
const path=require("node:path")
const assert=require("node:assert/strict")
const {pathToFileURL}=require("node:url")
const {chromium}=require("playwright")
;(async()=>{
 const root=path.resolve(__dirname,"..")
 const out=path.join(root,"runs")
 fs.mkdirSync(out,{recursive:true})
 const preview=process.argv.includes("--preview")
 const url=pathToFileURL(path.join(root,preview?"runs":"output","decision-gate.html")).href
 const browser=await chromium.launch({headless:true,executablePath:process.env.QA_CHROMIUM||undefined,args:["--disable-gpu","--disable-background-networking"]})
 try{
  const pg=await browser.newPage({offline:true,viewport:{width:1140,height:950}})
  let errors=[]
  pg.on("request",r=>{if(r.url()!==url)errors.push("External request")})
  pg.on("pageerror",e=>errors.push(e.message))
  pg.on("console",m=>{if(m.type()==="error")errors.push(m.text())})
  await pg.goto(url)
  assert.deepEqual(errors,[])
  const image=async k=>pg.screenshot({path:path.join(out,"gate-"+k+".png"),fullPage:true})
  await image("wide")
  let report=await pg.evaluate(()=>{
    const same=(x,y)=>JSON.stringify(x)===JSON.stringify(y)
    let checks=0,examples=0
    function expect(cond,what){if(!cond)throw Error(packet.name+" "+what)}
    data.panels.forEach((p,index)=>{
      el("panel").value=index;selectPanel()
      for(const m of ["B","C","U","F","D"]){
        expect(same(metrics[m].slice(0,6),p.expected[m]),"base "+m)
        checks++
      }
      for(const key of ["G","GF","H"]){
        el("policy").value=key;el("cutoff").value="95";update(true)
        expect(same(metrics.selected.slice(0,6),p.expected[key]),key)
        expect(same(edgeSummary,p.edges[key]),"paired changes "+key);checks++
        expect(el("mixNext").hidden===(mixed.length===0),"example visibility")
        if(mixed.length){el("mixNext").click();expect(el("neighbors").querySelector(".trigger"),"case marker")}
        if(key==="G")expect(metrics.selected[6]===p.delta,"top change")
        for(const f of Array.from(el("filter").options).map(o=>[o.value,o.disabled])){
          if(f[1])continue
          el("filter").value=f[0];prepareFilters(false)
          expect(hits.length>0,"filters")
          let old=hits[cursor]
          if(hits.length>1){
            el("next").click();expect(hits[cursor]!==old,"next")
            el("prev").click();expect(hits[cursor]===old,"prev")
          }
          expect(el("prompt").textContent.includes("Change for the "),"prompt")
          examples++
        }
        checks++
      }
      el("policy").value="G";el("cutoff").value="100";update(true)
      expect(same(metrics.selected.slice(0,6),p.expected.B),"no intervention")
      el("cutoff").value="0";update(true)
      expect(same(metrics.selected.slice(0,6),p.expected.A),"all approved")
      el("reset").click()
      expect(same(metrics.selected.slice(0,6),p.expected.G),"reset")
      checks+=3
    })
    el("panel").value=0;selectPanel()
    return {panels:data.panels.length,checks,examples}
  })
  if(!preview)assert.equal(report.panels,6)
  for(let i=0;i<report.panels;i++){
    const res=await pg.evaluate(async index=>{
      el("panel").value=index;selectPanel()
      const prompts=rows.map(r=>promptText(r)+"\n").join("")
      const h=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(prompts))
      const actual=Array.from(new Uint8Array(h),b=>b.toString(16).padStart(2,"0")).join("")
      return {actual,expected:packet.prompts}
    },i)
    assert.equal(res.actual,res.expected)
  }
  report.prompts=report.panels*6144
  const restore=await pg.evaluate(()=>{
    const checks=[]
    for(const p of data.panels){
      const key=p.tag+"-"+p.code+"/GF/90/95/15/3"
      if(!restoreCase(key)||el("ref").value!==key||el("bookmark").hash!=="#"+key)throw Error("End case")
      if(hits[cursor].state!==15||hits[cursor].q!==3||hits[cursor].index!==95)throw Error("Wrong case")
      checks.push(key)
    }
    for(const bad of ["g2-ar/G/95/96/0/0","g2-ar/G/95/0/16/0","bad","g2-ar/A/2/0/0/0","g2-ar/G/2/0/0/4"]){
      if(restoreCase(bad)||el("failure").textContent.length===0)throw Error("Invalid case")
    }
    return checks.length
  })
  assert.equal(restore,report.panels)
  await pg.goto(url+"#g2-ar/G/95/47/9/2")
  await pg.waitForFunction(()=>document.querySelector("#ref").value==="g2-ar/G/95/47/9/2")
  assert.equal(await pg.locator("#filter").inputValue(),"damage")
  assert.match(await pg.locator("#casename").innerText(),/block/)
  assert.match(await pg.locator("#why").innerText(),/keyboard/)
  report.caseLinks=restore+1
  assert.equal(await pg.locator("#neighbors .own").count(),1)
  assert.match(await pg.locator("#neighbors .trigger").first().innerText(),/bench/)
  await pg.getByRole("button",{name:/bench/}).click()
  assert.equal(await pg.locator("#ref").inputValue(),"g2-ar/G/95/47/13/2")
  assert.match(await pg.locator("#why").innerText(),/기본/)
  await pg.getByRole("button",{name:/bench/}).click()
  assert.equal(await pg.locator("#ref").inputValue(),"g2-ar/G/95/47/9/2")
  await pg.locator("#next").click()
  await pg.locator("#filter").selectOption("fix")
  await pg.locator("#detail summary").click()
  await pg.setViewportSize({width:375,height:812})
  assert.equal(await pg.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false)
  assert.equal(await pg.locator(".tbl").evaluate(x=>x.scrollWidth>x.clientWidth),false)
  await pg.locator(".tbl").screenshot({path:path.join(out,"gate-narrow-table.png")})
  await image("mobile")
  await pg.locator("#panel").selectOption("1")
  await pg.locator("#policy").selectOption("GF")
  assert.equal(await pg.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false)
  assert.deepEqual(errors,[])
  console.log(report)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
