// Chromium offline. Inspect our own generated HTML, never the browser profile.
const assert=require("node:assert/strict")
const fs=require("node:fs")
const path=require("node:path")
const {pathToFileURL}=require("node:url")
const {chromium}=require("playwright")
;(async()=>{
 const root=path.resolve(__dirname,".."),out=path.join(root,"runs")
 fs.mkdirSync(out,{recursive:true})
 const preview=process.argv.includes("--preview")
 const url=pathToFileURL(path.join(root,preview?"runs":"output","value-exchange.html")).href
 const browser=await chromium.launch({headless:true,executablePath:process.env.QA_CHROMIUM||undefined,
  args:["--disable-gpu","--disable-background-networking"]})
 try{
  const errors=[]
  const page=await browser.newPage({offline:true,viewport:{width:1190,height:882}})
  page.on("pageerror",e=>errors.push(e.message))
  page.on("request",r=>{if(r.url()!==url)errors.push("Unexpected "+r.url())})
  page.on("console",m=>{if(m.type()==="error")errors.push(m.text())})
  const shot=async name=>page.screenshot({path:path.join(out,"values-"+name+".png"),fullPage:true})
  await page.goto(url)
  assert.deepEqual(errors,[])
  const results=await page.evaluate(async()=>{
   const check=(x,label)=>{if(!x)throw new Error(label)}
   let sum=0,pages=0,changed=0
   const fragments=[],kindsSeen={ar:{},ab:{}}
   for(const group of Object.values(kindsSeen))for(const k of Object.keys(names))group[k]=0
   for(const code of ["ar","ab"])for(const r of [0,1]){
    const prefix=code+"/"+r
    const all=keys.filter(k=>k.startsWith(prefix+"/"))
    check(all.length===2304,"Length "+prefix)
    const counts=data.summary[prefix]
    for(const kind of kinds){
     const n=all.filter(k=>details(k).flag[kind]).length
     check(n===(kind==="all"?2304:counts[kind]),prefix+kind+n)
    }
    for(const key of all){
     const z=details(key),lines=texts(z)
     check(z.q!==z.f && z.one!==z.zero,"First item")
     for(const b of [0,1]){
      const {cells,kind}=matrix(z,b)
      kindsSeen[code][kind]++
      check(cells[2*r+b]===z.rows[b][2],"matrix base")
      check(cells[2*r+(1-b)]===z.rows[b][3],"matrix word")
      check(cells[2*(1-r)+b]===z.rows[b][4],"matrix rule")
      check(cells[2*(1-r)+1-b]===z.rows[b][5],"matrix joint")
     }
     check(lines[0].length===15 && lines[1].length===15,"text length")
     check(lines[0].filter((s,i)=>s!==lines[1][i]).length===1,"one line")
     check(lines[0][10]!==lines[1][10],"first verdict")
     for(const seq of lines){
      fragments.push(...seq,data.suffix)
      sum++
     }
     for(const entry of z.rows){
      check(Number.isInteger(entry[0])&&entry[0]>=2 && entry[1]>=0&&entry[1]<=1,"source")
      check(entry.length===6 && entry.slice(2).every(a=>Number.isFinite(a[1])&&Number.isInteger(a[0])&&a[0]>=0&&a[0]<8),"answer")
      changed+=Number(entry[2][0]!==entry[3][0])
     }
    }
    $("family").value=code;$("direction").value=r
    for(const kind of kinds){
     if(kind!=="all"&&!counts[kind])continue
     $("filter").value=kind;setPanel()
     check(selected.length===(kind==="all"?2304:counts[kind]),"selection "+kind)
     const first=$("caseCode").value
     next(1);next(-1);check(first===$("caseCode").value,"navigation")
     for(const m of ["W","I","J"]){
      $("donor").value=m;paintCase()
      const z=details(first)
      for(const [j,box] of [...document.querySelectorAll(".step")].entries()){
       const names=[...box.querySelectorAll(".value strong")].map(x=>x.textContent)
       const expected=[2,{W:3,I:4,J:5}[m]].map(k=>cn[z.rows[j][k][0]])
       check(JSON.stringify(names)===JSON.stringify(expected),"answer names "+first)
       check(box.querySelectorAll(".ok").length===expected.filter(x=>x===cn[z.gold]).length,"correctness")
      }
      check($("message").textContent.startsWith(m+" "),"method "+m)
      check(document.querySelectorAll(".matrix td.on").length===2,"original values")
      pages++
     }
    }
   }
   for(const code of ["ar","ab"])for(const k of Object.keys(names)){
    check(kindsSeen[code][k]===data.patterns[code][k],code+" "+k+" matrix count "+kindsSeen[code][k]+" vs "+data.patterns[code][k])
   }
   const raw=new TextEncoder().encode(fragments.join("\n")+"\n")
   const bytes=await crypto.subtle.digest("SHA-256",raw)
   const digest=[...new Uint8Array(bytes)].map(x=>x.toString(16).padStart(2,"0")).join("")
   check(digest===data.sha_prompts,"English reconstruction "+digest+" vs "+data.sha_prompts)
   for(const example of data.examples){
    gotoKey(example.id);check(details(example.id).flag[example.kind]&&$("caseCode").value===example.id,"example")
   }
   const start=data.examples.find(x=>x.id.startsWith("ar/0/")&&x.kind==="full")
   if(start)gotoKey(start.id)
   else{$("family").value="ar";$("direction").value=0;$("filter").value="flip";$("donor").value="W";setPanel()}
   check(!document.body.innerText.includes("undefined"),"language")
   return {sum,pages,changed,examples:data.examples.length,digest,preview:data.preview,first:$("caseCode").value}
  })
  assert.equal(results.sum,18432)
  assert.equal(results.preview,preview)
  if(preview)assert.equal(results.changed,0)
  const fit=async width=>{
   await page.setViewportSize({width,height:922})
   const bad=await page.evaluate(()=>[...document.querySelectorAll("main,.summary,.box,.fact,.value,.step,details[open],pre")]
      .filter(n=>n.clientWidth>0 && (n.scrollWidth>n.clientWidth+2 || n.getBoundingClientRect().right>innerWidth+2))
      .map(n=>n.nodeName+" "+n.className+" "+n.scrollWidth+"/"+n.clientWidth))
   assert.deepEqual(bad,[],String(width)+"px "+JSON.stringify(bad))
  }
  await fit(1190);await shot("desktop")
  await page.locator("#next").click()
  await page.locator("#prev").click()
  assert.equal(await page.locator("#caseCode").inputValue(),results.first)
  await page.locator("#donor").selectOption("I")
  await page.locator("#caseCode").fill("ar/0/0/0/2/0")
  await page.locator("#jump").click()
  assert.match(await page.locator("#jumpError").textContent(),/번호/)
  await page.locator("#caseCode").fill(results.first)
  await page.locator("#caseCode").press("Enter")
  await page.locator("#matrixView summary").click()
  await page.locator("#inputView summary").click()
  await page.locator("#audit summary").click()
  for(const width of [1440,1100,990,982,760,680,540,415,375,360,320])await fit(width)
  await fit(390);await shot("mobile")
  await fit(1190)
  await page.locator("#matrixView").screenshot({path:path.join(out,"values-matrix.png")})
  await page.reload()
  assert.equal(await page.locator("#caseCode").inputValue(),results.first)
  assert.deepEqual(errors,[])
  console.log(results)
 }finally{await browser.close()}
})().catch(e=>{console.error(e.stack||e);process.exitCode=1})
