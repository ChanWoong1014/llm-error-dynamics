// Optional local browser audit. No network activity or model installation.
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");
const root=path.resolve(__dirname,"..");
const preview=process.argv.includes("--preview");
const file=path.join(root,preview?"runs/transfer-qa":"output","timer-case.html");
const url=pathToFileURL(file).href;
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.QA_CHROMIUM||undefined,
    args:["--disable-gpu","--disable-background-networking"]});
 try{
   const errs=[];
   const page=await browser.newPage({offline:true,viewport:{width:1160,height:1200}});
   page.setDefaultTimeout(6000);
   page.on("pageerror",e=>errs.push(e.message));
   page.on("request",r=>{if(!r.url().startsWith("file:"))errs.push(r.url())});
   page.on("console",m=>{if(m.type()==="error")errs.push(m.text())});
   await page.goto(url);
   assert.equal(await page.locator("#ranks .r").count(),8);
   assert.match(await page.locator("#reason").textContent(),/병원.*학교.*0\.347.*0\.181/);
   const results=await page.evaluate(()=>{
     const data=JSON.parse(document.getElementById("archive").textContent);
     const f=id=>document.getElementById(id);
     const native=x=>Number(x.replace("−","-"));
     const choose=(id,val)=>{f(id).value=val; f(id).dispatchEvent(new Event("change"))};
     const must=(ok,info)=>{if(!ok)throw Error(info)};
     let cells=0,views=0;
     for(const tag of ["q15","g2"])for(const mode of ["U","X"])for(const marker of ["A","B"])
     for(const order of [0,1])for(const arm of ["both","intro","field"]){
       const v=data[tag].views[order+marker];
       const input={model:tag,mode,mark:marker,order:String(order),change:arm};
       for(const k in input)f(k).value=input[k];
       choose("change",arm);
       views++;
       for(const [side,name] of ["base",arm].entries()){
         const src=v.arms[name];
         const calculated=src.matrix[0].map((a,j)=>mode==="U"?a:
             (a-src.matrix[1][j]-src.matrix[2][j]+src.matrix[3][j])/4);
         const rs=[...f("ranks").children];
         const indices=calculated.map((_,j)=>j).sort((a,b)=>calculated[b]-calculated[a]||a-b);
         must(indices[0]===src[mode].pick,"rank");
         must(f("tops").querySelectorAll(".answer")[side].textContent===(indices[0]===v.target?"정답":"오답"),"correctness");
         must(f("cohort").textContent.includes(data[tag].counts[name+"_"+mode].toLocaleString("en-US")),"totals");
         const all=rs.map(r=>v.words.indexOf(r.querySelector("small").textContent));
         must(new Set(all).size===8&&!all.includes(-1),"vocabulary");
         for(const [i,r] of rs.entries()){
           const score=r.querySelectorAll(".score")[side];
           const j=all[i];
           must(Math.abs(native(score.querySelector(".num").textContent)-calculated[j])<0.000501,"precision");
           must(parseInt(score.querySelector(".rank").textContent)===indices.indexOf(j)+1,"order");
           must(Boolean(r.querySelector("mark"))===(j===v.target),"target");
           cells++;
         }
         choose("show",side===0?"base":"changed");
         const prompts=Array.from(f("inputs").querySelectorAll("pre"));
         must(prompts.length===(mode==="X"?4:1)&&prompts.every((z,i)=>z.textContent===src.prompts[i]),"inputs");
         const raw=Array.from(f("raw").querySelectorAll("tbody tr"));
         must(raw.length===8,"table length");
         for(const [i,tr] of raw.entries()){
           must(tr.cells[0].textContent===v.words[indices[i]],"table sort");
           must(Math.abs(native(tr.cells[tr.cells.length-1].textContent)-calculated[indices[i]])<0.000000501,"detail");
         }
       }
       choose("show","full");
       must(f("inputs").querySelector("pre").textContent===v.full,"full prompt");
     }
     return {views,cells};
   });
   assert.deepEqual(results,{views:48,cells:768});
   await page.goto(url+"#g2/U/A/1/field");
   await page.waitForFunction(()=>document.getElementById("model").value==="g2");
   assert.equal(await page.locator("#mark").inputValue(),"A");
   assert.equal(await page.locator("#mode").inputValue(),"U");
   await page.locator("#reset").click();
   await page.waitForFunction(()=>location.hash==="#q15/X/B/0/both");
   for(const width of [1160,805,768,601,575,390,320]){
     await page.setViewportSize({width,height:1080});
     for(const open of [false,true]){
       await page.locator("details").evaluate((e,o)=>e.open=o,open);
       assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1),"horizontal overflow "+width);
       const bad=await page.locator(".r, .w, .num, .pick, .rank, .score, .case").evaluateAll(
         es=>es.filter(e=>!e.closest(".scroll")&&e.offsetWidth>0&&e.scrollWidth>e.clientWidth+2).map(e=>e.className));
       assert.deepEqual(bad,[],String(width));
       if(preview&&!open&&[1160,390,320].includes(width))
         await page.screenshot({path:path.join(root,"runs","transfer-qa","timer-"+width+".png"),fullPage:true});
     }
   }
   assert.deepEqual(errs,[]);
   console.log("Timer case",results.views,"views",results.cells,"scores, 7 widths and all input variants verified");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
