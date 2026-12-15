// Test the generated research supplement in a fresh, offline browser context.
// Requires a local Playwright installation with Chromium available.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const { chromium } = require('playwright');
(async()=>{
  const root = path.resolve(__dirname,'..');
  const url = pathToFileURL(path.join(root,'output','explorer.html')).href;
  const browser = await chromium.launch({headless:true,executablePath:process.env.QA_CHROMIUM||undefined,args:['--disable-gpu','--disable-background-networking']});
  try{
    const page = await browser.newPage({offline:true,viewport:{width:1130,height:900},deviceScaleFactor:1});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    page.on('request',r=>{if(r.url()!==url)errors.push('external request '+r.url())});
    await page.goto(url);
    assert.deepEqual(errors,[]);
    const screenshot=async name=>page.screenshot({path:path.join(root,'runs','explorer-'+name+'.png'),fullPage:true});
    await screenshot('wide');
    const read=async q=>page.locator(q).innerText();
    const prev=await read('#answerTable');
    await page.locator('#forward').click();
    const changed=await read('#answerTable');
    assert.notEqual(prev,changed);
    await page.locator('#promptDetail summary').click();
    const prompt0=await read('#prompt');
    await page.selectOption('#decision','1');
    const prompt1=await read('#prompt');
    assert.notEqual(prompt0,prompt1);
    await page.selectOption('#asked','1');
    assert.notEqual(prompt1,await read('#prompt'));
    await page.locator('#promptDetail summary').click();
    const report=await page.evaluate(()=>{
      function options(id){return [...document.getElementById(id).options].map(o=>o.value);}
      function choose(id,v){let el=document.getElementById(id);el.value=v;el.dispatchEvent(new Event('change'));}
      let groups=0,cases=0,filters=0;
      for(let v of options('dataset')){
        choose('dataset',v);
        for(let t of options('model')){
          choose('model',t);
          for(let k of options('method')){
            choose('method',k);groups++;
            for(let f of options('filter')){
              const e=document.getElementById('filter');
              if([...e.options].find(o=>o.value===f).disabled)continue;
              filters++;choose('filter',f);
              const a=options('example');if(f==='all')cases+=a.length;
              if(!a.length)throw Error('no rows');
              for(let i of [a[0],a[a.length-1]]){
                choose('example',i);
                if(document.querySelectorAll('#answerTable tbody tr').length!==4)throw Error('missing answers');
                if(/undefined|NaN|null/.test(document.querySelector('#cases').textContent))throw Error('invalid case');
              }
            }
          }
        }
      }
      return {groups,cases,filters};
    });
    console.log(report);
    assert.ok(report.cases>=5*384);
    await page.click('button[data-tab="moves"]');
    assert.equal(await page.locator('#mvSource').inputValue(),'blind_compare');
    assert.equal(await page.locator('#mvModel').inputValue(),'g2');
    assert.equal(await page.locator('#mvMethod').inputValue(),'one_x0');
    assert.equal(await read('#mvTable button[data-pair="02"]'),'34');
    assert.equal(await read('#mvTable button[data-pair="10"]'),'105');
    assert.ok((await read('#mvNote')).includes('109개') && (await read('#mvNote')).includes('136개'));
    await screenshot('transitions');
    await page.locator('#mvTable button[data-pair="02"]').click();
    const id=await page.locator('#mvItem').inputValue();
    await page.click('#mvDetail');
    assert.equal(await page.locator('#example').inputValue(),id);
    assert.equal(await page.locator('#method').inputValue(),'one_x0');
    assert.equal(await page.locator('#answerTable tbody .negative').count()>=2,true);
    await page.click('button[data-tab="moves"]');
    let cross=await page.evaluate(()=>{
       const el=k=>document.getElementById(k);
       let n=0;
       for(const s of el('mvSource').options){
        el('mvSource').value=s.value;el('mvSource').onchange();
        for(const m of el('mvModel').options){
         el('mvModel').value=m.value;el('mvModel').onchange();
         for(const a of el('mvMethod').options){
          el('mvMethod').value=a.value;el('mvMethod').onchange();
          let sum=0;
          for(const b of el('mvTable').querySelectorAll('button')){
           b.click(); n++;sum+=Number(b.textContent);
           if(el('mvItem').options.length!==Number(b.textContent))throw Error('wrong move bin');
           if(/undefined|NaN|null/.test(el('moves').textContent))throw Error('invalid movement');
          }
          if(sum!==Number(el('mvTable').querySelector('tbody tr:last-child td:last-child').textContent))throw Error('totals');
         }
        }
       }
       return n;
    });
    console.log('Checked transitions in',cross,'nonempty cells');
    await page.selectOption('#mvSource','blind_compare');
    await page.selectOption('#mvModel','g2');
    await page.selectOption('#mvMethod','one_x0');
    await page.click('button[data-tab="binding"]');
    await screenshot('binding');
    await page.evaluate(()=>{
      let n=0;
      const el=k=>document.getElementById(k);
      function change(k,v){el(k).value=v;el(k).onchange();}
      for(const t of el('bindModel').options){
        change('bindModel',t.value);
        el('bindDemo').click();
        for(const op of el('bindOp').options){
          change('bindOp',op.value);
          for(const i of [0,11,127]){
            change('bindExample',String(i));
            for(let a of ['0','1'])for(let b of ['0','1']){
              change('bindA',a);change('bindB',b);n++;
              if(/undefined|NaN|null/.test(el('binding').textContent))throw Error('invalid binding case');
              const bars=el('bindCards').querySelectorAll('.track span');
              if(bars.length!==4||![...bars].every(k=>parseFloat(k.style.width)>=0&&parseFloat(k.style.width)<=100))throw Error('bad distribution');
            }
          }
        }
      }
      if(n!==480)throw Error('missing factor');
      change('bindModel','g2');el('bindDemo').click();
    });
    await page.click('button[data-tab="paths"]');
    await page.selectOption('#pathModel','q15');
    const tip=await read('#headText');assert.match(tip,/L16H07/);
    await page.locator('#heat').click({position:{x:60,y:64}});
    assert.notEqual(tip,await read('#headText'));
    await page.click('#leader');assert.equal(tip,await read('#headText'));
    await screenshot('heads');
    await page.selectOption('#pathModel','g2');
    await page.selectOption('#relation','1');
    await page.fill('#layer','39');await page.locator('#layer').press('Tab');
    assert.match(await read('#headText'),/L39/);
    await page.click('button[data-tab="cal"]');
    await screenshot('centering');
    for(let [button,number,obj,before,after] of [['calBag','27','가방','20.2%','74.1%'],['calBook','17','책','24.6%','60.4%']]){
      await page.click('#'+button);
      assert.equal(await page.inputValue('#calCase'),number);
      const body=await page.textContent('#calBody');
      assert.ok([obj,before,after].every(s=>body.includes(s)),body);
      await screenshot(button);
    }
    const cal=await page.evaluate(()=>{
      let n=0;
      const el=id=>document.getElementById(id);
      for(let t of el('calModel').options)for(let op of el('calOp').options)for(let fl of el('calFilter').options){
        el('calModel').value=t.value;el('calOp').value=op.value;el('calFilter').value=fl.value;el('calFilter').onchange();
        const ok=el('calCase').options.length;
        if(fl.value==='could'&&ok!==(t.value==='g2'?110:20))throw Error('repair key');
        if(fl.value==='stuck'&&ok!==(t.value==='g2'?35:163))throw Error('stuck key');
        if(!ok){if(!el('calNext').disabled||!el('calMain').hidden)throw Error('empty filter');continue}
        for(let i of new Set([0,Math.floor(ok/2),ok-1])){
          el('calCase').selectedIndex=i;el('calCase').onchange();n++;
          if(/NaN|undefined|null|Infinity/.test(el('calMain').textContent))throw Error('bad score');
          if(el('calBody').querySelectorAll('.response').length!==2)throw Error('empty result');
          const body=[...el('calStrength').querySelectorAll('tbody tr')];
          if(body.length!==5||!el('calReading').textContent)throw Error('strength');
          if(fl.value==='rank'&&(body[3].cells[3].textContent!=='오답'||parseFloat(body[3].cells[1].textContent)<50))throw Error('rank');
          if(fl.value==='could'&&body[1].cells[3].textContent!=='정답')throw Error('oracle');
          if(fl.value==='stuck'&&body[1].cells[3].textContent!=='오답')throw Error('stuck');
          const results=[...el('calBody').querySelectorAll('.response b')].map(a=>a.textContent);
          if(fl.value==='fix'&&results.join()!=='오답,정답')throw Error('not fixed');
          if(fl.value==='loss'&&results.join()!=='정답,오답')throw Error('not lost');
        }
        el('calNext').click();if(el('calCase').selectedIndex!==0)throw Error('counter next');
        el('calPrev').click();if(el('calCase').selectedIndex!==ok-1)throw Error('counter prev');
      }
      el('calFilter').value='fix';el('calModel').value='g2';el('calOp').value='meanq';el('calFilter').onchange();
      return n;
    });
    console.log('Validated calibration comparisons',cal);
    await page.click('button[data-tab="offset"]');
    await page.waitForFunction(()=>document.querySelector('#offCanvas').clientWidth>960);
    await screenshot('offset');
    assert.equal(await page.textContent('#offNow'),'399');
    assert.equal(await page.textContent('#offTop'),'409');
    assert.equal(await page.textContent('#offBase'),'439');
    await page.focus('#offKnob');await page.keyboard.press('ArrowRight');
    assert.equal(await page.textContent('#offValue'),'+0.100');
    await page.click('#offCanvas');
    const control=await page.evaluate(()=>{
      let tests=0;
      for(let tag of ['g2','q15'])for(let sp of ['direct','synonym','pref'])for(let m of ['base','uniform','meanq']){
        for(let [k,z] of Object.entries({offTag:tag,offPart:sp,offMethod:m})){
          $(k).value=z;$(k).onchange();
        }
        let row=D.offset[tag+'_'+sp][m];
        for(let [key,v] of Object.entries({offZero:row.original,offBest:row.peak,offFit:row.transfer})){
          $(key).click();
          if(+$('offNow').textContent!==v)throw Error('bad threshold preset '+key);
          tests++;
        }
        for(let b of [-99,-9.9,-1.46,-.46,0,1.46,9.90,99]){
          $('offKnob').value=String(b);$('offKnob').oninput();
          let y=+$('offKnob').value,total=0;
          let ok=row.scores.map((v,i)=>(v+y>0)===Boolean((i>>(i%2?1:2))&1));
          for(let i=0;i<ok.length;i+=8){
            let p=[0,2,4,6].map(k=>ok[i+k]&&ok[i+k+1]);
            total+=Number(p[0]&&p[1])+Number(p[0]&&p[2])+Number(p[1]&&p[3])+Number(p[2]&&p[3]);
          }
          if(total!==+$('offNow').textContent)throw Error('independent threshold');
          if(sp==='direct'&&tag==='g2'&&m==='uniform'&&$('offGrid').querySelectorAll('.up').length===2)throw Error('incompatible answer');
          if(/undefined|NaN/.test($('offset').textContent))throw Error('invalid rendering');
          tests++;
        }
      }
      return tests;
    });
    console.log('Validated',control,'threshold sliders, predictions and score presets.');
    for(let [k,z] of Object.entries({offTag:'g2',offPart:'direct',offMethod:'uniform'}))await page.selectOption('#'+k,z);
    await page.click('#offZero');
    const generated=await page.locator('button[data-tab="decode"]').isVisible();
    if(generated){
      await page.click('button[data-tab="decode"]');
      await screenshot('decode');
      const audit=await page.evaluate(()=>{
        const el=id=>document.getElementById('gen'+id);
        const select=(id,v)=>{el(id).value=v;el(id).onchange()};
        const lookup=()=>+el('Index').value;
        let checks=0,pages=0;
        for(let r of el('Run').options){
          select('Run',r.value);
          for(let area of ['plain','shop','week']){
            select('Area',area);
            for(let method of el('Method').options){
              select('Method',method.value);
              for(let bit of [1,2,4]){
                select('Score',bit);pages++;
                const seq=D.decoded.runs[r.value].answers[area];
                const input=seq[method.value];
                const t=el('Group').querySelector('tr.active');
                if(!t||el('Index').length!==1024||!t.cells[0].innerText.includes(method.text))throw Error('no generation '+method.value);
                let good=0,total=0;
                for(let i=0;i<1024;i+=8)for(let fixed of [0,1])for(let state of [0,1]){
                  const answers=[];
                  for(let change of [0,1])for(let question of [0,1]){
                    const flag=fixed?change*4+state*2:state*4+change*2;
                    answers.push(input[i+flag+question][1]&bit);
                  }
                  good+=+answers.every(Boolean);total++;
                }
                if(good<0||total!==512||t.cells[2].innerText!==(100*good/512).toFixed(1)+'%')throw Error('quartet mismatch '+r.value+area+method.value);
                if(t.cells[1].innerText!==(100*input.filter(a=>a[1]&bit).length/1024).toFixed(1)+'%')throw Error('item mismatch');
                for(let k of [0,5,367,896,1023]){
                  select('Index',k);
                  const pair=el('Split').querySelectorAll('.genText');
                  const orig=D.decoded.text[seq.base[k][0]],res=D.decoded.text[input[k][0]];
                  if(lookup()!==k||pair.length!==2||pair[0].textContent!==(orig||'(빈 응답)')||pair[1].textContent!==(res||'(빈 응답)'))throw Error('text differs '+k);
                  checks++;
                }
              }
            }
            for(let f of ['fix','loss','keep','miss','form','all']){
              select('Filter',f);
              const seq=D.decoded.runs[r.value].answers[area];
              const a=seq[el('Method').value],b=seq.base;
              const matches=b.filter((x,i)=>{
                let group=x[1]&4?(a[i][1]&4?'keep':'loss'):(a[i][1]&4?'fix':'miss');
                return f==='all'||group===f||(f==='form'&&!(x[1]&1)&&(x[1]&4));
              });
              if(matches.length!==el('Index').length||el('Empty').hidden!==!!matches.length)throw Error('filter '+f);
            }
            for(let k of [16,19]){
              select('Index',k);
              for(let [button,mask] of [['Other',k%2?4:2],['Ask',1],['Hold',k%2?2:4]]){
                el(button).click();if(lookup()!==(k^mask))throw Error('wrong counterpart '+button);
                el(button).click();if(lookup()!==k)throw Error('not reversible');
              }
              el('Back').click();el('Ahead').click();
              if(lookup()!==k)throw Error('navigation');
            }
          }
        }
        return {pages,checks};
      });
      console.log('Full completion audit',audit);
      await page.click('#genBox');
      assert.equal(await page.inputValue('#genIndex'),'11');
      assert.ok((await page.innerText('#genSetScore')).includes('실패 (3/4)'));
      assert.ok((await page.innerText('#genSetScore')).includes('성공 (4/4)'));
      assert.equal(await page.locator('#genSet tr.active td:nth-child(4) span').textContent(),'White');
      assert.equal(await page.locator('#genSet tr.active td:nth-child(5) span').textContent(),'Black.');
      await page.click('#genLockA');
      assert.equal(await page.locator('#genSet tbody tr').count(),4);
      assert.ok((await page.innerText('#genSetScore')).includes('실패 (3/4)'));
      assert.ok((await page.innerText('#genSetScore')).includes('성공 (4/4)'));
      await page.click('#genSet tbody tr:first-child button');
      assert.equal(await page.inputValue('#genIndex'),'8');
      await page.click('#genSentence');
      assert.equal(await page.inputValue('#genIndex'),'0');
      assert.equal(await page.locator('#genSplit .genText').first().textContent(),'The final color of the book is gray.');
      await page.click('#genBox');
      await page.setViewportSize({width:375,height:815});
      await screenshot('chair');
      await page.setViewportSize({width:1130,height:860});
      if(await page.locator('#genRun option[value="q15_timing"]').count()){
        await page.selectOption('#genRun','q15_timing');await page.selectOption('#genArea','plain');
        await page.selectOption('#genMethod','late_d');await page.selectOption('#genScore','4');
        await page.selectOption('#genFilter','fix');
        if(await page.isVisible('#genEmpty'))await page.selectOption('#genFilter','all');
        await screenshot('timing');
      }
    }
    const grid=await page.locator('button[data-tab="grid"]').isVisible();
    if(grid){
      await page.click('button[data-tab="grid"]');
      await page.click('#grCart');
      assert.equal(await page.inputValue('#grIndex'),'129');
      assert.match(await read('#grHint'),/공통 명령으로는/);
      assert.match(await read('#grPolicy'),/2개/);
      assert.match(await read('#grAnswer'),/white.+정답[\s\S]*black.+오답/);
      assert.match(await read('#grTotals'),/434\s*\/\s*512[\s\S]*469\s*\/\s*512[\s\S]*2\s*\/\s*141/);
      await screenshot('grid-pair');
      await page.click('#grPicks [data-code="0"]');
      assert.match(await read('#grAnswer'),/green.+오답[\s\S]*brown.+정답/);
      await page.focus('#grSlider');await page.keyboard.press('ArrowRight');
      assert.equal(await page.inputValue('#grSlider'),'4');
      await page.click('#grPicks [data-code="B"]');
      assert.match(await read('#grAmount'),/기본/);
      if(await page.locator('#grStep option[value="8"]').count()){
        await page.selectOption('#grStep','8');await page.click('#grPicks [data-code="3"]');
        assert.match(await read('#grAnswer'),/white.+정답[\s\S]*brown.+정답/);
        await page.click('#grFine');
        assert.equal(await page.inputValue('#grIndex'),'129');
        assert.equal(await page.inputValue('#grStep'),'8');
        assert.equal(await page.inputValue('#grSlider'),'2');
        assert.match(await read('#grAnswer'),/white.+정답[\s\S]*brown.+정답/);
        assert.match(await read('#grTotals'),/471\s*\/\s*512[\s\S]*0\s*\/\s*141/);
        await screenshot('grid-fine');
      }
      const checks=await page.evaluate(()=>{
        const el=k=>document.getElementById('gr'+k);
        const select=(k,v)=>{el(k).value=v;el(k).onchange()};
        let tried=0,states=0,replay=0;
        const source=JSON.parse(document.getElementById('payload').textContent).grid;
        for(let [tag,task] of Object.entries(source)){
          select('Model',tag);
          for(let [name,z] of Object.entries(task)){
            select('Task',name);
            for(let [den,m] of Object.entries(z.limits)){
              select('Step',den);let n=0;
              for(let f of ['need','can','miss','none']){
                select('Filter',f);let count=el('Index').length;
                if(el('Empty').hidden!==!!count||el('Live').hidden===!!count||
                  (f==='need'&&m.witness!==count))throw Error('paired prompt count '+tag+name+den+f);
                n+=count;
                if(!count)continue;
                el('Next').click();el('Back').click();
                const j=+el('Index').value;
                for(const button of el('Picks').children){
                  button.click();replay++;
                  const id='B012345678'.indexOf(button.dataset.code);
                  const actual=[...el('Answer').querySelectorAll('strong')].filter(x=>x.textContent.endsWith('정답')).length;
                  const expected=+(Number(z.answers[2*j][id])===((j>>1)&1))+(Number(z.answers[2*j+1][id])===(j&1));
                  if(expected!==actual||actual!==Number(button.querySelector('small').textContent[0]))throw Error('paired answers');
                  if(/undefined|NaN|null/.test(el('Live').innerText))throw Error('bad pair presentation');
                }
              }
              if(n!==m.total)throw Error('paired state count '+n);
              tried++;states+=n;
            }
          }
        }
        return [tried,states,replay];
      });
      console.log('Grid checks (conditions, states including nested grids, buttons)',checks);
      assert.ok(checks[0]===5||checks[0]===45);
      await page.click('#grCart');
    }
    const switches=await page.locator('#cbExperiment').isVisible() || await page.evaluate(()=>!!document.querySelector('#branchTabs')&&!document.querySelector('#branchTabs').hidden);
    if(switches){
      await page.evaluate(()=>{location.hash='switch'});
      await page.locator('#cbWork').waitFor({state:'visible'});
      await screenshot('key-value');
      const audit=await page.evaluate(()=>{
        const payload=JSON.parse(document.getElementById('payload').textContent).branches;
        const node=s=>document.getElementById('cb'+s);
        const change=(s,k)=>{node(s).value=k;node(s).dispatchEvent(new Event('change'))};
        let filtered=0,buttonStates=0,toggles=0,rows=0;
        for(const t of ['g2','q15']){
          change('Model',t);
          const run=payload.runs[t];
          if(run.rows.length!==1024)throw Error('branch inputs');
          for(const [part,b] of Object.entries({K:1,V:2,KV:3,R:4})){
            change('Part',part);
            const val=Number(node('Summary').querySelectorAll('strong')[2].innerText.split('/')[0]);
            if(val!==run.overlap[part])throw Error('aggregate reversal count');
            for(const filter of [...node('Filter').options].map(o=>o.value)){
              change('Filter',filter);
              const sel=node('Index');
              if(!sel.length)throw Error('empty branch selector');
              const selected=[...sel.options].map(o=>+o.value);
              for(const id of selected){
                const p=run.rows[id].ok;
                const cond={'all':true,'recover':p[0]==0&&p[7]==1,'lose':p[0]==1&&p[7]==0,'bad':p[0]==0&&p[7]==0,'rescue':p[0]==0&&p[7]==0&&p[b]==1};
                const expected=(p[0]==0&&p[7]==1)&&filter===(p[b]==1?(p[7-b]==0?'both':'fwd'):(p[7-b]==0?'rev':'none'));
                if(!(cond[filter]??expected))throw Error('filter mismatch '+filter);
                filtered++;
              }
              if(filter==='all'&&selected.length!==1024)throw Error('missing outcomes');
              for(const id of new Set([selected[0],selected.at(-1)])){
                change('Index',String(id));
                const actual=run.rows[id];
                const pred=payload.frames[id];
                const yes=mask=>{
                  if(node('Answer').innerText.includes('정답')!==(actual.ok[mask]==1))throw Error('bad selection');
                  if(node('Answer').innerText.indexOf(col[pred[2+Number(actual.pred[mask])]][0])<0)throw Error('bad color');
                  if(!node('Table').tBodies[0].rows[mask].classList.contains('cbActive'))throw Error('bad row');
                  const set=[...node('Switch').children].reduce((v,c)=>v+(c.getAttribute('aria-pressed')==='true'?+c.dataset.bit:0),0);
                  if(set!==mask)throw Error('bad mask');
                  if(Math.abs(parseFloat(node('Fill').style.width)-actual.share[mask])>.002)throw Error('bad fraction');
                };
                for(const k of [0,b,7,7-b]){
                  const n=node('Four').querySelector('button[data-state="'+k+'"]');
                  n.click();yes(k);buttonStates++;
                }
                let mask=7-b;
                for(const k of [1,2,1,4,1,2,1,4]){
                  node('Switch').querySelector('button[data-bit="'+k+'"]').click();mask^=k;yes(mask);toggles++;
                }
                if(/undefined|NaN|null/.test(node('Work').innerText))throw Error('missing case data');
                rows++;
              }
            }
          }
        }
        node('Demo').click();return {filtered,buttonStates,toggles,rows};
      });
      console.log('Path-specific checks',audit);
      await page.click('#cbMore summary');
      await screenshot('key-value-all');
      for(const width of [780,390,320]){
        await page.setViewportSize({width,height:900});
        const spill=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
        assert.ok(spill<=1,'branch overflow '+width+' '+spill);
        if(width===390)await screenshot('key-value-mobile');
      }
      await page.setViewportSize({width:1130,height:900});
      await page.click('#cbScan');
      await page.evaluate(()=>{location.hash='paths'});
    }
    if(await page.evaluate(()=>!!D.sites)){
      await page.evaluate(()=>{location.hash='site'});
      await page.waitForSelector('#ssWork');
      const checks=await page.evaluate(()=>{
        let cases=0,slices=0,sampled=0;
        const e=k=>document.getElementById('ss'+k),call=(k,v)=>{e(k).value=v;e(k).onchange();};
        for(const [tag,run] of Object.entries(D.sites)){
          if(run.data.length!==12288)throw Error('missing site inputs');
          call('Model',tag);
          for(let target of ['held_yes','held_no','self']){
            call('Target',target);
            for(let [m,pol] of ['native','uniform','carry'].entries()){
              call('Policy',pol);
              let sums={joint:0,h:0,n:0,flips:0,copied:0,only_patch:0,input_diff:0};
              let expected={full:0,local:0,both:0,stable:0,other:0};
              for(let [id,r] of run.data.entries()){
                const story=id>>8,q=(id>>6)&3,v=(id>>2)&15,j=id&3,own=(v>>(3-q))%2;
                if((q===j?'self':own?'held_yes':'held_no')!==target)continue;
                if(r.length!==18||!/^[0-7]{12}$/.test(r[5]))throw Error('unknown site layout');
                let k=6+4*m;
                const rr=r[k],ra=r[k+1],ar=r[k+2],aa=r[k+3];
                sums.n++;sums.joint+=aa-rr;sums.h+=ra-rr-aa+ar;
                const current=v.toString(2).padStart(4,'0'),a=current[j]==='1'?3:0;
                const alt=current.slice(0,j)+(a?'0':'1')+current.slice(j+1);
                let peer=run.data[story*256+q*64+parseInt(alt,2)*4+j];
                const y=r[5][4*m+a],z=r[5][4*m+3-a],w=peer[5][4*m+3-a];
                sums.flips+=Number(z!==y);sums.input_diff+=Number(w!==y);
                sums.copied+=Number(w!==y&&z===w);sums.only_patch+=Number(w===y&&z!==y);
                expected[y===w?(z===y?'stable':'local'):z===w?'both':z===y?'full':'other']++;
                cases++;
              }
              const summary=run.summary[pol+'_'+target];
              for(let [k,s] of Object.entries(sums)){
                const stat=['joint','h'].includes(k)?s/sums.n:s;
                if(Math.abs(stat-summary[k])>.000003)throw Error('site '+tag+'/'+target+'/'+pol+'/'+k);
              }
              for(let [key,count] of Object.entries({all:sums.n,...expected})){
                call('Filter',key);
                const found=Number(e('Count').textContent.replace(/\D/g,''));
                if(count!==found||e('Live').hidden!==!count||e('Empty').hidden!==!!count)throw Error('site list '+key);
                slices++;
                if(!count)continue;
                call('Index',count);
                e('After').click();
                if(e('Index').value!=='1')throw Error('site wrap');
                e('Before').click();
                if(Number(e('Index').value)!==count)throw Error('site reverse');
                for(let btn of e('Matrix').querySelectorAll('button')){
                  btn.click();
                  if(btn.getAttribute('aria-pressed')!=='true'||!e('Clicked').textContent.includes('가중치'))throw Error('missing cell explanation');
                  sampled++;
                }
              }
              call('Filter','all');
              const start=e('Story').textContent;
              e('Opposite').click();
              if(e('Story').textContent===start)throw Error('same donor');
              e('Opposite').click();
              if(e('Story').textContent!==start)throw Error('opposite not symmetric');
            }
          }
        }
        e('Demo').click();
        return {cases,slices,sampled};
      });
      assert.equal(checks.cases,73728);
      assert.equal(checks.slices,108);
      console.log('Key-by-value site recomputation',checks);
      await screenshot('site');
      await page.selectOption('#ssPolicy','carry');
      await page.click('#ssMatrix button[data-cell="2"]');
      await page.click('#ssLive summary');
      for(let width of [760,390,320]){
        await page.setViewportSize({width,height:800});
        const spill=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
        assert.ok(spill<=1,'site overflow '+width+' '+spill);
        if(width===390)await screenshot('site-mobile');
      }
      await page.setViewportSize({width:1130,height:900});
      await page.click('#cbScan');
      assert.equal(await page.locator('#ssWork').isVisible(),false);
      await page.evaluate(()=>{location.hash='paths'});
    }
    const phrases=await page.locator('button[data-tab="phrase"]').isVisible();
    if(phrases){
      await page.click('button[data-tab="phrase"]');
      await screenshot('phrase');
      await page.selectOption('#phModel','q3');
      await page.click('#phStart');
      assert.match(await read('#phValues'),/178 → 0/);
      await screenshot('phrase-q3');
      await page.click('#phBoth');
      assert.match(await read('#phValues'),/178 → 138/);
      await page.click('#phZero');
      await page.selectOption('#phFilter','fix');
      assert.ok(await page.isVisible('#phEmpty'));
      await page.click('#phReset');
      const n=await page.evaluate(()=>{
        const el=k=>document.getElementById('ph'+k);
        const select=(k,v)=>{el(k).value=v;el(k).onchange()};
        let n=0;
        function check(active,sz){
          const txt=el('Values').textContent;
          if(['undefined','null','NaN'].some(w=>txt.includes(w)))throw Error('invalid comparison');
          for(let k=1;k<4;k++)if(!el('Values').children[k-1].querySelector('b').textContent.endsWith('→ '+active[k]))throw Error('question scores');
          if(el('Live').hidden||el('Trial').tBodies[0].rows.length!==4)throw Error('example missing');
          if(el('Prompt').textContent.split('\n').length!==10||el('Chosen').textContent.split('\n').length!==10)throw Error('incomplete prompt');
          n++;
        }
        for(const tag of Object.keys(D.forms.runs)){
          select('Model',tag);
          for(let m=0;m<2;m++){
            select('Mode',String(m));
            el('Zero').click();
            for(let t=0;t<64;t++){
              const mask=t^(t>>1);
              if(t!==0)el('Switch').children[Math.log2(t&-t)].click();
              const actual=Array.from(el('Switch').children).reduce((a,b,i)=>a+(b.getAttribute('aria-pressed')==='true'?1<<i:0),0);
              if(mask!==actual)throw Error('Gray walk '+t);
              check(D.forms.runs[tag][m][mask],192);
            }
          }
        }
        el('Reset').click();
        select('Filter','any');
        if(el('Item').length!==192)throw Error('wrong count');
        el('Item').selectedIndex=0;
        el('Prev').click();if(el('Item').selectedIndex!==191)throw Error('prev wrap');
        el('Next').click();if(el('Item').selectedIndex!==0)throw Error('next wrap');
        for(const t of el('Trial').querySelectorAll('button')){
           const id=t.dataset.ph;
           el('Trial').querySelector('button[data-ph="'+id+'"]').click();
           if(el('Trial').querySelector('[aria-pressed=true]').dataset.ph!==id)throw Error('changed question');
        }
        if(D.rewrite){
          el('More').click();
          for(let tag of ['g2','q15']){
            select('Model',tag);
            for(let k=0;k<16;k++){
              el('Grid').children[k].click();const x=D.rewrite.runs[tag].cube[k];check(x,512);
              if(el('Props').hidden||el('Trial').tHead.rows[0].cells.length!==6)throw Error('paired question required');
              if(el('DetailTable').tBodies[0].rows.length!==4)throw Error('missing free answer');
            }
          }
          el('More').click();
        }
        return n;
      });
      console.log('Question variants checked',n);
      if(await page.isVisible('#phB')){
        await page.evaluate(()=>{location.hash='cross'});
        await page.waitForSelector('#phBits button');
        await screenshot('phrase-cross');
        await page.click('#phHead');await page.click('#phReverse');await page.click('#phNew');
        await page.setViewportSize({width:390,height:900});await screenshot('phrase-cross-mobile');
        await page.setViewportSize({width:1130,height:900});
        await page.click('#phMain');
      }
      await page.click('#phReset');
    }
    const four=await page.locator('button[data-tab="four"]').isVisible();
    if(four){
      await page.evaluate(()=>{location.hash='four'});
      await page.waitForSelector('#foScene');
      await screenshot('four');
      await page.evaluate(()=>{location.hash='purse'});
      await page.waitForSelector('#foNote');
      for (const task of ['fixed','free']){
        await page.selectOption('#foTask',task);
        assert.equal(await page.inputValue('#foTrial'),'2947');
        assert.match(await page.textContent('#foScene'),/46.*pants/);
        assert.match(await page.textContent('#foQuestion'),/purse/);
        assert.equal(await page.textContent('#foWords'),'정답 초록 · 기본 노랑 · 선택 방법 초록');
        await page.click('#foChoices button[data-focus="7"]');
        assert.equal(await page.textContent('#foWords'),'정답 초록 · 기본 초록 · 선택 방법 초록');
        await page.click('#foChoices button[data-focus="3"]');
        await page.selectOption('#foMethod','uniform');
        assert.equal(await page.textContent('#foWords'),'정답 초록 · 기본 노랑 · 선택 방법 노랑');
        await page.selectOption('#foMethod','carry');
      }
      await page.click('#foPurse');
      await page.evaluate(()=>document.getElementById('foScene').scrollIntoView());
      await screenshot('purse');
      const checks=await page.evaluate(()=>{
        const f=k=>document.getElementById('fo'+k);
        let cases=0,picks=0,filters=0;
        const F=D.four;
        const call=(k,v)=>{f(k).value=v;f(k).onchange()};
        for(let [key,r] of Object.entries(F.runs)){
          let [a,b,c]=key.split('_');
          f('Model').value=a;f('Task').value=b;f('Group').value=c;
          f('Filter').value='all';
          for(let m of ['carry','here','uniform','late','roll','meanq','route']){
            call('Method',m);
            if(f('Trial').options.length!==1536)throw Error('missing histories');
            const [cnt,pair,total,fix,loss]=r.count[m];
            const values=Array.from(f('Totals').querySelectorAll('b'),x=>+x.textContent.split('→')[1].replaceAll(',',''));
            if(String(values)!==String([cnt,pair,total]))throw Error('wrong scores');
            let checks=0;
            for(let i of [0,887,1535]){
              let option=f('Trial').options[i],n=+option.value;
              let s=Math.floor(n/64),v=n%16,j=Math.floor(n/16)%4;
              const [frame,order,cols,names]=F.stories[s];
              call('Trial',option.value);
              let btns=Array.from(f('Choices').querySelectorAll('button'));
              if(btns.length!==8)throw Error('missing buttons');
              for(let btn of btns){
                let q=+btn.dataset.focus%4,t=Math.floor(+btn.dataset.focus/4);
                const fresh=t?v|(8>>j):v;
                const truth=+cols[2*q+((fresh>>(3-q))&1)];
                const ix=s*64+fresh*4+q,ans=+r.answers[m][ix];
                const ncolor=k=>k===8?'색 없음':col[F.words[k]][0];
                btn.click();
                if(btn.getAttribute('aria-pressed')!=='true'||!f('Question').textContent.includes(names[q]))throw Error('question number');
                if(f('Words').textContent!=='정답 '+ncolor(truth)+' · 기본 '+ncolor(+r.answers.base[ix])+' · 선택 방법 '+ncolor(ans))throw Error('different answer');
                const text=f('Input').textContent;
                if(!text.includes('What is the final color of the '+names[q]+'?')||text.split('Change for the ').length!==5)throw Error('prompt');
                let inOrder=Array.from(order,k=>'Change for the '+(c==='same'?names[k]:F.lex[names[k]])+': '+(((fresh>>(3-Number(k)))&1)?'accepted':'rejected')+'.').join('\n');
                if(!text.includes(inOrder))throw Error('wrong line');
                if(b==='free'&&!text.endsWith(JSON.stringify(F.text[r.reply[m][ix]])))throw Error('reply');
                if(f('Lines').querySelectorAll('[data-mark]').length!==3)throw Error('missing marks');
                picks++;
              }
              if(/undefined|NaN|null/.test(f('Live').innerText))throw Error('missing trial');
              cases++;
            }
            for(let [type,expected] of Object.entries({fix,loss,hold:total-fix,fail:1536-total-loss})){
              call('Filter',type);
              if(f('Trial').options.length!==expected||f('Live').hidden!==!expected)throw Error('wrong filter '+type+' '+m);
              checks+=expected;filters++;
            }
            if(checks!==1536)throw Error('unclassified');
            f('Filter').value='all';
          }
        }
        f('Demo').click();return {cases,picks,filters};
      });
      console.log('Four-object trials',checks);
      if(await page.evaluate(()=>!!D.roles)){
        await page.evaluate(()=>{location.hash='roles'});
        await page.waitForSelector('#roExamples article');
        await page.setViewportSize({width:1130,height:1000});
        await screenshot('roles');
        const roleCheck=await page.evaluate(()=>{
          const e=k=>document.getElementById('ro'+k);
          const set=(k,v)=>{e(k).value=v;e(k).onchange()};
          let total=0,reports=0;
          for(const tag of ['g2','q15']){
            set('Model',tag);
            for(const kind of ['conflict','agree','outside','order']){
              set('Kind',kind);set('Filter','all');
              const n=['agree','conflict'].includes(kind)?1536:3072;
              if(e('Choice').length!==n)throw Error('role population');
              total+=n;
              for(let m=0;m<6;m++){
                set('Method',String(m));
                if(e('All').rows.length!==7||e('Table').rows.length!==7)throw Error('role tables');
                const r=e('All').rows[m+1].cells;
                const exact=Array.from(r).slice(1,4).map(v=>Number(v.textContent.replaceAll(',','')));
                if(exact.reduce((x,y)=>x+y)!==n)throw Error('sum');
                for(const [i,f] of ['both','mixed','neither','recover','lose'].entries()){
                  set('Filter',f);
                  const el=e('Choice');
                  if(i<3&&el.length!==exact[i])throw Error('role filter');
                  if(el.length){
                    e('Next').click();e('Prev').click();
                    if(e('Examples').querySelectorAll('article .pick').length!==2||
                       e('Examples').querySelectorAll('article .roLine').length!==8||
                       e('Examples').querySelectorAll('.roLine em').length!==2||
                       /undefined|NaN/.test(e('Examples').innerText))throw Error('role display');
                  }else if(!e('Read').hidden||e('None').hidden)throw Error('empty');
                  reports++;
                }
                set('Filter','all');
              }
            }
          }
          e('Reset').click();return {total,reports};
        });
        assert.deepEqual(roleCheck,{total:18432,reports:240});
        await require('./check_forced.cjs')(page,screenshot);
        for(const width of [810,390,320]){
          await page.setViewportSize({width,height:905});
          if(width===390)await screenshot('roles-mobile');
          assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth+1));
        }
        await page.setViewportSize({width:1150,height:950});
        await page.click('#whMain');
        assert.ok(!await page.locator('#roPane').isVisible());
        console.log('Role exchanges',roleCheck);
      }
      await page.selectOption('#foFilter','all');
      await page.selectOption('#foGroup','alias');
      await page.selectOption('#foTask','free');
      await page.click('#foReview summary');
      await screenshot('four-alias');
      await page.click('#foNext');
      await page.click('#foBack');
      await page.click('#foDemo');
      if(await page.evaluate(()=>!!D.withhold)){
        await page.evaluate(()=>{location.hash='gate'});
        await page.waitForSelector('#whAnswers article');
        await page.setViewportSize({width:1150,height:950});
        await screenshot('skip');
        let report=await page.evaluate(()=>{
          const f=k=>document.getElementById('wh'+k),W=D.withhold;
          const call=(k,v)=>{f(k).value=v;f(k).onchange()};
          let comparisons=0,combs=0;
          for(const [key,row] of Object.entries(W.runs)){
            const [co,task,style]=key.split('_');
            f('List').value=co;f('Task').value=task;f('Filter').value='all';
            call('Group',style);
            if(f('Item').length!==1536)throw Error('Missing four-object edits');
            const expected=['base','carry','selective'].map(m=>row.score[m][0]);
            const actual=Array.from(f('Totals').querySelectorAll('b'),b=>+b.textContent.split('/')[0].replaceAll(',',''));
            if(String(expected)!==String(actual))throw Error('Gate totals '+key);
            const values={save:'prevent',miss:'forego',extra:'extra',hurt:'new_harm'};
            for(const [k,label] of Object.entries(values)){
              call('Filter',k);
              if(row.cost[label]!==f('Item').length)throw Error(key+' '+label);
              if(f('Detail').hidden!==!row.cost[label])throw Error('filter empty');
              comparisons++;
            }
            call('Filter','all');
            let total=0;
            for(let s=0;s<48;s++){
              call('Item',String(32*s));
              if(f('Answers').querySelectorAll('article').length!==8||f('Plot').children.length!==24)throw Error('Gate sample '+key);
              let values=Array.from(f('Plot').children,x=>Number(x.textContent));
              if(values.some(v=>v<0||v>32))throw Error('Permutation range');
              total+=values.reduce((a,b)=>a+b,0);
              if(s===3)for(let k=0;k<24;k++){
                call('Perm',String(k));
                if(f('Plot').children[k].getAttribute('aria-pressed')!=='true')throw Error('Gate button');
                if(!f('PermInfo').textContent.includes('이 순열은 '+values[k]+'개'))throw Error('Gate detail');
              }
              combs+=24;
            }
            if(Math.abs(total/24-row.expected)>1.e-7)throw Error('Incorrect expected score '+key);
          }
          call('List','repeat');call('Task','fixed');call('Group','alias');f('Example').click();
          return {comparisons,combs};
        });
        console.log('Intervention decisions',report);
        await page.click('#whSwap');await page.click('#whOwn');
        for(const width of [1150,860,515,410,390,320]){
          await page.setViewportSize({width,height:875});
          const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
          assert.ok(overflow<=1,'intervention view width '+width+' overflow '+overflow);
          if(width===390)await screenshot('skip-mobile');
        }
        await page.setViewportSize({width:1150,height:900});
        await page.click('#whMain');
        await page.waitForSelector('#foScene');
      }
      await page.evaluate(()=>{location.hash='results'});
    }
    const mass=await page.locator('nav button[data-tab="mass"]').isVisible();
    if(mass){
      await page.evaluate(()=>{location.hash='mass'});
      await page.waitForSelector('#maScene');
      assert.match(await read('#maCounts'),/269\s*→\s*310/);
      assert.match(await read('#maTitle'),/19쌍/);
      await screenshot('mass-wide');
      const count=await page.evaluate(()=>{
        const change=(k,v)=>{document.getElementById(k).value=v;document.getElementById(k).onchange()};
        let total=0;
        for(const t of ['q15','g2'])for(const f of ['plain','shop']){
          change('maModel',t);change('maForm',f);
          const expected=D.mass[t][f].rows;
          const seen=new Set();
          for(const b of document.querySelectorAll('#maCells button:not(:disabled)')){
            b.click();
            const options=document.getElementById('maExample').options;
            const pool=expected.filter(r=>r[9]*4+r[10]===+b.dataset.cell);
            if(pool.length!==options.length||pool.length!==+b.textContent)throw Error('mass counts');
            for(let j=0;j<pool.length;j++){
              change('maExample',String(j));
              const r=pool[j];const txt=document.getElementById('maScene').textContent;
              if(/undefined|NaN|null/.test(txt))throw Error('missing mass case');
              const colors=Array.from(document.querySelectorAll('#maScene .maColor>div:not(:first-child) b'),e=>e.textContent);
              for(let k=0;k<4;k++){
                const answer=r[11+(k>>1)][k%2];
                if(!colors[k].includes(col[r[5+answer]][0])||!colors[k].includes(r[2]===answer?'정답':'오답'))throw Error('wrong color '+[t,f,r[0],k,colors[k],r[5+answer]].join(' '));
              }
              seen.add(r.slice(0,3).join());total++;
            }
          }
          if(seen.size!==512)throw Error('omitted mass cases');
        }
        document.getElementById('maReset').click();
        return total;
      });
      assert.equal(count,2048);
      const val=await read('#maScene');
      await page.click('#maNext');assert.notEqual(await read('#maScene'),val);
      await page.click('#maBack');assert.equal(await read('#maScene'),val);
      for(const width of [1130,970,800,550,404,390,320]){
        await page.setViewportSize({width,height:875});
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth<=1),'mass width '+width);
        if(width===390)await screenshot('mass-mobile');
      }
      await page.setViewportSize({width:1130,height:900});
      console.log('Verified all',count,'peer-only decision pairs and all colors in the mass view');
    }
    await page.click('button[data-tab="results"]');
    const count=await page.evaluate(()=>{
      let n=0;
      for(let s of document.getElementById('source').options){
        document.getElementById('source').value=s.value;document.getElementById('source').onchange();
        for(let k of document.getElementById('domain').options){
          document.getElementById('domain').value=k.value;document.getElementById('domain').onchange();
          const table=document.querySelector('#fullTable');n++;
          if(!table.querySelector('td')||/undefined|NaN|null/.test(table.textContent))throw Error('invalid results for '+s.value);
        }
      }return n;
    });
    await page.selectOption('#source','dialogue');
    await page.selectOption('#which','g2');
    await screenshot('tables');
    await require('./check_words.cjs')(page,screenshot);
    await require('./check_bit.cjs')(page,screenshot);
    await require('./check_boundary.cjs')(page,screenshot);
    for(let width of [780,390,320]){
      await page.setViewportSize({width,height:900});
      for(let tab of ['results',...(generated?['decode']:[]),...(grid?['grid']:[]),...(four?['four']:[]),...(phrases?['phrase']:[]),'paths','binding','cal','offset','moves','cases']){
        await page.click('button[data-tab="'+tab+'"]');
        let over=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
        assert.ok(over<=1,'overflow '+width+' '+tab+' '+over);
        if(width===390)await screenshot(tab+'-mobile');
      }
    }
    assert.deepEqual(errors,[]);
    console.log('Validated',count,'result tables, offline, 320 to 1130 pixels.');
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
