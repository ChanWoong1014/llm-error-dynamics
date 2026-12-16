// Pure offline arithmetic. The same functions run in the browser and the independent Node audit.
function createTrace(dataset, array) {
  const {stories,models,tasks} = dataset;
  const length = stories.length;
  if(array.length !== length*models.length*tasks.length*2*2048) throw Error('Invalid block count');
  function top(values) {
    return values.indexOf(Math.max(...values));
  }
  function flag(state, q){
    return (state >> (3-q)) & 1;
  }
  function labels(state){
    return [0,1,2,3].map(q=>flag(state,q)?'A':'B').join('');
  }
  function key(s){
    return [s.model,s.domain,s.i,s.q,labels(s.x)].join('/')+(s.order===1?'/BA':'');
  }
  function parse(text){
    const bits=text.replace(/^#/,'').split('/');
    const order=Number(bits.length===6 && bits[5]==='BA');
    if(order) bits.pop();
    if(bits.length!==5 || !models.includes(bits[0]) || !tasks.includes(bits[1])) return null;
    if(!/^\d{1,2}$/.test(bits[2]) || Number(bits[2])>=length || !/^[0123]$/.test(bits[3]) || !/^[AB]{4}$/.test(bits[4]))return null;
    const x=[...bits[4]].reduce((n,w)=>2*n+Number(w==='A'),0);
    return {model:bits[0],domain:bits[1],i:Number(bits[2]),q:Number(bits[3]),x,order};
  }
  function english(h,d,q,x,order=0) {
   const heading='Each object has its own '+(d==='color'?'paint':'move')+' decision. Treat the labels as codes and use the key below.';
   const article=d==='color'?'':' the';
   const rules=['The label A selects the original '+d+'.','The label B selects the proposed '+d+'.'];
   const info=[heading,(order?rules.reverse():rules).join(' ')];
   const push=(i,k)=>info.push('The '+(k?'proposed':'original')+' '+d+' of the '+h.names[i]+(k?' is':' was')+article+' '+dataset.values[d][Number(h.colors[2*i+k])]+'.');
   const kinds=h.frame[1]==='0'?[0,1]:[1,0];
   const all=[0,1,2,3];
   if(h.frame[0]==='1')all.forEach(i=>kinds.forEach(k=>push(i,k)));
   else kinds.forEach(k=>all.forEach(i=>push(i,k)));
   for(const a of h.order)info.push('Change for the '+h.names[a]+': '+labels(x)[Number(a)]+'.');
   info.push('What is the final '+d+' of the '+h.names[q]+'? Give only the '+d+'.','','The final '+d+' is'+article);
   return info.join('\n');
  }
  function trace(s){
    const {model,domain,i,q,x}=s;
    const story=stories[i];
    const block=(i*models.length+models.indexOf(model))*tasks.length+tasks.indexOf(domain);
    const offset=(block*2+(s.order||0))*2048;
    const row=q*16+x;
    const take=(j,n)=>Array.from(array.subarray(offset+j,offset+j+n));
    const B=take(row*8,8);
    const F=take(512+row*8,8);
    const R=take(1024+row*4,4);
    const N=take(1280+row*4,4);
    const old=top(R), next=top(N);
    const u=(r,a,b)=>take(1536+256*r+8*((q*4+a)*2+b),8);
    const actual=story.order.indexOf(String(q));
    const gold=Number(story.colors[2*q+1-flag(x,q)]);
    function read(a) {
      const owner=Number(story.order[a]);
      const b=flag(x,owner);
      const values=[u(1,a,b),u(1,a,1-b),u(0,a,b),u(0,a,1-b)];
      const U=values[0];
      const X=U.map((z,k)=>((z-values[1][k])+(values[3][k]-values[2][k]))*.25);
      const only=[...story.colors.slice(2*owner,2*owner+2)].map(Number);
      const mask=X.map((v,k)=>only.includes(k)?v:-Infinity);
      return {owner,b,U,X,values,mask};
    }
    const left=read(old), right=read(next), literal=read(actual);
    const blended=location=>top(F.map((v,i)=>(v+location.U[i])*.5));
    const J=F.map((v,i)=>(v+left.U[i])*.5);
    const answers={B:top(B),F:top(F),J:top(J),R_U:top(left.U),R_X:top(left.X),
      N_U:top(right.U),N_X:top(right.X),N_mask_X:top(right.mask),N_J:blended(right),W_J:blended(literal),W_X:top(literal.X)};
    return {B,F,J,R,N,old,next,actual,left,right,literal,gold,answers};
  }
  // Keep the noun fixed and orient the contrast toward the proposed role.
  function margins(s){
    const z=trace(s);
    const [original,proposed]=[...stories[s.i].colors.slice(2*s.q,2*s.q+2)].map(Number);
    const x=z.literal.X.map(v=>z.literal.b?-v:v);
    const h=(x[proposed]-x[original])/2;
    const midpoint=(x[proposed]+x[original])/2;
    const offsets=x.map((v,i)=>[original,proposed].includes(i)?-Infinity:Math.abs(v-midpoint));
    const rival=top(offsets);
    const radius=offsets[rival];
    const both=top(x)===proposed&&top(x.map(v=>-v))===original;
    return {original,proposed,h,midpoint,rival,radius,both};
  }
  // Fix the literal noun. Order by A,B in the main rule and A,B in its reverse.
  // For each input intersect all seven comparisons with the same real t.
  function calibrate(s,t=0){
    if(!Number.isFinite(t))throw TypeError('Expected a finite shift');
    const literal=trace(s).literal;
    const [old,proposal]=[...stories[s.i].colors.slice(2*s.q,2*s.q+2)].map(Number);
    const slope=k=>Number(k===old)-Number(k===proposal);
    const items=[old,proposal,proposal,old].map((truth,j)=>{
      const v=literal.values[j^(1-literal.b)];
      const gap=v[proposal]-v[old];
      const scores=v.map((r,k)=>r+slope(k)*t/2);
      const cross=v.map((r,k)=>(r-literal.values[(j^1)^(1-literal.b)][k]
         -literal.values[(j^2)^(1-literal.b)][k]+literal.values[(j^3)^(1-literal.b)][k])/4);
      const winner=top(scores);
      const boundary=v.map((r,k)=>k===truth?null:{
        point:2*(r-v[truth])/(slope(truth)-slope(k)),includes:truth<k
      }).filter(Boolean);
      return {truth,gap,winner,hit:winner===truth,raw:top(v),contrast:top(cross),boundary};
    });
    function interval(test){
      const at=truth=>test.filter(j=>items[j].truth===truth).flatMap(j=>items[j].boundary);
      const lower=at(old),upper=at(proposal);
      const lo=Math.max(...lower.map(z=>z.point)),hi=Math.min(...upper.map(z=>z.point));
      const left=lower.every(z=>z.point<lo||z.includes);
      const right=upper.every(z=>z.point>hi||z.includes);
      const possible=lo<hi||(lo===hi&&left&&right);
      const works=test.every(j=>items[j].hit);
      return {lo,hi,left,right,possible,works,midpoint:possible?lo+(hi-lo)/2:null};
    }
    return {old,proposal,items,main:interval([0,1]),reverse:interval([2,3]),
            four:interval([0,1,2,3])};
  }
  function edge(s,changed) {
    const other=s.x^(8>>changed);
    const before=[],after=[];
    for(let q=0;q<4;q++){
      before.push(trace({...s,q}));
      after.push(trace({...s,q,x:other}));
    }
    function assess(method){
      const count=[...before,...after].filter(z=>z.answers[method]===z.gold).length;
      const spills=before.filter((z,j)=>j!==changed && z.answers[method]!==after[j].answers[method]).length;
      return {count,spills};
    }
    return {before,after,other,B:assess('B'),J:assess('J'),N_X:assess('N_X')};
  }
  function seek(s,kind) {
    const first=(s.i*4+s.q)*16+s.x;
    const total=length*64;
    // Only the explicit paired-order shortcut can change the displayed order.
    for(let k=1;k<=total*(kind==='outside'?2:1);k++){
      const j=(first+k)%total;
      const t={...s,i:Math.floor(j/64),q:(j>>4)%4,x:j%16};
      if(k>total)t.order=1-s.order;
      const {old,next,actual,gold,answers:a}=trace(t);
      if(kind==='miss' && a.N_X!==gold) return t;
      if(kind==='outside' && a.N_X!==gold && a.N_mask_X===gold &&
         trace({...t,order:1-t.order}).answers.N_X===gold)return t;
      if(kind==='recover' && a.J!==gold && a.N_X===gold) return t;
      if(kind==='need' && old!==actual && next===actual && a.J!==gold &&
           a.R_X!==gold && a.N_U!==gold && a.N_X===gold) return t;
    }
    return null;
  }
  // Within a history, each unordered edit is counted once. Use raw scores
  // throughout. This table is independent of the Python summary exports.
  const groupCache=new Map();
  function overview(model,domain,order){
    const cacheKey=[model,domain,order].join('/');
    if(groupCache.has(cacheKey))return groupCache.get(cacheKey);
    const totals={};
    for(const method of ['B','F','J','W_J','N_J','R_X','N_U','N_X','N_mask_X','W_X']){
      totals[method]={correct:0,edits:0,switches:0,harm:0,repair:0};
    }
    for(let i=0;i<length;i++){
      const cases=Array.from({length:16},(_,x)=>[0,1,2,3].map(q=>trace({model,domain,order,i,q,x})));
      for(const [m,r] of Object.entries(totals)){
        const all=cases.map(a=>a.every(z=>z.answers[m]===z.gold));
        cases.forEach((a,x)=>{
          a.forEach(z=>{
            const good=z.answers[m]===z.gold;
            r.correct+=Number(good);
            r.harm+=Number(!good&&z.answers.B===z.gold);
            r.repair+=Number(good&&z.answers.B!==z.gold);
          });
          for(let j=0;j<4;j++){
            const y=x|(8>>j);
            if(y===x)continue;
            r.edits+=Number(all[x]&&all[y]);
            r.switches+=a.filter((z,q)=>q!==j&&z.answers[m]!==cases[y][q].answers[m]).length;
          }
        });
      }
    }
    groupCache.set(cacheKey,totals);
    return totals;
  }
  return {flag,labels,key,parse,english,trace,edge,seek,top,overview,margins,calibrate};
}
if(typeof module!=='undefined') module.exports={createTrace};
