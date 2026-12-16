// Pure offline arithmetic. The same functions run in the browser and the independent Node audit.
function createTrace(dataset, array) {
  const {stories,models,tasks} = dataset;
  const length = stories.length;
  if(array.length !== length*models.length*tasks.length*2048) throw Error('Invalid block count');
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
    return [s.model,s.domain,s.i,s.q,labels(s.x)].join('/');
  }
  function parse(text){
    const bits=text.replace(/^#/,'').split('/');
    if(bits.length!==5 || !models.includes(bits[0]) || !tasks.includes(bits[1])) return null;
    if(!/^\d{1,2}$/.test(bits[2]) || Number(bits[2])>=length || !/^[0123]$/.test(bits[3]) || !/^[AB]{4}$/.test(bits[4]))return null;
    const x=[...bits[4]].reduce((n,w)=>2*n+Number(w==='A'),0);
    return {model:bits[0],domain:bits[1],i:Number(bits[2]),q:Number(bits[3]),x};
  }
  function english(h,d,q,x) {
   const heading='Each object has its own '+(d==='color'?'paint':'move')+' decision. Treat the labels as codes and use the key below.';
   const article=d==='color'?'':' the';
   const info=[heading,'The label A selects the original '+d+'. The label B selects the proposed '+d+'.'];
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
    const offset=((i*models.length+models.indexOf(model))*tasks.length+tasks.indexOf(domain))*2048;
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
    const left=read(old), right=read(next);
    const J=F.map((v,i)=>(v+left.U[i])*.5);
    const answers={B:top(B),F:top(F),J:top(J),R_U:top(left.U),R_X:top(left.X),
      N_U:top(right.U),N_X:top(right.X),N_mask_X:top(right.mask)};
    return {B,F,J,R,N,old,next,actual,left,right,gold,answers};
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
    for(let k=1;k<=length*64;k++){
      const j=(first+k)%(length*64);
      const t={...s,i:Math.floor(j/64),q:(j>>4)%4,x:j%16};
      const {old,next,actual,gold,answers:a}=trace(t);
      if(kind==='miss' && a.N_X!==gold) return t;
      if(kind==='recover' && a.J!==gold && a.N_X===gold) return t;
      if(kind==='need' && old!==actual && next===actual && a.J!==gold &&
           a.R_X!==gold && a.N_U!==gold && a.N_X===gold) return t;
    }
    return null;
  }
  return {flag,labels,key,parse,english,trace,edge,seek,top};
}
if(typeof module!=='undefined') module.exports={createTrace};
