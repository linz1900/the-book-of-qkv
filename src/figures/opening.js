function mountOrder(el,zh){
 const t=(z,e)=>zh?z:e;
 const terms=[t('咖啡','Coffee'),t('牛奶','Milk')], rates=[[4,1,2],[1,2,5]];
 const current=[2,3];
 const cup='<svg viewBox="0 0 15 14" width="22" height="21" aria-hidden="true" shape-rendering="crispEdges"><path fill="#ffda88" d="M2 4h9v7H3v-1H2zm9 1h3v4h-3V8h2V6h-2zM1 12h11v1H1z"/><path fill="#ffda8899" d="M4 1h1v2H4zM7 0h1v3H7z"/></svg>';
 const milk='<svg viewBox="0 0 15 14" width="22" height="21" shape-rendering="crispEdges" aria-hidden="true"><path fill="#8ce5ca" d="M5 0h5v2H5zM4 2h7v2H4zM3 4h9v9H3z"/><path fill="#508b94" d="M3 5h9v5H3zM9 3h2v2H9z"/><path fill="#c7f4e7" d="M5 7h4v1H5z"/></svg>';
 el.innerHTML=`<div class="control orderopts"><div class="seg">${[t('订单 1','Order 1'),t('订单 2','Order 2'),t('只点牛奶','Milk only')].map(s=>'<button>'+s+'</button>').join('')}</div><button class="replay" aria-label="${t('重置','Reset')}"><svg class="ic"><use href="#i-reset"/></svg></button></div>
 <div class="inputs">${terms.map((s,i)=>`<div><span>${[cup,milk][i]}${s}</span><div class="steps"><button aria-label="${t('减少','Less ')+s}">−</button><output></output><button aria-label="${t('增加','More ')+s}">+</button></div></div>`).join('')}</div>
 <div class="slips">${rates.map(([a,b,c],i)=>`<div class="slip"><div class="slipname">${t('价目表 ','Price list ')+(i?'B':'A')}</div>${[...terms,t('固定费','Flat fee')].map((s,j)=>`<div class="lineitem"><span>${s}</span><code></code></div>`).join('')}<div class="tot"><span>${t('总价','Total')}</span><b></b></div></div>`).join('')}</div>
 <div class="status" aria-live="polite"></div>`;
 const presets=[[2,3],[1,0],[0,1]],buttons=el.querySelectorAll('.seg button');
 function draw(){
  buttons.forEach((b,i)=>b.setAttribute('aria-pressed',presets[i].join()===current.join()));
  el.querySelectorAll('.steps').forEach((d,i)=>{
    d.firstElementChild.disabled=!current[i];d.lastElementChild.disabled=current[i]>=8;d.querySelector('output').textContent=current[i];
  });
  let totals=[];
  el.querySelectorAll('.slip').forEach((r,i)=>{
    let [a,b,c]=rates[i];let sum=a*current[0]+b*current[1]+c;
    totals.push(sum);r.querySelector('b').textContent=sum;
    r.querySelectorAll('code').forEach((s,j)=>s.textContent=j===2?c:current[j]+' × '+rates[i][j]+' = '+(current[j]*rates[i][j]));
  });
  const delta=Math.abs(totals[0]-totals[1]);
  el.querySelector('.status').textContent=delta?t('两张账单相差 '+delta+' 元。这笔订单可以区分两套价格。','The totals differ by '+delta+'. This order separates the lists.'):t('两套价格都算出 '+totals[0]+' 元。单凭这张收据，无法分辨。','Both lists give '+totals[0]+'. This receipt cannot distinguish them.');
 }
 buttons.forEach((b,i)=>b.onclick=()=>{current.splice(0,2,...presets[i]);draw()});
 el.querySelectorAll('.steps button').forEach((b,j)=>b.onclick=()=>{current[j>>1]+=j%2?1:-1;draw()});
 el.querySelector('.replay').onclick=()=>buttons[0].click();draw();
}
function mountMultiply(el,zh){
 const t=(z,e)=>zh?z:e;let sel=1,flipped=0;
 el.innerHTML=`<div class="control"><span>${t('权重方向','Weights')}</span><div class="seg"><button>${t('转置 A','Use Aᵀ')}</button><button>${t('直接用 A','Use A')}</button></div></div><div class="product"></div><div class="mathread" aria-live="polite"></div>`;
 const buttons=el.querySelectorAll('.seg button');
 function draw(){
  const x=[2,3,1,0],w=flipped?[4,1,2,2]:[4,2,1,2],b=[2,0];
  const result=x.map((_,i)=>x[i&2]*w[i%2]+x[(i&2)+1]*w[2+i%2]+b[i%2]);
  const row=sel&2,col=sel%2;
  buttons.forEach((s,i)=>s.setAttribute('aria-pressed',flipped===i));
  const grid=el.querySelector('.product');
  grid.innerHTML=[x,w,b,result].map((arr,k)=>`<div class="matsection"><small>${['X',flipped?'A':'Aᵀ','b','Y'][k]}</small><div class="mbody" data-m="${k}">${arr.map((v,i)=>{
   const on=k===0?(i&2)===row:k===3?sel===i:col===i%2;
   return k===3?`<button aria-label="${[t('第一单','Order one'),t('第二单','Order two')][i>>1]+' '+[t('总价','price'),t('时间','time')][i%2]+' '+v}" aria-pressed="${on}">${v}</button>`:`<span class="${on?'on':''}">${v}</span>`;
  }).join('')}</div></div>`).join('').replaceAll('</div></div><div class="matsection">','</div></div><i></i><div class="matsection">');
  grid.querySelectorAll('i').forEach((n,i)=>n.textContent=['×','+','='][i]);
  grid.querySelectorAll('button').forEach((button,i)=>button.onclick=()=>{sel=i;draw();grid.querySelectorAll('button')[i].focus({preventScroll:true})});
  const which=(row?t('第二单','Order 2'):t('第一单','Order 1'))+(col?t('制作时间',' · time'):t('价格',' · price'));
  el.querySelector('.mathread').innerHTML='<span>'+which+'</span><code>'+x[row]+' × '+w[col]+' + '+x[row+1]+' × '+w[col+2]+' + '+b[col]+' = <b>'+result[sel]+'</b></code>';
 }
 buttons.forEach((s,i)=>s.onclick=()=>{flipped=i;draw()}); draw();
}
