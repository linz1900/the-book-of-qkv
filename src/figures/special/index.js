/* Local, deterministic experiments for The Book of QKV.
 * Every invocation owns its controls and style scope. No remote assets.
 * Registered chapter IDs are mirrored in items.json. */
;(() => {
'use strict'
const registry = Object.create(null)

/* Additional figures. All calculations are shared by both language editions. */
;(() => {
  'use strict';
  const labs = {}, seq=n=>Array.from({length:n},(_,i)=>i);
  const fmt=(x,n=4)=>String(Number(x.toFixed(n))).replace('-','−');
  const row=s=>`<div class="a-row">${s}</div>`;
  const val=s=>`<div class="a-value">${s}</div>`;
  const sub=s=>`<div class="a-sub">${s}</div>`;
  const result=(equation,detail,warn=false)=>`<div aria-live="polite" aria-atomic="true"><div class="a-result ${warn?'bad':''}">${equation}</div><p class="a-blurb">${detail}</p></div>`;
  const cell=(v,c='')=>`<b class="${c}">${v}</b>`;
  const lab=(v,top=false)=>`<span class="a-label ${top?'top':''}">${v}</span>`;
  const bar=(n,v,c='')=>cell(`${v}<span class="a-mass"><i style="width:${100*n}%"></i></span>`,c+' a-tall');
  const grid=(n,rows)=>`<div class="a-heat" style="--cols:${n}">${rows.flat().join('')}</div>`;
  const mix=(n)=>`<div class="a-stack" aria-hidden="true"><i style="width:${100*n}%"></i><i style="width:${100*(1-n)}%"></i></div>`;
  const range=(key,name,min,max,step=1)=>`<label class="a-rng">${name}<input type="range" data-a="${key}" min="${min}" max="${max}" step="${step}" aria-label="${name}"><output></output></label>`;
  const choices=(k,title,items)=>`<div class="a-select" role="group" aria-label="${title}"><span>${title}</span><div class="a-set">${items.map((s,i)=>`<button type="button" data-a="${k}" data-n="${i}">${s}</button>`).join('')}</div></div>`;
  const diagram=(key,func)=>labs[key]=(el,lang)=>{
    const tr=(zh,en)=>lang==='en'?en:zh;
    const [title,init,controls,draw,hint,custom]=func(tr);
    const n=key[0]==='T'?Number(key.slice(1)):key;
    const state={...init};
    el.classList.add('labA');
    el.innerHTML=`<section aria-label="${title}"><h4 class="a-title"><span>${tr('图','Fig.')} ${n}.1</span>${title}</h4><div class="a-frame"><div class="a-head">${controls}<button type="button" class="a-reset">${tr('复位','Reset')}</button></div><div class="a-body"></div><div class="a-hint">${hint}</div></div></section>`;
    const body=el.querySelector('.a-body');
    function paint(){
      const focus=body.contains(el.getRootNode().activeElement)?el.getRootNode().activeElement:null;
      body.innerHTML=draw(state);
      el.querySelectorAll('button[data-a]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.n===state[b.dataset.a])));
      el.querySelectorAll('input[data-a]').forEach(b=>{if(key==='T37'&&['x','y'].includes(b.dataset.a))b.max=state.img?35:7;b.value=state[b.dataset.a];b.nextElementSibling.value=b.value});
      if(custom)custom(body,state,paint);
      if(focus && focus.dataset.a)body.querySelector(`[data-a="${focus.dataset.a}"][data-n="${focus.dataset.n}"]`)?.focus({preventScroll:true});
    }
    el.oninput=e=>{const k=e.target.dataset.a;if(k){state[k]=+e.target.value;paint()}};
    el.onclick=e=>{const b=e.target.closest('button');if(!b)return;if(b.classList.contains('a-reset'))Object.assign(state,init);else if(b.dataset.a)state[b.dataset.a]=+b.dataset.n;else return;paint()};
    paint();
  };
  // Forward and reverse paths in a scalar graph. Detached values remain in the forward graph.
  diagram('T04',t=>[
    t('同一个输出，两条反向路径','One output, two gradient paths'),
    {w:2,d:0,p:1},
    range('w','w',-3,4)+choices('d',t('第二支','Branch B'),['3w','3 × detach(w)'])+choices('p',t('方向','Pass'),[t('前向','Forward'),t('反向','Backward')]),
    ({w,d,p})=>{
      const u=w*w,v=3*w,L=u+v,g=2*w+(d?0:3);
      const box=(x,y,w,s,alt=false)=>`<rect x="${x-w/2}" y="${y-21}" width="${w}" height="42" fill="${alt?'#403965':'#22464f'}" stroke="${alt?'#b8a4ff':'#86e4c7'}" rx="5"/><text x="${x}" y="${y+5}">${s}</text>`;
      const arrow=(x,y,dir)=>`<path d="M-5 -4 L3 0 L-5 4Z" fill="#86e4c7" transform="translate(${x} ${y}) rotate(${dir+(p?180:0)})"/>`;
      return `<svg viewBox="0 0 400 225" style="max-width:490px" role="img" aria-label="w = ${w}, u = ${u}, v = ${v}, L = ${L}, dL/dw = ${g}">
      <path d="M185 38 L92 91 M92 131 L185 188" fill="none" stroke="#86e4c7" stroke-width="2"/>
      <path d="M215 38 L308 91" fill="none" stroke="${p&&d?'#ffbe81':'#b8a4ff'}" stroke-width="2" ${p&&d?'stroke-dasharray="5 4"':''}/>
      <path d="M308 131 L215 188" fill="none" stroke="#b8a4ff" stroke-width="2"/>
      ${arrow(134,67,150)}${arrow(134,157,31)}${p&&d?'<text x="267" y="71" style="fill:#ffbe81">×</text>':arrow(266,67,30)}${arrow(266,157,149)}
      ${box(200,23,130,'w = '+fmt(w))}${box(92,111,162,`u = w² = ${u}`)}${box(308,111,162,`v = 3w = ${fmt(v)}`,true)}
      ${box(200,201,160,'L = u + v = '+fmt(L))}
      <text x="67" y="56">${p?'× '+fmt(2*w):'A'}</text><text x="333" y="56">${p?'× '+(d?0:3):'B'}</text>
      <text x="60" y="172">${p?'× 1':''}</text><text x="340" y="172">${p?'× 1':''}</text></svg>`+
      result(p?`dL/dw = ${fmt(2*w)} + ${d?0:3} = ${fmt(g)}`:`L = ${u} + (${fmt(v)}) = ${fmt(L)}`,
      d?t('分离后仍读取第二支的数值。反传在该支的入口停止。','The second value still enters the sum. Detaching stops the gradient at the entrance to that branch.'):t('两条路径都使用同一个参数。反向箭头旁的乘数给出每条边的局部导数。','Both paths use the same parameter. In the backward pass each arrow carries a local derivative.'));
    },t('第 4.1 节。固定 w，再比较两种写法的输出与梯度。','Section 4.1. Hold w fixed and compare the two outputs and gradients.')
  ]);
  diagram('T05',t=>[
    t('残差项与分支梯度相加','Adding the shortcut and branch gradients'),
    {f:1,p:0},
    choices('f',t('分支 F(x)','Branch F(x)'),['−x','0 · x','x'])+choices('p',t('相加后','After the sum'),[t('保留','Identity'),'ReLU']),
    ({f,p})=>{
      const x=[-2,3],g=[4,5],a=f-1;
      const z=x.map(v=>v*(1+a)),r=z.map((v,i)=>p&&v<=0?0:g[i]);
      const dx=r.map(v=>v*(1+a));
      const strip=(name,vs,cls='')=>[lab(name),...vs.map(v=>cell(fmt(v),cls))];
      return `<div class="a-pairs"><div>${sub(t('前向 · 两个通道','Forward · two channels'))}${grid(3,[
      strip('x',x),strip('+ F(x)',x.map(v=>v*a),'a-cool'),strip('= z',z),strip(p?'ReLU(z)':'y',p?z.map(v=>Math.max(0,v)):z,'a-sel')])}</div>
      <div>${sub(t('反向 · 两路贡献','Backward · two paths'))}${grid(3,[strip('g',g),strip(t('直连','Direct'),r),strip(t('+ 分支','+ Branch'),r.map(v=>a*v),'a-cool'),strip('= ∂L/∂x',dx,'a-sel')])}</div></div>`+
      result(`∂L/∂x = (${dx.map(v=>fmt(v)).join(', ')})`,
      p?t('本图按 PyTorch 约定，ReLU 在零处导数取零。反传梯度先过门，再分到两路。','Here ReLU uses derivative zero at zero, as in PyTorch. The incoming gradient passes through the gate before it splits.'):
      (f===0?t('直连仍传回 (4, 5)，但分支传回 (−4, −5)，两者抵消。','The shortcut still carries (4, 5), but the branch adds (−4, −5), cancelling it.'):t('零分支保留直连的全部梯度。换成恒等分支，两路添加相同的量。','A zero branch preserves the shortcut gradient. An identity branch adds an equal contribution.')));
    },t('第 5.3 节。输入固定为 (−2, 3)，输出梯度固定为 (4, 5)。框线标记最终结果。','Section 5.3. The input is (−2, 3) and the upstream gradient is (4, 5). Outlined cells show the results.')
  ]);
  // Row sums, value leakage and denominator leakage must be checked separately.
  const dot=(x,y)=>x.reduce((acc,v,i)=>acc+v*y[i],0);
  const weights=(mass,mask,early)=>{
    const z=mass.reduce((a,v,i)=>a+((!early||mask[i])?v:0),0);
    return mass.map((v,i)=>mask[i]&&z?v/z:0);
  };
  const prob=n=>(n===1/3?'1/3':n===.25?'1/4':n===.5?'1/2':fmt(n,3));
  diagram('T13',t=>[
    t('因果掩码改变了哪一个分母','Which denominator does the causal mask change?'),
    {r:1,v:4,m:2},
    choices('r',t('查询行','Query'),['1','2','3'])+range('v','v₃',-2,10)+
    choices('m',t('遮挡','Mask'),[t('不遮挡','None'),t('归一化后','After softmax'),t('归一化前','Before softmax')]),
    ({r,v,m})=>{
      const V=[2,6,v],get=(i,j)=>weights([1,1,i===2?2:1],seq(3).map(k=>j===0||k<=i),j===2);
      const A=seq(3).map(i=>get(i,m)),vals=A.map(a=>dot(a,V));
      const cells=(i,a)=>a.map((z,k)=>bar(z,prob(z),(i===r?'a-sel ':'')+(k>i&&m?'a-ghost':'')));
      return sub(t('左侧为权重。最右列是这一行的加权和。','Weights appear at left, with each weighted sum in the last column.'))+
      grid(5,[[lab(''),...['k₁','k₂','k₃',t('输出','Output')].map(x=>lab(x,true))],
      ...A.map((a,i)=>[lab('q'+['₁','₂','₃'][i]),...cells(i,a),cell(fmt(vals[i],3),'a-cool '+(i===r?'a-sel':''))])])+
      result(`${A[r].map((p,k)=>prob(p)+' × '+(V[k]<0?'('+fmt(V[k])+')':V[k])).join(' + ')} ≈ ${fmt(vals[r])}`,t('同一行在三种次序下的结果依次为','The same row with no mask, late masking and early masking gives')+' '+seq(3).map(j=>fmt(dot(get(r,j),V))).join(' / ')+'.',m<2&&r<2);
    },
    t('第 13.2、13.7 节。固定第二行，把第三个值从 4 改为 10。不遮挡时输出从 4 变为 6，先遮挡时始终为 4。斜纹格为不可见位置。','Sections 13.2 and 13.7. For query two, move the last value from 4 to 10. With no mask the output changes from 4 to 6. Masking first keeps it at 4. Hatching marks hidden positions.')
  ]);
  diagram('Q15',t=>[
    t('分别检查被遮住的键和值','Test the hidden key and value separately'),
    {v:99,k:0,m:0},
    range('v','v₃',0,120)+range('k',t('第三项分数','Third score'),-5,5)+
    choices('m',t('可见列','Visible columns'),['1, 2',t('删去第三列','Drop column 3'),t('全部遮挡','Block all'),t('全部可见','Allow all')]),
    ({v,k,m})=>{
      const V=[2,6,v],e=[1,1,m===1?0:Math.exp(k)],mask=[m!==2,m!==2,m===3];
      const a=weights(e,mask,true),b=weights(e,mask,false);
      const item=(x,i,render)=>m===1&&i===2?cell('—','a-ghost'):render(x,i);
      const r=(label,x,plain=false)=>[lab(label),...x.map((n,i)=>item(n,i,(z,j)=>plain?cell(fmt(z,2),mask[j]?'':'a-ghost'):bar(z,prob(z),mask[j]?'':'a-ghost')))];
      return grid(4,[[lab(''),...['1','2','3'].map(n=>lab(n,true))],r(t('指数','Exp'),e,true),r(t('值','Values'),V,true),r(t('先遮挡','Early'),a),r(t('后清零','Late'),b)])+
      '<div style="margin-top:12px">'+row([['A',a],['B',b]].map(([id,x])=>val(id+' · Σ = '+fmt(x.reduce((l,r)=>l+r),3)+' → '+fmt(dot(x,V)))).join(''))+'</div>'+
      result(t('A 先遮挡','A · Mask first')+' = '+fmt(dot(a,V))+'　 '+t('B 后清零','B · Zero last')+' = '+fmt(dot(b,V)),
      [t('两种次序都忽略第三个值。改变第三项分数，只有 B 的分母仍受影响。','Both orders ignore the third value. Changing its score reveals that it still enters the denominator of B.'),
      t('第三列已删除，剩余两列的分母都是 2。','Dropping the third column leaves a denominator of 2 in both methods.'),
      t('整行无可见键。A 先标记空行，再清零该行全部权重。直接对三个负无穷做归一化会遇到未定义的减法。','With no visible keys, A marks the empty row before clearing all weights. Normalizing three negative infinities directly would subtract negative infinity from itself.'),
      t('第三列现在可见。键和值都可以改变输出。','Column three is visible. Its key and value can both affect the result.')][m],m===0);
    },
    t('Q15。固定前两个分数为零，关闭丢弃。Σ 表示系数之和。第三个分数也为零时，先遮挡得到 4，后清零得到 8/3。','Q15. The first two scores are zero and dropout is off. Σ denotes the coefficient sum. With a third score of zero, masking first gives 4 and zeroing last gives 8/3.')
  ]);
  diagram('T24',t=>[
    t('冻结主路，沿旁路加入低秩更新','A low-rank update alongside a frozen projection'),
    {alpha:2,m:0},
    range('alpha','α',0,8)+choices('m',t('计算路径','Evaluation'),[t('双路','Separate'),t('合并','Merged')]),
    ({alpha,m})=>{
      const s=alpha/2,delta=2*s;
      const box=(x,y,w,name,desc,color)=>`<rect x="${x}" y="${y}" width="${w}" height="56" rx="6" fill="var(--a${color})" stroke="#8986b5"/><text x="${x+w/2}" y="${y+22}">${name}</text><text class="a-note" x="${x+w/2}" y="${y+43}">${desc}</text>`;
      const top=box(101,4,198,'x = (1, 1, 0)',t('输入','Input'),'m');
      const plus=box(112,265,176,'y = '+(10+delta),t('输出','Output'),'h');
      const arrow=(x,y)=>`<path d="M${x-5} ${y-8} l5 8 5 -8" fill="none" stroke="#8986b5" stroke-width="2"/>`;
      const paths=`<path d="M200 60 v14 H81 V134 M200 74 H305 V89 M305 145 V164 M81 190 V242 H305 V220 M200 242 v23" fill="none" stroke="#8986b5" stroke-width="2"/>${arrow(81,134)}${arrow(305,89)}${arrow(305,164)}${arrow(200,265)}`;
      return `<svg viewBox="0 0 400 326" style="max-width:490px" role="img" aria-label="x = (1,1,0), W = (10,0,1), B = (1,1), y = ${10+delta}">${top}${m?`<path d="M200 60 V266" stroke="#8986b5" stroke-width="2"/>${arrow(200,132)}${arrow(200,265)}${box(65,132,270,`(${10+s}, ${s}, 1)`,t('合并后的 W + sBA','Merged W + sBA'),'p')}`:
      paths+box(6,134,150,'W · xᵀ = 10',t('冻结的权重','Frozen weights'),'m')+
      box(215,89,180,'A · xᵀ = (1,1)ᵀ',t('降到 2 维','Down to 2'),'p')+
      box(215,164,180,'s · 2 = '+delta,'B = (1, 1)','p')+
      '<circle cx="200" cy="242" r="14" fill="#302e54" stroke="#8986b5"/><text x="200" y="247">+</text>'}${plus}</svg>`+
      result(`s = ${alpha}/2 = ${s}　 y = 10 + ${delta} = ${10+delta}`,
      t('A 取输入的前两维。B 把这两个分量相加。合并权重时，第一项和第二项各增加 s。','A selects the first two input coordinates and B adds them. Merging increases the first and second weights by s each.'));
    },
    t('第 24.2 节的缩放算例。固定秩 2，W = (10, 0, 1)，无偏置、无丢弃。α 从 2 改为 6，只有增量变为三倍。','Scaling example from Section 24.2. Rank 2, W = (10, 0, 1), no bias or dropout. Increasing α from 2 to 6 triples only the update.')
  ]);
  diagram('T31',t=>[
    t('移动卷积核，追踪亮度台阶','Slide a kernel across a brightness step'),
    {x:1,y:0,r:0,b:0},
    choices('x',t('起始列','First column'),['1','2','3'])+choices('y',t('起始行','First row'),['1','2'])+
    choices('r',t('卷积核','Kernel'),['0°','180°'])+choices('b',t('亮度','Offset'),['+0','+10']),
    ({x,y,r,b})=>{
      const scene=[0,0,3,3].map(v=>v+10*b),sign=r?-1:1;
      const pair=[-sign,sign],response=seq(3).map(i=>2*sign*(scene[i+1]-scene[i]));
      const area=grid(4,seq(3).map(i=>scene.map((n,j)=>cell(n,(j<2?'a-cool ':'')+((i===y||i===y+1)&&(j===x||j===x+1)?'a-sel':'')))));
      const kernel=grid(2,seq(2).map(()=>pair.map(i=>cell(fmt(i),i>0?'':'a-cool'))));
      const out=grid(3,seq(2).map(i=>response.map((z,j)=>cell(fmt(z),i===y&&j===x?'a-hot a-sel':''))));
      return `<div class="a-layer"><div>${sub(t('灰度图 3 × 4','Image 3 × 4'))}${area}</div><div>${sub(t('核 2 × 2','Kernel 2 × 2'))}${kernel}</div><div>${sub(t('输出 2 × 3','Output 2 × 3'))}${out}</div></div>`+
      result(`2 × (${scene[x]} × (${fmt(-sign)}) + ${scene[x+1]} × (${fmt(sign)})) = ${fmt(response[x])}`,
      response[x]===0?t('窗口只覆盖一种亮度。每行的两个乘积正好抵消。','This window covers a uniform region. The two products in each row cancel.'):
      t('窗口越过分界线。两行各贡献 ','This window crosses the edge. Each row contributes ')+fmt(response[x]/2)+'.');
    },
    t('第 31.1 节。互相关使用步幅 1，无填充。两边同时增亮并不改变局部差值，翻转非对称的核会改变响应符号。','Section 31.1. Cross-correlation uses stride one without padding. A uniform offset preserves local differences. Flipping this asymmetric kernel changes the sign.')
  ]);
  diagram('T42',t=>[
    t('第 129 个分数如何改变前 128 项','How score 129 changes the other 128 terms'),
    {s:5,m:0},
    range('s',t('最后的分数','Last score'),-4,9)+choices('m',t('重标范围','Rescale'),[t('分子和分母','Both sums'),t('仅分母','Denominator only')]),
    ({s,m})=>{
      const max=Math.max(0,s),r=Math.exp(-max),last=Math.exp(s-max),z=128*r+last,a=128*(m?1:r)+last;
      return `<div class="a-stat"><div>${sub(t('首块 · 128 个零分数','First tile · 128 zero scores'))}
      <div class="a-pixels" style="margin:8px 0" aria-hidden="true">${('<b style="background:rgba(134,228,199,'+(.12+.88*r)+')"></b>').repeat(128)}</div>
      ${val('r = '+fmt(r,6))}</div>
      <div>${sub(t('归一化后的权重份额','Normalized probability mass'))}<div style="margin:8px 0">${mix(128*r/z)}</div>
      ${row(`<span class="a-key">1–128 · ${fmt(128*r/z,4)}</span><span class="a-key alt">129 · ${fmt(last/z,4)}</span>`)}</div></div>`+
      '<div style="margin-top:12px">'+grid(4,[
      [lab(''),...([t('原有项','Old mass'),t('新项','New term'),t('合计','Total')]).map(x=>lab(x,true))],
      [lab('L'),cell(fmt(128*r,4)),cell(fmt(last,4),'a-cool'),cell(fmt(z,4))],
      [lab('A'),cell(fmt(128*(m?1:r),4),m?'a-hot':''),cell(fmt(last,4),'a-cool'),cell(fmt(a,4))]])+'</div>'+
      result(`A / L ≈ ${fmt(a/z,5)}`,m&&s>0?t('输出大于 1，尽管每个值都等于 1。旧分子沿用了原来的尺度。','The output exceeds one even though every value is one. The old numerator retained its original scale.'):
      s<=0?t('最后一项没有抬高最大值，重标因子为 1。此时遗漏重标也不改变输出。','The maximum did not increase. The scale factor is one, so omitting it makes no difference.'):
      t('每个值都为 1，分子与分母应始终相等。','Every value equals one, so the numerator must always equal the denominator.'),m&&s>0);
    },
    t('第 42.3 节。每个方块对应一项旧分数，颜色随重标因子变化。首块最大值为零。图中比较一次分块更新，没有测量显存流量。','Section 42.3. Each tile cell represents an old score. Its shade follows the scale factor. The first maximum is zero. This is one tiled update, with no memory traffic measurement.')
  ]);
  // FP32 frames at steps 0…16, made with the approved diffuse() and a seed of 7.
  const frames = {8:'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',36:'AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIA/AACAPwAAgL8AAIC/AACAvwAAgD8AAIA/AACAvwAAgL8AAIC/AACAPwAAgD8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIA/AACAPwAAgL8AAIC/AACAvwAAgD8AAIA/AACAvwAAgL8AAIC/AACAPwAAgD8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAvwAAgL8AAIC/AACAPwAAgD8AAIC/AACAvwAAgL8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAPwAAgD8AAIC/AACAvwAAgL8AAIA/AACAPwAAgL8AAIC/AACAvwAAgD8AAIA/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIA/AACAPwAAgL8AAIC/AACAvwAAgD8AAIA/AACAvwAAgL8AAIC/AACAPwAAgD8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIA/AACAPwAAgL8AAIC/AACAvwAAgD8AAIA/AACAvwAAgL8AAIC/AACAPwAAgD8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIA/AACAPwAAgD8AAIC/AACAvwAAgD8AAIA/AACAPwAAgL8AAIC/AACAPwAAgD8AAIA/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAPwAAgD8AAIA/AACAvwAAgL8AAIA/AACAPwAAgD8AAIC/AACAvwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgL8AAIC/AACAPwAAgD8AAIA/AACAvwAAgL8AAIA/AACAPwAAgD8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIC/AACAPwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIC/AACAvwAAgL8AAIA/AACAPwAAgD8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIC/AACAPwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/FW+hv8qtN7/hHvy+rPbBv5kXeL/WU0S/Vi+Xv3ukpb8Gy/W+JSSRv3nftL/e04y/5toTv38N4r6SmEq/9FPQvmwVzb/iEIW/wOAGva5ghb8JQU6/vG8Lv8wE3L7J9Zu/p/B8v4mgfb/QbNq/3j+Gvxh+6L89zBe/Sj2+vwxTwL9GiW6/Salnv3wCUb8IoAg+u8vuvstfmL/46KG/aCiVv++ywr8w5KC+9G4kvo35rr/2dYG/G86AvwSaK7/jM0e/wV95v11Xgb/NoWa/PnaIv9wjDsBGMq+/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'}, cache={};
  function sample(size){
    if(cache[size])return cache[size];
    const bytes=Uint8Array.from(atob(frames[size]),c=>c.charCodeAt(0)),data=new DataView(bytes.buffer);
    return cache[size]=Float32Array.from(seq(bytes.length/4),i=>data.getFloat32(i*4,true));
  }
  function paintFrames(body,state,refresh){
    const w=state.img?36:8,data=sample(w);
    body.querySelectorAll('canvas').forEach(canvas=>{
      const step=+canvas.dataset.t,width=canvas.hasAttribute('data-field')?w*12:w;
      canvas.width=canvas.height=width;
      const ctx=canvas.getContext('2d');
      const scale=width/w;
      for(let y=0;y<w;y++)for(let x=0;x<w;x++){
        const val=data[(step*w+y)*w+x],c=Math.max(0,Math.min(255,Math.round((val+1)*127.5)));
        ctx.fillStyle=`rgb(${c},${c},${c})`;
        ctx.fillRect(x*scale,y*scale,scale,scale);
      }
      if(!canvas.hasAttribute('data-field'))return;
      const markX=state.x*scale,markY=state.y*scale;
      ctx.lineWidth=w===36?3:1;
      ctx.strokeStyle='#ef8727';ctx.strokeRect(markX-1,markY-1,scale+2,scale+2);
      canvas.onclick=e=>{
        const b=canvas.getBoundingClientRect();
        const get=f=>Math.max(0,Math.min(w-1,Math.floor(f*w)));
        state.x=get((e.clientX-b.x)/b.width);
        state.y=get((e.clientY-b.y)/b.height);
        refresh();
      };
    });
  }
  diagram('T37',t=>[
    t('同一条前向轨迹中的十六次加噪','Sixteen noise steps along one forward trajectory'),
    {step:4,img:0,x:3,y:3},
    choices('img',t('亮纹','Pattern'),[t('条纹 8 × 8','Stripe 8 × 8'),t('茶杯 36 × 36','Cup 36 × 36')])+range('step',t('步数 t','Step t'),0,16)+range('x','x',0,7)+range('y','y',0,7),
    state=>{
      const {step,img}=state,size=img?36:8;
      state.x=Math.min(size-1,state.x);state.y=Math.min(size-1,state.y);
      const traj=sample(size),at=i=>traj[(i*size+state.y)*size+state.x];
      const a=.8**step,c=Math.sqrt(a),x=at(step),noise=x-at(0)*c;
      const caption=t('第 ','Step ')+step+(t(' 步，像素',' at pixel'))+` (${state.x}, ${state.y}) = ${fmt(x)}`;
      return `<div class="a-films">${[0,2,4,8,16].map(v=>`<button type="button" data-a="step" data-n="${v}" aria-label="${t('步数','Step')} ${v}"><canvas aria-hidden="true" data-t="${v}"></canvas>t = ${v}</button>`).join('')}</div>
      <div class="a-current"><canvas data-field data-t="${step}" role="img" aria-label="${caption}"></canvas>
      <div>${sub(t('像素位置（从零计起）','Pixel position (zero-based)'))}
      <div style="margin:9px 0">${val('(' + state.x + ', ' + state.y + ')')}</div>
      ${row(`<span class="a-key">Aₜ = ${fmt(a)}</span><span class="a-key alt">1 − Aₜ = ${fmt(1-a)}</span>`)}
      ${mix(a)}
      ${sub(t('信号系数的平方与累计噪声方差','Squared signal coefficient and cumulative noise variance'))}
      ${val('√Aₜ = '+fmt(c,5))}</div></div>`+
      result(`x(${step}) ≈ ${fmt(c,5)} × (${fmt(at(0))}) ${noise<0?'−':'+'} ${fmt(Math.abs(noise),5)} ≈ ${fmt(x,5)}`,
      t('大图可点选像素。橙框标出观察位置。等式第二项是此前所有噪声的合计贡献。','Select a pixel on the larger image or use the sliders. The orange outline marks the probe. The second term is the accumulated contribution of all noise increments.')+
      (Math.abs(x)>1?t(' 当前值超出显示范围，下一步仍使用原数值。',' The pixel lies outside the display range. The next update still uses the unclipped value.'):''));
    },
    t('第 37.1 节。条纹为书中输入，茶杯用同一程序另算。每条轨迹只在开始设随机种子 7，β = 0.2，两种图案的原像素均为 −1 或 1。仅显示时截到 [−1, 1]。','Section 37.1. The stripe uses the book input. The cup runs the same calculation on a second pattern. Both start with pixels of −1 or 1. Each trajectory sets seed 7 once and uses β = 0.2. Clipping to [−1, 1] affects display only.'),
    paintFrames
  ]);
  Object.assign(registry,labs);
})();

/* Independent interactive views of the approved bilingual book.
   All source data and captions are local. No run-time network or library dependencies. */
;(() => {
  "use strict";
  const labs = {};
  const fmt = (n, places = 3) => String(+n.toFixed(places));
  const grid = (cols, cells) => `<div class="qb-grid" style="--qb-cols:${cols}">${cells.join('')}</div>`;
  const cell = (value, kind='') => `<span class="qb-cell qb-${kind}">${value}</span>`;
  const line = html => `<div class="qb-line">${html}</div>`;
  const note = html => `<div class="qb-note">${html}</div>`;
  const stats = entries => `<div class="qb-counts">${entries.map(([name,val])=>`<div class="qb-reading">${name}<b>${val}</b></div>`).join('')}</div>`;
  const key = entries => `<div class="qb-key">${entries.map(([name,kind])=>`<span><i class="qb-${kind}"></i>${name}</span>`).join('')}</div>`;
  const range = (name,title,lo,hi,step=1) => `<label class="qb-slide"><span>${title}</span><input data-range="${name}" aria-label="${title}" type="range" min="${lo}" max="${hi}" step="${step}"><output></output></label>`;
  const group = (name,title,items) => `<div class="qb-group" role="group" aria-label="${title}"><span>${title}</span>${items.map((x,i)=>`<button type="button" data-bkey="${name}" data-n="${i}">${x}</button>`).join('')}</div>`;
  // Redraw only the plot, never replace an actively dragged slider.
  function lab(id,initial,create) {
    labs[id]=(el,lang)=>{
      const t=(zh,en)=>lang==='zh'?zh:en;
      const cfg=create(t);
      const s={...initial};
      el.innerHTML=`<div class="qbLab" data-qb="${id}" role="group" aria-label="${cfg.title}">
        <div class="qb-top"><div class="qb-title">${cfg.title}</div><button type="button" class="qb-reset">↺ ${t('复位','Reset')}</button></div>
        <div class="qb-controls"></div><div class="qb-body" aria-live="polite" aria-atomic="true"></div>
        <div class="qb-caption">${cfg.caption}</div></div>`;
      const root=el.firstElementChild;
      const controls=root.querySelector('.qb-controls'),body=root.querySelector('.qb-body');
      let template=null;
      function draw(){
        const html=cfg.controls(s);
        if(html!==template){controls.innerHTML=html;template=html}
        controls.querySelectorAll('input').forEach(input=>{
          input.value=s[input.dataset.range];
          input.nextElementSibling.value=input.value;
        });
        body.innerHTML=cfg.plot(s);
        root.querySelectorAll('[data-bkey]').forEach(b=>b.setAttribute('aria-pressed',s[b.dataset.bkey]===+b.dataset.n));
      }
      root.addEventListener('click',ev=>{
        const btn=ev.target.closest('button');
        if(!btn)return;
        const {bkey,n}=btn.dataset;
        if(btn.classList.contains('qb-reset'))Object.assign(s,initial);
        else if(bkey) s[bkey]=+n;
        else return;
        draw();
        if(bkey && !btn.isConnected)root.querySelector(`[data-bkey="${bkey}"][data-n="${n}"]`)?.focus({preventScroll:true});
      });
      root.addEventListener('input',ev=>{
        if(ev.target.dataset.range){s[ev.target.dataset.range]=Number(ev.target.value);draw()}
      });
      draw();
    };
  }

  // T34 · synthetic, 160-sample hop and 400-sample window at 16 kHz.
  lab('T34',{offset:0,gap:0},t=>({
    title:t('窗口 3 落在哪一帧？','Where does audio window 3 land?'),
    controls:()=>group('gap',t('帧 F1','Frame F1'),[t('保留','Present'),t('移除','Missing')])+range('offset',t('音频偏移 (ms)','Audio offset (ms)'),-30,65),
    plot({offset,gap}){
      const l=30+offset,r=l+25;
      const h=[0,40,80].map((a,i)=>i===1&&gap?0:Math.max(0,Math.min(r,a+40)-Math.max(l,a)));
      const valid=h.reduce((a,b)=>a+b,0);
      return `<div class="qb-flow"><b>${t('视频帧','Video frames')}</b><span class="qb-muted">25 fps</span></div>
        <div class="qb-time-scale"><span>0</span><span>40</span><span>80</span><span>120 ms</span></div>
        <div class="qb-track">${h.map((n,i)=>`<span class="${i===1&&gap?'qb-gap':''}" style="flex:1">${i===1&&gap?t('缺失','Absent'):'F'+i}</span>`).join('')}</div>
        <div class="qb-track"><span class="qb-window" style="left:${l/1.2}%;width:${25/1.2}%"><b>25 ms</b></span>${[40,80].map(a=>`<span class="qb-bound" style="left:${a/1.2}%"></span>`).join('')}</div>
        <div class="qb-mid qb-hot qb-num">[${l}, ${r}) ms</div>${line(t('与各帧重叠的时长','Overlap by frame'))}`+
        grid(4,[...h.map((n,i)=>cell(`<small>F${i}</small>${i===1&&gap?'—':n+' ms'}`,n?'on':'hatch')),cell(`<small>${t('无对应帧','Missing')}</small>${25-valid} ms`,'warm')])+
        note(`${t('覆盖率','Coverage')} <b>${valid}/25 = ${4*valid}%</b> · ${valid?t('按有效时长归一化的权重','Weights over observed time')+' ('+h.map(n=>fmt(n/valid)).join(', ')+')':t('无交集，返回无效标记。','No overlap. Return an invalidity flag.')}`);
    },
    caption:t('按窗口内均匀分布计算。移除中间帧，再把音频推迟 10 毫秒，观察覆盖率。','Assume a uniform feature within the window. Remove the middle frame and delay audio by 10 ms. Check the coverage.')
  }));
  // Q22 · QKᵀ=0, V=I₅. Each entry of the output is a weight.
  lab('Q22',{mode:1,block:0},t=>({
    title:t('因果掩码从哪一列开始？','Where does the causal mask start?'),
    controls:()=>group('mode',t('可见范围','Visibility'),[t('左上','Upper left'),t('缓存末尾','Cache tail'),t('取交集','Intersection')])+group('block',t('首行','First row'),[t('不变','Keep'),t('全遮','Block all')]),
    plot({mode,block}){
      const n=[0,1].map(i=>block&&i===0?0:i+(mode===1?4:1));
      return `<div class="qb-flow"><span class="qb-num">${['j ≤ i','j ≤ i + 3','(j ≤ i) ∩ (j ≤ i + 3)'][mode]}</span><span class="qb-muted">V = I₅</span></div>
        <div class="qb-grid qb-mask qb-num"><span></span>${[0,1,2,3,4].map(i=>`<span>K${i}</span>`).join('')}
        ${n.map((count,i)=>`<span>Q${i}</span>`+[0,1,2,3,4].map(j=>cell(j<count?(count===1?'1':'1/'+count):'×',j<count?'on':'hatch')).join('')).join('')}</div>`+
        line(t('上下文向量，按值通道排序','Context vectors in value-channel order'))+
        n.map((count,i)=>`<div class="qb-num">Y${i} = [${[0,1,2,3,4].map(j=>j<count?fmt(1/count):0).join(', ')}]</div>`).join('')+
        note(t('两行可见列数','Visible columns per row')+` <b>${n.join(' / ')}</b> · ${block?t('全遮行直接置零。','The blocked row is zeroed explicitly.'):mode===2?t('取交集后，较窄的左上限制仍然有效。','The stricter upper-left restriction survives the intersection.'):mode===1?t('两个查询对应缓存下标 3 和 4。','The two queries are at cache indices 3 and 4.'):t('内置条件从局部下标 0 开始。','The built-in rule starts at local index 0.')}`);
    },
    caption:t('点积均为零，可见位置等权。叉号表示该键被排除。这里只计算可见范围，不测后端速度。','All dot products are zero, so visible keys share the mass equally. A cross excludes a key. This calculation gives no backend timings.')
  }));

  // Q34 · first pair belongs to the row, two others to the column.
  function compass(angle,base){
    const x=40*Math.cos(angle),y=-40*Math.sin(angle);
    return `<svg viewBox="-50 -50 100 100" aria-hidden="true" fill="none" stroke="currentColor">
      <circle r="40" opacity=".32"/><path d="M-46 0H46 M0-46V46" opacity=".32"/>
      <path d="M0 0L${40*Math.cos(base)} ${-40*Math.sin(base)}" stroke-width="2.5" opacity=".4" stroke-dasharray="3 3"/>
      <path d="M25 0A25 25 0 0 0 ${25*Math.cos(angle)} ${-25*Math.sin(angle)}" opacity=".55" stroke-width="2"/>
      <path d="M0 0L${x} ${y}" stroke-width="2.4"/><circle cx="${x}" cy="${y}" r="3.7" fill="currentColor"/><circle r="2" fill="currentColor"/>
      </svg>`;
  }
  lab('Q34',{pos:6,source:0},t=>({
    title:t('六个通道，三个独立旋转平面','Six channels in three rotation planes'),
    controls:()=>group('source',t('输入','Input'),[t('查询 (1, 0)','Query (1, 0)'),t('键 (2, 0)','Key (2, 0)')]),
    plot({pos,source}){
      const row=Math.floor(pos/4),col=pos%4,a=1+source;
      const ang=[row,col,col*.01],base=[1,2,.02];
      const desc=[t('行','Row'),t('列','Column')+' · 1',t('列','Column')+' · 2'];
      return `<div class="qb-picker-wrap"><div class="qb-axis-picker" role="group" aria-label="${t('选择坐标','Pick a coordinate')}">
      ${Array.from({length:12},(_,i)=>{
        const r=i>>2,c=i%4;
        return `<button type="button" class="${r===row?'qb-row':c===col?'qb-col':''}" data-bkey="pos" data-n="${i}">(${r},${c})</button>`;
      }).join('')}</div><div><b>${t('选择图块坐标','Select a patch')}</b>
      <div class="qb-muted">${t('虚线标出 (1,2) 的方向。转角单位为弧度。','Dashed lines mark the directions at (1,2). Angles are in radians.')}</div>
      <div class="qb-num">φ = (${ang.map(x=>fmt(x)).join(', ')})</div></div></div>
      <div class="qb-rulers">${ang.map((p,i)=>`<div><b>${desc[i]}</b>${compass(p,base[i])}<div class="qb-num">φ ${fmt(p)}</div><div class="qb-num">(${fmt(a*Math.cos(p),4)}, ${fmt(a*Math.sin(p),4)})</div></div>`).join('')}</div>`+
      note(t('相对 (1,2) 的角度变化','Angle changes from (1,2)')+' <b>('+ang.map((x,i)=>fmt(x-base[i])).join(', ')+')</b>');
    },
    caption:t('底数 10000，行与列分别分 2 和 4 个通道。圆中只示方向，数对保留向量长度。','Base 10000. Row and column receive two and four channels respectively. The circles show direction only. The pairs retain the magnitude.')
  }));

  // Q35 · successful predictions out of 256; first and median warm milliseconds
  // taken from the four approved CPU records, in the manuscript's method order.
  const bench=[
    [[229,.785,.243],[205,2.527,1.017],[30,8.355,8.060]],
    [[186,.588,.215],[116,5.403,1.788],null],
    [[256,.754,.410],[256,1.840,2.135],[158,8.838,7.160]],
    [[172,.344,.246],[180,2.684,.901],[171,10.186,6.331]]
  ];
  lab('Q35',{length:1,metric:0},t=>({
    title:t('找回前一个符号','Recovering the previous symbol'),
    controls:()=>group('length',t('长度','Length'),[64,128,256])+group('metric',t('记录','Measure'),[t('准确率','Accuracy'),t('耗时 (ms)','Time (ms)')]),
    plot({length,metric}){
      const names=[t('正弦','Sine'),t('学习表','Table'),'RoPE','ALiBi'];
      const scale=[1,6,11][length];
      return `<div class="qb-muted">${metric?t('空方块为首次前向，实心圆为随后 30 次的中位数。','Hollow squares mark first calls. Discs mark the median of the next 30.')+' 0–'+scale+' ms':t('虚线为只看当前符号的期望准确率 12.5%。','The dashed line marks 12.5% expected accuracy using just the current symbol.')}</div>`+
      bench.map((byLength,i)=>{
        const d=byLength[length];
        const details=!d?`<div class="qb-hatch"></div><span class="qb-hot">${t('越界','Out of range')}</span>`:
        metric?`<div class="qb-rail" aria-hidden="true"><i class="qb-dot qb-coldmark" style="left:${d[1]/scale*100}%"></i><i class="qb-dot" style="left:${d[2]/scale*100}%"></i></div>
          <span class="qb-num"><span class="qb-hot">${d[1].toFixed(3)}</span> / <span class="qb-ink">${d[2].toFixed(3)}</span></span>`:
          `<div class="qb-meter" aria-hidden="true"><i style="width:${d[0]/256*100}%"></i><span style="left:12.5%" class="qb-marker"></span></div>
           <div><b>${fmt(d[0]/256*100,2)}%</b><div class="qb-num qb-muted">${d[0]}/256</div></div>`;
        return `<div class="qb-bar"> <span>${names[i]}</span>${details}</div>`;
      }).join('')+
      note(length===2?t('学习表没有编号 128 的行，无法给出 256 长度的结果。','The learned table has no row at index 128. It cannot produce a result at length 256.'):
        length===1&&metric?t('旋转的首次读数低于复用中位数。两者相减无法可靠估算建表成本。','The first RoPE call is faster than the warm median. Their difference is not a reliable estimate of table setup cost.'):
        t('每条序列只取最后 32 个位置，8 条序列合计 256 次判断。','Score only the last 32 positions of each sequence, giving 256 decisions across eight sequences.'));
    },
    caption:t('读取正文的单线程 CPU 记录。每种长度只测一个批次，同一个训练种子。切换选项不会重新训练。','Recorded single-thread CPU runs from this problem. One test batch per length and one training seed. Changing the view does not retrain a model.')
  }));

  // Q38 · work in descending score order and scatter back by original ID.
  lab('Q38',{k:0,p:.65,tau:1},t=>({
    title:t('越过阈值的第一项','The first token to reach the threshold'),
    controls:()=>group('k','Top-k',[t('不限制','Off'),1,2,3,4])+range('p','Top-p',.01,1,.01)+range('tau',t('温度','Temperature'),.25,3,.05),
    plot({k,p,tau}){
      const ids=[1,2,0].slice(0,k||3);
      const scores=[1,6,3].map(x=>Math.exp((Math.log(x)-Math.log(6))/tau));
      const total=ids.reduce((a,i)=>a+scores[i],0);
      const kept=[],probs=[0,0,0];
      let sum=0;
      for(const i of ids){
        sum+=scores[i];kept.push(i);
        if(p!==1&&sum + Number.EPSILON*total >= p*total)break;
      }
      for(const i of kept)probs[i]=scores[i]/sum;
      return `<div class="qb-flow"><b>${t('按分数排序','In score order')}</b><span class="qb-hot qb-num">p = ${p.toFixed(2)}</span></div>
      <div class="qb-masses" aria-hidden="true">${ids.map((i,j)=>{
        const width=scores[i]/total*100;
        return `<span class="qb-mass" style="width:${width}%;background:${['#86e4c7','#b8a4ff','#9ab9ff'][j]}">${width>13?'ID '+i:''}</span>`;
      }).join('')}<i class="qb-marker" style="left:${100*p}%"></i></div>`+
      line(t('每项占比与截断决定','Mass and decision for each candidate'))+
      grid(ids.length,ids.map(i=>cell(`<small>ID ${i} · ${kept.includes(i)?t('保留','Keep'):t('排除','Drop')}</small>${fmt(scores[i]/total,4)}`,kept.includes(i)?'on':'hatch')))+
      line(t('按原词号归位并重新归一化','Restore vocabulary order and renormalize'))+
      grid(3,probs.map((v,i)=>cell(`<small>ID ${i}</small>${fmt(v,4)}`,v?'warm':'hatch')))+
      note(`${t('最短前缀','Shortest prefix')} <b>[${kept.join(', ')}]</b> · ${t('累计占比','Cumulative mass')} <b>${fmt(sum/total,4)} ≥ ${p.toFixed(2)}</b>`);
    },
    caption:t('原分数依次为 ln 1、ln 6、ln 3。橙线标出阈值。比较 k 为 2 和 4 的结果，阈值计算发生在截断之后。','The logits are ln 1, ln 6 and ln 3. The orange line marks the threshold. Compare k of 2 and 4. The nucleus uses mass after the top-k cut.')
  }));

  // Q85 · quotas and allocation are distinct. Show one row per layer.
  lab('Q85',{case:0,step:0},t=>({
    title:t('第 100 次访问前后','On the hundredth access'),
    controls:({case:c})=>group('case',t('预算','Budget'),[t('两层 · 8 格','2 layers · 8 slots'),t('四层 · 12 格','4 layers · 12 slots')])+
      group('step',t('步骤','Step'),c?[t('第 99 次','Access 99'),t('第 100 次','Access 100'),t('写入 20、21','Append 20, 21')]:[t('第 99 次','Access 99'),t('先写入','Write'),t('再分配','Rebalance')]),
    plot(s){
      const c=s.case,step=s.step,after=c?step>0:step===2;
      const L=c?4:2,C=c?12:8,allocated=c?(step===2?3:2):2;
      const count=c?[99+(step?1:0),0,step===2?1:0,0]:[step?2:1,98];
      const used=c?[3,0,step===2?1:0,0]:[step===0?3:step===1?4:1,3];
      const quota=count.map((n,i)=>after?1+Math.floor((C-L)*(i===2?0:n)/100):C/L);
      const slots=quota.slice(0,allocated).reduce((a,b)=>a+b,0);
      const valid=used.reduce((a,b)=>a+b,0);
      return key([[t('有效','Occupied'),'on'],[t('已分配未使用','Allocated, empty'),'plain'],[t('未分配','Unallocated'),'hatch']])+
      quota.map((q,i)=>`<div class="qb-line qb-slots"><b>${t('层','Layer')} ${i}</b><span>${count[i]} ${t('次访问',count[i]===1?'access':'accesses')} · ${t('有效 / 配额','Used / quota')} ${used[i]} / ${q}</span></div>`+
      `<div class="qb-slotrow"><span class="qb-num">L${i}</span>`+grid(C,Array.from({length:C},(_,j)=>j>=q?'<span></span>':cell(i===2&&j===0&&used[2]?'21':j<used[i]?'●':'',i>=allocated?'hatch':j<used[i]?'on':'')))+'</div>').join('')+
      stats([[t('有效格','Occupied'),valid],[t('已分配','Allocated'),slots],[t('预算','Budget'),C]])+
      note(c?[
        t('访问都落在第 0 层。六格已分配，另两层尚未申请缓冲区。','Every access has hit layer 0. Six slots are allocated. The last two layers have no buffers.'),
        t('保留四格后，剩余八格全归第 0 层。它仍只写过三格。','After reserving four slots, all eight extra slots go to layer 0. It still holds only three entries.'),
        t('第 2 层的配额为一格。写入返回 False，只有 21 留下。','Layer 2 has one slot. The write returns False and only 21 survives.')
      ][step]:[
        t('每格 8 字节。第 1 层一次写入、97 次读取，第 0 层只写入过一次。','Each slot costs 8 bytes. Layer 1 has one write and 97 reads. Layer 0 has only one write.'),
        t('第 100 次访问先写满最后一格，按旧配额返回 True。这里暂停在重新分配之前。','Access 100 fills the last slot in layer 0. The write fits the old quota and returns True. This view pauses before rebalancing.'),
        t('调整时再淘汰三格。有效数据占 32 字节，已分配的缓冲区却占 56 字节。','Rebalancing evicts three slots. Valid data occupy 32 bytes while the buffers occupy 56 bytes.')
      ][step]);
    },
    caption:t('每层先保留一格，余量按访问次数分配，份额向下取整。每行从左端起画出该层配额，空白处不计入容量。','Reserve one slot per layer, then round down each share of the remainder. Each row starts at the left. Blank space outside a quota adds no capacity.')
  }));

  // Q98 · fixed, approved permutation and the coordinate-only masked decoder.
  lab('Q98',{ratio:.5,delta:0},t=>({
    title:t('将图块放回原坐标','Put each patch back in place'),
    controls:()=>range('ratio',t('遮挡比例','Mask ratio'),0,1,.05)+group('delta',t('可见区预测','Visible prediction'),[t('原值','Original'),'+1']),
    plot({ratio,delta}){
      const p=[2,0,3,1],u=[0,1,2,3].map(i=>p.indexOf(i)),x=[1,3,5,7];
      const m=Math.floor(4*ratio),visible=4-m;
      const hidden=u.map(i=>i>=visible);
      const pred=x.map((v,i)=>hidden[i]?1+Math.floor(i/2)+i%2:v+delta);
      const errors=pred.map((v,i)=>hidden[i]?(v-x[i])**2:0);
      const sum=errors.reduce((a,b)=>a+b,0);
      const loss=m?sum/m:0;
      const patch=(i,v,kind)=>cell(`<small>ID ${i}</small>${v}`,kind);
      const stage=(title,items)=>`<div><div class="qb-line">${title}</div>${grid(2,items)}</div>`;
      return `<div class="qb-reorder">`+
      stage('① '+t('原图','Input'),x.map((v,i)=>patch(i,v,'')))+
      stage('② '+t('乱序编码','Shuffle'),p.map((i,j)=>patch(i,j<visible?x[i]:'×',j<visible?'on':'hatch')))+
      stage('③ '+t('还原与预测','Restore'),pred.map((v,i)=>patch(i,v,hidden[i]?'warm':'on')))+
      `</div>${line('p = (2, 0, 3, 1)　 →　 u = (1, 3, 0, 2)')}
      ${line(t('只有橙色预测的平方误差计入损失','Only squared errors for the orange predictions count'))}`+
      grid(4,errors.map((e,i)=>patch(i,hidden[i]?e:'—',hidden[i]?'warm':'hatch')))+
      note(`${t('遮挡块数','Hidden patches')} <b>${m}</b> · <b>MSE = ${m?`${sum} / ${m} = `:''}${fmt(loss,5)}</b>`);
    },
    caption:t('每个 16 × 16 图块为常量。遮挡位置预测为 1 加行、列下标。改变可见区的预测，检查损失是否变化。','Each 16 × 16 patch is constant. A hidden patch is predicted as one plus its row and column indices. Change visible predictions and check the loss.')
  }));

  // Q100 · one-dimensional cross-section of three-dimensional points (x,0,0).
  lab('Q100',{copy:1,permute:0,transform:0},t=>({
    title:t('重复点会移动质心吗？','Does a duplicate move the centroid?'),
    controls:()=>group('copy',t('副本','Copy'),[t('不添加','Omit'),t('计入','Count'),t('屏蔽','Mask')])+
      group('permute',t('行序','Order'),[t('原顺序','Original'),t('末行移到最前','Last row first')])+
      group('transform',t('坐标','Coordinates'),['x','3x + 5']),
    plot({copy,permute,transform}){
      const a=transform?5:0,b=transform?11:2;
      const points=[{x:a,valid:true,id:'A'},{x:b,valid:true,id:'B'}];
      if(copy)points.push({x:b,valid:copy===1,id:'B′'});
      if(permute)points.unshift(points.pop());
      const xs=points.filter(p=>p.valid).map(p=>p.x);
      const center=xs.reduce((p,q)=>p+q,0)/xs.length;
      const radius=Math.max(...xs.map(x=>Math.abs(x-center)));
      const peak=Math.max(...xs.map(x=>(x-center)/radius));
      const point=(x,label,cls='')=>`<i class="qb-point qb-${cls}" style="left:${x}%" data-mark="${label}"></i>`;
      return `<div class="qb-flow"><b>${t('输入横坐标','Input coordinates')}</b><span class="qb-muted">y = z = 0</span></div>
      <div class="qb-scatter" aria-hidden="true">${point(0,'A · '+a)}${point(100,'B · '+b)}
      ${copy?point(100,'','copy'+(copy===2?' qb-skip':'')):''}${point((center-a)/(b-a)*100,'μ '+fmt(center),'center')}</div>`+
      grid(points.length,points.map(p=>cell(`<small>${p.id} · x = ${p.x}</small>${p.valid?'→ '+fmt((p.x-center)/radius):t('屏蔽','Masked')}`,p.valid?'on':'hatch')))+
      stats([[t('质心 x','Centroid x'),fmt(center,4)],[t('最大半径','Max radius'),fmt(radius,4)],[t('归一化后的最大值','Normalized max'),fmt(peak)]])+
      note(copy===1?t('B 和副本都参与求均值，质心向右偏。归一化后，最右端只到 0.5。','Both B and its copy enter the mean. The centroid moves right. The largest normalized coordinate falls to 0.5.'):
        t('只有 A 和 B 参与计算。把行与有效标记一起换序不会改变最大值。','Only A and B count. Permuting rows and validity flags together preserves the maximum.'));
    },
    caption:t('纵向叠放代表坐标重合。空心圆表示屏蔽。逐点映射只读归一化后的横坐标。','Stacked dots share a coordinate. A hollow circle is masked. The pointwise map reads only the normalized horizontal coordinate.')
  }));
  Object.assign(registry,labs);
})();

/* Calculations from the approved opening sections. No run-time dependencies. */
;(() => {
'use strict'
const labs={}, green='#86e4c7', purple='#b8a4ff', orange='#ffbe81', ink='#ebeafc', gray='#c6c5e3',
      faint='#555276', pale='#393661', mint='#22464f', iris='#403965', peach='#50404c', white='#302e54'
const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i)), add=v=>v.reduce((a,b)=>a+b,0), σ=x=>1/(1+Math.exp(-x))
const num=(x,n=4)=>Number(x.toFixed(n)).toString().replace('-','−')
const text=(x,y,s,c=ink,size=12,anchor='middle',w=500)=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+size+'" font-weight="'+w+'" text-anchor="'+anchor+'">'+s+'</text>'
const line=(x,y,a,b,c=faint,w=1,d='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+d+'"/>'
const box=(x,y,w,h,fill,r=3,stroke='none')=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'"/>'
const dot=(x,y,c=green,r=4,stroke=white)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="'+stroke+'" stroke-width="1.15"/>'
const path=(pairs,c,w=2,d='')=>'<polyline points="'+pairs.map(a=>a.join(',')).join(' ')+'" stroke-width="'+w+'" stroke-linejoin="round" stroke-linecap="round" stroke="'+c+'" stroke-dasharray="'+d+'" fill="none"/>'
const arr=(x,y,u,v,c=gray)=>{const a=Math.atan2(v-y,u-x);return line(x,y,u,v,c,1.4)+[-.48,.48].map(d=>line(u,v,u-5*Math.cos(a+d),v-5*Math.sin(a+d),c,1.4)).join('')}
const range=(k,title,lo,hi,inc=1)=>'<label class="lc-ctrl lc-range"><span>'+title+'</span><input type="range" data-c="'+k+'" aria-label="'+title+'" min="'+lo+'" max="'+hi+'" step="'+inc+'"><output></output></label>'
const pick=(k,title,a)=>'<div class="lc-ctrl" role="group" aria-label="'+title+'"><span>'+title+'</span><div class="lc-choices">'+a.map((v,i)=>'<button type="button" data-c="'+k+'" data-n="'+i+'">'+v+'</button>').join('')+'</div></div>'
const axes=([x0,x1],[y0,y1],xt,yt,labels=xt)=>{
 const x=v=>34+288*(v-x0)/(x1-x0), y=v=>138-119*(v-y0)/(y1-y0)
 let svg=yt.map(v=>line(34,y(v),322,y(v))+text(28,y(v)+4,num(v,2),gray,11,'end')).join('')
 svg+=xt.map((v,i)=>line(x(v),138,x(v),142,gray)+text(x(v),157,labels[i],gray,11)).join('')+line(34,19,34,138,gray)+line(34,138,322,138,gray)
 return {x,y,svg}
}
function panel(key,maker){
 labs[key]=(el,lang)=>{
  const tr=(a,b)=>lang==='en'?b:a
  const [title,base,tools,draw]=maker(tr), vals={...base}
  el.classList.add('labC')
  el.innerHTML='<section aria-label="'+title+'"><h4 class="lc-title"><span>'+tr('图','Fig.')+' '+Number(key.slice(1))+'.1</span>'+title+'</h4><div class="lc-frame"><div class="lc-tools">'+tools+'<button type="button" class="lc-reset">↺ '+tr('复位','Reset')+'</button></div><div class="lc-graphic"></div><div class="lc-read" aria-live="polite" aria-atomic="true"><div class="lc-value"></div><p class="lc-comment"></p></div></div></section>'
  const q=s=>el.querySelector(s), ctrl=el.querySelectorAll('[data-c]')
  function render(){
   const [svg,legend,number,note]=draw(vals)
   for (const node of ctrl){
    const v=node.dataset.c==='nudge'?[22900,23100,23101].indexOf(vals.n):vals[node.dataset.c]
    if(node.tagName==='INPUT'){node.value=v;node.nextElementSibling.textContent=num(v)}
    else node.setAttribute('aria-pressed',String(+node.dataset.n===v))
   }
   q('.lc-graphic').innerHTML='<svg class="lc-map" viewBox="0 0 340 166" role="img" aria-label="'+title+'"><desc>'+number+'</desc>'+svg+'</svg><div class="lc-key">'+legend.map(([c,label])=>'<span><i style="background:'+c+'"></i>'+label+'</span>').join('')+'</div>'
   q('.lc-value').textContent=number
   q('.lc-comment').textContent=note
  }
  for(const n of ctrl)n.addEventListener(n.tagName==='INPUT'?'input':'click',()=>{if(n.dataset.c==='nudge')vals.n=[22900,23100,23101][+n.dataset.n];else vals[n.dataset.c]=+(n.dataset.n??n.value);render()})
  q('.lc-reset').onclick=()=>{Object.assign(vals,base);render()}
  render()
 }
}
panel('T03',t=>[t('概率翻倍，损失减少多少','How far does the loss fall when probability doubles?'),{p:.1,b:0},
 range('p',t('初始概率 p','Initial p'),.01,.5,.01)+pick('b',t('单位','Units'),[t('纳特','Nats'),t('比特','Bits')]),({p,b})=>{
 const f=a=>-Math.log(a)/(b?Math.LN2:1), top=b?7:5
 const {x,y,svg}=axes([0,1],[0,top],[0,.2,.4,.6,.8,1],[0,1,2,3,4,top])
 let g=svg+path(seq(250,i=>{const a=.01+.99*i/249;return [x(a),y(f(a))]}),purple)
 for(const [a,c]of [[p,orange],[2*p,green]])g+=line(x(a),138,x(a),y(f(a)),c,1.4,'3 2')+line(x(a),y(f(a)),322,y(f(a)),c,1,'3 3')+dot(x(a),y(f(a)),c)
 g+=text(315,12,b?'−log₂ p':'−ln p',purple,12,'end')
 return [g,[[orange,'p = '+num(p)],[green,'2p = '+num(2*p)]],'L   '+num(f(p))+' → '+num(f(2*p))+'      Δ = −'+num(f(p)-f(2*p)),t('横轴是观测词的概率。改变起点，两个标记之间的纵向差仍为同一常数。','The horizontal axis gives the observed word’s probability. The vertical gap stays fixed as you move the starting point.')]
}])
panel('T09',t=>[t('同一份语料，三种抽样单位','Three sampling units for the same corpus'),{n:10,l:100},
 range('n',t('短文篇数','Short documents'),1,15)+range('l',t('长文词元数','Long document tokens'),20,200,10),({n,l})=>{
 const labels=[t('等权文档','Documents'),t('全部词元','Tokens'),t('有效预测','Predictions')]
 let g='',fractions=[]
 ;[[1,1],[l,10],[l-1,9]].forEach(([a,b],j)=>{
  const y=j*55,d=a+n*b,L=325*a/d,S=325*b/d
  g+=text(8,y+14,labels[j],ink,12,'start')+text(332,y+14,a+' / '+d+'   ·   '+num(100*a/d,2)+'%',green,12,'end')
  g+=box(8,y+22,L-1,22,green,2)
  for(let i=0;i<n;i++)g+=box(8+L+S*i,y+22,S-1,22,i%2?'#b8a4ff':purple,2)
  fractions.push(a+'/'+d)
 })
 return [g,[[green,t('一篇长文','Long document')],[purple,t('每格一篇短文','One short document per block')]],fractions.join('    ·    '),t('每篇短文有 10 个词元。绿色段表示抽中长文的概率。没有起始符时，每篇的末词都不能再预测下一个词。','Each short document has 10 tokens. Green marks the probability of selecting the long one. With no start symbol each document contributes one fewer prediction than tokens.')]
}])
panel('T15',t=>[t('每一次调用都从首字符算起','How much of the prefix is read again?'),{start:0,budget:4},
 pick('start',t('提示','Prompt'),['r','ra','rain','rain|'])+range('budget',t('生成预算','Token budget'),0,5),({start,budget})=>{
 const n=[1,2,4,5][start],s='rain|',k=Math.min(5-n,budget)
 let g='',work=0
 for(let i=0;i<4;i++){
  const j=n+i,y=7+40*i
  g+=text(42,y+18,'#'+(i+1),i<k?ink:gray,12,'end')
  if(i>=k){g+=line(59,y+14,310,y+14,faint,1,'4 5');continue}
  work+=j
  for(let q=0;q<=j;q++){
   const x=59+48*q+(q===j?23:0)
   g+=box(x,y,43,28,q===j?purple:q<n?mint:iris)+text(x+21.5,y+19,s[q],q===j?white:ink,15)
   if(q===j)g+=arr(x-24,y+14,x-4,y+14)
  }
 }
 return [g,[[green,t('提示','Prompt')],[purple,t('深色为新字符，浅色为重读','New in dark violet, reread in pale violet')]],
 s.slice(0,n+k)+'     ·     '+t('调用 ','Calls ')+k+'     ·     '+t('处理位置 ','Positions read ')+work,
 n+k===5?t('末尾的竖线是结束符。已遇到结束符时，剩余预算不会触发更多调用。','The vertical bar ends the sequence. Once it appears, spare budget cannot trigger another call.'):t('每行深色格是这次的输出。预算耗尽时，程序不会额外补一个结束符。','The dark cell on each row is that call’s output. No extra end symbol is added when the budget runs out.')]
}])
panel('T18',t=>[t('从位置 0 到位置 6 的路径','Paths from position 0 to position 6'),{w:3,l:3},
 range('w',t('窗口宽度 W','Window width W'),1,7)+range('l',t('层数 L','Layers L'),1,5),({w,l})=>{
 const x=i=>30+47*i,y=d=>145-d*125/l
 let g='',v=[1,0,0,0,0,0,0],active='',nodes=''
 for(let d=0;d<=l;d++){
  if(d>0)v=v.map((_,i)=>{const a=v.slice(Math.max(0,i-w+1),i+1);return add(a)/a.length})
  nodes+=text(10,y(d)+4,d,gray,10)
  for(let i=0;i<7;i++){
   const can=i+(l-d)*(w-1)>=6
   if(d>0)for(let j=Math.max(0,i-w+1);j<=i;j++){
    if(can&&j<=(d-1)*(w-1))active+=line(x(j),y(d-1),x(i),y(d),green,1.4)
    else g+=line(x(j),y(d-1),x(i),y(d),faint,.8)
   }
   nodes+=dot(x(i),y(d),v[i]?can?green:purple:can?peach:pale,6,can?orange:white)
   if(!d)nodes+=text(x(i),163,i,gray,11)
  }
 }
 return [g+active+nodes,[[green,t('通向终点的信号','Signal on a complete path')],[purple,t('未到终点','Signal out of reach')],[orange,t('终点可读','Visible to the target')]],
 'jₘᵢₙ = '+Math.max(0,6-l*(w-1))+'    ·    '+t('末位信号 ','Final signal ')+num(v[6],6),
 t('从下向上逐层取窗口平均，左侧标层数。','Read from the bottom up. Each layer averages its windows. Layer numbers are at left. ')+(v[6]===0?t('首位的 1 还传不到末位。','The initial 1 has no path to the last position.'):w===3&&l===3?t('唯一的路径是 0 → 2 → 4 → 6，三次各除以 3，得到 1/27。','Only 0 → 2 → 4 → 6 reaches the target. Three divisions by 3 give 1/27.'):t('能读到第一个词并不保证它能保留很大权重。','Access to the first token does not guarantee high weight.'))]
}])
panel('T22',t=>[t('改动一个偏置后，哪几次调用能读到它','Which calls see the changed bias?'),{shared:1,edit:2},
 pick('shared',t('权重','Weights'),[t('独立副本','Copies'),t('共享','Tied')])+range('edit',t('修改第几块','Edit block'),1,3),({shared,edit})=>{
 let g='',items='',diff=[]
 for(let j=1;j<=3;j++){
  const x=62+108*(j-1),a=shared?170:x,changed=shared||edit===j
  g+=line(a,52,x,103,changed?green:faint,2)
  if(j!==3)g+=arr(x+42,121,x+65,121)
  if(!shared||j===2)items+=box(a-44,15,88,38,changed?mint:pale,5,changed?green:faint)+text(a,31,'θ'+(shared?'':j)+' · 172',ink,12)+text(a,46,changed?'Δb = +1':'Δb = 0',changed?green:gray,11)
  items+=box(x-42,102,84,38,j===edit?iris:pale,5,j===edit?purple:faint)+text(x,127,'F'+j,ink,15)+text(x,157,changed?'+1':'0',changed?green:gray,12)
  diff.push(changed?1:0)
 }
 return [g+items,[[green,t('实际修改的参数','Edited weights')],[purple,t('指定的调用','Selected call')]],
 '26 + '+(shared?1:3)+' × 172 = '+(shared?198:542)+'    ·    Δb = ('+diff.join(', ')+')',
 t('上排是保存的权重，下排是三次调用。下方的数字只记录同一个偏置分量的变化，不能直接当成块的输出差。','Stored parameters are above the three calls. The numbers below each call measure the change in one bias component. A block’s output can change by a different amount.')]
}])
panel('T23',t=>[t('旧域与新域的损失沿不同方向移动','Two validation losses, one update'),{a:1,n:8},
 range('a',t('训练中 A 的次数','A count in ten'),0,10)+range('n',t('更新次数','Updates'),0,8),({a,n})=>{
 let d=1.6
 const trace=seq(9,i=>{
  const p=σ(d),loss=f=>-f*Math.log(p)-(1-f)*Math.log(1-p)
  d-=.8*(p-a/10)
  return [loss(.9),loss(.2),p]
 })
 const [old,domain,p]=trace[n],top=Math.max(2,Math.ceil(Math.max(...trace.flatMap(c=>c.slice(0,2)))))
 const {x,y,svg}=axes([0,8],[0,top],seq(9,i=>i),seq(top+1,i=>i))
 let g=svg+line(x(n),18,x(n),138,gray,1,'3 2')
 for(const [i,c]of [[0,purple],[1,green]]){
  const points=trace.map((v,j)=>[x(j),y(v[i])])
  g+=path(points,c,1,'2 4')+path(points.slice(0,n+1),c,2)+dot(...points[n],c,5)
 }
 return [g,[[purple,t('旧验证集','Old validation')+' · '+num(old)],[green,t('新验证集','New validation')+' · '+num(domain)]],
 'P(A) = '+p.toFixed(4)+'    ·    '+t('合并损失 ','Combined loss ')+num((old+domain)/2),
 t('横轴是更新次数，纵轴是每词平均损失。虚线延伸至第八步。旧验证集中 A 占九成，新验证集中只占两成。','The curves show loss per token against update count. Dots extend the run to step eight. A occurs in nine tenths of the old validation set and two tenths of the new one.')]
}])
panel('T25',t=>[t('奖励能否区分质量和单位','Can the reward separate mass from units?'),{p:.6,b:0},
 range('p',t('首个回答的概率','First answer probability'),0,1,.05)+pick('b',t('对照回答','Alternative'),['3','8 kg']),({p,b})=>{
 let g='',sum=0
 for(const i of [0,1]){
  let y=17+48*i,pi=i?1-p:p,r=i&&!b?0:.5,c=i?purple:green
  sum+=pi*r
  g+=box(7,y,69,30,i?iris:mint)+text(41,y+20,i?b?'8 kg':'3':'3 kg',c,13)
  g+=arr(78,y+15,99,y+15,c)+box(102,y,70,30,peach)+text(137,y+20,'r = '+r,ink,12)
  g+=arr(174,y+15,194,y+15,c)+box(198,y,134,30,pale)
  if(pi*r)g+=box(198,y+27,268*pi*r,3,c,1)
  g+=text(265,y+18,num(pi,2)+' × '+r+' = '+num(pi*r,3),ink,11)
 }
 g+=text(6,129,'0',gray,11,'start')+text(334,129,'0.5',gray,11,'end')+box(7,134,326,15,pale,0)
 if(p)g+=box(7,134,p*326,15,green,0)
 if(b&&p<1)g+=box(7+p*326,134,(1-p)*326,15,purple,0)
 return [g,[[green,t('首项贡献','First contribution')],[purple,t('对照项贡献','Alternative contribution')]],
 'E[r] = '+num(sum,3)+'      dE[r]/dp = '+(b?0:.5),b?t('两个回答都有 kg，概率从第二项移到第一项时，期望奖励保持不变。','Both answers contain kg. Moving probability to the correct number leaves expected reward unchanged.'):t('评分器只检查独立的单位词 kg。没有单位的第二项对期望奖励没有贡献。','The scorer only detects the word kg. Without the unit the second answer contributes no reward.')]
}])
panel('T26',t=>[t('偏好分差从哪里来','Where does the DPO margin come from?'),{kind:0,b:.5},
 pick('kind',t('概率变化','Probability change'),[t('胜者上升','Winner gains'),t('两项都降','Both fall'),t('两项不变','No change')])+range('b','β',.1,2,.1),({kind,b})=>{
 const ref=kind===1?[Math.log(.4),Math.log(.4)]:[-3,-4],diff=[[1,0],[-1,-3],[0,0]][kind],m=diff[0]-diff[1],loss=Math.log1p(Math.exp(-b*m))
 const x=n=>58+263*(n+5)/5
 let g=''
 for(let j=-5;j<=0;j++)g+=line(x(j),19,x(j),127,faint,1,'3 3')+text(x(j),146,num(j),gray,11)
 ref.forEach((q,i)=>{
  const y=42+67*i,c=i?purple:green,l=q+diff[i]
  g+=text(48,y+4,i?t('落选','Loss'):t('胜出','Win'),ink,12,'end')+line(58,y,321,y,faint)
  if(diff[i])g+=arr(x(q),y,x(l)+(l>q?-6:6),y,c)
  g+=dot(x(q),y,white,5,gray)+dot(x(l),y,c,diff[i]?5:3,c)
  g+=text(Math.max(83,Math.min(292,(x(q)+x(l))/2)),y-13,'u = '+num(diff[i]),c,12)
 })
 g+=text(170,163,t('对数概率','Log probability'),gray,11)
 return [g,[[gray,t('空心为参考','Open = reference')],[green,t('胜出策略概率','Winner, current')],[purple,t('落选策略概率','Loser, current')]],
 'm = '+m+'    σ(βm) = '+num(σ(b*m))+'    L = '+num(loss),
 kind===1?t('参考中两项各占 0.4。更新后分别为 '+num(.4/Math.E)+' 和 '+num(.4/Math.exp(3))+'，其余概率分给第三项。胜者下降较少，分差仍为正。','Starting from 0.4 each, the answers fall to '+num(.4/Math.E)+' and '+num(.4/Math.exp(3))+'. A third answer takes the remainder. The winner loses less, so the margin stays positive.'):t('两条横线的有向位移相减，得到偏好分差。改变 β 只会改变分差进入损失时的尺度。','Subtract the two signed displacements to get the margin. Changing β rescales the margin inside the loss.')]
}])
panel('T27',t=>[t('终点以后的 99 应该传多远','Should a padded reward flow backward?'),{g:.5,err:0},
 range('g',t('折扣 γ','Discount γ'),0,1,.05)+pick('err',t('终点','End'),[t('在终点截断','Stop at end'),t('误读填充','Include padding')]),({g,err})=>{
 const r=[0,0,4,99],u=[0,0,0,err?99:0],x=i=>44+84*i
 for(let i=2;i>=0;i--)u[i]=r[i]+g*u[i+1]
 let svg=box(259,2,75,160,err?peach:pale,4)
 for(let i=0;i<4;i++){
  const p=i===3,skip=p&&!err
  svg+=text(x(i),21,p?t('填充','Pad'):'t = '+(i+1),gray,11)
  svg+=box(x(i)-29,30,58,28,p?white:mint)+text(x(i),49,r[i],skip?gray:ink,14)
  if(!skip)svg+=arr(x(i),61,x(i),88)
  svg+=box(x(i)-32,93,64,30,skip?white:p?orange:green)+text(x(i),112,skip?'×':num(u[i],3),skip?gray:white,12)
  if(i&&!skip)svg+=arr(x(i)-32,108,x(i-1)+33,108,p?orange:purple)+text(x(i)-42,98,'γ',p?orange:purple,11)
 }
 svg+=text(128,148,'Gₜ = rₜ + γ Gₜ₊₁',ink,13)
 return [svg,[[green,t('下排为回报','Returns below')],[purple,t('从右向左折扣','Discount from right to left')]],'G = ('+u.slice(0,3).map(v=>num(v,5)).join(', ')+')',
 err?t('这是错误路径。第一步多算了 99γ³。先排除填充，再递推才能阻止这部分奖励跨越终点。','This path is incorrect. The first return gains a spurious 99γ³. Exclude padding before propagating the reward.'):t('第三步已结束，右边没有新动作。把折扣调到 1，三个回报都会包含完整的 4 分。','There is no action after step three. With unit discount all three returns contain the full reward of four.')]
}])
panel('T28',t=>[t('两个比率相乘后，哪一步的变化消失了','What does a product of ratios hide?'),{r:1.5,b:0},
 range('r',t('第一项比率','First ratio'),.5,2,.05)+pick('b',t('第二项','Second'),[t('取倒数','Reciprocal'),t('保持原样','Stay fixed')]),({r,b})=>{
 const z=b?1:1/r,x=v=>67+128*(v+1)
 let s=''
 ;[-1,0,1].forEach((v,i)=>s+=line(x(v),7,x(v),132,v===0?gray:faint,1,v===0?'':'2 2')+text(x(v),147,[.5,1,2][i],gray,11))
 const values=[r,z,r*z]
 values.forEach((a,i)=>{
  const y=24+43*i,j=x(Math.log2(a)),c=[green,purple,orange][i]
  s+=text(51,y+4,['r₁','r₂','r₁r₂'][i],ink,13,'end')+box(Math.min(j,x(0)),y-7,Math.abs(j-x(0)),14,c,1)+dot(j,y,c,5)
 })
 s+=text(194,163,t('概率比（对数轴）','Probability ratio · log scale'),gray,11)
 return [s,[[green,t('第一词','Token 1')],[purple,t('第二词','Token 2')],[orange,t('整句','Sequence')]],num(r)+' × '+num(z)+' ≈ '+num(r*z),
 t('中线表示当前概率与采样时相同。','The center line marks no change from sampling. ')+(r===1?t('两个位置都未发生变化。','Both positions are unchanged.'):b?t('第二项保持为 1，整句的比率跟随第一项。','The second ratio is one, so the sequence tracks the first token.'):t('两项在对数轴上的位移相互抵消。只检查整句会漏掉两个位置的变化。','The two log displacements cancel. Checking only the sequence misses both changes.'))]
}])
panel('T29',t=>[t('同一条回答，换一个比较组','One answer against different baselines'),{r:2,mode:1},
 range('r',t('难题第二条奖励','Hard item, second score'),0,10)+pick('mode',t('减去','Subtract'),[t('全批均值','Batch mean'),t('组均值','Group mean'),t('组内标准化','Group z-score')]),({r,mode})=>{
 const z=[0,r,8,10],mean=(18+r)/4,v=z.map((a,i)=>{const m=mode?(i<2?r/2:9):mean;return (a-m)/(mode===2?Math.abs(a-m)+1e-6:1)})
 const limit=mode===2?1:7
 let svg=line(197,7,197,151,gray,1,'3 2')
 v.forEach((q,i)=>{
  const y=18+i*36,c=i<2?green:purple,end=197+q*119/limit
  svg+=text(4,y+4,(i<2?'A':'B')+(i%2+1)+' · '+z[i],c,12,'start')
  svg+=line(78,y,316,y,faint)+line(197,y,end,y,c,3)+dot(end,y,c,5)
  const right=end<197&&end<110||end>=197&&end<=285
  svg+=text(end+(right?10:-10),y-7,num(q,3),c,11,right?'start':'end')
 })
 svg+=text(197,161,'0',gray,11)
 return [svg,[[green,t('A 难题','A · hard')],[purple,t('B 易题','B · easy')],[gray,t('左侧为原分','Raw scores on left')]],'A = ('+v.slice(0,2).map(a=>num(a,6)).join(', ')+')   B = ('+v.slice(2).map(a=>num(a,6)).join(', ')+')',
 !mode?t('全批均值为 '+num(mean)+'。难题内的相对胜者也可能落在零线左边。','The batch mean is '+num(mean)+'. Even a relative winner on the hard item can fall below zero.'):mode===1?t('两组均值分别是 '+num(r/2)+' 和 9。对不同题分别居中，同分时两条回答都回到零。','The means are '+num(r/2)+' and 9. Each item has its own center. Tied answers both return to zero.'):t('每组减均值后除以总体标准差加 10⁻⁶。难题的两条回答同分时，分子均为零。','After centering each group, divide by its population standard deviation plus 10⁻⁶. A tie gives two zero numerators.')]
}])
panel('T30',t=>[t('相差万分之一的两次提交','Two submissions one ten-thousandth apart'),{n:23100},
 range('n',t('数值乘以 10 000','Value × 10,000'),22880,23120,1)+pick('nudge',t('边界样本','Boundary cases'),['2.2900','2.3100','2.3101']),
 ({n})=>{
 const x=v=>24+(v-22880)*292/240,ok=Math.abs(n-23000)<=100,c=ok?green:orange,fmt=v=>(v/10000).toFixed(4)
 let s=box(x(22900),42,x(23100)-x(22900),27,mint,0)+line(24,56,316,56,gray)+text(170,11,t('容差范围','Tolerance interval'),gray,11)
 for(const v of [22900,23000,23100])s+=line(x(v),37,x(v),73,gray)+text(x(v),87,fmt(v),gray,11)
 s+=dot(x(n),56,c,5)+text(Math.max(30,Math.min(310,x(n))),30,fmt(n),c,12)
 const b=n<=23000?22900:23100,zoom=v=>170+54*(v-b)
 s+=path([[x(b),95],[170,126]],faint,1.5,'3 3')+text(5,113,t('局部','Detail'),gray,11,'start')
 s+=box(b===22900?170:62,121,108,12,mint,0)+line(62,127,278,127,gray)
 for(let v=b-2;v<=b+2;v++)s+=line(zoom(v),119,zoom(v),136,gray)+text(zoom(v),152,fmt(v),gray,11)
 if(Math.abs(n-b)<=2)s+=dot(zoom(n),127,c,5)
 return [s,[[green,t('含两端','Endpoints included')],[orange,t('超出容差','Outside tolerance')]],
 'FINAL='+fmt(n)+'    ·    '+Math.abs(n-23000)+(ok?' ≤ ':' > ')+'100',
 t('上图是整个区间，下图放大较近的端点。以万分之一为单位，提交值与 23000 的绝对差最多为 100 时通过。','The lower scale magnifies the nearer endpoint. In ten-thousandths, the absolute difference from 23000 may be at most 100.')]
}])
panel('T36',t=>[t('改变偏置，观察判别边界的平移','Moving a discriminator’s boundary'),{b:0,w:.5},
 range('w',t('第二个权重','Second weight'),-1,1,.1)+range('b',t('偏置 b','Bias b'),-1.5,1.5,.05),({b,w})=>{
 const x=v=>112+48*v,y=v=>83-48*v
 let s=box(5,7,214,152,white,3,faint)+line(5,83,219,83,faint)+line(112,7,112,159,faint)+text(213,77,'x₁',gray,10,'end')+text(118,18,'x₂',gray,10,'start')
 let ys=[-1.55,1.55]
 if(w){const cut=[(-2.17-b)/w,(2.17-b)/w].sort((a,b)=>a-b);ys=[Math.max(ys[0],cut[0]),Math.min(ys[1],cut[1])]}
 s+=path(ys.map(v=>[x(-w*v-b),y(v)]),orange,2)
 const scores=[]
 ;[1,-1].forEach((a,i)=>{
  const c=i?purple:green,logit=a*(1+w*.5)+b,p=σ(logit),v=21+78*i
  scores.push(p)
  s+=dot(x(a),y(a*.5),c,6)+text(x(a),y(a*.5)-11,i?'G':'R',c,12)
  s+=text(234,v,(i?'G':'R')+'   s = '+num(logit,2),c,12,'start')
  s+=box(234,v+9,100,13,pale,1)+box(234,v+9,p*100,13,c,1)+line(284,v+6,284,v+25,gray,1)+text(234,v+39,'D = '+num(p),ink,11,'start')
 })
 return [s,[[green,t('真实中心 R','Real center R')],[purple,t('生成中心 G','Generated center G')],[orange,'D = 0.5']],
 's = x₁ '+(w<0?'−':'+')+' '+num(Math.abs(w))+'x₂ '+(b<0?'−':'+')+' '+num(Math.abs(b)),
 t('只画出两个分布的中心。取 D ≥ 0.5 为判真，目前判真的中心有 '+scores.filter(p=>p>=.5).length+' 个。右侧条形中点是判别阈值。','Only the two centers are drawn. At D ≥ 0.5 the classifier labels '+scores.filter(p=>p>=.5).length+' of the two centers as real. The ticks on the bars mark this threshold.')]
}])
Object.assign(registry,labs)
})()

/* Engineering figures. Inputs are local and deterministic. No simulated training,
   downloads or hardware measurements are presented as observations. */
;(() => {
  'use strict'
  const labs = {}
  const A=(n,fn)=>Array.from({length:n},(_,i)=>fn(i))
  const num=(n,d=3)=>Number(n.toFixed(d))
  const list=a=>'['+a.join(', ')+']'
  const grid=(n,items)=>'<div class="qd-grid" style="--dn:'+n+'">'+items.join('')+'</div>'
  const cell=(s,c='',sub='')=>'<div class="qd-box '+c+'">'+s+(sub!==''?'<small>'+sub+'</small>':'')+'</div>'
  const row=(values,c=i=>'')=>grid(values.length,values.map((v,i)=>cell(v,c(i))))
  const text=(s,c='note')=>'<div class="qd-'+c+'">'+s+'</div>'
  const note=s=>text(s)
  const label=s=>text(s,'label')
  const eq=s=>text(s,'eq')
  const duo=(x,y)=>'<div class="qd-duo"><div>'+x+'</div><div>'+y+'</div></div>'
  const stat=(...pairs)=>'<div class="qd-stat">'+pairs.map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('')+'</div>'
  const bar=(k,v,m,color='#86e4c7')=>'<div class="qd-bar"><span>'+k+'</span><div class="qd-track"><i style="width:'+100*v/m+'%;background:'+color+'"></i></div><span class="qd-count">'+num(v)+'</span></div>'
  const group=(name,caption,items)=>'<div class="qd-set" role="group" aria-label="'+caption+'"><span>'+caption+'</span>'+items.map((s,i)=>'<button type="button" data-key="'+name+'" data-choice="'+i+'">'+s+'</button>').join('')+'</div>'
  const slider=(k,title,min,max,step=1)=>'<label class="qd-pair"><span>'+title+'</span><input data-key="'+k+'" type="range" min="'+min+'" max="'+max+'" step="'+step+'" aria-label="'+title+'"><output></output></label>'
  const svg=(w,h,name,body)=>'<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="'+name+'" xmlns="http://www.w3.org/2000/svg">'+body+'</svg>'
  const line=(a,b,x,y,c='#8986b5',width=1.6,dash='')=>'<line x1="'+a+'" y1="'+b+'" x2="'+x+'" y2="'+y+'" stroke="'+c+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'"/>'
  const dot=(x,y,r,c)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'
  const tag=(x,y,s,c='#ebeafc',size=16)=>'<text x="'+x+'" y="'+y+'" text-anchor="middle" fill="'+c+'" font-size="'+size+'" font-weight="600">'+s+'</text>'
  const box=(x,y,w,h,c)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="4" fill="'+c+'"/>'
  const teal='#86e4c7', purple='#b8a4ff', orange='#ffbe81'
  function panel(id,init,make){
    labs[id]=(el,lang)=>{
      const t=(c,e)=>lang==='en'?e:c, cfg=make(t), state={...init}
      el.innerHTML='<div class="qd-demo" data-qd="'+id+'" role="group" aria-label="'+cfg.title+'"><div class="qd-head"><div class="qd-title">'+cfg.title+'</div><button type="button" class="qd-reset">↺ '+t('复位','Reset')+'</button></div><div class="qd-controls">'+cfg.controls+'</div><div class="qd-plot" aria-live="polite" aria-atomic="true"></div><div class="qd-caption">'+cfg.caption+'</div></div>'
      const r=el.firstElementChild
      const render=()=>{
        r.querySelectorAll('input').forEach(n=>{
          n.value=state[n.dataset.key]
          n.nextElementSibling.value=n.value
        })
        r.querySelectorAll('button[data-key]').forEach(n=>n.setAttribute('aria-pressed',state[n.dataset.key]===+n.dataset.choice))
        r.querySelector('.qd-plot').innerHTML=cfg.draw(state)
      }
      r.addEventListener('click',e=>{
        const b=e.target.closest('button')
        if(!b)return
        if(b.matches('.qd-reset'))Object.assign(state,init)
        else state[b.dataset.key]=+b.dataset.choice
        render()
      })
      r.addEventListener('input',e=>{
        if(!e.target.matches('input[data-key]'))return
        state[e.target.dataset.key]=+e.target.value
        render()
      })
      render()
    }
  }
  panel('Q04',{reply:0,hash:0},t=>({
    title:t('从偏移 4 接着写，还是重写？','Resume at offset 4 or start again?'),
    controls:group('reply',t('响应','Response'),['206 · 4–9','206 · 5–9','200','416'])+group('hash',t('完整文件摘要','Full digest'),[t('吻合','Match'),t('不吻合','Mismatch')]),
    draw:({reply,hash})=>{
      const ok=reply===0||reply===2,src=['4–9 / 10','5–9 / 10','0–9 / 10','∅'][reply]
      const message=[
        t('起点和长度都吻合，六个字节可接在已有四字节之后。','The start and length agree. Append the six bytes after the four on disk.'),
        t('偏移 4 处缺一个字节。不要把偏移 5 处的数据接在文件末尾。','Offset 4 is missing. Appending offset 5 would hide the gap.'),
        t('服务器返回了全部十字节，须从头覆盖。直接追加会得到十四字节。','The server returned all ten bytes. Overwrite from the start. Appending would produce fourteen bytes.'),
        t('本地只有四字节，尚未达到已知总长十字节。416 不能证明下载成功。','Only four of ten bytes are present. A 416 response cannot establish completion.')
      ][reply]
      return label(t('临时文件 · 从 0 编号','Temporary file · zero-based offsets'))+
        row(A(10,i=>i),i=>i<4?'active':'faint')+
        label(t('响应内容','Response body')+' · '+src)+
        row(A(10,i=>reply===3||i<[4,5,0][reply]?(i===4&&reply===1?'?':'·'):i),i=>i===4&&reply===1?'hot':reply===3||i<[4,5,0][reply]?'faint':'cool')+
        stat([t('收到字节','Bytes received'),[6,5,10,0][reply]],[t('摘要核对','Digest check'),ok?(hash?t('失败','Fail'):t('通过','Pass')):t('未执行','Not run')],[t('发布文件','Publish'),ok&&!hash?t('可以','Yes'):t('禁止','No')])+
        note(message+(ok?(hash?t(' 长度虽对，摘要不符，不能替换目标。',' The length matches but the digest fails. Keep the destination intact.'):t(' 对十字节整体核验后再替换。',' Verify all ten bytes before replacing the destination.')):''))
    },
    caption:t('固定请求 bytes=4-，总长为 10。绿色表示已有数据，紫色表示收到的数据。只有凑齐了整份内容才检查摘要。','The request is fixed at bytes=4- for a ten-byte object. Green marks stored bytes and violet marks incoming bytes. Check the digest only on a complete candidate.')
  }))
  panel('Q20',{groups:1,rule:0},t=>({
    title:t('六个查询头各自读哪一组值？','Which values do the six query heads read?'),
    controls:group('groups',t('键值组数','KV groups'),['1','2','3','6'])+group('rule',t('分配','Assignment'),[t('连续分组','Contiguous'),t('取余对照','Modulo check')]),
    draw:({groups,rule})=>{
      const g=[1,2,3,6][groups],r=6/g,vals=[2,7,4,3,5,9]
      const correct=A(6,i=>Math.floor(i/r)),route=A(6,i=>rule?i%g:correct[i])
      const out=route.map(i=>vals[i]),bad=route.filter((x,i)=>x!==correct[i]).length
      const x=(i,n)=>(i+.5)*384/n
      let body=route.map((v,i)=>line(x(i,6),39,x(v,g),110,v===correct[i]?teal:orange,2.4,v===correct[i]?'':'5 3')).join('')
      body+=A(6,i=>box(x(i,6)-26,6,52,34,route[i]===correct[i]?'#22464f':'#50404c')+tag(x(i,6),29,'Q'+i)).join('')
      body+=A(g,i=>box(x(i,g)-27,109,54,52,'#403965')+tag(x(i,g),129,'G'+i,purple,14)+tag(x(i,g),151,vals[i],purple,18)).join('')
      return svg(384,168,t('查询头到键值组的连线','Query heads linked to KV groups'),body)+
        label(t('各头读数','Output by head'))+row(out,i=>route[i]===correct[i]?'':'hot')+
        eq((rule?'h mod '+g:'⌊h / '+r+'⌋')+' → '+list(route))+
        note(bad?t('有 '+bad+' 个头读错了组，图中以虚线标出。比较所有输出，不能只抽查第一个头。',bad+' heads read the wrong group, marked with dashed lines. Checking the first head alone misses the error.'):g===1||g===6?t('两种规则恰好一致。换成两组或三组才能区分。','The rules coincide at this endpoint. Try two or three groups to distinguish them.'):t('同组头的输出相同。切到取余对照，观察分组边界。','Heads in a group agree. Switch to modulo assignment to inspect the boundary.'))
    },
    caption:t('查询头从零编号。每组的值为常数，且每行至少有一个可见键。下排给出组号和常数值。','Heads start at zero. Each group has constant values and each row has at least one visible key. The lower boxes show group IDs and values.')
  }))
  panel('Q29',{angle:90,adj:0},t=>({
    title:t('单位向量旋转后，哪个通道变化？','Where does the rotated basis vector land?'),
    controls:slider('angle',t('转角（度）','Angle in degrees'),0,360,15)+group('adj',t('配对','Pairing'),[t('前后半区','Split halves'),t('相邻对照','Adjacent check')]),
    draw:({angle,adj})=>{
      const a=angle*Math.PI/180,x=Math.cos(a),y=Math.sin(a),j=adj?1:2
      const v=[num(x),0,0,0,7,8];v[j]=num(y)
      const plot=svg(210,202,t('第一对旋转平面','Plane of the first pair'),
        '<circle cx="102" cy="104" r="71" stroke="#8986b5" stroke-width="1.7" fill="#292746"/>'+
        line(14,104,190,104)+line(102,18,102,188)+tag(187,126,'x₀',purple)+tag(125,20,adj?'x₁':'x₂',purple)+
        line(102,104,102+71*x,104,orange,2,'4 3')+line(102+71*x,104,102+71*x,104-71*y,orange,2,'4 3')+
        line(102,104,102+71*x,104-71*y,teal,3)+dot(102,104,3,teal)+dot(102+71*x,104-71*y,5,teal))
      return duo(text(plot,'vector'),label(t('输入 · 只旋转前四项','Input · rotate the first four'))+
        row([1,0,0,0,7,8],i=>i===0||i===j?'active':i>3?'muted':'')+
        eq('(x₀, x'+(adj?'₁':'₂')+') = ('+v[0]+', '+v[j]+')')+label(t('第一对的长度','Norm of the first pair'))+eq('√(cos² θ + sin² θ) = 1'))+
        label(t('输出 · 尾部两项不变','Output · the last two entries are unchanged'))+
        eq(list(v))+
        note(Math.abs(y)<1e-8?t('正弦分量为零，两种配对无法由这次读出区分。','The sine term vanishes, so this readout cannot distinguish the pairings.'):adj?t('正弦分量被送到了下标 1。即使向量长度正确，写入的通道仍然错了。','The sine term lands at index 1. Length is preserved even though the channel is wrong.'):t('下标 0 与下标 2 配对。切换配对方式，观察同一角度下正弦分量的位置。','Channels 0 and 2 form a pair. Change the pairing and track the sine term at this same angle.'))
    },
    caption:t('给第一对直接指定角度，图中使用从零开始的通道下标。末两项不参与旋转。','The first pair receives the specified angle directly. Channel indices start at zero. The last two coordinates bypass rotation.')
  }))
  panel('Q01',{cut:0,stop:0},t=>({
    title:t('续写从哪一列开始？','Where does the continuation start?'),
    controls:group('cut',t('截取起点','Slice at'),[t('整批宽度','Batch width'),t('有效长度','Valid length')])+group('stop',t('计算掩码','Build mask'),[t('按原长度','From lengths'),t('按编号对照','From IDs')]),
    draw:({cut,stop})=>{
      const r=[1,2].map((len,i)=>{
        const mask=[!i||stop?0:1,1],offset=cut?mask[0]+1:2,ids=[2,9,7]
        return '<div>'+label((i?'B · [2, 9]':'A · [9]')+' → '+t('输入与续写','Prompt and suffix'))+
          grid(3,ids.map((v,j)=>cell(v,(j===0&&!i?'faint':j===2?'cool':j===0&&stop?'hot':'')+(offset===j?' cut':''),j<2?'m='+mask[j]:'+1')))+
          eq((i?'B':'A')+'['+offset+':] → '+list(ids.slice(offset)))+'</div>'
      })
      return text(r.join(''),'duo')+note(stop?t('编号 2 兼作填充。按编号判断会把 B 的首个真词元也屏蔽掉。','ID 2 is reused for padding. Testing the ID also masks the first real token in B.'):t('两行填充后编号完全相同，第一列的有效标记不同。','The padded IDs match exactly, but the first mask column differs.'))+
       note(cut?t('短行截取时混入了输入中的 9。填充发生在左侧，续写起点仍是下标 2。','The short row leaks 9 into the suffix. Left padding keeps the continuation at index 2.'):t('两行均从下标 2 读出 7。截去共同的输入宽度后，才在续写中找停止符。','Both rows return 7 at index 2. Remove the common prompt width before finding the end marker in the suffix.'))
    },
    caption:t('表中 m 是输入掩码。斜纹表示左填充，橙线标出截取起点。固定两行各生成一个 7。','Here m is the input mask. Hatching denotes left padding. The orange edge marks the slice boundary. Both rows append a fixed 7.')
  }))
  panel('K04',{count:5,capacity:3},t=>({
    title:t('沿绝对位置读出环形缓存','Reading a ring by absolute position'),
    controls:slider('count',t('累计写入','Writes'),0,9)+slider('capacity',t('容量','Capacity'),1,5),
    draw:({count,capacity})=>{
      const first=Math.max(0,count-capacity),idx=A(count-first,i=>first+i)
      const slots=A(capacity,i=>idx.find(x=>x%capacity===i))
      const ring='<circle cx="125" cy="123" r="86" fill="none" stroke="#8986b5" stroke-width="2" stroke-dasharray="4 4"/>'+
       tag(125,120,'t = '+count,teal,18)+tag(125,141,'W = '+capacity,purple,16)+
       slots.map((p,i)=>{
        const angle=i*2*Math.PI/capacity,x=125+86*Math.sin(angle),y=123-86*Math.cos(angle),next=i===count%capacity
        return box(x-33,y-26,66,52,next?'#50404c':p===undefined?'#393661':'#22464f')+
        tag(x,y-6,'#'+i,next?orange:teal,15)+tag(x,y+16,p===undefined?'–':10*(p+1),next?orange:teal,18)
       }).join('')
      return duo(text(svg(250,242,t('物理槽号及其内容','Physical slots and contents'),ring),'vector'),label(t('槽号顺序','Physical order'))+
        row(slots.map(x=>x===undefined?'–':10*(x+1)),i=>i===count%capacity?'hot':'')+
        label(t('从旧到新 · 上为位置，下为值','Oldest first · position above value'))+
        (idx.length?grid(idx.length,idx.map(x=>cell('p'+x,'cool',10*(x+1)))):eq('[]'))+
        eq(count+' mod '+capacity+' = '+(count%capacity)))+
        note(t('下一项 '+(10*(count+1))+' 写入橙色槽 '+(count%capacity)+'，其绝对位置是 '+count+'。','The next value '+(10*(count+1))+' goes into orange slot '+(count%capacity)+' at absolute position '+count+'.'))
    },
    caption:t('从 10 起每次加 10。调节容量会从头重放这组写入。读取不会增加计数。','Values increase by 10 from 10. Changing capacity replays the writes from the beginning. Reading never advances the counter.')
  }))
  panel('Q37',{a:2,b:6,kv:1},t=>({
    title:t('同一批请求需要多少缓存？','How much memory does this batch need?'),
    controls:slider('a',t('长度 A','Length A'),0,8)+slider('b',t('长度 B','Length B'),0,8)+group('kv',t('键值头数','KV heads'),['1','8','32']),
    draw:({a,b,kv})=>{
      const heads=[1,8,32][kv],size=2*32*heads*128*2,n=a+b,m=Math.max(a,b)*2
      const gridRows=packed=>[a,b].map((len,i)=>grid(9,[cell(i?'B':'A','blank'),...A(8,j=>cell(j<len?j:packed&&j<m/2?'×':'',j<len?'':packed&&j<m/2?'hot':'faint'))])).join('')
      return eq('2 × 32 × '+heads+' × 128 × 2 = '+size+' B')+
        duo(label(t('按实际长度','Compact')+' · '+n)+gridRows(false),label(t('填到最长行','Padded')+' · '+m)+gridRows(true))+
        stat([t('紧凑布局','Compact'),num(size*n/2**20,6)+' MiB'],[t('填充布局','Padded'),num(size*m/2**20,6)+' MiB'],[t('填充效率','Padded efficiency'),(m?num(100*n/m,2):100)+'%'])+
        note(m?t('额外分配 '+(m-n)+' 个位置，增加 '+((m-n)*size)+' 字节。','Padding allocates '+(m-n)+' extra positions, costing '+((m-n)*size)+' bytes.'):t('两行都为空，按约定效率为 1。','Both rows are empty. Efficiency is defined as 1.'))
    },
    caption:t('每格一个位置，× 表示已分配的填充槽，斜纹表示未分配。固定 32 层、32 个查询头、宽度 128 和半精度。','One cell per position. × marks allocated padding and hatching marks unallocated space. Hold 32 layers, 32 query heads, width 128 and half precision fixed.')
  }))
  panel('Q51',{i:1,order:0,side:0},t=>({
    title:t('第二个图块的左上角在哪里？','Which pixel starts the second patch?'),
    controls:slider('i',t('序列下标','Sequence index'),0,5)+group('order',t('遍历','Order'),[t('行优先','Row first'),t('列优先对照','Column first')])+group('side',t('图像宽度','Width'),['6','5']),
    draw:({i,order,side})=>{
      const w=side?5:6
      if(side)return label(t('每行最后一列没有配对列','The last column has no partner'))+
        grid(5,A(20,j=>cell(1+j,j%5===4?'hot':'muted')))+eq('5 mod 2 = 1 → ValueError')+
        note(t('四行各剩一个像素。必须在展平之前拒绝，不能静默删掉最后一列。','A pixel remains in each row. Reject the shape before flattening. Dropping the last column would change the image.'))
      const ids=A(6,k=>order?3*(k%2)+Math.floor(k/2):k)
      const patch=id=>{
        const start=2*(id%3)+2*w*Math.floor(id/3)+1
        return [start,start+1,start+w,start+w+1]
      }
      const blocks=A(6,j=>'<div class="'+(j===ids[i]?'qd-selected':'')+'">'+grid(2,patch(j).map((v,k)=>cell(v,k?'muted':j===ids[i]?'active':'')))+'</div>')
      const a=ids.map(j=>patch(j)[0])
      return text(blocks.join(''),'cells')+text('↓','arrow')+row(a,j=>j===i?'active':ids[j]!==j?'hot':'')+
        eq('i = '+i+' → (r, c) = ('+Math.floor(ids[i]/3)+', '+ids[i]%3+') → '+a[i])+
        note(order?t('列优先得到的第二项是 13，行优先应为 3。两种顺序输出长度都是 6。','Column-first traversal gives 13 in the second slot. Row-first traversal gives 3. Both lengths are six.'):t('高亮图块按行展平得到 '+list(patch(ids[i]))+'，投影只选首项。','The selected patch flattens to '+list(patch(ids[i]))+'. The projection picks the first element.'))
    },
    caption:t('按行填入从 1 开始的整数。每块边长和步幅均为 2，偏置和位置向量全为零。','Fill rows with consecutive integers starting at 1. Patch side and stride are both 2. Bias and position vectors are zero.')
  }))
  panel('V01',{mask:0,rule:0},t=>({
    title:t('真零和缺测分别落在哪一组？','Where do a real zero and a missing entry land?'),
    controls:group('mask',t('有效位','Flags'),['10111','00111','00110','00000'])+
      group('rule',t('分组','Grouping'),[t('按原位','By position'),t('先删除','Drop first'),t('忽略真零','Drop real zeros')]),
    draw:({mask,rule})=>{
      const x=[8,9,2,0,7],flags=['10111','00111','00110','00000'][mask]
      const pairs=x.map((v,i)=>({v,i,good:flags[i]==='1'&&!(rule===2&&v===0)}))
      const selected=rule===1?pairs.filter(a=>a.good):pairs
      const ans=[]
      const slices=A(Math.ceil(selected.length/2),i=>{
        const group=selected.slice(i*2,i*2+2),valid=group.filter(v=>v.good)
        const sum=valid.reduce((y,a)=>y+a.v,0)
        const mean=valid.length?sum/valid.length:'None'
        ans.push(mean)
        return '<div class="qd-slice">'+grid(group.length,group.map(a=>cell(a.v,a.good?'':'faint','#'+a.i)))+
          text('↓','arrow')+eq(valid.length?sum+' / '+valid.length:'∅')+cell(mean,valid.length?'active':'hot')+'</div>'
      })
      return label(t('原值与标记','Input and flags'))+grid(x.length,x.map((v,i)=>cell(v,flags[i]==='0'?'faint':'','m='+flags[i])))+
        (slices.length?text(slices.join(''),'pack'):'')+eq(list(ans))+
        note(rule===1?t('先删除会让后续值跨越原分组边界。全无效时连应保留的空槽也消失。','Dropping first can move later values across bin boundaries. If all are invalid, even the empty bins disappear.'):rule===2?t('把值为零误作无效，会少算一个有效观测。','A zero test can discard a valid observation and reduce the denominator.'):t('每两个原位置闭合一组。空组保留 None，末项单独成组。','Close each pair of original positions. Empty bins retain None. The final element gets its own bin.'))
    },
    caption:t('下标从零开始。斜纹格不计入分母。“先删除”和“忽略真零”用于复现错误。','Indices start at zero. Hatched cells do not count toward a denominator. The two discard rules reproduce errors.')
  }))
  panel('Q09',{swap:0,wrong:0},t=>({
    title:t('损失都相同，梯度落在哪一格？','Equal losses, different gradient locations'),
    controls:group('swap',t('行顺序','Row order'),['A / B','B / A',t('只留 B','B alone')])+group('wrong',t('监督','Supervision'),[t('只按标签','By labels'),t('误加 A','Also train A'),t('剔除 0','Exclude 0')]),
    draw:({swap,wrong})=>{
      const users=[['A','B'],['B','A'],['B']][swap],w=users.length
      const pos=users.flatMap(id=>A(w,j=>{
        const pad=id==='B'&&j>0,x=id==='A'?j+1:0
        const target=(id==='B'&&j===0&&wrong!==2)||(id==='A'&&wrong===1)
        return {id,pad,x,target}
      }))
      const count=pos.filter(a=>a.target).length
      const grad=count?num(.5/count):0
      return duo(label(t('词元与输入掩码','IDs and input mask'))+grid(w,pos.map(a=>cell(a.id+' · '+a.x,a.pad?'faint':'','m='+Number(!a.pad)))),
        label(t('训练标签与展平位置','Labels and flat indices'))+grid(w,pos.map((a,i)=>cell(a.target?1:-100,a.target?'active':'muted','#'+i))))+
        label(t('对两类分数的梯度','Gradient for the two logits'))+grid(w,pos.map(a=>cell(a.target?'(+'+grad+', −'+grad+')':'(0, 0)',a.target?'cool':'muted')))+
        stat([t('有效目标','Targets'),count],[t('平均交叉熵','Mean CE'),count?'ln 2':t('无分母','No targets')])+
        note(!count?t('值为 0 的真实词元失去了唯一标签。对空集合不能直接取平均。','The real zero lost the only label. An empty set has no mean.'):wrong===1&&swap!==2?t('把 A 的两项也错标为 1，平均损失没变，梯度却分散在三项。','Assigning label 1 to both A positions leaves the mean unchanged but spreads the gradient across three positions.'):t('只有 B 的真实零词元有标签。去掉 A 后，宽度应缩至 1。','Only the real zero in B is labelled. Removing A should reduce the width to one.'))
    },
    caption:t('A 为 [1, 2]，B 为 [0]，填充值为 0。按位置做二分类，不移位。两类分数都为零，按有效目标取均值。','A is [1, 2], B is [0] and padding is zero. Classify at each position without shifting. Both logits are zero. Average over valid targets.')
  }))
  panel('Q17',{pad:0,block:0},t=>({
    title:t('屏蔽一列和屏蔽一行有什么差别？','Blocking a column versus blocking a row'),
    controls:group('pad',t('填充标记','Padding'),['101','100','001','000','111'])+group('block',t('填充查询','Padded queries'),[t('保留','Keep'),t('屏蔽','Block')]),
    draw:({pad,block})=>{
      const flags=['101','100','001','000','111'][pad],p=i=>flags[i]==='1'
      const matrix=A(3,i=>A(3,j=>+(j>i||p(j)||(block&&p(i)))))
      const rows=[cell('Q / K','blank'),...A(3,j=>cell('K'+j,p(j)?'hot':'muted'))]
      matrix.forEach((rr,i)=>{
        rows.push(cell('Q'+i,p(i)&&block?'hot':'muted'),...rr.map((v,j)=>cell(v,!v?'active':j>i?'faint':block&&p(i)?'hot':'cool')))
      })
      const closed=matrix.filter(a=>a.every(Boolean)).length
      return text(grid(4,rows),'narrow')+
        stat([t('末行','Last row'),list(matrix[2])],[t('全遮行数','Fully blocked rows'),closed])+
        note(t('斜纹标出未来列，橙色格显示关闭的填充查询，紫色格显示其余被屏蔽的填充键。','Hatching marks future keys. Orange cells mark blocked padding queries. Violet cells mark the remaining excluded padding keys.'))+
        note(closed?t('全遮行没有任何可见列，归一化前要单独处理。','A fully blocked row has no visible column. Handle it before normalization.'):t('每行至少有一个可见键。','Every row has at least one visible key.'))
    },
    caption:t('行对应查询，列对应键。1 表示禁止，0 表示可见。上三角、键填充与可选查询填充按逻辑或合并。','Rows are queries and columns are keys. One means blocked, zero visible. Combine future positions, padded keys and optional padded queries using OR.')
  }))
  panel('Q26',{k:3,mode:0},t=>({
    title:t('七层网络在哪里切开？','Where should seven layers be split?'),
    controls:slider('k',t('请求段数','Requested segments'),1,9)+group('mode',t('检查对象','Inspect'),[t('激活量','Activations'),t('状态副作用','State changes')]),
    draw:({k,mode})=>{
      const s=Math.min(7,k),sizes=A(s,i=>Math.floor(7/s)+Number(i<7%s)),peak=s+Math.ceil(7/s),start=[]
      for(let n=0,i=0;i<s;n+=sizes[i++])start.push(n)
      const seq=start.map((p,i)=>'<div class="qd-slice" style="flex:'+sizes[i]+' 1 0;padding:3px">'+
        grid(sizes[i],A(sizes[i],j=>cell(p+j+1,mode&&p+j===2?'hot':i%2?'cool':'')))+'</div>').join('')
      const y=n=>157-13*n
      const costs=A(7,i=>i+1+Math.ceil(7/(i+1)))
      const graph=svg(380,191,t('各段数的激活量近似值','Estimated activation units for each segment count'),
        line(19,157,368,157)+costs.map((v,i)=>{
          const x=38+51*i
          return box(x-14,y(v),28,157-y(v),i===s-1?teal:'#267366')+tag(x,y(v)-7,v,teal,15)+tag(x,179,'s'+(i+1),i===s-1?teal:'#c6c5e3',14)
        }).join(''))
      return label(t('层号与分段','Layer indices and segments'))+text(seq,'pack')+
        eq('s = '+s+' → '+list(sizes))+
        (mode?label(t('第 3 层采用 BatchNorm · 运行均值','Layer 3 uses BatchNorm · running mean'))+
          bar(t('前向后','After forward'),1,2)+bar(t('原样重放后','After replay'),1.5,2,orange)+
          eq('0 → 0.5 × 0 + 0.5 × 2 = 1\n1 → 0.5 × 1 + 0.5 × 2 = 1.5')+
          note(t('训练批均值为 2。若重放又更新了状态，即使梯度吻合，运行均值也变了。本题让含第 3 层的整段只执行一次。','The batch mean is 2. Replaying the update changes the running mean even when gradients match. The entire segment containing layer 3 runs directly once.')):
          duo(graph,stat([t('段边界','Boundaries'),s],[t('最长段','Longest segment'),Math.ceil(7/s)],[t('估计激活量','Estimated units'),peak]))+
          note(t('柱高取 s + ⌈7 / s⌉。切得更细会缩短重算区间，却留下更多边界。段数超过层数时最多切成七段。','Each bar is s + ⌈7 / s⌉. Shorter recomputation intervals leave more boundaries. Segment count is capped at seven.')))
    },
    caption:t('假设每层激活量相近，柱高仅用于比较分段选择。状态分支采用批输入 1、3，更新系数为 0.5。','The bars estimate relative costs for similar activation sizes. The state example uses inputs 1 and 3 and an update coefficient of 0.5.')
  }))
  panel('Q42',{n:3,a:4},t=>({
    title:t('为什么两份困惑度不能直接平均？','Why do the two perplexities not average?'),
    controls:slider('n',t('文档 B 的目标数','Targets in B'),0,7)+slider('a',t('文档 A 的信息量（比特）','Bits in A'),0,6),
    draw:({n,a})=>{
      const ppl=2**a,pooled=2**(a/(n+1)),mean=n?(ppl+1)/2:ppl
      return label(t('每格对应一个有效目标，格内为该目标的概率','Each box gives the probability of one valid target'))+
        grid(n+1,[cell('A','cool','1/'+ppl),...A(n,()=>cell('B','','1'))])+
        eq('PPL = 2^('+a+' / '+(n+1)+') = '+num(pooled,5))+
        bar(t('文档 A','Document A'),ppl,ppl,purple)+
        bar(t('逐文档平均','Mean of PPLs'),mean,ppl,orange)+
        bar(t('合并所有目标','Pooled targets'),pooled,ppl)+
        note(n===0?t('B 没有有效目标，困惑度未定义。汇总时只保留 A。','B has no valid targets, so it has no perplexity. Only A contributes.'):a===0?t('所有目标的概率都是 1，两个方法都给出 1。这组输入查不出汇总顺序错误。','All targets have probability 1. Both methods give 1, hiding the aggregation error.'):t('B 每多一个概率为 1 的目标，总信息量不变，分母却增加 1。逐文档平均读不出这个变化。','Adding a probability-one target to B leaves total information unchanged and increases the divisor by one. Averaging document perplexities misses the change.'))
    },
    caption:t('A 只有一个目标。B 的每项信息量为零。按有效目标平均负对数概率，再取指数。','A has one target. Each target in B contributes zero bits. Average the negative log probabilities over valid targets, then exponentiate.')
  }))
  panel('Q88',{q:10,budget:0},t=>({
    title:t('一次通过校准，换个查询还成立吗？','Does pruning pass on a different query?'),
    controls:slider('q',t('查询 q','Query q'),-10,10)+group('budget',t('误差上限','Error limit'),['0.01','1','1.01','2']),
    draw:({q,budget})=>{
      const p=x=>1/(1+Math.exp(2*x)),limit=[.01,1,1.01,2][budget]
      const err=x=>2*p(x),x=n=>24+(n+10)*16,y=v=>140-58*v
      const display=n=>n<.0001?n.toExponential(3):num(n,9)
      const plot=svg(380,180,t('横轴为查询，纵轴为删去第一个键值对后的绝对误差','Absolute error after removing the first KV pair, plotted against query'),
        line(24,140,348,140)+line(24,20,24,140)+line(184,25,184,140,'#8986b5',1,'4 4')+
        line(24,y(limit),344,y(limit),orange,2,'5 4')+
        '<polyline fill="none" stroke="'+teal+'" stroke-width="3" points="'+A(161,i=>x(i/8-10)+','+y(err(i/8-10))).join(' ')+'"/>'+
        [-10,-5,0,5,10].map(n=>tag(x(n),160,n,'#c6c5e3',15)).join('')+tag(366,160,'q',purple,15)+
        [0,1,2].map(n=>tag(10,y(n)+5,n,'#c6c5e3',14)).join('')+
        dot(x(q),y(err(q)),5,err(q)<=limit?teal:orange))
      return label(t('删去第一项，第二项的权重变成 1','Drop the first entry. The second weight becomes 1.'))+
        grid(2,[cell('k = −1 · v = 2','hot','α = '+display(p(q))),cell('k = 1 · v = 0','','α = '+display(p(-q)))])+
        duo(plot,stat([t('原读数','Before'),display(err(q))],[t('删后','After'),0],[t('绝对误差','Absolute error'),display(err(q))],[t('满足上限','Within limit'),err(q)<=limit?t('是','Yes'):t('否','No')]))+
        eq('|Δ| = 2 / (1 + exp(2q))')+
        note(t('查询从 10 改到 −10，权重从保留项移到被删项。误差从约 4.12 × 10⁻⁹ 变到接近 2。','Changing the query from 10 to −10 moves the weight from the retained pair to the removed pair. Error rises from about 4.12 × 10⁻⁹ to nearly 2.'))
    },
    caption:t('固定删去第一个键值对，单独检验不同查询的读出误差。橙色虚线为误差上限，判定使用未舍入的数值。','Hold the deletion fixed and vary the query. The dashed orange line marks the error limit. Compare unrounded values.')
  }))
  Object.assign(registry,labs)
})()

;function experimentKit(root,en){
 const t=(a,b)=>en?b:a,fmt=x=>String(+x.toFixed(4)), $=s=>root.querySelector(s);
 const row=(name,parts)=>'<div class="xrow"><b>'+name+'</b><div>'+parts.join('')+'</div></div>';
 const tile=(text,size=0,off=false)=>'<span '+(off?'class="off"':'')+' style="--x:'+Math.min(100,Math.max(0,size*100))+'%">'+text+'</span>';
 const ctl=(key,label,min,max,value,step=1)=>'<label>'+label+' <output></output><input type="range" data-k="'+key+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+value+'"></label>';
 const ck=(key,label,on=false)=>'<label><input type="checkbox" data-k="'+key+'" '+(on?'checked':'')+'>'+label+'</label>';
 function mount(title,inputs,paint){
   root.innerHTML='<div class="xqlab"><div class="xhead"><b>'+title+'</b><button type="button" data-reset>↺ '+t('复位','Reset')+'</button></div><div class="xcontrols">'+inputs+'</div><div class="xbody" role="status"></div></div>';
   let controls=[...root.querySelectorAll('[data-k]')];
   function update(){
    let o={};
    for(let el of controls){
     let v=el.type==='checkbox'?el.checked:+el.value;
     if(el.type==='range')el.parentElement.querySelector('output').value=v;
     o[el.dataset.k]=v;
    }
    $('.xbody').innerHTML=paint(o);
   }
   controls.forEach(el=>el.oninput=update);
   $('[data-reset]').onclick=()=>{controls.forEach(el=>{el.value=el.defaultValue;el.checked=el.defaultChecked});update()};
   update();
 }
 const note=(txt,w=false)=>'<div class="xread'+(w?' xwarn':'')+'">'+txt+'</div>';
 return {t,fmt,$,row,tile,ctl,ck,mount,note}
}
;const panels={
T16:(root,en)=>{
  const ui=root,t=(z,e)=>en?e:z;
  ui.innerHTML=`<style>
  :host{display:block;container-type:inline-size;color-scheme:dark}
  *{box-sizing:border-box}
  figure{background:#252445;color:#f1f0ff;font:15px/1.55 system-ui,sans-serif;margin:18px 0;border-radius:13px;border:1px solid #58567b;padding:18px 20px;overflow-wrap:anywhere}
  figcaption,section,.ctrl{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  figcaption{border-bottom:1px solid #514e76;padding-bottom:12px;margin-bottom:16px}
  figcaption b,output{color:#8ce5ca;font:15px ui-monospace,monospace}
  button{padding:6px 12px;font:inherit;background:#323059;border:1px solid #66628a;border-radius:6px;color:inherit;cursor:pointer}
  button:last-child#reset{margin-left:auto}
  button:focus-visible,input:focus-visible{outline:2px solid #ffd477;outline-offset:3px}
  button[aria-pressed=true]{color:#8ce5ca;background:#25464f;border-color:#8ce5ca}
  input{flex:1;min-width:95px;max-width:210px;accent-color:#bcaeff}
  .ctrl{justify-content:space-between}.ctrl section{flex:1;min-width:194px}
  svg{display:block;width:100%;margin:8px auto;max-height:325px}
  svg text{font:600 15px ui-monospace,monospace;text-anchor:middle;dominant-baseline:central}
  .badge{background:#33315b;color:#e8e4ff;border-radius:7px;padding:12px;margin-top:10px}
  .badge b{color:#ffd477} h4{font:600 16px/1.5 system-ui,sans-serif;margin:18px 0 10px;border-top:1px solid #514e76;padding-top:15px}
  .state{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-top:13px}
  .state div{font:15px ui-monospace,monospace;background:#343258;border-radius:6px;padding:10px 0;text-align:center;border:1px solid #5a5878}
  .state div.active{border-color:#ffd477;color:#ffd477}.state div.done{color:#8ce5ca;border-color:#8ce5ca}
  small{font-size:13px;color:#cecae8}
  @container (max-width:480px){figure{padding:13px 10px;font-size:14px}figcaption strong{flex:1}button{padding:6px 9px}.state{gap:4px}svg text{font-size:17px}}
  </style><figure>
  <figcaption><b>16.1</b><strong>${t('保留哪条路？','Which path survives?')}</strong><button id="reset">${t('复位','Reset')}</button></figcaption>
  <div class="ctrl"><section><label for="prob">p(A)</label><input type="range" id="prob" min="20" max="85" value="60"><output for="prob"></output></section><section>${t('束宽','Beam width')}<button data-w="1">1</button><button data-w="2">2</button></section></div>
  <div class="picture"></div><div class="badge" id="summary" aria-live="polite"></div>
  <small>${t('绿色为保留的最佳完整路径。虚线表示首轮就剪掉的分支。每条路径最后都以概率 1 结束。','Mint marks the best surviving completion. Dashed branches were pruned in round one. All paths end with probability one.')}</small>
  <h4>${t('已经读入 [ ，下一个词元能跨几步？','After reading [ , how far can one token go?')}</h4>
  <section>${['7','7]',']','77','EOS'].map(s=>`<button data-token="${s}">${s}</button>`).join('')}</section>
  <div class="state"><div>∅</div><div>[</div><div>[7</div><div>[7]</div></div>
  <div class="badge" id="valid" aria-live="polite"></div></figure>`;
  const $=s=>ui.querySelector(s), all=s=>[...ui.querySelectorAll(s)], f=x=>x.toFixed(3);
  let w=1, token='7]';
  function draw(){
    const a=+$('#prob').value/100, b=1-a, cut=w===2?-1:a>=.5?1:0;
    $('output').textContent=f(a);
    for(let el of all('[data-w]'))el.setAttribute('aria-pressed',Number(el.dataset.w)===w);
    const leaves=[['Ax',.5*a,.5],['Ay',.5*a,.5],['Bx',.9*b,.9],['By',.1*b,.1]];
    const best=items=>items.slice().sort((x,y)=>y[1]-x[1])[0];
    const answer=best(leaves.filter((x,i)=>Math.floor(i/2)!==cut)), oracle=best(leaves);
    function node(x,y,text,live,off,width=106){
      const color=off?'#aaa7c7':live?'#8ce5ca':'#eeeaff';
      return `<rect x="${x-width/2}" y="${y-20}" width="${width}" height="40" rx="6" stroke="${color}" fill="${live?'#21484e':'#353359'}" stroke-dasharray="${off?'4 4':'none'}"/><text x="${x}" y="${y}" fill="${color}">${text}</text>`
    }
    const line=(x,y,u,v,live,off)=>`<path d="M${x} ${y}L${u} ${v}" stroke="${off?'#928eb2':live?'#8ce5ca':'#b1adce'}" stroke-width="${live?3:1.5}" stroke-dasharray="${off?'4 4':'none'}"/>`;
    let svg=node(36,126,'1.0',true,false,66);
    for(let i=0;i<2;i++){
      const y=62+i*128, name='AB'[i], live=answer[0][0]===name;
      svg+=line(69,126,101,y,live,i===cut)+node(157,y,name+' '+f(i?b:a),live,i===cut,112);
      for(let j=0;j<2;j++){
        const leaf=leaves[2*i+j], cy=y+(j?31:-31);
        svg+=line(213,y,291,cy,leaf===answer,i===cut)+node(350,cy,leaf[0]+' '+f(leaf[1]),leaf===answer,i===cut,118);
        svg+=`<text x="249" y="${y+(j?30:-30)}" fill="#c9bfff">×${leaf[2]}</text>`;
      }
    }
    $('.picture').innerHTML=`<svg role="img" aria-label="${leaves.map(l=>l[0]+' '+f(l[1])).join(', ')}" viewBox="0 0 414 252">${svg}</svg>`;
    $('#summary').innerHTML=`${t('束搜索','Beam')} <b>${answer[0]} · ${f(answer[1])}</b>　${t('穷举','Exhaustive')} <b>${oracle[0]} · ${f(oracle[1])}</b><br>${answer[1]<oracle[1]?t('更好的后缀被提前剪掉了。','A better continuation was pruned early.'):t('本次找到了最高分。换个起始概率再试。','This run found a maximizer. Try another starting probability.')}`;
    for(const el of all('[data-token]'))el.setAttribute('aria-pressed',el.dataset.token===token);
    const end=token==='7]'?3:token==='7'?2:1;
    all('.state div').forEach((el,i)=>el.className=i<end?'done':i===end?'active':'');
    $('#valid').textContent=token==='7]'?t('依次读入数字与右括号，已经可以结束。','Digit then closing bracket. EOS is now allowed.'):token==='7'?t('数字通过，还需一个右括号。','Digit accepted. A closing bracket is still required.'):token==='77'?t('第二个 7 不合法，整个词元被拒，状态不前进。','The second 7 fails. Reject the whole token and keep the prior state.'):t('还缺数字，此处不能闭合或结束。','The digit is missing. Closing or ending here is invalid.');
  }
  $('#prob').oninput=draw;
  for(const el of all('button'))el.onclick=()=>{
    if(el.id==='reset'){w=1;token='7]';$('#prob').value='60'}
    if(el.dataset.w)w=Number(el.dataset.w);
    if(el.dataset.token)token=el.dataset.token;
    draw()
  };
  draw()
},
T19:(root,en)=>{
 const t=(z,e)=>en?e:z, ui=root;
 const options=[t('无材料','None'),t('检索','Retrieve'),t('给真证据','Insert gold'),t('给矛盾证据','Insert conflict')];
 ui.innerHTML=`<style>
 :host{display:block;container-type:inline-size;color-scheme:dark}
 *{box-sizing:border-box}
 figure{background:#252445;color:#f2efff;font:15px/1.5 system-ui,sans-serif;overflow-wrap:anywhere;border:1px solid #59567e;margin:20px 0;padding:19px;border-radius:13px}
 figcaption,header,.chooser,.flags,.record,.trace,.metrics{display:flex;gap:9px;flex-wrap:wrap;align-items:center}
 figcaption{border-bottom:1px solid #535076;padding-bottom:12px;margin-bottom:16px}
 figcaption b{color:#8ce5ca;font:15px ui-monospace,monospace}
 figcaption button{margin-left:auto}
 button{background:#313055;color:inherit;border:1px solid #676288;padding:6px 12px;border-radius:6px;cursor:pointer;font:inherit}
 button[aria-pressed=true]{background:#27474f;border-color:#8ce5ca;color:#8ce5ca}
 input{accent-color:#8ce5ca}
 button:focus-visible,input:focus-visible{outline:2px solid #ffd477;outline-offset:2px}
 label{cursor:pointer}
 .flags{margin:12px 0 18px;font-size:14px;gap:6px 17px;color:#d6d3f1}
 .record{justify-content:space-between;padding:9px 0;border-bottom:1px solid #4e4b71}
 .record b{font:16px ui-monospace,monospace}
 .record i{color:#c8c2ef;font-style:normal;font-size:13px}
 .pick{color:#8ce5ca}.mute{color:#b9b6d4}
 .trace{flex-wrap:nowrap;gap:5px;margin-top:13px}
 .trace section{flex:3;min-width:0;text-align:center}
 .trace section:last-child{flex:2}
 .trace p{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3px;margin:6px 0}
 .trace section:last-child p{grid-template-columns:1fr 1fr}
 .trace b{font:14px ui-monospace,monospace;color:#dfd8ff;background:#383660;padding:10px 0;border-radius:5px}
 .trace .source b{background:#22484d;color:#8ce5ca}
 .trace .question b{background:#514150;color:#ffd477}
 small{font-size:13px;color:#d1cce8}
 .result{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:15px}
 .result div{background:#302e52;border:1px solid #59577e;border-radius:8px;text-align:center;padding:11px}
 .result strong{color:#ffd477;font:600 25px ui-monospace,monospace;display:block}
 .result .current{border-color:#8ce5ca}
 .metrics{gap:8px 18px;margin:16px 0 8px;color:#d8d3f1}
 .metrics b{color:#8ce5ca}.metrics .bad{color:#f3a7ba}
 aside{font-size:14px;color:#dfddf6}
 @container(max-width:500px){figure{padding:13px 10px;font-size:14px}figcaption strong{flex:1}button{font-size:13px;padding:5px 8px}.flags{font-size:13px}.trace{flex-wrap:wrap}.trace section,.trace section:last-child{flex:1 0 100%}.trace section{display:grid;grid-template-columns:31% 1fr;align-items:center;text-align:left}.trace b{text-align:center}.trace p{margin:0}.trace b{padding:7px}}
 </style><figure><figcaption><b>19.1</b><strong>${t('Blue 站，R7 在几号站台？','Which platform for R7 at Blue?')}</strong><button id="reset">${t('复位','Reset')}</button></figcaption>
 <div class="chooser">${options.map((s,i)=>`<button data-mode="${i}">${s}</button>`).join('')}</div>
 <div class="flags">${[t('保留材料','Keep passage'),t('读取站台','Use passage'),t('加入示例','Add example')].map((s,i)=>`<label><input type="checkbox" id="f${i}" ${i===2?'':'checked'}> ${s}</label>`).join('')}</div>
 <div id="flow"></div></figure>`;
 const $=s=>ui.querySelector(s),modes=[...ui.querySelectorAll('[data-mode]')], flags=[0,1,2].map(i=>$('#f'+i));
 let mode=1;
 function draw(){
  modes.forEach((b,i)=>b.setAttribute('aria-pressed',mode===i));
  const [keep,use,demo]=flags.map(f=>f.checked);
  const docs=[['Blue','R2','1'],['Blue','R7','3'],['Grey','R7','5']];
  const score=([station,train])=>Number(station==='Blue')+Number(train==='R7');
  const ranked=docs.slice().sort((x,y)=>score(y)-score(x));
  const selected=[null,ranked[0],['Blue','R7','3'],['Blue','R7','8']][mode];
  const given=keep&&selected?selected:null;
  const answer=use&&given?given[2]:'3';
  const supported=given&&answer===given[2], correct=answer==='3';
  const explain=!selected?t('没有证据，默认答案 3 恰好正确。','The default 3 happens to be right without evidence.'):
   !keep?t('材料已选中，却没能进入最终提示。','A selected passage did not reach the final prompt.'):
   !use?t('读取已关闭。换成矛盾材料，检查答案会不会跟着变。','Reading is disabled. Switch to conflicting evidence to see if the answer follows.'):
   correct?t('正确且有据。换成矛盾材料，观察答案是否响应干预。','Correct and supported. Switch to conflicting evidence to test sensitivity.'):
   t('材料支持 8，但独立真值为 3。引用吻合也会答错。','The passage supports 8, but the independent truth is 3. A matching citation can still be wrong.');
  const field=(label,values,cl)=>`<section class="${cl}"><small>${label}</small><p>${values.map(x=>`<b>${x}</b>`).join('')}</p></section>`;
  const status=(label,ok)=>`<span>${label}　<b class="${ok?'':'bad'}">${ok?t('是','Yes'):t('否','No')}</b></span>`;
  $('#flow').innerHTML=`<header><small>${mode===1?t('按匹配字段数排序，取首条','Rank by matching fields, take the first'):t('跳过检索','Retrieval bypassed')}</small></header>
  ${(mode===1?ranked:selected?[selected]:[]).map((r,i)=>`<div class="record ${i===0?'pick':'mute'}"><b>${r.join(' · ')}</b><i>${mode===1?score(r)+'/2':'—'} ${i===0?'↓':''}</i></div>`).join('')}
  <div class="trace">${field(t('示例','Example'),demo?['Oak','S2','P-6']:['_','_','_'],'')}${field(t('材料','Evidence'),given||['_','_','_'],given?'source':'')}${field(t('问题','Question'),['Blue','R7'],'question')}</div>
  <div aria-live="polite"><div class="result"><div class="${!demo?'current':''}"><small>${t('无示例','No example')}</small><strong>${answer}</strong></div><div class="${demo?'current':''}"><small>${t('有示例','With example')}</small><strong>P-${answer}</strong></div></div>
  <div class="metrics">${status(t('有据','Supported'),supported)}${status(t('正确','Correct'),correct)}${status(t('带前缀','Prefixed'),demo)}</div><aside>${explain}</aside></div>`;
 }
 modes.forEach((el,i)=>el.onclick=()=>{mode=i;draw()});
 flags.forEach(el=>el.onchange=draw);
 $('#reset').onclick=()=>{mode=1;flags.forEach((f,i)=>f.checked=i!==2);draw()};
 draw()
},
T33:(root,en)=>{
const t=(a,b)=>en?b:a,$=s=>root.querySelector(s)
const mount=(title,body)=>root.innerHTML=`<style>
.vizT33{background:#232241;color:#ebeafc;border:1px solid #555276;container-type:inline-size;padding:clamp(10px,2vw,20px);border-radius:12px;font:14px/1.6 var(--ui,system-ui)}
.vizT33 .line,.vizT33 .head{display:flex;flex-wrap:wrap;gap:8px 15px;align-items:center;justify-content:space-between;margin:10px 0}
.vizT33 .head{margin:0 0 14px}.vizT33 input{accent-color:#b8a4ff;vertical-align:middle}.vizT33 input[type=range]{max-width:100%}
.vizT33 button,.vizT33 select{cursor:pointer;border:1px solid #555276;border-radius:5px;padding:5px 10px;font:inherit;color:#ebeafc;background:#35325b}
.vizT33 :focus-visible{outline:3px solid #ffbe81}.vizT33 button[aria-pressed=true]{background:#514b81;color:#232241}
.vizT33 .note{border-left:3px solid #b8a4ff;background:#393661;padding:10px;margin-top:12px}
.vizT33 .cell{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;text-align:center;align-items:center}
.vizT33 .cell span{display:block;background:#403965;border-radius:4px;padding:7px 0;font:14px/1.5 var(--mono,monospace)}
.vizT33 .cell .hide{color:#ffbe81;background:repeating-linear-gradient(135deg,#50404c 0,#50404c 6px,#423647 6px,#423647 12px)}
.vizT33 .cell .ok{background:#22464f;color:#86e4c7}
.vizT33 .small{font-size:12px;color:#c6c5e3;margin:9px 0 4px}
@container(max-width:350px){.vizT33 .cell span{font-size:12px}.vizT33 .line{font-size:12px}}
</style><div class="vizT33"><div class="head"><b>${title}</b><button data-reset>↺ ${t('复位','Reset')}</button></div>${body}</div>`
mount(t('两张图，三种接法','Two images, three interfaces'),`
<div class="line"><button data-mode="0">${t('逐块','Patches')}</button><button data-mode="1">${t('压缩','Pool')}</button><button data-mode="2">${t('外部记忆','External')}</button></div>
<div class="small">${t('视觉编码器 · A 和 B 各输出一张表','Vision encoder · separate A and B tables')}</div>
<div class="cell" style="grid-template-columns:4fr 9fr"><span>A · 4 × d</span><span class="ok">B · 9 × d</span></div>
<div class="bridge" style="text-align:center;padding:13px 0"></div>
<div class="stream" style="display:flex;gap:4px;flex-wrap:wrap"></div>
<div class="where" style="font-size:13px;padding:8px 0"></div>
<div class="probe">
<div class="line"><label>${t('图 B 特征','Feature B')} <input type="range" min="2" max="5" value="2"> <output></output></label><label><input type="checkbox"> ${t('错误地开放两图','Leak both images')}</label></div>
<div class="note" role="status"></div></div>`)
let mode=0
function draw(){
 const [a,b]=[[4,9],[2,2],[1,1]][mode], tok=['ask',...Array(a).fill('A'),'read','then',...Array(b).fill('B'),'turn']
 root.querySelectorAll('[data-mode]').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.mode===mode))
 $('.bridge').textContent=['↓ '+t('线性映射 · 13 行','Linear map · 13 rows'),'↓ '+t('每图两个查询 · 4 行','Two queries per image · 4 rows'),'↳ '+t('独立 K、V 表 · 跨注意力','External K and V · cross-attention')][mode]
 $('.stream').innerHTML=tok.map((x,i)=>`<span style="border-radius:5px;padding:4px 7px;background:${x==='A'?'#403965':x==='B'?'#22464f':x==='read'?'#50404c':'#35325b'};text-align:center;border:1px solid #555276;min-width:19px"><small>${i}</small><br>${x}</span>`).join('')
 $('.where').textContent=t('语言侧 '+tok.length+' 行。read 位于第 '+(a+1)+' 行（从 0 起）。','Language side · '+tok.length+' rows. The read token is at index '+(a+1)+'.')
 $('.probe').hidden=mode!==2
 const v=+$('input[type=range]').value,bad=$('input[type=checkbox]').checked,y=bad?(4*Math.exp(1)+9*v*Math.exp(v))/(4*Math.exp(1)+9*Math.exp(v)):1
 $('output').value=v
 $('.note').textContent=`read → ${bad?'A + B':'A'} → ${y.toFixed(4)}　${bad?t('前面的词读到了未来图片。','An earlier word reads a future image.'):t('只看 A，改变 B 不会影响这一行。','Only A is visible. Varying B leaves this row unchanged.')}`
}
root.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=+b.dataset.mode;draw()})
root.querySelectorAll('input').forEach(b=>b.oninput=draw)
$('[data-reset]').onclick=()=>{mode=0;$('input[type=range]').value=2;$('input[type=checkbox]').checked=false;draw()}
draw()
},
T44:(root,en)=>{
 const t=(a,b)=>en?b:a;
 root.innerHTML=`<div class="viz"><div class="vizhead"><strong>${t('微批之间断电','Power loss between microbatches')}</strong><button class="reset">${t('复位','Reset')}</button></div>
 <div class="steps44"><div>① ${t('已反传','Backward done')}<b>8</b></div><div>Ⅱ ${t('保存点','Snapshot')}<b>∑g = 8 · n = 1</b></div><div>② ${t('下一批','Next batch')}<b>0 + 0 + 0</b></div></div>
 <div class="adjust"><label><input type="checkbox" checked> ${t('恢复梯度和计数','Restore gradient and count')}</label><label><input type="checkbox" checked> ${t('从第二批继续','Resume at batch two')}</label></div>
 <div class="read" aria-live="polite"></div><div class="desc"></div></div><small>${t('本书自拟梯度示例，学习率 0.1，初值 1，普通梯度下降。','Illustrative gradients. Learning rate 0.1, initial weight 1, plain gradient descent.')}</small>`
 const [g,start]=root.querySelectorAll('input')
 function draw(){
  let n=+g.checked+Number(!start.checked), grad=8*n/(3+n)
  root.querySelector('.read').innerHTML=[['∇',2,t('连续','Reference')],['∇',grad,t('恢复','Resumed')]].map(([name,x,k],i)=>`<div>${k} · ${name} = ${i?8*n:8}/${i?3+n:4} = ${x.toFixed(2)} · w → ${(1-.1*x).toFixed(2)}<div style="height:10px;margin:4px 0 12px;border-radius:3px;background:${i?'var(--gold)':'var(--cold)'};width:${x/4*100}%"></div></div>`).join('')
  root.querySelector('.desc').textContent=[t('漏掉了第一批，权重没有动。','The first contribution was lost. The weight did not change.'),start.checked?t('梯度和游标都接上了，每个目标恰好出现一次。','Gradient and cursor agree. Each target counted once.'):t('从头重算也能对上，但前提是第一批可以原样重放。','Recomputing works if the first batch can be replayed exactly.'),t('同一批既恢复又重算，分子加了两次 8，分母也多了一项。','Restoring and recomputing double-counted the eight and added one to the denominator.')][n]
 }
 root.querySelector('button').onclick=()=>{g.checked=start.checked=true;draw()};g.onchange=start.onchange=draw;draw()
},
Q23:(root,en)=>{
 const {t,fmt,$,row,tile,ctl,ck,mount,note}=experimentKit(root,en)
mount(t('前缀会跟着末词变吗？','Can a suffix change the prefix?'),ck('flip',t('翻转最后一行','Flip final row'),true)+ck('unsafe',t('用全允许表替换因果表','Replace causal mask with all ones')),({flip,unsafe})=>{
  const z=1/Math.sqrt(1.00001), x=[1,1,flip?-1:1], v=x.map(a=>a*z);
  const read=i=>v.slice(0,unsafe?3:i+1).reduce((a,b)=>a+b,0)/(unsafe?3:i+1);
  const y=x.map((a,i)=>a+read(i)),delta=Math.abs(y[0]-1-z);
  return row(t('输入 x','Input x'),x.map(a=>tile(a,a>0?.75:.25)))+
   [0,1,2].map(i=>row('Q'+i+' → V',v.map((a,j)=>unsafe||j<=i?tile(fmt(1/(unsafe?3:i+1)),1/(unsafe?3:i+1)):tile('×',0,true)))).join('')+
   row(t('输出 y','Output y'),y.map(a=>tile(fmt(a),Math.abs(a)/2)))+
   note(t('前两行相对未翻转时的最大变化','Largest prefix change from unflipped input')+'　<strong>'+fmt(delta)+'</strong> · '+(delta>1e-5?t('第三列分到了权重。','Column 3 received weight.'):t('保持翻转，切换许可规则。','Keep the last row flipped and switch the rule.')),delta>1e-5)
})
},
Q30:(root,en)=>{
 const {t,fmt,$,row,tile,ctl,ck,mount,note}=experimentKit(root,en)
mount(t('续写时的两个起点','Two offsets for continuation'),ctl('a',t('请求 A','Request A'),0,9,3)+ctl('b',t('请求 B','Request B'),0,9,7)+ck('again',t('错误地再转一次','Rotate twice by mistake')),({a,b,again})=>{
  const bars=(start,name)=>row(name,Array.from({length:9},(_,j)=>tile(j,j===start||j===start+1?1:0)));
  const disc=(start,offset,label)=>{
   let m=start*(again?2:1);
   return '<g transform="translate('+offset+',74)"><circle r="53" fill="#292746" stroke="#8986b5"/><path d="M-58 0H58 M0 -58V58" stroke="#555276"/>'+
    [start,m].map((r,i)=>'<path d="M0 0 L'+(50*Math.cos(r))+' '+(-50*Math.sin(r))+'" stroke="'+(i?'#b8a4ff':'#ffbe81')+'" stroke-width="'+(i?3:5)+'"/>').join('')+
    '<circle cx="'+(50*Math.cos(m))+'" cy="'+(-50*Math.sin(m))+'" r="4" fill="#b8a4ff"/><text text-anchor="middle" y="72" font-size="12" fill="#b8a4ff">'+label+' · '+m+' rad</text></g>'
  };
  return bars(a,'A · [ '+a+', '+(a+1)+' ]')+bars(b,'B · [ '+b+', '+(b+1)+' ]')+
    (Math.max(a,b)>7?note(t('越界。九行表只允许 0 至 8。','Out of range. The nine rows run from 0 to 8.'),true):
    '<svg viewBox="0 0 320 154" role="img" aria-label="'+t('首个新词的旋转角','First new token angle')+'">'+disc(a,80,'A')+disc(b,240,'B')+'</svg>'+
    note(t('每条请求的第一个新词。金色为正确角度，紫色为实际角度。','First new token per request. Gold shows the expected angle, purple the applied angle.')+' A = ['+fmt(Math.cos(a*(again?2:1)))+', '+fmt(Math.sin(a*(again?2:1)))+']',again))
})
},
Q32:(root,en)=>{
 const {t,fmt,$,row,tile,ctl,ck,mount,note}=experimentKit(root,en)
mount(t('第 4 行读取六个键','Row 4 reads six keys'),ctl('h',t('头编号 h','Head h'),0,3,0)+ctl('boost',t('第 0 列内容优势','Content boost at 0'),0,2,0,.25)+ck('old',t('旧式符号','Legacy sign'))+ck('future',t('关闭因果遮罩','Remove causality')),({h,boost,old,future})=>{
  const m=2**(-2*(h+1)), bias=[0,1,2,3,4,5].map(j=>-m*(old?j-4:Math.abs(j-4)));
  let z=bias.map((b,j)=>b+(j===5?(future?1000:-Infinity):j===0?boost:0));
  const weights=z.map(v=>Math.exp(v-Math.max(...z))), total=weights.reduce((a,b)=>a+b,0);
  return row('j',[0,1,2,3,4,5].map(i=>tile(i)))+row(t('偏置','Bias'),bias.map(v=>tile(fmt(v),Math.abs(v))))+
   row(t('概率','Probability'),weights.map((v,j)=>j===5&&!future?tile('×',0,true):tile(fmt(v/total),v/total)))+
   note('m = '+m+' · '+(future?t('未来列的分数 1000 压倒了其他列。','The future score of 1000 dominates.'):('P(0) / P(4) = <strong>'+fmt(Math.exp(z[0]-z[4]))+'</strong>')),old||future)
})
},
Q57:(root,en)=>{
 const {t,fmt,$,row,tile,ctl,ck,mount,note}=experimentKit(root,en)
mount(t('图块能改写哪一行？','Which rows can the patches change?'),ctl('gate',t('门值','Gate'),-.5,1,.2,.1)+ck('a',t('样本 A 首块可见','A can read patch 1'),true)+ck('b',t('样本 B 首块可见','B can read patch 1')),({gate,a,b})=>{
  const show=(ok,n)=>row((n?'B':'A')+t(' · 图块',' · Patches'),[0,1,2,3,4].map(j=>tile(ok&&j===0?'2':'×',ok&&j===0?1:0,!ok||j>0)))+
   row(t('三个词','Text input'),[0,1,2].map(j=>tile(3*n+j)))+
   row(t('输出','Output'),[0,1,2].map(j=>tile(fmt(3*n+j+(ok?2*gate:0)),ok?Math.abs(gate):0)));
  return show(a,0)+show(b,1)+note(t('每词增量','Increment per token')+'　A = <strong>'+fmt(a?2*gate:0)+'</strong>　B = <strong>'+fmt(b?2*gate:0)+'</strong> · '+(gate===0?t('零门会掩盖无效的遮罩。','A zero gate can hide a mask error.'):t('每个样本只有一份图块许可表。','All tokens in a sample share patch permissions.')))
})
},
Q84:(root,en)=>{
 const {t,fmt,$,row,tile,ctl,ck,mount,note}=experimentKit(root,en)
mount(t('两个半字节拼成一个字节','Pack two nibbles per byte'),ctl('v',t('第 3 个值','Third value'),-7,7,4.2,.1)+ck('old',t('写入偏移改成 +7','Write with a +7 offset'))+ck('readOld',t('读取偏移改成 −7','Read with a −7 offset')),({v,old,readOld})=>{
  const rounded=v%1===0.5||v%1===-.5?2*Math.round(v/2):Math.round(v);
  const q=[-7,2,rounded], n=[...q.map(a=>a+(old?7:8)),old?0:8], bytes=[n[1]*16+n[0],n[3]*16+n[2]];
  const dec=n.slice(0,3).map(a=>a-(readOld?7:8));
  return row(t('量化整数','Grid values'),[...q,0].map((a,i)=>tile(a,0,i===3)))+
    row(t('低 · 高 · 低 · 高','Low · high · low · high'),n.map((a,i)=>tile(a.toString(2).padStart(4,'0'),a/15,i===3)))+
    row(t('打包字节','Bytes'),bytes.map(a=>tile(a+' · 0x'+a.toString(16).toUpperCase(),a/255)))+
    row(t('解码结果','Decoded'),dec.map(a=>tile(a,Math.abs(a)/8)))+
    note(old===readOld?t('编解码约定相同。阴影通道为补位，不进入输出。','Offsets agree. Discard the shaded padding channel.'):t('偏移不一致。三个通道的误差都是 ','Offsets disagree. Each channel is off by ')+(dec[0]-q[0]),old!==readOld)
})
},
Q94:(root,en)=>{
 const {t,fmt,$,row,tile,ctl,ck,mount,note}=experimentKit(root,en)
let mu=3, trace=[];
mount(t('点选一个允许抽取的词','Choose an eligible token'),'',()=>{
 const bits=[1,2,3,3], p=bits.map(b=>2**(-b)),ok=bits.map((b,i)=>b<=mu||i===0),den=p.reduce((s,v,i)=>s+(ok[i]?v:0),0);
 return row(t('原概率','Original p'),p.map(x=>tile(x,x)))+row(t('比特','Bits'),bits.map((b,i)=>tile(b,b/3,!ok[i])))+
  row(t('抽样概率','Sampling p'),p.map((x,i)=>ok[i]?tile(fmt(x/den),x/den):tile('×',0,true)))+
  '<div class="xbuttons">'+bits.map((b,i)=>'<button data-pick="'+i+'" '+(ok[i]?'':'disabled')+'>'+t('词 ','Token ')+(i+1)+'</button>').join('')+'</div>'+
  note('τ = 2 · η = 0.5 · μ = <strong>'+fmt(mu)+'</strong><br>'+ (trace.length?trace.slice(-5).join('<br>'):t('先选词 3，再选词 1。','Try token 3 followed by token 1.')));
});
const reset=$('[data-reset]');
const render=reset.onclick;
reset.onclick=()=>{mu=3;trace=[];render()};
root.querySelector('.xbody').onclick=e=>{
 const i=e.target.dataset.pick;if(i===undefined||e.target.disabled)return;
 const b=[1,2,3,3][Number(i)],next=mu-.5*(b-2);
 trace.push(mu+' − 0.5 × ('+b+' − 2) = '+next);mu=next;
 render();
 const btn=$('[data-pick="'+i+'"]');(btn.disabled?$('[data-pick="0"]'):btn).focus({preventScroll:true});
}
}
}

// Two equiprobable 8 x 8 stripe images. The posterior log likelihood ratio
// is 2 sqrt(A_t) <x_t,stripe> / (1-A_t). Its half gives the tanh argument.
const truth=Array.from({length:64},(_,i)=>i%8===3||i%8===4?1:-1)
function sample(seed){
 let s=seed
 const rand=()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return (s+.5)/4294967296}
 const normal=()=>Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand())
 const frames=[]
 let x=truth.map(normal)
 for(let t=64;t>=1;t--){
  const A=.8**t,r=Math.sqrt(A),sigma=Math.sqrt(1-A)
  const L=r/(1-A)*x.reduce((sum,v,i)=>sum+v*truth[i],0)
  const rho=Math.tanh(L),clean=truth.map(a=>a*rho)
  const noise=x.map((v,i)=>(v-r*clean[i])/sigma)
  const mean=x.map((v,i)=>(v-.2*noise[i]/sigma)/Math.sqrt(.8))
  const variance=.2*(1-.8**(t-1))/(1-A)
  const z=t===1?truth.map(()=>0):truth.map(normal)
  const next=mean.map((v,i)=>v+Math.sqrt(variance)*z[i])
  frames.push({x,t,z,next,clean,mean,variance,noise,p:(1+rho)/2})
  x=next
 }
 return frames
}
const panel=(x,i,label)=>{
 const shade=y=>Math.round(130+115*Math.max(-1,Math.min(1,y)))
 const at=(i,n)=>n===0?i%8:Math.floor(i/8)
 return '<div><svg viewBox="0 0 80 80" role="img" aria-label="'+label+'">'+x.map((v,k)=>'<rect x="'+at(k,0)*10+'" y="'+at(k,1)*10+'" width="10" height="10" fill="rgb('+[shade(v),shade(v),shade(v)].join(',')+')"/>').join('')+'<rect x="'+(at(i,0)*10+1)+'" y="'+(at(i,1)*10+1)+'" width="8" height="8" fill="none" stroke="#ff9232" stroke-width="1.6"/></svg>'+label+'<br><b>'+x[i].toFixed(4)+'</b></div>'
}
function reverse(el,lang){
 const t=(a,b)=>lang==='en'?b:a
 let i=27,n=0
 const paths=[sample(5),sample(43),sample(7)]
 el.classList.add('labA')
 el.innerHTML='<section><h4 class="a-title"><span>'+t('图','Fig.')+' 37.2</span>'+t('从噪声到条纹的 64 步','From noise to a stripe in 64 steps')+'</h4><div class="a-frame"><div class="rtools">'+
 '<label>'+t('轨迹','Path')+' <select><option>A</option><option>B</option><option>C</option></select></label><label>'+t('像素','Pixel')+' <select><option value="27">(3, 3)</option><option value="25">(1, 3)</option></select></label><button>↺ '+t('复位','Reset')+'</button></div>'+
 '<div class="rstep"><b>t = 64</b><input aria-label="'+t('已完成步数','Completed steps')+'" type="range" min="0" max="63" value="0"><b>t = 1</b></div>'+
 '<div class="rbody" aria-live="polite"></div></div><p class="a-blurb">'+t('两种反色条纹先验各占一半，每步 β = 0.2。程序按两种似然直接计算条件均值。三条轨迹各用固定的随机数，向右拖动时剩余步数减少。橙框标出同一像素，显示时才截断亮度。','The two opposite stripes have equal prior probability. At each step β = 0.2. The conditional mean comes directly from the two likelihoods. Each path has fixed random draws. Moving right reduces the steps remaining. The orange square tracks one pixel. Only displayed intensities are clipped.')+'</p></section>'
 const get=s=>el.querySelector(s),slide=get('input'),[a,b]=el.querySelectorAll('select')
 function draw(){
  i=+b.value;n=+slide.value
  const {t:k,x,clean,mean,variance,next,p,z}=paths[a.selectedIndex][n]
  get('.rbody').innerHTML='<div class="rpics">'+[x,clean,mean,next].map((v,j)=>panel(v,i,[t('当前','Current')+' · '+k,t('原图估计','Clean estimate'),t('上一步均值','Step mean'),t('采样','Sample')+' · '+(k-1)][j])).join('')+'</div>'+
   '<div class="rformula">'+t('亮纹的后验概率','Posterior probability of a bright stripe')+'　'+(p*100).toFixed(2)+'%<br>'+mean[i].toFixed(4)+' + √'+variance.toFixed(5)+' × ('+z[i].toFixed(4)+') ≈ '+next[i].toFixed(4)+'</div>'+
   '<div class="rend">'+(k===1?t('最后一步的方差为零，采样像素就是均值。','The final variance is zero. The sample equals the mean.'):t('原图估计综合了整张图。采样时，程序在上一步的均值上再加一项独立噪声。','Every pixel contributes to the clean estimate. A fresh noise draw separates the sample from the step mean.'))+'</div>'
 }
 get('button').onclick=()=>{a.selectedIndex=0;b.selectedIndex=0;slide.value='0';draw()}
 slide.oninput=a.onchange=b.onchange=draw
 draw()
}

registry.reverse=reverse;

const styles = `.labA{--aa:#86e4c7;--ab:#b8a4ff;--ac:#ffbe81;--ai:#ebeafc;--al:#555276;--am:#22464f;--ap:#403965;--ah:#50404c;--af:var(--ui,system-ui);--ao:var(--mono,monospace);container:calcbox / inline-size;display:block;max-width:100%;margin:1.65rem 0;color:var(--ai);font:14px/1.62 var(--af);text-align:left;overflow-wrap:anywhere}
.labA *{box-sizing:border-box;letter-spacing:normal}
.labA .a-title{display:flex;align-items:baseline;gap:12px;margin:0 0 .65rem;font:600 16px/1.5 var(--af);text-align:left}
.labA .a-title span{font:500 13px var(--ao);color:var(--aa);white-space:nowrap}
.labA .a-frame{background:#232241;border:1px solid #555276;border-radius:10px;min-width:0}
.labA .a-head,.labA .a-row,.labA .a-set,.labA .a-select,.labA .a-rng{display:flex;gap:7px;align-items:center;flex-wrap:wrap}
.labA .a-head{padding:15px;gap:12px 19px;border-bottom:1px solid var(--al);font-size:13px;background:#292746;border-radius:10px 10px 0 0}
.labA .a-rng{flex:1 1 148px;max-width:300px}
.labA input[type=range]{min-width:65px;flex:1 1 70px;width:auto;max-width:235px;accent-color:var(--aa);height:28px;cursor:pointer;margin:0}
.labA output{font:600 13px var(--ao);color:var(--aa)}
.labA button{appearance:none;display:inline-flex;justify-content:center;align-items:center;cursor:pointer;border:1px solid #555276;color:var(--ai);border-radius:5px;min-height:33px;padding:5px 10px;background:#35325b;font:500 13px/1.35 var(--af);white-space:normal;text-align:center;box-shadow:none;margin:0}
.labA button:hover{background:#292746;border-color:#8986b5}
.labA button[aria-pressed=true]{background:var(--aa);border-color:var(--aa);color:#232241}
.labA button.a-reset{margin-inline-start:auto;background:none;border:none;color:#c6c5e3;text-decoration:underline;text-underline-offset:4px;padding:4px}
.labA :focus-visible{outline:3px solid #ffbe81;outline-offset:3px}
.labA .a-body{padding:18px;min-width:0}
.labA .a-row{justify-content:space-between;gap:10px}
.labA .a-value,.labA .a-result{font:600 14px/1.6 var(--ao);font-variant-numeric:tabular-nums}
.labA .a-result{color:var(--aa);background:var(--am);border-left:3px solid var(--aa);border-radius:2px;padding:10px 13px;margin-top:15px}
.labA .a-result.bad{color:var(--ac);background:var(--ah);border-color:#ffbe81}
.labA .a-blurb{margin:10px 0 0;font:400 13px/1.7 var(--af);color:#c6c5e3;text-align:left}
.labA .a-sub{font:500 12px/1.55 var(--af);color:#c6c5e3}
.labA .a-hint{font:400 13px/1.6 var(--af);padding:12px 16px;color:#c6c5e3;border-top:1px solid var(--al);background:#302e54;border-radius:0 0 10px 10px}
.labA .a-head .a-set{gap:4px}
.labA .a-heat{display:grid;gap:5px;grid-template-columns:repeat(var(--cols),minmax(0,1fr));border:0;background:none;margin:0;width:100%;align-content:center}
.labA .a-heat>*{padding:6px 1px;display:flex;align-items:center;justify-content:center;font:500 13px/1.35 var(--ao);border-radius:4px;position:relative;min-height:32px;background:#393661;min-width:0}
.labA .a-heat b{font-weight:700;background:var(--am);color:var(--aa)}
.labA .a-heat .a-hot{color:var(--ac);background:var(--ah)}
.labA .a-heat .a-cool{color:var(--ab);background:var(--ap)}
.labA .a-heat .a-sel{outline:2px solid #ffbe81;outline-offset:-1px}
.labA .a-heat .a-ghost{background:repeating-linear-gradient(135deg,#292746,#292746 5px,#393661 5px,#393661 7px);color:#c6c5e3}
.labA .a-heat .a-label{font:500 12px/1.35 var(--af);background:transparent;color:#c6c5e3;justify-content:flex-start}
.labA .a-heat .a-label.top{justify-content:center}
.labA .a-heat .a-mass{width:calc(100% - 8px);position:absolute;bottom:4px;left:4px;display:flex;height:4px}
.labA .a-mass i{background:var(--aa);border-radius:1px}
.labA .a-heat .a-tall{min-height:42px;padding-bottom:9px}
.labA .a-stack{display:flex;min-height:28px;align-items:stretch;background:#393661;border-radius:4px;overflow:hidden}
.labA .a-stack i{display:block;background:var(--aa)}
.labA .a-stack i+i{background:#b8a4ff}
.labA .a-key{color:var(--aa);font-weight:600}
.labA .a-key.alt{color:var(--ab)}
.labA svg{max-width:100%;width:100%;height:auto;display:block;overflow:visible;margin:0 auto}
.labA svg text{font:500 15px var(--ao);fill:var(--ai);text-anchor:middle}
.labA svg .a-note{font:500 14px var(--af)}
.labA .a-pairs{display:grid;gap:13px;grid-template-columns:1fr 1fr}
.labA .a-pairs>div{display:grid;align-content:start;gap:6px}
.labA .a-films{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:7px;align-items:stretch}
.labA .a-films button{display:flex;flex-direction:column;gap:5px;width:100%;min-width:0;padding:4px;font:500 12px var(--ao)}
.labA canvas{display:block;width:100%;height:auto;aspect-ratio:1;image-rendering:pixelated;border-radius:2px;margin:0}
.labA canvas[data-field]{max-width:205px;cursor:crosshair}
.labA .a-current{display:grid;grid-template-columns:minmax(132px,205px) 1fr;align-items:center;gap:19px;margin:18px auto 10px}
.labA .a-current .a-stack{margin:8px 0;height:12px;min-height:12px}
.labA .a-layer{display:grid;grid-template-columns:1fr 1fr 1fr;gap:13px;align-items:center;margin:0 0 12px}
.labA .a-layer>div{text-align:center;display:flex;flex-direction:column;gap:4px}
.labA .a-pixels{display:grid;grid-template-columns:repeat(16,1fr);gap:2px;max-width:270px;width:100%;border-radius:3px}
.labA .a-pixels b{height:8px;border-radius:1px}
.labA .a-stat{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center}
@container calcbox (max-width:540px){
.labA .a-head,.labA .a-body{padding:12px}.labA .a-head{gap:10px 13px}
.labA .a-pairs,.labA .a-current,.labA .a-stat{grid-template-columns:1fr}
.labA .a-current{gap:12px}.labA canvas[data-field]{margin:0 auto;max-width:190px}
.labA .a-title{font-size:15px;gap:8px}.labA .a-layer{gap:8px}.labA .a-layer .a-sub{font-size:11px}
.labA .a-heat{gap:4px}.labA .a-heat>*{font-size:12px;padding-left:0;padding-right:0}
.labA .a-heat .a-label{font-size:11px}.labA .a-result{font-size:13px;padding:10px}
.labA .a-films{gap:4px}.labA .a-films button{padding:2px;font-size:10px}
.labA button{min-height:36px}.labA .a-pixels{max-width:100%}.labA .a-head .a-rng{max-width:none}
}
@container calcbox (max-width:380px){
.labA .a-layer{grid-template-columns:1.35fr .8fr 1fr;gap:6px}
.labA .a-layer .a-heat{gap:3px}
.labA .a-layer .a-heat>*{font-size:11px;min-height:30px}
}

/* All diagram rules live under .qbLab. */
.qbLab {
 --qb-ink:#ebeafc;--qb-cold:#86e4c7;--qb-hot:#ffbe81;--qb-soft:#c6c5e3;--qb-edge:#555276;--qb-mist:#292746;--qb-apricot:#50404c;--qb-mono:var(--mono,monospace);
 container-type:inline-size;box-sizing:border-box;min-width:0;width:100%;margin-block:1.65rem;
 color:var(--qb-ink);background:#232241;border:1px solid var(--qb-edge);border-radius:9px;
 font:14px/1.55 var(--ui,system-ui);font-variant-numeric:tabular-nums;text-align:left;overflow-wrap:anywhere;letter-spacing:0;
}
.qbLab *,.qbLab *::before,.qbLab *::after {box-sizing:border-box}
.qbLab .qb-top,.qbLab .qb-controls,.qbLab .qb-key,.qbLab .qb-counts {display:flex;align-items:center;gap:10px 16px;flex-wrap:wrap}
.qbLab .qb-top {padding:12px 16px;justify-content:space-between;background:var(--qb-mist);border-radius:9px 9px 0 0}
.qbLab .qb-title {display:flex;align-items:center;gap:10px;font-weight:670;flex:1;font-size:16px;line-height:1.45}
.qbLab .qb-title::before {content:"";width:5px;height:5px;background:var(--qb-cold);flex:none;margin:0 5px 7px 0;box-shadow:0 7px var(--qb-cold),7px 7px var(--qb-cold),7px 0 var(--qb-hot)}
.qbLab .qb-controls {padding:13px 16px;border-bottom:1px solid var(--qb-edge);gap:8px 20px}
.qbLab .qb-group {display:flex;flex-wrap:wrap;gap:4px;align-items:center;min-width:0;max-width:100%}
.qbLab .qb-group > span {color:var(--qb-soft);margin-right:4px;font-size:13px}
.qbLab button {appearance:none;display:inline-flex;align-items:center;justify-content:center;font:550 13px/1.3 var(--ui,system-ui);cursor:pointer;width:auto;min-width:32px;max-width:100%;min-height:34px;height:auto;white-space:normal;margin:0;padding:6px 10px;text-transform:none;letter-spacing:normal;color:var(--qb-ink);background:#302e54;border:1px solid var(--qb-edge);border-radius:5px;box-shadow:none}
.qbLab button:hover {border-color:var(--qb-cold)}
.qbLab button[aria-pressed=true] {background:var(--qb-cold);border-color:var(--qb-cold);color:#232241}
.qbLab .qb-reset {color:var(--qb-cold);background:transparent;border-color:transparent;padding-inline:5px}
.qbLab button:focus-visible,.qbLab input:focus-visible {outline:3px solid #ffbe81;outline-offset:2px}
.qbLab .qb-slide {display:flex;align-items:center;gap:10px;min-width:min(238px,100%);flex:1;font-size:13px;flex-wrap:wrap}
.qbLab .qb-slide > span {color:var(--qb-soft)}
.qbLab .qb-slide input[type=range] {accent-color:var(--qb-cold);cursor:pointer;min-width:90px;flex:1;max-width:100%;height:30px;margin:0}
.qbLab .qb-slide output {font:600 13px var(--qb-mono);color:var(--qb-cold);min-width:4ch}
.qbLab .qb-body {padding:18px 16px 10px}
.qbLab .qb-caption {color:var(--qb-soft);padding:0 16px 16px;font-size:13px}
.qbLab .qb-note {background:var(--qb-mist);color:#86e4c7;padding:10px 12px;margin-top:14px;border-left:3px solid var(--qb-cold);border-radius:0 5px 5px 0}
.qbLab .qb-note b {color:inherit}
.qbLab .qb-ink {color:var(--qb-cold)} .qbLab .qb-hot {color:var(--qb-hot)}
.qbLab .qb-muted {color:var(--qb-soft);font-size:13px}
.qbLab .qb-num {font:500 13px/1.6 var(--qb-mono)}
.qbLab .qb-key {font-size:12px;gap:5px 13px;color:var(--qb-soft)}
.qbLab .qb-key > span {display:inline-flex;align-items:center;gap:6px}
.qbLab .qb-key i {width:11px;height:11px;border-radius:2px;border:1px solid var(--qb-edge)}
.qbLab .qb-counts {margin-top:12px;justify-content:space-between;gap:7px 16px}
.qbLab .qb-reading {display:flex;gap:2px;flex-direction:column;color:var(--qb-soft);font-size:12px}
.qbLab .qb-reading > b {font:600 16px/1.45 var(--qb-mono);color:var(--qb-ink)}
.qbLab .qb-meter {position:relative;background:#393661;display:flex;min-width:0;border-radius:4px;height:26px}
.qbLab .qb-meter > i {display:block;background:var(--qb-cold);height:100%;border-radius:3px;flex:none}
.qbLab .qb-marker {position:absolute;bottom:-4px;top:-4px;border-left:2px dashed var(--qb-hot);pointer-events:none}
.qbLab .qb-grid {display:grid;grid-template-columns:repeat(var(--qb-cols), minmax(0,1fr));gap:6px;align-items:stretch}
.qbLab .qb-grid > div {min-width:0}
.qbLab .qb-cell {min-width:0;min-height:42px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;padding:6px 1px;font:500 13px/1.45 var(--qb-mono);color:var(--qb-ink);border:1px solid var(--qb-edge);background:#302e54;border-radius:4px}
.qbLab .qb-cell small {font:500 12px/1.5 var(--ui,system-ui);color:inherit}
.qbLab .qb-on {background:var(--qb-cold);color:#302e54;border-color:var(--qb-cold)}
.qbLab .qb-warm {background:var(--qb-apricot);color:var(--qb-hot);border-color:#8e674e}
.qbLab .qb-hatch {background:repeating-linear-gradient(130deg,#292746,#292746 4px,#393661 4px,#393661 6px);color:var(--qb-soft);border-style:dashed}
.qbLab .qb-line {margin:12px 0 5px;color:var(--qb-soft);font-size:13px}
.qbLab .qb-track {display:flex;height:42px;position:relative;gap:0;align-items:stretch}
.qbLab .qb-track > span {display:grid;place-items:center;border:1px solid #555276;background:var(--qb-mist);border-radius:3px;font:600 13px var(--qb-mono);color:var(--qb-cold)}
.qbLab .qb-track > .qb-gap {background:#232241;border-style:dashed;color:var(--qb-soft)}
.qbLab .qb-track > .qb-window {position:absolute;top:0;bottom:0;background:var(--qb-apricot);border-color:#8e674e;color:var(--qb-hot)}
.qbLab .qb-track > .qb-bound {position:absolute;border:none;background:none;top:-43px;bottom:0;border-left:1px dashed #86e4c7;border-radius:0;pointer-events:none}
.qbLab .qb-time-scale {display:flex;justify-content:space-between;font:12px var(--qb-mono);color:var(--qb-soft);margin-block:6px}
.qbLab .qb-slotrow {display:grid;grid-template-columns:3ch 1fr;gap:9px;align-items:center;margin:9px 0}
.qbLab .qb-slotrow .qb-cell {min-height:32px;padding:4px 0}
.qbLab .qb-slotrow .qb-grid {gap:3px}
.qbLab .qb-slots {display:flex;align-items:center;flex-wrap:wrap;gap:6px;justify-content:space-between}
.qbLab .qb-rulers {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;text-align:center;margin-top:14px}
.qbLab .qb-rulers > div {min-width:0;background:#292746;border-radius:6px;padding:9px 4px;color:var(--qb-cold);font-size:13px}
.qbLab .qb-rulers > div:first-child {color:var(--qb-hot);background:#50404c}
.qbLab .qb-rulers svg {display:block;width:min(100%,148px);height:auto;margin:4px auto;overflow:visible;color:inherit}
.qbLab .qb-axis-picker {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px;max-width:360px;margin:auto}
.qbLab .qb-axis-picker button {background:#292746;font:13px var(--qb-mono);padding:6px 2px}
.qbLab .qb-axis-picker .qb-col {background:#22464f;color:#86e4c7}
.qbLab .qb-axis-picker .qb-row {background:var(--qb-apricot);color:var(--qb-hot)}
.qbLab .qb-axis-picker button[aria-pressed=true] {background:var(--qb-cold);color:#232241}
.qbLab .qb-picker-wrap {display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:center}
.qbLab .qb-picker-wrap .qb-axis-picker {margin:0}
.qbLab .qb-bar {display:grid;grid-template-columns:62px minmax(0,1fr) 92px;gap:10px;align-items:center;padding-block:8px}
.qbLab .qb-bar > :last-child {text-align:right}
.qbLab .qb-bar .qb-meter {height:18px}
.qbLab .qb-rail {height:4px;border-radius:2px;margin:8px 0;background:#555276;position:relative}
.qbLab .qb-dot {display:block;position:absolute;border-radius:50%;width:12px;height:12px;top:50%;transform:translate(-50%,-50%);background:var(--qb-cold);border:2px solid var(--qb-cold)}
.qbLab .qb-coldmark {background:#35325b;border-color:var(--qb-hot);border-radius:1px}
.qbLab .qb-mask {margin-top:8px;align-items:center;grid-template-columns:3ch repeat(5,minmax(0,1fr))}
.qbLab .qb-mask > span {text-align:center}
.qbLab .qb-mask .qb-cell {min-height:46px}
.qbLab .qb-reorder {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.qbLab .qb-mid {text-align:center}
.qbLab .qb-reorder .qb-grid {gap:4px}
.qbLab .qb-reorder .qb-line {margin-top:0}
.qbLab .qb-flow {display:flex;align-items:center;justify-content:space-between;gap:10px}
.qbLab .qb-masses {display:flex;position:relative;height:38px;margin-top:10px;background:var(--qb-mist);border-radius:4px}
.qbLab .qb-mass {display:grid;place-items:center;color:#232241;font:600 13px var(--qb-mono);box-shadow:inset 1px 0 0 white;white-space:nowrap;overflow:hidden}
.qbLab .qb-masses > .qb-marker {border:0;width:2px;margin-left:-1px;background:#ffbe81;box-shadow:0 0 0 1px #302e54}
.qbLab .qb-scatter {display:block;position:relative;height:104px;margin:6px 8% 0}
.qbLab .qb-scatter:before {content:"";position:absolute;top:60%;width:100%;height:1px;background:#8986b5}
.qbLab .qb-point {position:absolute;transform:translate(-50%,-50%);top:60%;height:12px;width:12px;background:var(--qb-cold);border:2px solid var(--qb-cold);border-radius:50%}
.qbLab .qb-point:after {content:attr(data-mark);position:absolute;top:13px;left:50%;transform:translateX(-50%);font:13px var(--qb-mono);white-space:nowrap}
.qbLab .qb-point.qb-center {border:2px solid var(--qb-hot);background:#35325b;border-radius:0;top:60%}
.qbLab .qb-point.qb-center:after {top:auto;bottom:18px;color:var(--qb-hot)}
.qbLab .qb-point.qb-copy {top:43%;background:var(--qb-cold)}
.qbLab .qb-point.qb-skip {background:#35325b;border:2px dashed #8986b5}
@container (max-width:490px){
 .qbLab .qb-controls,.qbLab .qb-body,.qbLab .qb-top {padding-inline:10px}
 .qbLab .qb-caption {padding:0 10px 12px}
 .qbLab .qb-group {gap:4px}
 .qbLab button {padding-inline:7px}
 .qbLab .qb-top {gap:5px}
 .qbLab .qb-title {font-size:15px}
 .qbLab .qb-grid {gap:4px}
 .qbLab .qb-slotrow .qb-grid {gap:2px}
 .qbLab .qb-slotrow .qb-cell {font-size:11px}
 .qbLab .qb-bar {grid-template-columns:50px minmax(0,1fr) 86px;gap:8px;font-size:13px}
 .qbLab .qb-rulers {gap:4px}
 .qbLab .qb-rulers > div {font-size:12px}
 .qbLab .qb-rulers .qb-num {font-size:12px}
 .qbLab .qb-picker-wrap {grid-template-columns:1fr;gap:8px}
 .qbLab .qb-picker-wrap .qb-axis-picker {width:100%;margin:auto}
 .qbLab .qb-reorder {grid-template-columns:1fr;gap:10px}
 .qbLab .qb-reorder .qb-grid {grid-template-columns:repeat(4,minmax(0,1fr))}
 .qbLab .qb-reorder .qb-cell {font-size:12px}
}
@media (prefers-reduced-motion:no-preference){.qbLab .qb-meter>i {transition:width .15s ease-out}}
@media print {.qbLab .qb-controls,.qbLab .qb-reset {display:none}.qbLab .qb-body {break-inside:avoid}.qbLab {print-color-adjust:exact}}

.qbLab .qb-time-scale {display:grid;grid-template-columns:repeat(3,1fr) 0}
.qbLab .qb-time-scale span {width:max-content}
.qbLab .qb-time-scale span:nth-child(2),.qbLab .qb-time-scale span:nth-child(3) {transform:translateX(-50%)}
.qbLab .qb-time-scale span:last-child {transform:translateX(-100%)}
.qbLab .qb-track .qb-window b {position:relative;z-index:1;background:var(--qb-apricot);padding:2px}

.labC{display:block;max-width:100%;margin:1.6rem 0;font:14px/1.6 var(--ui,system-ui);text-align:left;container-type:inline-size;overflow-wrap:anywhere;--cw:#86e4c7;--cl:#555276;--cd:#c6c5e3;--cm:var(--mono,monospace)}
.labC *{box-sizing:border-box;letter-spacing:normal}
.labC .lc-title{display:flex;gap:12px;align-items:baseline;margin:0 0 .6rem;font:600 16px/1.6 var(--ui,system-ui);color:inherit;text-align:left}
.labC .lc-title span{font:500 13px var(--cm);white-space:nowrap}
.labC .lc-frame{border-radius:10px;border:1px solid var(--cl);background:#232241;color:#ebeafc;color-scheme:dark}
.labC .lc-tools,.labC .lc-ctrl,.labC .lc-choices,.labC .lc-key{display:flex;flex-wrap:wrap;align-items:center;gap:7px;min-width:0}
.labC .lc-tools{gap:12px 18px;padding:13px 16px;background:#292746;border-radius:10px 10px 0 0;border-bottom:1px solid var(--cl);font-size:13px}
.labC .lc-range{flex:1 1 164px;max-width:330px}
.labC .lc-ctrl input[type=range]{cursor:pointer;flex:1 1 68px;accent-color:var(--cw);height:28px;width:auto;min-width:58px;max-width:260px;margin:0}
.labC .lc-ctrl output{font:600 13px var(--cm);color:var(--cw)}
.labC button{border:1px solid #555276;background:#35325b;color:#ebeafc;font:500 13px/1.38 var(--ui,system-ui);border-radius:5px;cursor:pointer;min-height:33px;padding:5px 10px;margin:0;text-align:center;box-shadow:none;white-space:normal}
.labC button:hover{border-color:#c6c5e3;background:#22464f}
.labC button[aria-pressed=true]{color:#232241;background:var(--cw);border-color:var(--cw)}
.labC button:focus-visible,.labC input:focus-visible{outline:3px solid #ffbe81;outline-offset:2px}
.labC .lc-reset{margin-left:auto;background:none;color:var(--cd)}
.labC .lc-graphic{padding:14px 16px 8px}
.labC svg.lc-map{display:block;width:100%;max-width:550px;height:auto;aspect-ratio:340/166;margin:auto;overflow:visible}
.labC .lc-map text{font-family:var(--ui,system-ui);letter-spacing:0;font-variant-numeric:tabular-nums}
.labC .lc-key{gap:4px 18px;justify-content:center;color:var(--cd);font-size:13px;margin:.45rem 0 0}
.labC .lc-key span{display:inline-flex;align-items:center;gap:6px}
.labC .lc-key i{width:9px;height:9px;display:inline-block;border-radius:2px}
.labC .lc-read{padding:11px 16px;border-top:1px solid var(--cl)}
.labC .lc-value{color:var(--cw);font:600 14px/1.62 var(--cm);white-space:pre-line;overflow-wrap:anywhere}
.labC .lc-comment{margin:.4em 0 0;color:#c6c5e3;line-height:1.65;text-align:left;font:inherit}
@container (max-width:445px){.labC .lc-tools{gap:9px;padding:10px 12px}.labC .lc-range{max-width:100%;flex-basis:100%}.labC .lc-graphic{padding:11px 5px}.labC .lc-ctrl{gap:5px 9px}.labC .lc-read{padding:11px}.labC .lc-key{gap:3px 10px;font-size:12px}.labC button{min-height:36px;padding:6px 8px}.labC .lc-value{font-size:13px}.labC .lc-title{font-size:15px;gap:9px}}

/* Numerical panels for engineering problems. Container sizing is local to each figure. */
.qd-demo{
 --di:#ebeafc;--da:#86e4c7;--du:#c6c5e3;--dg:#555276;--dp:#292746;--dh:#ffbe81;--dx:#b8a4ff;
 --dm:var(--mono,monospace);
 container-type:inline-size;box-sizing:border-box;width:100%;min-width:0;
 color:var(--di);background:#232241;border:1px solid var(--dg);border-radius:9px;
 margin:1.65rem 0;font:14px/1.55 var(--ui,system-ui);letter-spacing:0;text-align:left;
 font-variant-numeric:tabular-nums;overflow-wrap:anywhere;color-scheme:dark
}
.qd-demo *,.qd-demo *::after,.qd-demo *::before{box-sizing:border-box}
.qd-demo .qd-head,.qd-demo .qd-controls,.qd-demo .qd-set,.qd-demo .qd-pair,.qd-demo .qd-stat,.qd-demo .qd-duo,.qd-demo .qd-bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.qd-demo .qd-head{background:var(--dp);border-radius:9px 9px 0 0;justify-content:space-between;padding:12px 16px}
.qd-demo .qd-title{font-size:16px;line-height:1.45;font-weight:670;display:flex;flex:1;align-items:center;gap:10px}
.qd-demo .qd-title::before{content:"";width:5px;height:5px;background:var(--da);flex:none;margin:0 5px 7px 0;box-shadow:0 7px var(--da),7px 7px var(--da),7px 0 var(--dh)}
.qd-demo .qd-controls{padding:12px 16px;gap:10px 18px;border-bottom:1px solid var(--dg)}
.qd-demo .qd-set{gap:5px;min-width:0}
.qd-demo .qd-set>span,.qd-demo .qd-pair>span{color:var(--du);font-size:13px;margin-right:2px}
.qd-demo button{width:auto;min-width:34px;max-width:100%;min-height:34px;cursor:pointer;white-space:normal;border:1px solid var(--dg);background:#302e54;box-shadow:none;padding:6px 10px;color:var(--di);border-radius:5px;font:550 13px/1.3 var(--ui,system-ui);appearance:none;letter-spacing:0;margin:0}
.qd-demo button:hover{border-color:var(--da)}
.qd-demo button[aria-pressed=true]{color:#232241;background:var(--da);border-color:var(--da)}
.qd-demo :is(button,input):focus-visible{outline:3px solid #ffbe81;outline-offset:2px}
.qd-demo button.qd-reset{background:transparent;color:var(--da);border:1px solid transparent;padding:6px}
.qd-demo button.qd-reset:hover{border-color:var(--dg)}
.qd-demo .qd-pair{flex:1 0 min(100%,220px);max-width:420px;gap:7px}
.qd-demo .qd-pair input{flex:1 1 100px;accent-color:var(--da);padding:0;margin:0;min-width:65px;width:90px;min-height:29px;cursor:pointer}
.qd-demo .qd-pair output{color:var(--da);font:600 14px var(--dm);min-width:25px}
.qd-demo .qd-plot{padding:16px;display:grid;grid-template-columns:minmax(0,1fr);gap:10px;min-width:0}
.qd-demo .qd-stat{align-items:stretch;border:1px solid var(--dg);border-radius:6px;background:var(--dg);gap:1px;overflow:hidden}
.qd-demo .qd-stat>div{flex:1 0 min(100%,104px);min-width:0;padding:8px 12px;background:var(--dp);color:var(--du);font-size:12px}
.qd-demo .qd-stat b{display:block;font:600 16px/1.36 var(--dm);color:var(--da);margin-top:4px}
.qd-demo .qd-label{color:var(--du);font:500 13px/1.45 var(--ui,system-ui)}
.qd-demo .qd-duo{gap:12px 20px;justify-content:space-between}
.qd-demo .qd-duo>div{flex:1 1 min(100%,235px);min-width:0}
.qd-demo .qd-grid{display:grid;grid-template-columns:repeat(var(--dn),minmax(0,1fr));gap:4px;margin:4px 0;align-items:stretch}
.qd-demo .qd-box{border-radius:4px;background:#22464f;color:#86e4c7;min-height:33px;border:1px solid #267366;padding:5px 1px;text-align:center;display:grid;place-content:center;justify-items:center;align-content:center;font:600 14px/1.35 var(--dm);min-width:0}
.qd-demo .qd-box small{font:400 11px/1.4 var(--dm);color:inherit;margin:1px 0}
.qd-demo .qd-box.muted{color:#c6c5e3;border-color:#555276;background:#292746}
.qd-demo .qd-box.hot{color:#ffbe81;border-color:#8e674e;background:#50404c}
.qd-demo .qd-box.cool{color:#b8a4ff;border-color:#8076bf;background:#403965}
.qd-demo .qd-box.faint{color:#c6c5e3;border-color:#555276;background:repeating-linear-gradient(135deg,#292746,#292746 4px,#393661 4px,#393661 5px)}
.qd-demo .qd-box.active{color:#302e54;border-color:var(--da);background:var(--da)}
.qd-demo .qd-box.focus{outline:2px solid #ffbe81;outline-offset:0}
.qd-demo .qd-box.blank{background:none;border-color:transparent}
.qd-demo .qd-box.cut{border-left:4px solid var(--dh)}
.qd-demo .qd-eq{border:1px dashed var(--dg);border-radius:5px;padding:8px;background:#292746;color:var(--di);text-align:center;font:550 14px/1.55 var(--dm);white-space:pre-line}
.qd-demo .qd-note{color:var(--di);line-height:1.65}
.qd-demo .qd-caption{border-top:1px solid #555276;padding:10px 16px;color:#c6c5e3;font-size:13px}
.qd-demo .qd-plot svg{display:block;width:100%;max-width:520px;height:auto;max-height:none;margin:0 auto;font-family:var(--dm);line-height:1.2;background:none;overflow:visible}
.qd-demo .qd-plot svg text{font-family:var(--dm);letter-spacing:0}
.qd-demo .qd-count{font:550 14px var(--dm);color:var(--di);min-width:52px;text-align:right}
.qd-demo .qd-bar{gap:8px;justify-content:space-between}
.qd-demo .qd-track{flex:1 1 100px;min-width:65px;height:15px;border-radius:3px;background:#393661;position:relative}
.qd-demo .qd-track i{border-radius:3px;display:block;height:100%;background:var(--da)}
.qd-demo .qd-bar span:first-child{flex:0 0 min(38%,144px);min-width:0;color:var(--du);font-size:13px}
.qd-demo .qd-pack{display:flex;gap:5px;align-items:stretch}
.qd-demo .qd-pack>div{min-width:0;flex:1 1 auto}
.qd-demo .qd-slice{border:1px solid var(--dg);border-radius:6px;padding:6px;background:#302e54}
.qd-demo .qd-slice .qd-eq{font-size:13px;padding:5px 2px;margin-top:5px}
.qd-demo .qd-vector{max-width:241px;margin:auto}
.qd-demo .qd-narrow{max-width:530px;margin:auto;width:100%}
.qd-demo .qd-cells{display:grid;gap:8px;grid-template-columns:repeat(3,minmax(0,1fr));max-width:536px;width:100%;margin:0 auto}
.qd-demo .qd-cells>div{background:#292746;padding:4px;border-radius:5px;outline:1px solid #555276}
.qd-demo .qd-cells>div.qd-selected{outline:2px solid var(--da);background:#22464f}
.qd-demo .qd-cells .qd-box{padding:4px 0;min-height:29px}
.qd-demo .qd-arrow{text-align:center;color:var(--du);font:16px var(--dm)}
@container(max-width:500px){
 .qd-demo .qd-head,.qd-demo .qd-controls,.qd-demo .qd-plot,.qd-demo .qd-caption{padding:10px}
 .qd-demo .qd-title{font-size:15px}
 .qd-demo .qd-set button{padding:6px 8px}
 .qd-demo .qd-grid{gap:3px}
 .qd-demo .qd-box{font-size:13px;padding:5px 0}
 .qd-demo .qd-stat>div{padding:7px 8px}
 .qd-demo .qd-stat b{font-size:15px}
 .qd-demo .qd-eq{font-size:13px}
 .qd-demo .qd-duo{gap:8px}
 .qd-demo .qd-cells{gap:6px}
}

.xqlab{border:1px solid #555276;background:#232241;color:#ebeafc;padding:clamp(12px,2vw,22px);border-radius:12px;font:14px/1.6 var(--ui,system-ui);container-type:inline-size}.xqlab *{box-sizing:border-box}.xqlab .xhead,.xqlab .xcontrols{display:flex;align-items:center;justify-content:space-between;gap:8px 16px;flex-wrap:wrap}.xqlab .xhead{font-size:16px;margin-bottom:16px}.xqlab button{background:#302e54;border:1px solid #555276;color:#ebeafc;font:14px/1.3 var(--ui,system-ui);padding:7px 10px;border-radius:6px;cursor:pointer}.xqlab button:disabled{color:#8986b5;cursor:default;border-color:#555276}.xqlab button:focus-visible,.xqlab input:focus-visible{outline:3px solid #ffbe81;outline-offset:3px}.xqlab input{accent-color:#b8a4ff;margin-right:6px;cursor:pointer}.xqlab input[type=range]{display:block;width:100%;margin:9px 0}.xqlab .xcontrols label{flex:1 1 160px;cursor:pointer}.xqlab output{float:right;font-weight:bold}.xqlab .xbody{border-top:1px solid #555276;padding-top:12px;margin-top:12px}.xqlab .xrow{display:grid;grid-template-columns:minmax(86px,24%) 1fr;gap:8px;align-items:center;margin:7px 0}.xqlab .xrow b{font-size:12px;font-weight:500;color:#c6c5e3}.xqlab .xrow>div{display:flex;gap:4px}.xqlab .xrow span{font:13px/1.5 var(--mono,monospace);background:linear-gradient(to right,#514b81 var(--x),#292746 var(--x));border-radius:4px;padding:8px 2px;flex:1;text-align:center;overflow-wrap:anywhere}.xqlab .xrow span.off{background:repeating-linear-gradient(135deg,#292746,#292746 4px,#393661 4px,#393661 6px);color:#c6c5e3}.xqlab .xread{padding:9px 12px;border-left:3px solid #b8a4ff;margin-top:14px;background:#393661}.xqlab .xread strong{color:#b8a4ff}.xqlab .xwarn{background:#50404c;border-color:#ffbe81;color:#ffbe81}.xqlab svg{display:block;width:100%;height:auto}.xqlab .xbuttons{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}@container(max-width:460px){.xqlab .xrow{grid-template-columns:1fr;gap:3px}.xqlab .xrow span{font-size:11px}.xqlab .xcontrols label{flex-basis:120px}}

:host{display:block;container-type:inline-size;min-width:0;text-align:start;color:#ebeafc;font:14px/1.6 var(--ui,system-ui);font-variant-numeric:tabular-nums;overflow-wrap:anywhere;color-scheme:dark;letter-spacing:normal}
*,*::before,*::after{box-sizing:border-box}
[hidden]{display:none!important}
.labA,.labC,.qbLab,.qd-demo{margin:0}
.qbLab,.qd-demo{border:none;background:none}
.special .lab-title{display:flex;align-items:baseline;gap:11px;color:#f6f5ff;margin:0 0 11px;font:600 16px/1.45 var(--ui,system-ui)}
.special .lab-title span{font:14px var(--mono,monospace);color:#86e4c7;flex:none}
.special .lab-title strong{flex:1;min-width:0;font-weight:600}
.special .lab-title button{border:1px solid #5e5a80!important;border-radius:5px!important;color:#e2defa!important;background:transparent!important;font:13px/1.4 var(--ui,system-ui)!important;min-height:32px;flex:none;padding:4px 10px!important;cursor:pointer;text-decoration:none;white-space:nowrap}
.special :is(.a-frame,.lc-frame,.vizT33,.xqlab,.viz,figure){background:#232241;border-radius:11px;border:1px solid #58547a;margin:0;color:#ebeafc;font:14px/1.6 var(--ui,system-ui)}
.special :is(.vizT33,.xqlab,.viz,figure){padding:19px 20px}
.special :is(.qb-controls,.qd-controls,.qb-body,.qd-plot,.qd-caption,.qb-caption){background:#232241;border-inline:1px solid #58547a}
.special :is(.a-head,.lc-tools,.qb-controls,.qd-controls){background:#292746;padding:15px 18px;border-radius:10px 10px 0 0}
.special :is(.qb-controls,.qd-controls){border-top:1px solid #58547a}
.special :is(.qd-caption,.qb-caption,.a-hint){border-radius:0 0 10px 10px;padding:12px 18px;background:#232241;font-size:14px;color:#c6c5e3}
.special :is(.qd-caption,.qb-caption){border-top:1px solid #514e75;border-bottom:1px solid #58547a}
.special .qb-on,.special .qd-box.active{color:#232241}
.special :is(.xqlab button,select){font:14px/1.4 var(--ui,system-ui);color:#e2defa;background:#343159;border:1px solid #5e5a80;padding:5px 8px;border-radius:5px;min-height:32px}
.special :is(button,input,select){max-width:100%;cursor:pointer;accent-color:#86e4c7}
.special button[aria-pressed=true]{border-color:#9e90da!important;background:#514c7a!important;color:#fff!important}
.special button:disabled{cursor:default;color:#b9b4d6}
.special button:focus-visible,.special input:focus-visible,.special select:focus-visible{outline:2px solid #ffd477!important;outline-offset:3px}
.special output{color:#86e4c7;font:600 14px var(--mono,monospace)}
.special .xcontrols:empty+.xbody{padding:0;margin:0;border:0}
.special .xrow>div{min-width:0}
.special .qb-marker{box-shadow:0 0 0 1px #232241}
.special .qb-mass{box-shadow:inset 1px 0 #232241}
.special .xrow span{min-width:0}
@media (hover:hover){.special button:enabled:hover{background:#494572!important;color:white!important;border-color:#9e90da!important}}
.special .rtools,.rstep,.adjust{display:flex;align-items:center;flex-wrap:wrap;gap:10px 18px}
.rtools{padding:14px 18px;background:#292746;border-radius:10px 10px 0 0;border-bottom:1px solid #555276}
.rstep{padding:16px 18px;font:14px var(--mono,monospace)}
.rstep input{flex:1;min-width:50px}
.rbody{padding:0 18px 16px}
.rpics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;text-align:center;color:#c6c5e3;font-size:13px}
.rpics b{font:600 14px var(--mono,monospace);color:#f1efff}
.special .rpics svg{margin-bottom:7px;border-radius:4px}
.rformula,.viz .read{margin:16px 0 10px;padding:11px 13px;color:#86e4c7;background:#22464f;font:14px/1.7 var(--mono,monospace);border-left:3px solid #86e4c7}
.steps44{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;margin-bottom:16px}
.steps44 div{padding:12px;background:#373460;border-radius:5px;color:#e0dcff}
.steps44 b{display:block;font:600 14px/1.6 var(--mono,monospace);color:#ffd477;margin-top:6px}
.adjust label{display:flex;align-items:center;gap:7px}
.viz~small{display:block;font-size:13px;line-height:1.65;margin-top:10px;color:#c6c5e3}
@container (max-width:510px){
 .special .lab-title{font-size:15px;gap:8px}
 .special .lab-title span{font-size:13px}
 .special .lab-title button{font-size:12px!important;padding:4px 6px!important}
 .special :is(.a-head,.lc-tools,.qd-controls,.qb-controls,.qd-caption,.qb-caption,.a-hint,.vizT33,.xqlab,.viz,figure,.rtools,.rstep,.rbody){padding:12px 10px}
 .special :is(.qd-plot,.qb-body,.a-body){padding:12px 10px}
 .special button{min-height:36px}
 .steps44{grid-template-columns:1fr}
 .steps44 div{display:flex;justify-content:space-between;gap:8px;padding:8px 10px;align-items:center}
 .steps44 b{margin:0}
 .rpics{grid-template-columns:repeat(2,minmax(0,1fr))}
 .rstep{gap:8px}
 .special .xrow span{font-size:12px;padding-inline:0}
 .special .xrow>div{gap:3px}
}
@container (max-width:345px){
 .special .lab-title{display:grid;grid-template-columns:1fr auto;gap:6px}
 .special .lab-title strong{grid-column:1/-1;grid-row:2}
 .special .lab-title button{grid-column:2;grid-row:1}
 .special :is(.qd-plot,.qb-body,.a-body){padding-inline:7px}
 .special .xrow span{font-size:11px}
}
@media print{.special .lab-title button{display:none}.special{print-color-adjust:exact}}
`;


/** Install a single interactive figure, preserving local event handlers on reset. */
window.mountSpecial = function mountSpecial(id, el, zh) {
  const extra = Object.hasOwn(panels, id)
  if (!extra && !registry[id]) throw new Error('No experiment for ' + id)
  const shadow = el.shadowRoot || el.attachShadow({ mode: 'open' })
  const style = document.createElement('style')
  style.textContent = styles
  const root = document.createElement('div')
  root.className = 'special'
  root.lang = zh ? 'zh-Hans' : 'en'
  shadow.replaceChildren(root, style)
  if (extra) panels[id](root, !zh)
  else registry[id](root, zh ? 'zh' : 'en')

  // Match the reader's caption and keep delegated events inside the group.
  const q = selector => root.querySelector(selector)
  const group = q('.qbLab,.qd-demo') || root
  const old = q('.a-title,.lc-title,.qd-head,.qb-top,figcaption,.vizT33 .head,.vizhead,.xhead')
  const reset = q('.a-reset,.lc-reset,.qb-reset,.qd-reset,.reset,#reset,[data-reset],.rtools button')
  const nested = old.querySelector('.qb-title,.qd-title,strong') || old.querySelector('b')
  const title = (nested || old.lastChild).textContent.trim()
  const head = document.createElement('div')
  head.className = 'lab-title'
  const number = document.createElement('span')
  const fallback = id === 'reverse' ? '37.2' : (id[0]==='T' ? Number(id.slice(1)) : id) + '.1'
  number.textContent = (zh ? '图 ' : 'Fig. ') + (el.dataset.number || fallback)
  const caption = document.createElement('strong')
  caption.textContent = title
  reset.type = 'button'
  reset.textContent = zh ? '↺ 复位' : '↺ Reset'
  reset.setAttribute('aria-label', (zh ? '复位 · ' : 'Reset · ') + title)
  head.append(number, caption, reset)
  old.remove()
  group.prepend(head)
  group.setAttribute('role','group')
  group.setAttribute('aria-label', title)
}
})();
