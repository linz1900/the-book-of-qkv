/* The Book of QKV | T20 · Top-k routing
   Original SVG and deterministic test case. The calculation also runs in Node. */
;(() => {
'use strict'
const tokens = [[2,1,1,0], [0,1,3,2], [1,3,0,1]]
const range = n => Array.from({length:n},(_,i)=>i)
const palette = ['#83edcb','#9dceff','#ffabd1','#c3b0ff']
const gold='#ffd477', ink='#f7f6ff', dim='#bebede', off='#9a9bbf', lilac='#c3afff', ground='#211f40'
const fmt=(v,d=4)=>Number(v.toFixed(d)).toString().replace('-','−')
const pct=v=>(v*100).toFixed(1)+'%'
const tokenName=t=>'x'+'₀₁₂'[t]
function route(scores,k) {
  if(!Array.isArray(scores)||scores.length!==4||range(4).some(i=>!Number.isFinite(scores[i]))) throw new RangeError('Expected four finite logits')
  if(!Number.isInteger(k)||k<1||k>4) throw new RangeError('Top-k must be 1, 2, 3 or 4')
  const ids=range(4).sort((i,j)=>scores[j]-scores[i]||i-j).slice(0,k)
  const weights=[0,0,0,0], max=scores[ids[0]]
  let z=0
  for(const i of ids) z+=(weights[i]=Math.exp(scores[i]-max))
  for(const i of ids) weights[i]/=z
  return {ids,weights}
}
// Only the first output coordinate of each 4 → 6 → 4 FFN is needed.
// Illustrative, bias-free projections. Other output rows cannot affect this coordinate.
function first(i,x) {
  const relu=v=>Math.max(0,v)
  switch(i) {
    case 0: return relu(x[1])
    case 1: return 2*relu(x[0])
    case 2: return -relu(x[2])
    case 3: return relu(x[3])+relu(x[2]+x[3])
    case 4: return relu(x[0])/4
  }
}
function sample(token,k,override) {
  if(!Number.isInteger(token)||!tokens[token]) throw new RangeError('Unknown token')
  const x=tokens[token].slice(), scores=x.slice()
  // Identity router as in F185. Change one logit while holding the FFN input fixed.
  if(override!==undefined) scores[2]=override
  const {ids,weights}=route(scores,k)
  const shared=first(4,x), values=[null,null,null,null]
  let routed=0
  for(const i of ids){
    values[i]=first(i,x)
    routed+=weights[i]*values[i]
  }
  return {token,x,k,ids,weights,scores,values,shared,routed,output:routed+shared,used:64+48*k}
}

const ui="'Inter','Segoe UI','PingFang SC','Microsoft YaHei','Noto Sans CJK SC',sans-serif"
const mono="'DM Mono','SFMono-Regular',Consolas,'DejaVu Sans Mono',monospace"
function label(x,y,s,color=ink,size=17,bold=500,code=false,anchor='middle'){
  return `<text x="${x}" y="${y}" font-family="${code?mono:ui}" text-anchor="${anchor}" fill="${color}" font-size="${size}" font-weight="${bold}">${s}</text>`
}
const rect=(x,y,w,h,r,fill,stroke='none',sw=1.4,dash='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" ${dash?'stroke-dasharray="'+dash+'"':''}/>`
const dot=(x,y,r,color)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${color}"/>`
const path=(d,c,w=2,dash='')=>`<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" ${dash?'stroke-dasharray="'+dash+'"':''}/>`
const tip=(x,y,c,angle=0,size=1)=>`<path d="M0 0L-9 -4.8L-9 4.8Z" transform="translate(${x} ${y}) rotate(${angle}) scale(${size})" fill="${c}"/>`
const op=(x,y,c,text,r=21)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="#302d54" stroke="${c}" stroke-width="1.8"/>`+label(x,y+7,text,c,21,700)
function net(x,y,c,scale=1){
  let wires='',units=''
  const layers=[4,6,4].map((n,i)=>range(n).map(j=>[i*27,(j-(n-1)/2)*7]))
  for(let i=0;i<3;i++)for(const [x1,y1] of layers[i]){
    units+=dot(x1,y1,2.35,c)
    if(i<2)for(const [x2,y2] of layers[i+1])wires+=`M${x1} ${y1}L${x2} ${y2}`
  }
  return `<g transform="translate(${x} ${y}) scale(${scale})"><path d="${wires}" stroke="${c}" opacity=".28" stroke-width=".78"/>${units}</g>`
}
function gate(x,y,c){
  return `<g transform="translate(${x} ${y})">`+path('M-14 0H-4Q1 0 4 -10H14M-4 0H14M-4 0Q1 0 4 10H14',c,1.8)+
      [[-14,0],[14,-10],[14,0],[14,10]].map(([a,b])=>rect(a-2.8,b-2.8,5.6,5.6,1,c)).join('')+'</g>'
}
const active=(s,i)=>s.ids.includes(i)
const hue=(s,i)=>active(s,i)?palette[i]:off
const tile=(i,on)=>on?['#203e46','#243857','#472d50','#383059','#41354b'][i]:'#2a2848'
function alt(s,zh){
  const shares=s.ids.map(i=>'E'+i+' '+pct(s.weights[i])).join(zh?'、':', ')
  const z=s.scores.map(x=>fmt(x)).join(', ')
  return zh?`词元 ${s.token}，分数 [${z}]。入选 ${shares}。另加一次共享专家。输出首维约 ${fmt(s.output)}。`:
    `Token ${s.token}, logits [${z}]. Selected ${shares}. Add the shared expert once. First output coordinate about ${fmt(s.output)}.`
}
function wide(s,zh){
  const t=(z,e)=>zh?z:e
  const cy=239, rows=[131,203,275,347]
  let a=''
  // Gold bypass starts before routing and joins after the weighted sum.
  a+=path('M70 239H153',lilac,2.6)+tip(154,239,lilac)
  a+=path('M113 239V61Q113 39 135 39H413',gold,2.6)+tip(417,39,gold)+dot(113,239,4.5,gold)
  a+=path('M579 39H806Q827 39 827 60V213',gold,2.6)+tip(827,217,gold,90)
  a+=rect(184,22,156,33,6,ground)+label(262,45,t('每个词元都走','Always active'),gold,17,600)
  a+=rect(418,12,160,54,9,tile(4,true),gold,1.5)+label(459,45,t('共享','Shared'),gold,zh?17:16,700)+net(505,39,gold)
  a+=rect(637,22,114,33,6,ground)+label(694,45,t('只加一次','Add once'),gold,17,600)
  for(const i of range(4)){
    const y=rows[i],on=active(s,i),c=hue(s,i),line=on?c:'#696b91'
    const start=cy+(i-1.5)*17
    const stroke=on?2.6:1.7,dash=on?'':'5 6'
    a+=path(`M280 ${start}C312 ${start} 292 ${y} 339 ${y}H411`,line,stroke,dash)
    if(on)a+=tip(417,y,c)
    a+=rect(331,y-17,56,34,7,on?'#292a48':ground,on?c:'#65658c',1.2)
    a+=label(359,y+6,fmt(s.scores[i]),c,18,600,true)
    a+=rect(418,y-27,160,54,9,tile(i,on),on?c:'#686989',on?1.7:1.4,on?'':'5 4')
    a+=label(459,y+7,'E'+i,c,20,600,true)+net(499,y,c)
    const w=1.9+4.2*s.weights[i],ey=cy+(i-1.5)*8
    if(on){
      a+=path(`M579 ${y}H677C720 ${y} 690 ${ey} 721 ${ey}`,line,w)
      a+=tip(729,ey,c,0,0.82)
    }
    a+=rect(600,y-17,78,34,6,ground)
    a+=label(639,y+5,on?pct(s.weights[i]):t('跳过','Skip'),c,17,on?700:500,on)
    if(on)a+=rect(609,y+12,60,3,1.5,'#474768')+rect(609,y+12,60*s.weights[i],3,1.5,c)
  }
  a+=label(359,90,t('分数','Logit'),dim,16,600)+label(498,90,t('专家网络','Expert FFN'),dim,16,600)+label(639,90,t('权重','Gate'),dim,16,600)
  a+=rect(16,158,58,162,10,'#322f56','#8177aa')
  a+=label(45,141,t('输入','Input'),dim,17,600)+label(45,349,tokenName(s.token),ink,22,600)
  s.x.forEach((v,i)=>{a+=rect(26,169+i*36,38,32,4,['#54487a','#4e4374','#48406a','#433966'][i])+label(45,191+i*36,v,ink,18,600,true)})
  a+=rect(155,184,125,110,12,'#393061',lilac,1.9)+gate(217,209,lilac)
  a+=label(217,246,t('路由器','Router'),ink,20,700)+label(217,274,'Top-'+s.k,lilac,17,600,true)
  a+=path('M769 239H799',ink,2.4)+tip(804,239,ink)
  a+=op(749,239,ink,'Σ',21)+label(753,286,t('加权和','Mix'),dim,16,600)
  a+=op(827,239,gold,'+',21)+path('M849 239H888',gold,2.4)+tip(895,239,gold)
  a+=label(866,215,'y'+'₀₁₂'[s.token],gold,20,700)+label(854,286,t('输出','Output'),dim,16,600)
  return a
}

function narrow(s,zh){
  const t=(z,e)=>zh?z:e
  let a=rect(23,10,233,39,7,'#343158','#776d9d')+label(139,35,tokenName(s.token)+' = [ '+s.x.join('   ')+' ]',ink,16,600)
  a+=path('M140 49V76',lilac,2.5)+tip(140,79,lilac,90)
  a+=path('M256 29H305Q318 29 318 42V188',gold,2.3)+tip(318,194,gold,90)
  a+=rect(22,80,236,42,8,'#393061',lilac)+gate(51,101,lilac)+label(155,107,t('路由器','Router')+'   ·   Top-'+s.k,ink,17,600)
  a+=rect(282,195,72,84,8,tile(4,true),gold)+label(318,219,t('共享','Shared'),gold,15,600)+net(295,248,gold,.84)
  a+=path('M318 279V389Q318 403 304 403H165',gold,2.4)+tip(160,403,gold,180)
  a+=rect(284,288,70,25,4,ground)+label(319,306,t('必经','Always'),gold,14,600)
  for(const i of range(4)){
    const x=35+i*70,on=active(s,i),c=hue(s,i),start=140+(i-1.5)*18,line=on?c:'#77789c'
    a+=path(`M${start} 122C${start} 138 ${x} 125 ${x} 152V190`,line,2,on?'':'4 5')
    if(on)a+=tip(x,194,c,90,.8)
    a+=rect(x-23,149,46,27,6,ground,line,1)+label(x,168,fmt(s.scores[i]),c,15,600,true)
    a+=rect(x-31,195,62,84,8,tile(i,on),on?c:'#747798',1.5,on?'':'5 4')+label(x,221,'E'+i,c,17,700,true)+net(x-21,248,c,.79)
    if(on){
      const ey=138+(i-1.5)*9
      a+=path(`M${x} 279V312Q${x} 345 ${ey} 345`,c,1.6+s.weights[i]*3)
    }
    a+=rect(x-30,288,60,25,5,ground)+label(x,306,on?pct(s.weights[i]):t('跳过','Skip'),c,14,600,on)
  }
  a+=op(140,345,ink,'Σ',18)+path('M140 364V380',ink,2.4)+tip(140,384,ink,90,.85)
  a+=label(97,378,t('加权和','Mix'),dim,14,500)+op(140,403,gold,'+',18)
  a+=path('M121 403H76',gold,2.4)+tip(71,403,gold,180)+label(37,410,'y'+'₀₁₂'[s.token],gold,19,700)
  return a
}
function svg(s,zh=true,small=false,uid='route'){
  const box=small?'360 434':'910 392'
  return `<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${alt(s,zh)}" viewBox="0 0 ${box}">
    <defs><pattern id="${uid}" width="17" height="17" patternUnits="userSpaceOnUse"><circle cx="4" cy="4" r="0.86" fill="#4b4b73" opacity=".57"/></pattern></defs>
    <rect width="100%" height="100%" fill="${ground}"/><rect width="100%" height="100%" fill="url(#${uid})"/>
    ${small?narrow(s,zh):wide(s,zh)}</svg>`
}
const style=`
:host{display:block;min-width:0;color-scheme:dark}
*{box-sizing:border-box}
.special{--muted:#c2c1df;--edge:#514f76;--mono:${mono};container:moe / inline-size;font:400 15px/1.6 ${ui};letter-spacing:normal;text-align:left;color:#efefff;background:#252344;border:1px solid #57567f;border-radius:12px;overflow:hidden}
button,input,summary{font:inherit;cursor:pointer;touch-action:manipulation}
button{color:inherit;border:0;appearance:none;background:transparent;line-height:1.3}
button:focus-visible,input:focus-visible,summary:focus-visible,a:focus-visible{outline:2px solid #ffd477;outline-offset:2px}
.head,.controls,.dash,.edit,.group,.options,.mathline,.score,.result,.reset{display:flex;align-items:center}
.head,.controls,.dash,.edit{justify-content:space-between;gap:12px}
.head{padding:16px 20px 0}
.head strong{font-size:19px;font-weight:650;line-height:1.4;color:white;margin-right:auto;letter-spacing:-.02em}
.fig{white-space:nowrap;font-size:14px;color:#ffd477}
.reset{gap:5px;color:var(--muted);padding:5px 0 5px 5px;font-size:14px;white-space:nowrap}
.reset:hover{color:white}
.reset svg{width:16px;height:16px}
.controls{padding:15px 20px;flex-wrap:wrap;gap:10px 16px;border-bottom:1px solid var(--edge)}
.group{gap:9px;color:var(--muted);font-size:14px;font-weight:500}
.options{padding:3px;gap:3px;border:1px solid #525079;border-radius:7px;background:#1e1d3a}
.options button{padding:0 10px;min-width:32px;height:29px;font:500 14px var(--mono);border-radius:4px}
.options button:hover{background:#44406f}
.options button[aria-pressed=true]{background:#bfaaff;color:#211b3d;font-weight:700}
.group:first-child button{font-family:${ui};font-size:16px;min-width:39px}
.group:first-child button[aria-pressed=true]{background:#a8d5ff}
.usage{margin-left:auto;font-size:13px;color:var(--muted);white-space:nowrap}
.usage b{font:600 15px var(--mono);color:#f6f5ff;display:inline-block;margin-left:5px}
.drawing{background:#211f40;line-height:0;padding:12px 8px;display:grid;place-items:center}
.drawing svg{display:block;width:100%;max-width:975px;height:auto}
.drawing .mobile{display:none;max-width:390px}
.edit{border-top:1px solid var(--edge);padding:14px 20px 0;gap:16px}
.score{gap:10px;font-size:14px;white-space:nowrap}
.score b{font:600 15px var(--mono);color:#ffabd1}
.score output{font:600 15px var(--mono);min-width:3.1em;text-align:center;background:#372840;border:1px solid #79516e;padding:4px;border-radius:4px;color:#ffc1de}
.track{display:flex;align-items:center;flex:auto;gap:9px;color:#cfcae6;font:13px var(--mono)}
input[type=range]{appearance:none;margin:0;min-width:0;width:100%;height:32px;background:none;color:#ffabd1;accent-color:#ffabd1;cursor:ew-resize}
input[type=range]::-webkit-slider-runnable-track{background:linear-gradient(to right,#ffabd1 0 var(--p),#59577c var(--p) 100%);height:5px;border-radius:4px}
input[type=range]::-webkit-slider-thumb{appearance:none;width:16px;height:16px;border-radius:50%;background:#ffb6d7;box-shadow:0 0 0 3px #352d52;margin-top:-5.5px}
input[type=range]::-moz-range-track{height:5px;border-radius:4px;background:#59577c}
input[type=range]::-moz-range-progress{height:5px;background:#ffabd1}
input[type=range]::-moz-range-thumb{width:15px;height:15px;border:0;border-radius:50%;background:#ffb6d7}
p{margin:0}.hint{font-size:14px;line-height:1.65;padding:8px 20px 14px;color:#dad9f3;text-wrap:pretty}
.result{background:#1d1c38;gap:8px 18px;padding:13px 20px;flex-wrap:wrap;border-block:1px solid #464669}
.result>span{font-weight:500;color:var(--muted);font-size:14px}
.mathline{font:500 15px/1.65 var(--mono);gap:2px 9px;flex-wrap:wrap}
.mathline b{font-size:16px;color:white}
.mathline span{white-space:nowrap}
.sign{color:#bab8d3}
details{padding:0 20px 1px;font-size:14px;color:#d4d4ee}
summary{color:#bfdbff;font-weight:500;list-style:none;padding:11px 0}
summary::-webkit-details-marker{display:none}
summary:before{content:'▸';display:inline-block;color:#c3afff;width:17px}
details[open] summary:before{content:'▾'}
details p{margin:0 0 12px}
details a{color:#a4d6ff;text-underline-offset:3px}
.src{font-size:13px;color:#bab9dc}
code{display:block;white-space:normal;color:#eeeaff;font:14px/1.7 var(--mono);margin:0 0 10px;overflow-wrap:anywhere}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin-bottom:12px}
th,td{padding:5px 3px;text-align:right;border-bottom:1px solid var(--edge);font-size:14px}
th{font-weight:500;color:#bab8d7}
th:first-child,td:first-child{text-align:left}
@container moe (max-width:720px){
 .head{padding:15px 14px 0;gap:10px}.controls{padding:12px 14px}.options button{padding:0 8px}
 .drawing{padding:7px 1px}.edit{padding:10px 14px 0}.result{padding:11px 14px}.hint{padding:7px 14px 12px}details{padding-inline:14px}
 .head strong{font-size:17px}.mathline{font-size:14px}
}
@container moe (max-width:598px){
 .drawing .desktop{display:none}.drawing .mobile{display:block}
 .head{flex-wrap:wrap;gap:5px 10px}.head strong{order:3;width:100%;font-size:19px}
 .controls{gap:10px 12px}.usage{margin-left:0;font-size:13px}.usage b{font-size:14px}
 .drawing{padding:5px}.score{gap:7px}.edit{gap:10px}
 .group{gap:6px}.options button,.group:first-child button{height:31px;min-width:30px;padding:0 6px}
 .group:first-child button{min-width:32px}
 .result{gap:3px 14px}.mathline{gap:1px 6px}.score{font-size:13px}.score output{font-size:14px}
}
@container moe (max-width:406px){
 .controls{display:grid;grid-template-columns:auto auto;gap:8px}
 .group:nth-child(2){grid-area:2/1/3/3;justify-content:space-between}
 .group:nth-child(2) button{width:clamp(36px,14cqw,55px)}
 .usage{text-align:right;white-space:normal;line-height:1.4}.usage b{display:block}
 .group:first-child button{min-width:29px}.track{gap:5px}.edit{flex-wrap:wrap}.track{min-width:110px}
 .mathline,.mathline b{font-size:13px}
 th,td{font-size:12px}
}
@container moe (max-width:300px){.controls{display:flex}.usage{text-align:left}.usage b{display:inline}}
@media (prefers-reduced-motion:no-preference){
 .options button{transition:background .12s,color .12s}
}
`
const title=zh=>zh?'一个词元会交给哪些专家？':'Which experts process this token?'
const hint=(s,zh)=>{
  const t=(z,e)=>zh?z:e
  const names=s.ids.map(i=>'E'+i).join(zh?'、':', ')
  const last=s.ids[s.k-1]
  const tie=range(4).find(i=>!active(s,i)&&s.scores[i]===s.scores[last])
  if(s.k===4)return t('四位专家都执行。共享专家仍然单独计算一次，不占这四个名额。','All four experts run. The shared expert still runs once, outside the four slots.')
  if(tie!==undefined){
    const lead=t(`E${last} 和 E${tie} 同分，最后一个名额给编号较小的 E${last}。`,`E${last} and E${tie} tie. The lower index, E${last}, wins the last slot. `)
    if(tie===2)return lead+t(`把 E2 调到 ${fmt(s.scores[2]+0.1)}，再看哪条线亮起。`,`Raise E2 to ${fmt(s.scores[2]+0.1)} and watch the route change.`)
    return lead+t('并列规则由本例指定。','This tie rule is specific to the example.')
  }
  if(s.k===1)return t(`只选中 ${names}。在一个分数上做 softmax，权重始终为 1。`,`Only ${names} runs on the routed branch. Softmax over one logit always gives a weight of 1.`)
  if(s.token===0 && s.k===2 && s.scores[2]>1)return t('E2 挤掉了 E1。E2 的输出首维是 −1，分到的权重越大，合并后的首维越小。','E2 displaced E1. Its first coordinate is −1, so giving E2 more weight lowers the first coordinate of the mix.')
  if(!active(s,2))return t(`只给 ${names} 分配权重。只要 E2 还在落选区间，调它的分数就不会改变输出。`,`Only ${names} receive weight. Changing E2 has no effect until it wins a slot.`)
  return t(`路由器选中了 ${names}。这些专家的权重合计为 1，金色的共享支路另加一次。`,`The router selected ${names}. Their weights sum to one. Add the gold branch once, separately.`)
}
function mount(el,zh=true,initial={}){
  const t=(z,e)=>zh?z:e
  let token=initial.token??0,k=initial.k??2,override=initial.override
  const shadow=el.shadowRoot||el.attachShadow({mode:'open'})
  const group=(name,key,items,mark)=>`<div class="group" role="group" aria-label="${name}">${name}<div class="options">${items.map(i=>`<button type="button" data-${key}="${i}" aria-label="${name} ${i}">${mark(i)}</button>`).join('')}</div></div>`
  shadow.innerHTML=`<style>${style}</style>
    <div class="special" role="group" aria-label="${title(zh)}" lang="${zh?'zh-Hans':'en'}">
      <div class="head"><span class="fig">${t('图','Fig.')} 20.2</span><strong>${title(zh)}</strong>
      <button type="button" class="reset"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 8A7 7 0 1 1 4 14 M4 2v6h6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>${t('复位','Reset')}</button></div>
      <div class="controls">
        ${group(t('词元','Token'),'token',range(3),tokenName)}
        ${group('Top-K','k',[1,2,3,4],i=>i)}
        <span class="usage">${t('触及参数','Parameters used')}<b></b></span>
      </div>
      <div class="drawing"></div>
      <div class="edit"><label class="score" for="score"><b>E2</b> ${t('分数','logit')}<output for="score"></output></label>
        <div class="track"><span>−2</span><input id="score" aria-label="${t('E2 的路由分数','E2 router logit')}" type="range" min="-2" max="4" step="0.1" value="1"><span>4</span></div>
      </div>
      <p class="hint"></p>
      <div class="result"><span>${t('输出的第 1 维','First output coordinate')}</span><div class="mathline" aria-live="polite" aria-atomic="true"></div></div>
      <details>
        <summary>${t('权重和输出是怎么算的？','How are the weights and output calculated?')}</summary>
        <p>${t('每条亮起的路线都把同一个输入向量送进独立的前馈网络。路由器只决定派发给谁、怎么合并。这个例子用单位矩阵打分，初始分数等于输入各分量。拖动滑块只改 E2 的分数，专家收到的输入不变。','Every active path sends the same input vector to a separate feedforward network. The router controls dispatch and mixing. Its identity matrix initially gives each input coordinate as a logit. The slider overrides only E2’s logit, leaving the expert input unchanged.')}</p>
        <code class="soft"></code>
        <p>${t('在入选的 K 项中减去最大分数，再取指数并除以这些指数之和。每条彩色线的粗细表示它在混合中的权重。金线绕过路由器，共享专家单独加一次。','Subtract the highest selected logit, exponentiate, then divide by the sum over the K selected entries. Thicker colored paths carry more weight. The gold path bypasses the router and adds the shared output once.')}</p>
        <table><thead><tr>${[t('专家','Expert'),t('权重','Weight'),t('首维','First'),t('贡献','Term')].map(x=>'<th>'+x+'</th>').join('')}</tr></thead><tbody></tbody></table>
        <p class="cost"></p>
        <p>${t('这里只跟踪一个输出分量。记输入为 (a, b, c, d)，R 为 ReLU。五个网络的输出首维在这个算例中取下列值。未选中的专家跳过计算。数字经四舍五入，求和使用完整精度。','Only one output coordinate is shown. For input (a, b, c, d), let R be ReLU. These are the first coordinates of the five example networks. Unselected experts are skipped. The display rounds after computing the full-precision sum.')}</p>
        <code>E0 = R(b)　 E1 = 2R(a)　 E2 = −R(c)<br>E3 = R(d) + R(c+d)　 S = R(a)/4</code>
        <p class="src">${t('Top-K 路由参考','Top-k routing follows')} <a href="https://arxiv.org/abs/2401.04088" target="_blank" rel="noopener noreferrer">Jiang et al. (2024), Mixtral of Experts</a> &#167;2.1${t('。共享支路参考','. Shared branch inspired by')} <a href="https://arxiv.org/abs/2401.06066" target="_blank" rel="noopener noreferrer">Dai et al. (2024), DeepSeekMoE</a> Fig. 2(c). ${t('四选 K 加一条共享支路是本章的教学设定。','The four-plus-one configuration is a teaching example.')}</p>
      </details>
    </div>`
  const $=sel=>shadow.querySelector(sel)
  $('details').open=Boolean(initial.expanded)
  const control=$('input')
  function render(){
    const s=sample(token,k,override)
    shadow.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.k===k)))
    shadow.querySelectorAll('[data-token]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.token===token)))
    control.value=s.scores[2]
    control.style.setProperty('--p',(s.scores[2]+2)*100/6+'%')
    $('output').textContent=s.scores[2].toFixed(1).replace('-','−')
    $('.usage b').textContent=s.used+' / 256'
    $('.drawing').innerHTML=svg(s,zh,false,'wideDots').replace('<svg ','<svg class="desktop" ')+svg(s,zh,true,'smallDots').replace('<svg ','<svg class="mobile" ')
    $('.hint').textContent=hint(s,zh)
    const n=v=>v<0?'('+fmt(v)+')':fmt(v)
    const plus='<span class="sign">+</span>'
    const terms=s.ids.map(i=>`<span style="color:${palette[i]}">${fmt(s.weights[i])} × ${n(s.values[i])}</span>`)
    terms.push(`<span style="color:${gold}">${fmt(s.shared)}</span>`)
    $('.mathline').innerHTML=terms.join(plus)+`<b>${k===1?'=':'≈'} ${fmt(s.output)}</b>`
    $('.soft').textContent='softmax(['+s.ids.map(i=>fmt(s.scores[i])).join(', ')+']) '+(k===1?'=':'≈')+' ['+s.ids.map(i=>fmt(s.weights[i])).join(', ')+']'
    $('tbody').innerHTML=s.ids.map(i=>`<tr><td style="color:${palette[i]}">E${i}</td><td>${fmt(s.weights[i])}</td><td>${fmt(s.values[i])}</td><td>${fmt(s.values[i]*s.weights[i])}</td></tr>`).join('')+
      `<tr><td style="color:${gold}">${t('共享','Shared')}</td><td>1</td><td>${fmt(s.shared)}</td><td>${fmt(s.shared)}</td></tr>`
    $('.cost').textContent=t(`路由器有 16 个参数。每个专家是 4 → 6 → 4 的无偏置前馈网络，含 48 个参数。这个词元触及 16 + 48 + ${k} × 48 = ${s.used} 个参数。这个计数不能直接换算成加速比。`,`The router has 16 parameters. Each bias-free 4 → 6 → 4 network has 48. This token touches 16 + 48 + ${k} × 48 = ${s.used} parameters. This count alone does not predict speedup.`)
  }
  control.oninput=()=>{override=control.valueAsNumber;render()}
  shadow.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>{k=+b.dataset.k;render()})
  shadow.querySelectorAll('[data-token]').forEach(b=>b.onclick=()=>{if(token!==+b.dataset.token){token=+b.dataset.token;override=undefined;render()}})
  $('.reset').onclick=()=>{k=2;token=0;override=undefined;$('details').open=false;render()}
  render()
  return {state:()=>({token,k,override,expanded:$('details').open})}
}
globalThis.QKVMoe=Object.freeze({route,sample,svg,mount})
})();
