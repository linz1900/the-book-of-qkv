function mountXor(el, zh) {
  const lang = (cn, en) => zh ? cn : en;
  const toggle = i => `<button type="button" class="xor-input xor-box" role="switch"
    aria-label="${lang('输入开关', 'Input switch')} x${i}">
    <span>x<sub>${i}</sub></span><span class="xor-track"></span>
  </button>`;
  const hidden = i => `<div class="xor-unit xor-box">
    <span>x<sub>${i}</sub> − x<sub>${3-i}</sub></span>
    <span class="xor-value"></span>
  </div>`;
  const edges = paths => `<svg class="xor-wires" aria-hidden="true" viewBox="0 0 100 164"
    preserveAspectRatio="none">${paths.map(d => `<path d="${d}" vector-effect="non-scaling-stroke"/>`).join('')}</svg>`;
  el.innerHTML = `<style>
    .xor-demo{font:400 .875rem/1.45 var(--ui);color:#e2e1f6;container-type:inline-size}
    .xor-demo *{box-sizing:border-box}
    .xor-demo button{appearance:none;padding:0;border:0;font:inherit;cursor:pointer;color:inherit;background:transparent}
    .xor-demo button:focus-visible{outline:2px solid #a1d6ff;outline-offset:3px}
    .xor-top{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
    .xor-demo .xor-modes{display:flex;background:#1e1d3b;border:1px solid #57547c;padding:3px;gap:3px;border-radius:6px}
    .xor-demo .xor-modes button{border-radius:3px;padding:5px 11px;color:#c5c3de;line-height:1.5}
    .xor-demo .xor-modes button:hover{background:#39365d}
    .xor-demo .xor-modes button[aria-pressed=true]{background:#514e7f;color:#fff}
    .xor-target{color:#cac8e7;white-space:nowrap}
    .xor-target b{color:#ffd477;font:500 1rem var(--mono)}
    .xor-net{display:grid;grid-template-columns:clamp(52px,16%,99px) 1fr clamp(107px,32%,190px) 1fr clamp(55px,16%,97px);
      grid-template-rows:auto 72px 20px 72px;align-items:center;text-align:center;
      margin:23px 0 20px;font:400 1rem/1.35 var(--mono)}
    .xor-label{grid-row:1;font:400 .875rem/1.4 var(--ui);color:#bdbbdb;padding-bottom:11px}
    .xor-col1{grid-column:1}
    .xor-col2{grid-column:3}
    .xor-col3{grid-column:5}
    .xor-demo .xor-box{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;height:100%;
      border-radius:5px;border:1px solid #5e5b85;background:#302f55;line-height:1.25;white-space:nowrap}
    .xor-demo .xor-box sub{font:inherit;font-size:.75em;vertical-align:-.25em}
    .xor-demo .xor-input{grid-column:1}
    .xor-demo .xor-input[aria-checked=true]{background:#453d4f;border-color:#917650;color:#ffda84}
    .xor-demo .xor-input:hover{border-color:#ffd477}
    .xor-track{display:flex;align-items:center;justify-content:space-between;width:40px;padding:3px 4px;
      font:500 .875rem/1 var(--mono);color:#ccc9e7;background:#212040;border-radius:4px}
    .xor-track::before{content:'';height:13px;width:13px;border-radius:2px;background:#a3a1c4}
    .xor-input[aria-checked=true] .xor-track{color:#ffda84;flex-direction:row-reverse}
    .xor-input[aria-checked=true] .xor-track::before{background:#ffd477}
    .xor-unit{grid-column:3}
    .xor-unit>span:first-child{color:#deddf3}
    .xor-value{font:400 .9375rem/1.4 var(--mono);color:#c9c7e2}
    .xor-demo .xor-box[data-sign="1"]{border-color:#4e998a;background:#23444b}
    .xor-demo .xor-box[data-sign="-1"]{border-color:#9483c7;background:#443962}
    .xor-box[data-sign="1"] .xor-value{color:#95efd4}
    .xor-box[data-sign="-1"] .xor-value{color:#d1bdff}
    .xor-sum{grid-column:5;grid-row:2 / 5;max-height:83px}
    .xor-sum .xor-value{font-size:1.5rem;line-height:1.1}
    .xor-sum .xor-add{font-size:.9375rem}
    .xor-sum[data-match="false"] .xor-value{color:#ffb990}
    .xor-demo .xor-wires{width:100%;height:164px;grid-row:2 / 5;display:block;overflow:visible;min-width:0;pointer-events:none}
    .xor-demo .xor-wires path{stroke:#625f85;fill:none;stroke-width:1.4}
    .xor-demo .xor-wires path[data-sign="1"]{stroke:#86e4c7;stroke-width:2.25}
    .xor-demo .xor-wires path[data-sign="-1"]{stroke:#b8a4ff;stroke-width:2.25;stroke-dasharray:5 4}
    .xor-caption{padding-top:13px;color:#d6d5ec;border-top:1px solid #484669;line-height:1.65;text-wrap:pretty}
    @container (max-width:410px){
      .xor-demo .xor-modes button{padding-inline:8px}
      .xor-net{font-size:.9375rem;margin:18px 0}
      .xor-value,.xor-sum .xor-add{font-size:.875rem}
      .xor-label{font-size:.8125rem}
      .xor-unit .xor-value{font-size:.8125rem}
    }
  </style>
  <div class="xor-demo">
    <div class="xor-top">
      <div class="xor-modes" role="group" aria-label="${lang('隐藏层激活函数','Hidden activation')}">
        <button type="button">${lang('用 ReLU','With ReLU')}</button>
        <button type="button">${lang('去掉 ReLU','Linear only')}</button>
      </div>
      <span class="xor-target">${lang('目标值','Target')} &nbsp;<b></b></span>
    </div>
    <div class="xor-net">
      <div class="xor-label xor-col1">${lang('开关','Inputs')}</div>
      <div class="xor-label xor-col2">${lang('隐藏层','Hidden units')}</div>
      <div class="xor-label xor-col3">${lang('求和','Sum')}</div>
      ${toggle(1)}${toggle(2)}
      ${edges(['M0,29 H100','M0,135 H100','M0,43 C38,43 62,121 100,121','M0,121 C38,121 62,43 100,43'])}
      ${hidden(1)}${hidden(2)}
      ${edges(['M0,36 C50,36 50,70 100,70','M0,128 C50,128 50,94 100,94'])}
      <div class="xor-sum xor-box"><span class="xor-add"></span><span class="xor-value"></span></div>
    </div>
    <div class="xor-caption" role="status" aria-live="polite" aria-atomic="true"></div>
  </div>`;
  const one = selector => el.querySelector(selector);
  const all = selector => Array.from(el.querySelectorAll(selector));
  const inputs = all('.xor-input'), units = all('.xor-unit'), wires = all('.xor-wires');
  const modes = all('.xor-modes button'), paths = all('.xor-wires path');
  inputs.forEach((node,i) => node.style.gridRow = i===0 ? '2' : '4');
  units.forEach((node,i) => node.style.gridRow = i===0 ? '2' : '4');
  wires.forEach((node,i) => node.style.gridColumn = i===0 ? '2' : '4');
  const x = [1,0];
  let rectify = true;
  function paint() {
    const target = x[0] ^ x[1];
    const delta = [x[0]-x[1], x[1]-x[0]];
    const h = delta.map(d => rectify ? Math.max(0,d) : d);
    const sum = h[0]+h[1];
    modes.forEach((button,i) => button.setAttribute('aria-pressed', String(i===0 ? rectify : !rectify)));
    one('.xor-target b').textContent = target;
    const fmt = n => n<0 ? '−1' : String(n);
    inputs.forEach((button,i) => {
      button.setAttribute('aria-checked', String(!!x[i]));
      button.querySelector('.xor-track').textContent = x[i];
      units[i].dataset.sign = h[i];
      const step = rectify ? `ReLU(${fmt(delta[i])})` : `${x[i]} − ${x[1-i]}`;
      units[i].querySelector('.xor-value').textContent = `${step} = ${fmt(h[i])}`;
    });
    // Show the signed contribution on each edge, before and after the hidden layer.
    [x[0],x[1],-x[0],-x[1],h[0],h[1]].forEach((n,i) => paths[i].dataset.sign = n);
    one('.xor-sum').dataset.sign = sum;
    one('.xor-sum').dataset.match = sum===target;
    one('.xor-sum .xor-value').textContent = sum;
    one('.xor-add').textContent = h[1] < 0 ? '1 − 1' : `${fmt(h[0])} + ${h[1]}`;
    const msg = !target
      ? lang('两个输入相同，两个差值都是 0。只拨动一个开关，观察哪一路会改变。','The inputs match, so both differences are zero. Flip one switch to see which unit responds.')
      : rectify
        ? lang(`ReLU 把${x[0]?'下':'上'}路的 −1 变成 0，另一路的 1 保留下来。去掉 ReLU 再比较一次。`,
            `ReLU clips −1 to 0 in the ${x[0]?'lower':'upper'} unit. The other unit passes 1 through. Try removing ReLU.`)
        : lang('两个差值 1 和 −1 互相抵消。即使开关不同，输出也只能是 0。','The two differences cancel. The output is 0 even though the switches differ and XOR requires 1.');
    one('.xor-caption').textContent = msg;
  }
  inputs.forEach((node,i) => node.addEventListener('click', () => {x[i] ^= 1; paint()}));
  modes.forEach((node,i) => node.addEventListener('click', () => {rectify = i===0; paint()}));
  paint();
}
