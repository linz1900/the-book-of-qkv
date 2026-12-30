// One gradient update from w = 1. Every frame is recomputed from that same point.
function mountLoss(el, zh) {
  const t = (cn, en) => zh ? cn : en;
  const fmt = n => String(+n.toFixed(4)).replace('-', '−');
  const label = t('学习率', 'Learning rate');
  el.innerHTML = `
    <style>
      .gd-plot{--gd-mint:#86e4c7;--gd-gold:#ffd477;--gd-quiet:#c6c4e3;container-type:inline-size;line-height:1.5;font:14px/1.5 var(--ui);color:var(--gd-quiet);width:100%}
      .gd-top,.gd-range,.gd-ticks,.gd-numbers,.gd-stat{display:flex;align-items:center}
      .gd-top{gap:20px;justify-content:space-between}
      .gd-range{gap:12px;flex:1;white-space:nowrap;cursor:pointer}
      .gd-value{font:500 15px var(--mono);color:var(--gd-mint);min-width:4ch}
      .gd-range input{width:0;flex:1;cursor:ew-resize;accent-color:#b8a4ff;margin:0;height:26px;background:transparent;appearance:none}
      .gd-range input::-webkit-slider-runnable-track{background:linear-gradient(to right,#b8a4ff var(--gd-fill),#514e76 var(--gd-fill));height:5px;border-radius:4px}
      .gd-range input::-webkit-slider-thumb{appearance:none;width:15px;height:15px;margin-top:-5px;background:#c1b1ff;border-radius:50%;box-shadow:0 0 0 2px #232241}
      .gd-range input::-moz-range-track{background:#514e76;height:5px;border-radius:4px}
      .gd-range input::-moz-range-progress{background:#b8a4ff;height:5px;border-radius:4px}
      .gd-range input::-moz-range-thumb{width:15px;height:15px;border:0;border-radius:50%;background:#c1b1ff}
      .gd-ticks{gap:2px;padding:3px;border:1px solid #58567d;border-radius:6px;background:#1e1d3d}
      .gd-ticks button{flex:1;min-width:0;cursor:pointer;font:14px/1 var(--mono);padding:7px 10px;background:none;color:#d2d1ed;border:0;border-radius:3px}
      .gd-ticks button:hover{background:#38365f;color:white}
      .gd-ticks button[aria-pressed=true]{background:#514d7d;color:#fff}
      .gd-ticks button:focus-visible,.gd-range input:focus-visible{outline:2px solid #a1d6ff;outline-offset:2px}
      .gd-chart{display:block;width:100%;height:203px;margin:12px 0 8px;overflow:visible;font:13px var(--mono);fill:currentColor}
      .gd-numbers{justify-content:space-evenly;padding:12px 0;border-top:1px solid #49476b;font:15px/1.5 var(--mono);gap:12px;color:#dedcf6}
      .gd-stat{gap:10px;white-space:nowrap}
      .gd-stat span{color:#aba9d0}
      .gd-stat b{font-weight:500;color:var(--gd-mint)}
      .gd-stat i{font-style:normal;color:var(--gd-gold)}
      .gd-note{display:block;font:14px/1.6 var(--ui);color:var(--gd-quiet)}
      @container (max-width:480px) {
        .gd-top{flex-direction:column;align-items:stretch;gap:7px}
        .gd-numbers{justify-content:space-around;gap:6px;font-size:14px}
        .gd-stat{flex-direction:column;gap:3px}
      }
    </style>
    <div class="gd-plot">
      <div class="gd-top">
        <label class="gd-range">${label} η
          <input type="range" min="0" max="0.60" step="0.01" value="0.10" aria-label="${label} η">
          <span class="gd-value"></span>
        </label>
        <div class="gd-ticks" role="group" aria-label="${t('试试这几个学习率','Learning rate presets')}">
          ${['0.10','0.25','0.50'].map(rate=>`<button type="button" data-rate="${rate}">${rate}</button>`).join('')}
        </div>
      </div>
      <svg class="gd-chart" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"></svg>
      <div aria-live="polite" aria-atomic="true">
        <div class="gd-numbers"></div>
        <div class="gd-note"></div>
      </div>
    </div>`;
  const find = q => el.querySelector(q);
  const svg = find('.gd-chart'), range = find('.gd-range input');
  const buttons = el.querySelectorAll('.gd-ticks button');
  const loss = w => (2*w-5)**2 / 2;
  const gold = '#ffd477', mint = '#86e4c7', lilac = '#b8a4ff';
  const draw = () => {
    const eta = +range.value, next = 1 + 6*eta, value = loss(next);
    const width = Math.max(200, Math.floor(svg.getBoundingClientRect().width) || 550);
    const left = 26, right = width - 16, floor = 174;
    const x = w => left + (right-left)*(w-.3)/4.4;
    const y = v => floor - v*15;
    // The midpoint control ordinate of the exact quadratic Bézier is −9.68.
    const line = (x1,y1,x2,y2,c,attr='') => `<path d="M${x1},${y1} L${x2},${y2}" stroke="${c}" fill="none" ${attr}/>`;
    const text = (px,py,content,anchor='middle',fill='currentColor') =>
      `<text x="${px}" y="${py}" text-anchor="${anchor}" fill="${fill}">${content}</text>`;
    const curve = `M${left},${y(loss(.3))} Q${x(2.5)},${y(-9.68)} ${right},${y(loss(4.7))}`;
    const guides = [9,6,3,0].map(v=>line(left,y(v),right,y(v),v?'#444269':'#6a678b')+text(left-10,y(v)+4,v,'end')).join('');
    const ticks = (width>440 ? [.5,1,1.5,2,2.5,3,3.5,4,4.5] : [1,2,2.5,3,4]);
    const base = x(2.5);
    const tickLabels = ticks.map(w=>text(x(w),floor+21,w,'middle',w===2.5?lilac:'currentColor')).join('');
    const mark = (w,c) => line(x(w),y(loss(w)),x(w),floor,c,'stroke-dasharray="3 4" opacity=".8"');
    const key = (a,content,c,square) => (square ? `<rect x="${a-4}" y="9" width="8" height="8" fill="${c}"/>` : `<circle cx="${a}" cy="13" r="4.5" fill="${c}"/>`) + text(a+10,17,content,'start');
    svg.setAttribute('viewBox',`0 0 ${width} 203`);
    svg.innerHTML = `
      ${text(1,17,'L(w)','start')}
      ${key(base-(zh?64:66),t('更新前','Before'),gold,true)}
      ${key(base+12,t('更新后','After'),mint,false)}
      ${guides}${tickLabels}${text(width-1,floor+21,'w','end')}
      ${line(left,28,left,floor,'#6a678b')}
      ${line(base,29,base,floor,lilac,'stroke-dasharray="3 5" opacity=".5"')}
      <path d="${curve}" stroke="${lilac}" fill="none" stroke-width="2.4" stroke-linecap="round"/>
      ${mark(1,gold)}${mark(next,mint)}
      <rect x="${x(1)-6}" y="${y(loss(1))-6}" width="12" height="12" fill="${gold}" stroke="#232241" stroke-width="1.5"/>
      <circle cx="${x(next)}" cy="${y(value)}" r="${eta===0?3.7:6}" fill="${mint}" stroke="#232241" stroke-width="1.6"/>`;
    find('.gd-value').textContent = eta.toFixed(2);
    range.style.setProperty('--gd-fill', (eta/.60)*100+'%');
    buttons.forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.rate===eta)));
    const change = value - 4.5;
    find('.gd-numbers').innerHTML = `
      <div class="gd-stat">w <div><i>1</i> <span>→</span> <b>${fmt(next)}</b></div></div>
      <div class="gd-stat">L(w) <div><i>4.5</i> <span>→</span> <b>${fmt(value)}</b></div></div>
      <div class="gd-stat">ΔL <div>${change>0?'+':''}${fmt(change)}</div></div>`;
    const pct = Math.round(400*eta);
    find('.gd-note').textContent =
      eta===0 ? t('梯度是 −6，但学习率为零，参数留在原处。','The gradient is −6. A zero learning rate leaves the weight unchanged.') :
      eta<.25 ? t(`权重向右移动了 ${fmt(6*eta)}，走完了到最低点这段距离的 ${pct}%。`,`The weight moves ${fmt(6*eta)} to the right, covering ${pct}% of the distance to the minimum.`) :
      eta===.25 ? t('这一步恰好到达最低点。预测值 2 × 2.5 = 5，与目标相同。','This step lands at the minimum. The prediction 2 × 2.5 = 5 matches the target.') :
      eta<.5 ? t('这一步越过了最低点，但离 2.5 比原来更近，损失仍然下降。','The step crosses the minimum but ends closer to 2.5, so the loss still falls.') :
      eta===.5 ? t('1 和 4 到 2.5 的距离相同，走了这一步，损失原封不动。','Both 1 and 4 are equally far from 2.5. The loss is unchanged.') :
      t('步子太大，落点离 2.5 比起点更远，损失反而上升。','This step goes too far. The weight ends farther from 2.5 and the loss rises.');
  };
  buttons.forEach(b=>b.addEventListener('click',()=>{range.value=b.dataset.rate;draw()}));
  range.addEventListener('input',draw);
  draw();
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(()=>{ if (el.contains(svg)) draw(); else observer.disconnect(); });
    observer.observe(svg);
  }
}
