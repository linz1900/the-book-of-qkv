function mountProp(el, zh) {
  const lang = (a, b) => zh ? a : b;
  const pairNames = [['Sigmoid', 'tanh'], ['GELU', 'SiLU']];
  // Φ(x) − 1/2 = φ(x) · (x + x³/3 + x⁵/(3·5) + …), evaluated only on [−4, 4].
  function evaluate(x, gates) {
    const s = 1 / (1 + Math.exp(-x));
    const t = Math.tanh(x);
    if (!gates) return [[s, t], [s * (1 - s), 1 - t * t]];
    const phi = Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
    let term = x, sum = x;
    for (let n = 1; n <= 54; n++) {
      term *= x * x / (2 * n + 1);
      sum += term;
    }
    const cdf = 0.5 + phi * sum;
    return [[x * cdf, x * s], [cdf + x * phi, s + x * s * (1 - s)]];
  }
  const minus = n => String(n).replace('-', '−');
  const headings = [lang('激活值', 'Output'), lang('局部斜率', 'Local slope')];
  const colour = ['#86e4c7', '#b8a4ff'];
  el.innerHTML = `
    <style>
      .prp-box{font:400 14px/1.45 var(--ui);color:#e2e1f6;container-type:inline-size}
      .prp-tools,.prp-slider,.prp-seg,.prp-data,.prp-head{display:flex;align-items:center}
      .prp-tools{gap:18px;justify-content:space-between;flex-wrap:wrap}
      .prp-slider{flex:1;min-width:184px;gap:10px;cursor:pointer}
      .prp-input{flex:1;height:28px;background:transparent;accent-color:#ffd477;width:100%;min-width:0;margin:0;padding:0;cursor:pointer}
      .prp-z{font:15px var(--mono);color:#ffd477;white-space:nowrap;min-width:8ch;text-align:right}
      .prp-seg{background:#1e1d3b;padding:3px;gap:2px;border:1px solid #545173;border-radius:6px}
      .prp-seg button{font:500 14px/1.4 var(--ui);color:#c7c5e3;white-space:nowrap;border:0;border-radius:3px;background:transparent;cursor:pointer;flex:1;margin:0;padding:6px 11px;min-height:32px;transition:background-color .14s}
      .prp-seg button:hover{background:#39375f}
      .prp-seg button[aria-pressed=true]{background:#514c7f;color:#faf9ff}
      .prp-seg button:focus-visible,.prp-input:focus-visible{outline:2px solid #ffd477;outline-offset:3px}
      .prp-plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,237px),1fr));gap:21px;padding-top:18px}
      .prp-plot{min-width:0}
      .prp-head{justify-content:space-between;color:#edebff;margin:0 3px 2px;gap:6px;font-size:15px;font-weight:550}
      .prp-form{font:14px var(--mono);color:#bcbade}
      .prp-plot svg{display:block;width:100%;height:auto;aspect-ratio:286/156;cursor:crosshair;touch-action:pan-y;user-select:none;overflow:visible;font:12.5px var(--mono)}
      .prp-plot svg text{fill:#bcbade;font:12.5px var(--mono);pointer-events:none}
      .prp-data{justify-content:space-between;gap:4px;margin-top:9px;padding-top:9px;border-top:1px solid #49466b;flex-wrap:wrap}
      .prp-row{display:flex;align-items:center;gap:7px;font:14px/1.6 var(--mono)}
      .prp-name{font:14px/1.5 var(--ui);color:#d6d5ee}
      .prp-row:first-child{color:#86e4c7}
      .prp-row:last-child{color:#b8a4ff}
      .prp-row:before{content:'';background:currentColor;width:7px;height:7px;border-radius:50%}
      .prp-row:last-child:before{border-radius:0}
      @container(max-width:548px){
        .prp-tools{gap:10px}
        .prp-seg,.prp-slider{flex:1 1 100%}
        .prp-plot svg{max-height:178px}
      }
      @container(min-width:495px) and (max-width:578px){
        .prp-row{display:grid;grid-template-columns:9px auto;gap:2px 5px}
        .prp-row .prp-val{grid-column:2}
      }
      @container(max-width:294px){
        .prp-seg button{padding-inline:5px}
        .prp-row{gap:4px}
        .prp-slider{min-width:0}
      }
    </style>
    <div class="prp-box">
      <div class="prp-tools">
        <div class="prp-seg" role="group" aria-label="${lang('选择激活函数','Compare activations')}">
          ${pairNames.map((pair, i) => `<button type="button" aria-pressed="${i === 0}">${pair.join(' · ')}</button>`).join('')}
        </div>
        <label class="prp-slider">
          <span>${lang('输入', 'Input')}</span>
          <input class="prp-input" type="range" min="-4" max="4" step="0.05" value="1" aria-label="${lang('输入 z', 'Input z')}">
          <span class="prp-z"></span>
        </label>
      </div>
      <div class="prp-plots">
        ${headings.map((label, i) => `<div class="prp-plot">
          <div class="prp-head">${label}<span class="prp-form">${i ? 'f′(z)' : 'f(z)'}</span></div>
          <svg viewBox="0 0 286 156" role="img" aria-label="${label}"></svg>
          <div class="prp-data">${[0,1].map(() => '<span class="prp-row"><span class="prp-name"></span><span class="prp-val"></span></span>').join('')}</div>
        </div>`).join('')}
      </div>
    </div>`;
  const input = el.querySelector('.prp-input');
  const zValue = el.querySelector('.prp-z');
  const plots = [...el.querySelectorAll('.prp-plot')];
  const buttons = [...el.querySelectorAll('.prp-seg button')];
  const xPos = x => 32 + (x + 4) * 29.75;
  let mode = 0;
  let graphs = [];
  function draw(plot, i) {
    const svg = plot.querySelector('svg');
    const [min, max, ticks] = i
      ? mode ? [-0.25, 1.25, [0, 0.5, 1]] : [-0.05, 1.05, [0, 0.5, 1]]
      : mode ? [-0.55, 4.25, [0, 2, 4]] : [-1.1, 1.1, [-1, 0, 1]];
    const yPos = y => 127 - (y - min) * 116 / (max - min);
    const xTicks = [-4, -2, 0, 2, 4];
    const points = Array.from({length: 225}, (_, k) => {
      const x = k / 28 - 4;
      return [xPos(x), ...evaluate(x, mode)[i].map(yPos)];
    });
    svg.innerHTML = `
      ${xTicks.map(n => `<path d="M${xPos(n)} 11V127" stroke="${n ? '#403e60' : '#646188'}"/>
        <text x="${xPos(n)}" y="147" text-anchor="middle">${minus(n)}</text>`).join('')}
      ${ticks.map(n => `<path d="M32 ${yPos(n)}H270" stroke="${n ? '#403e60' : '#646188'}"/>
        <text x="25" y="${yPos(n)+4}" text-anchor="end">${minus(n)}</text>`).join('')}
      ${colour.map((col,j) => `<path d="M${points.map(p => p[0].toFixed(2)+' '+p[j+1].toFixed(3)).join('L')}" stroke="${col}" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round" fill="none"/>`).join('')}
      <g class="prp-marker">
        <path d="M0 6V130" stroke="#ffd477" stroke-width="1.25" stroke-dasharray="3 3"/>
        <path d="M-4 2H4L0 7Z" fill="#ffd477"/>
        <circle r="5.5" stroke="#232241" stroke-width="1.5" fill="${colour[0]}"/>
        <rect x="-3.5" width="7" height="7" fill="${colour[1]}" stroke="#232241" stroke-width="1.3"/>
      </g>`;
    plot.querySelectorAll('.prp-name').forEach((e, j) => e.textContent = pairNames[mode][j]);
    return {
      svg, yPos,
      marker: svg.querySelector('.prp-marker'),
      circle: svg.querySelector('circle'),
      square: svg.querySelector('rect'),
      values: plot.querySelectorAll('.prp-val')
    };
  }
  function refresh() {
    const x = Number(input.value);
    const result = evaluate(x, mode);
    zValue.textContent = 'z = ' + minus(x.toFixed(2));
    graphs.forEach(({svg, yPos, marker, circle, square, values}, i) => {
      const ys = result[i];
      marker.setAttribute('transform', 'translate(' + xPos(x) + ' 0)');
      circle.setAttribute('cy', yPos(ys[0]));
      square.setAttribute('y', yPos(ys[1]) - 3.5);
      const readouts = ys.map(v => minus(v.toFixed(5)));
      values.forEach((e,j) => e.textContent = readouts[j]);
      svg.setAttribute('aria-label', headings[i] + ', ' + zValue.textContent + ', ' +
        pairNames[mode].map((name,j) => name + ' ' + readouts[j]).join(', '));
    });
  }
  function selectPair(index) {
    mode = index;
    buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(mode === i)));
    graphs = plots.map(draw);
    refresh();
  }
  buttons.forEach((button, i) => button.addEventListener('click', () => selectPair(i)));
  input.addEventListener('input', refresh);
  plots.forEach(plot => {
    const svg = plot.querySelector('svg');
    function move(event) {
      const matrix = svg.getScreenCTM();
      if (!matrix) return;
      const point = svg.createSVGPoint();
      point.x = event.clientX;
      point.y = event.clientY;
      const x = point.matrixTransform(matrix.inverse()).x;
      input.value = String(Math.round(((x - 32) / 29.75 - 4) * 20) / 20);
      refresh();
    }
    svg.addEventListener('pointerdown', e => {
      if (!e.isPrimary || e.button !== 0) return;
      svg.setPointerCapture(e.pointerId);
      move(e);
    });
    svg.addEventListener('pointermove', e => {
      if (svg.hasPointerCapture(e.pointerId)) move(e);
    });
  });
  selectPair(0);
}
