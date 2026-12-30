;(() => {
  'use strict';
  const t0 = performance.now(), root = document.documentElement;
  const report = document.createElement('pre');
  report.id='qa';
  report.style.cssText='position:fixed;top:5px;left:5px;z-index:2147483647;width:min(710px,calc(100vw - 14px));max-height:78vh;box-sizing:border-box;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;background:#091426f8;color:#a8efd6;font:13px/1.38 monospace;border:1px solid #678d9d;border-radius:6px;padding:8px;margin:0;user-select:text;direction:ltr';
  document.body.append(report);
  const errors=[],warnings=[], counts={};
  const status = window.qkvQA = {errors,warnings,counts,phase:'Starting',current:'init',done:0};
  const count=(s,re)=>(s.match(re)||[]).length;
  function print(){
    const msg=[status.phase+' '+status.done+'/312 · '+status.current+' · '+((performance.now()-t0)/1000).toFixed(1)+'s · '+root.clientWidth+'px'];
    for(const [l,c] of Object.entries(counts))msg.push(l+' '+c.pages+' pages | figs '+c.figures+' | code '+c.code+' | test badges '+c.tests+' | checks '+c.checks+' | answers closed '+c.closed+'/'+c.answers+' | cites '+c.cites);
    msg.push('Errors '+errors.length+' · warnings '+warnings.length,...errors.slice(0,10),...warnings.slice(0,6));
    report.textContent=msg.join('\n');report.style.color=errors.length?'#ffc597':'#adffdf';
  }
  function fail(s){
    errors.push(status.current+' '+s);
    if(status.phase==='PASS')status.phase='FAIL';
    if(errors.length<6||status.phase==='FAIL')print();
  }
  function warn(s){warnings.push(status.current+' '+s)}
  window.addEventListener('error',e=>fail('error '+(e.message||e.target?.tagName)+' @'+e.lineno+':'+e.colno),true);
  window.addEventListener('unhandledrejection',e=>fail('promise '+String(e.reason).slice(0,130)));
  const delay=n=>new Promise(resolve=>setTimeout(resolve,n));
  const list=(el,s)=>Array.from(el.querySelectorAll(s));
  const eq=(label,a,b)=>{if(a!==b)fail(label+' '+a+' expected '+b)};
  const seen={en:new Set(),zh:new Set()};
  function decode(){
    const payload=document.querySelector('#db').textContent.trim();
    const raw=atob(payload),bytes=new Uint8Array(raw.length);
    for(let i=0;i<bytes.length;i++)bytes[i]=raw.charCodeAt(i);
    return JSON.parse(window.bin.strFromU8(window.bin.gunzipSync(bytes)));
  }
  function route(lang,id){
    const hash='#/'+lang+'/'+id;
    const ready=()=>location.hash===hash&&root.lang.startsWith(lang)&&document.querySelector('#text #'+id);
    return new Promise((resolve,reject)=>{
      const observer=new MutationObserver(check);
      function finish(err){
        clearTimeout(timeout);observer.disconnect();
        window.removeEventListener('hashchange',check);
        if(err)reject(err);else resolve();
      }
      function check(){if(ready())finish()}
      const timeout=setTimeout(()=>finish(new Error('route timeout '+location.hash+' '+root.lang+' heading '+document.querySelector('#text h1')?.id)),3000);
      observer.observe(document.querySelector('#text'),{childList:true,subtree:true,attributes:true,attributeFilter:['id']});
      observer.observe(root,{attributes:true,attributeFilter:['lang']});
      window.addEventListener('hashchange',check);
      if(location.hash!==hash)location.hash=hash;
      check();
    });
  }
  function limit(n){
    const field=document.getElementById('topK')
    field.value=String(n)
    field.dispatchEvent(new Event('input',{bubbles:true}))
    field.dispatchEvent(new Event('change',{bubbles:true}))
  }
  function inspect(db,lang,id){
    const text=document.getElementById('text'), article=db.articles[lang][id], c=counts[lang];
    c.pages++;
    if(!text.querySelector('#refs'))fail('no references');
    const figures=list(text,'figure[id]');
    const expected=db.gallery[lang].filter(x=>x.id===id).map(x=>x.anchor);
    eq('fig IDs',figures.map(f=>f.id).join(','),expected.join(','));
    if(!figures.length)fail('no figures');
    for(const fig of figures){
      let el=fig.querySelector('[data-figure]')||fig.lastElementChild;
      if(fig.hasAttribute('data-special'))el=el?.shadowRoot?.querySelector('.special');
      if(!el||!el.childElementCount||!el.querySelector('button,input,select,canvas,svg,[role="button"]')){
        fail('empty figure '+fig.id); continue;
      }
      if(fig.hasAttribute('data-plot')&&!el.querySelector('.ql-view svg'))fail('plot SVG '+fig.id);
      c.figures++;
      for(const node of list(el,'button,.lab-title strong,.ql-caption,.ql-heading,.ql-read,label')){
        if(node.clientWidth>0&&node.scrollWidth>node.clientWidth+4){
          warn(fig.id+' label +'+(node.scrollWidth-node.clientWidth)+'px '+node.textContent.trim().slice(0,40));
        }
      }
    }
    const answers=list(text,'details.answer');
    eq('answers',answers.length,count(article,/class="answer"/g));
    for(const a of answers){
      if(a.open)fail('answer open');
      else c.closed++;
      if(!a.querySelector(':scope > summary'))fail('missing answer prompt');
    }
    c.answers+=answers.length;
    const tests=text.querySelectorAll('details[data-source] .badge').length;
    eq('test badges',tests,count(article,/class="badge"/g));c.tests+=tests;
    const cites=text.querySelectorAll('.cite').length;
    eq('citations',cites,count(article,/class="cite"/g));c.cites+=cites;
    const sources=list(text,'details[data-source]');
    eq('source blocks',sources.length,count(article,/data-source="/g));
    if(!sources.length)fail('no source');
    for(const d of sources){
      const key=d.dataset.source,code=d.querySelector('pre>code'),body=db.files[key];
      if(seen[lang].has(key))fail('duplicate '+key);
      seen[lang].add(key);
      if(!code||body===undefined){fail('missing '+key);continue}
      const s=code.textContent;
      if(s!==body){
        let i=0;while(i<Math.min(s.length,body.length)&&s[i]===body[i])i++;
        fail('code mismatch '+key+' @'+i+' len '+s.length+'/'+body.length);
      }else c.code++;
      if(key.endsWith('/checks.py'))c.checks++;
    }
    // Graph is invariant to document position. All targets must be whole nodes.
    const links=db.ranked[id]
    const rows=()=>list(document,'#paths button')
    const cap=10
    eq('K cap',document.getElementById('topK').max,'10')
    eq('default K',document.getElementById('topK').value,'5')
    eq('default size',rows().length,Math.min(links.length,5))
    const first=rows().map(b=>b.textContent)
    limit(1)
    eq('K=1',rows().length,Math.min(links.length,1))
    eq('disabled minus',document.getElementById('fewerLinks').disabled,true)
    limit(cap)
    eq('disabled plus',document.getElementById('moreLinks').disabled,true)
    const buttons=rows()
    eq('stable prefix',buttons.slice(0,5).map(b=>b.textContent).join('/'),first.join('/'))
    eq('links',buttons.length,Math.min(cap,links.length))
    for(let j=0;j<buttons.length;j++){
      buttons[j].click()
      const shown=Number(buttons[j].querySelector('em').textContent)
      eq('displayed level', shown>=0.70?3:shown>=0.54?2:1, links[j].level)
      if(!buttons[j].style.getPropertyValue('--tone').startsWith('#'))fail('missing color')
      if(!document.querySelector('#because details code')?.textContent.endsWith(links[j].score.toFixed(5)))fail('score details')
      const dest=document.querySelector('#because .readlink')
      eq('target',dest?.hash,'#/'+lang+'/'+links[j].id)
      for(const el of list(document,'#network a')){
        if(!/^#\/(zh|en)\/[TQKV][0-9]+$/.test(el.hash))fail('invalid vertex '+el.hash)
      }
      if(!document.querySelector('#because p')?.textContent)fail('no reason')
    }
    limit(5)
    if(document.querySelector('#local'))fail('section mode still present')
    const excess=Math.max(root.scrollWidth,document.body.scrollWidth)-root.clientWidth;
    if(excess>1)fail('page overflow +'+excess+'px');
  }
  async function main(){
    print();
    const db=decode(), ids=db.catalog.map(x=>x.id);
    eq('catalog',new Set(ids).size,156);
    const nFiles=Object.keys(db.files).filter(k=>k.endsWith('.py')).length;
    if(document.fonts)await Promise.race([document.fonts.ready,delay(500)]);
    status.phase='Running';
    for(const lang of ['en','zh']){
      const c=counts[lang]={pages:0,figures:0,code:0,checks:0,tests:0,answers:0,closed:0,cites:0};
      for(const id of ids){
        const start=performance.now();
        status.current=lang+'/'+id;
        await route(lang,id);
        inspect(db,lang,id);
        status.done++;
        if(status.done===1||status.done%5===0||status.done%156===0)print();
        // Keep real fragment navigations below Chromium's IPC rate guard.
        const pause=56-(performance.now()-start);
        if(pause>0)await delay(pause);
      }
      eq('unique sources',seen[lang].size,nFiles);eq('source matches',c.code,nFiles);
      eq('figures',c.figures,db.gallery[lang].length);
      eq('closed',c.closed,c.answers);
    }
    for(const key of Object.keys(counts.en))eq('bilingual '+key,counts.en[key],counts.zh[key]);
    // Test import and reset on a local JSON fixture, including an isolated chapter.
    const at=id=>document.getElementById(id)
    const pick=async text=>{
      const dt=new DataTransfer()
      dt.items.add(new File([text],'weights.json',{type:'application/json'}))
      at('fileWeights').files=dt.files
      await at('fileWeights').onchange({target:at('fileWeights')})
    }
    const example=structuredClone(db.weights)
    await route('en','Q15')
    const getDest=()=>document.querySelector('#because .readlink')?.hash
    const previous=getDest()
    at('moreLinks').click()
    eq('plus',at('topK').value,'6')
    at('fewerLinks').click()
    eq('minus',at('topK').value,'5')
    limit(0);eq('below min',at('topK').value,'1')
    limit(1000);eq('above max',at('topK').value,'10')
    eq('no eleventh row',list(document,'#paths button').length,10)
    at('moreLinks').click()
    eq('plus disabled at ten',at('topK').value,'10')
    limit(10);limit(2.5);eq('no fractions',at('topK').value,'10')
    await route('en','Q87')
    eq('K across pages',at('topK').value,'10')
    eq('no padding',list(document,'#paths button').length,Math.min(10,db.ranked.Q87.length))
    await route('en','Q15')
    at('weightsToggle').click()
    // No shared terms at all.
    example.Q.Q15={onlyTestConcept:3};example.K.Q15={secondTestConcept:2}
    await pick(JSON.stringify(example))
    eq('empty map',at('paths').querySelectorAll('button').length,0)
    example.K.Q87={onlyTestConcept:3}
    await pick(JSON.stringify(example))
    eq('import',getDest(),'#/en/Q87')
    eq('single match',at('paths').querySelectorAll('button').length,1)
    await pick('{invalid')
    eq('bad file kept current',getDest(),'#/en/Q87')
    delete example.Q.Q15
    await pick(JSON.stringify(example))
    eq('missing ID rejected',getDest(),'#/en/Q87')
    await route('zh','Q15')
    eq('switch languages after load',getDest(),'#/zh/Q87')
    at('resetWeights').click()
    eq('restore defaults',getDest(),previous.replace('/en/','/zh/'))
    await pick(JSON.stringify(db.weights))
    eq('reimport default',getDest(),previous.replace('/en/','/zh/'))
    at('resetWeights').click()
    eq('K across imports and languages',at('topK').value,'10')
    eq('default rank restored',list(document,'#paths button').length,Math.min(10,db.ranked.Q15.length))
    status.current='Top-K + JSON + reset'
    await delay(120);
    status.phase=errors.length?'FAIL':'PASS';
    print();
  }
  function boot(){main().catch(e=>{status.phase='STOP';fail(e.message);print()})}
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',boot,{once:true});else boot();
})();
