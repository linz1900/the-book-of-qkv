(()=>{
'use strict'
const by=id=>document.getElementById(id),all=(sel,root=document)=>[...root.querySelectorAll(sel)]
const db=JSON.parse(bin.strFromU8(bin.gunzipSync(Uint8Array.from(atob(by('db').textContent.trim()),c=>c.charCodeAt(0)))))
const text=by('text'),side=by('sidenav'),rail=by('rail'),layer=by('shade'),mapButton=by('mapbutton')
const phone=matchMedia('(max-width:1150px)'),compact=matchMedia('(max-width:919px)')
const order=db.catalog.map(x=>x.id),meta=Object.fromEntries(db.catalog.map(x=>[x.id,x]))
let zh=false,language='en',key='',track='',nav=[],navtargets=[]
const t=(z,e)=>zh?z:e
const safe=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
// Only external inputs can contain pre-migration problem numbers.
const legacyId=id=>Object.hasOwn(db.legacy,id)?db.legacy[id]:id
const route=(id,anchor='',lang=language)=>'#/'+lang+'/'+id+(anchor?'/'+anchor:'')
const getTitle=id=>meta[id]?.[language]||db.articles[language][id].match(/<h1>(.*?)<\/h1>/)[1]
const label=id=>db.labels[id]?.[+!zh]||getTitle(id)
let custom=null,notice='',serial=0
const kField=by('topK'),maxLinks=Math.max(1,Math.min(10,order.length-1))
let topK=Math.min(5,maxLinks)
kField.max=String(maxLinks)
kField.value=String(topK)
function setLimit(n,commit=true){
 const next=Number.isInteger(n)?Math.max(1,Math.min(maxLinks,n)):topK
 if(commit)kField.value=String(next)
 if(next===topK)return
 topK=next
 graph(true)
}
by('fewerLinks').onclick=()=>setLimit(topK-1)
by('moreLinks').onclick=()=>setLimit(topK+1)
kField.oninput=()=>{if(kField.value && kField.validity.valid)setLimit(kField.valueAsNumber,false)}
kField.onchange=kField.onblur=()=>setLimit(kField.valueAsNumber)
kField.onkeydown=e=>{
 if(e.key==='Enter'){e.preventDefault();setLimit(kField.valueAsNumber);kField.select()}
}
window.addEventListener('pageshow',()=>{kField.value=String(topK)})

function graph(keepSelection=false){
 by('mapBody').hidden=!meta[key]
 by('noChapter').hidden=!!meta[key]
 by('fewerLinks').disabled=topK===1
 by('moreLinks').disabled=topK===maxLinks
 if(meta[key])drawBookMap(db,key,zh,custom,topK,keepSelection)
 by('weightsToggle').classList.toggle('loaded',!!custom)
 by('resetWeights').hidden=!custom
 by('weightStatus').textContent=notice||(custom?t('已导入本地权重。','Local weights loaded.'):'')
}
by('weightsToggle').onclick=()=>{
 const el=by('weightOptions')
 el.hidden=!el.hidden
 by('weightsToggle').setAttribute('aria-expanded',!el.hidden)
}
by('getWeights').onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(db.weights,null,2)+'\n'],{type:'application/json'}))
 a.download='QKV-weights.json'
 document.body.appendChild(a);a.click();a.remove()
 setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
by('resetWeights').onclick=()=>{
 serial++;custom=null;notice=t('已恢复默认权重。','Defaults restored.');graph()
}
by('loadWeights').onclick=()=>by('fileWeights').click()
by('fileWeights').onchange=async e=>{
 const file=e.target.files[0];if(!file)return
 e.target.value=''
 const token=++serial
 try{
  if(file.size>2097152)throw new Error('2 MB')
  const weights=JSON.parse((await file.text()).replace(/^\uFEFF/,''))
  if(token!==serial)return
  for(const role of ['Q','K']){
   const rows=weights[role]
   for(const old of Object.keys(db.legacy)){
    if(!Object.hasOwn(rows,old))continue
    const id=legacyId(old)
    if(Object.hasOwn(rows,id))throw Error('Duplicate ID: '+id)
    rows[id]=rows[old]
    delete rows[old]
   }
  }
  const {ranked}=rankBook(weights,order)
  custom={weights,ranked}
  notice=''
  graph()
 }catch(error){
  if(token!==serial)return
  const reason=error instanceof SyntaxError?'JSON':error.message
  notice=t('无法导入（'+reason+'）。已保留原权重，请对照默认文件检查。','Could not load ('+reason+'). Existing weights kept. Check the format against the default file.')
  by('weightStatus').textContent=notice
 }
}
function navigate(){
 const first=key==='T01',theory=key.startsWith('T')
 const tag=theory?key.slice(1):meta[key]?key:''
 const a=(dest,code,label,cls='')=>'<a class="'+cls+'" href="#'+dest+'">'+(code.startsWith('i-')?'<svg class="ic"><use href="#'+code+'"/></svg>':'<i>'+code+'</i>')+'<span>'+safe(label)+'</span></a>'
 const navData=[]
 if(first)navData.push(a('preface','00',t('前言','Preface')))
 navData.push(a(key,tag,label(key)))
 const tiny=t(['从报价到预测','误差与损失','非线性与异或','激活函数的斜率','练习'],['Price prediction','Errors and loss','Beyond linearity','Activation slopes','Exercises'])
 const targets=all('.story>h2,.story>h3:not(.credit)',text).filter(h=>h.tagName==='H2'||!theory)
 for(const h of targets){
  const line=h.textContent.trim()
  if(h.id==='refs'||h.id==='follow'||h.id==='implementation'){
   navData.push(a(h.id,h.id==='refs'?'i-book':'i-code',line,'aux'));continue
  }
  const num=h.querySelector('span')?.textContent||''
  const s=first&&num?tiny[Number(num.split('.')[1])-1]:line.slice(num.length).trim()
  navData.push(a(h.id,num||'·',s,'sub'))
 }
 side.querySelector('nav').innerHTML=navData.join('')
 nav=all('nav a',side);navtargets=nav.map(el=>by(el.hash.slice(1)))
 side.scrollTop=0
 const work=by('work')
 const codeAnchor=by('follow')||by('implementation')||targets.at(-2)
 work.hidden=!meta[key]||!codeAnchor;work.href='#'+(codeAnchor?.id||key)
 work.querySelector('span').textContent=theory?t('追问与代码','Questions & code'):t('实现与测试','Code & tests')
 by('getzip').hidden=!meta[key]
 by('getzip').onclick=()=>saveExamples(db,key)
 by('foot').replaceChildren()
 const i=order.indexOf(key)
 const footer=(id,left)=>{
  const el=document.createElement('a')
  el.href='#'+id;el.title=getTitle(id)
  el.textContent=(left?'← ':'')+(meta[id]?id+'  ':'')+label(id)+(left?'':' →')
  by('foot').append(el)
 }
 footer(i<=0?'preface':order[i-1],true)
 footer(i<0?'T01':order[i+1]||'credits',false)
}
function update(){
 if(!navtargets.length)return
 const maximum=document.documentElement.scrollHeight-innerHeight
 by('progress').style.width=(maximum>0?Math.min(100,scrollY/maximum*100):0)+'%'
 let idx=maximum>0&&scrollY+2>=maximum?nav.length-1:navtargets.findLastIndex(n=>n.getBoundingClientRect().top<=topOffset()+42)
 idx=Math.max(0,idx);track=navtargets[idx].id
 nav.forEach((a,i)=>{if(i===idx)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current')})
 const current=track==='preface'?track:key
 const crumb=(current==='preface'?'00':current.startsWith('T')?current.slice(1):meta[current]?current:'')+(meta[current]||current==='preface'?'　/　':'')+label(current)
 if(by('crumb').textContent!==crumb)by('crumb').textContent=crumb
 const docTitle=getTitle(current)+' · The Book of QKV'
 if(document.title!==docTitle)document.title=docTitle
}
const figs={order:mountOrder,multiply:mountMultiply,loss:mountLoss,xor:mountXor,prop:mountProp};
const allLang=all('[data-zh],[data-aria]').map(el=>[el,el.hasAttribute('data-aria')?'aria-label':'',el.dataset.aria||el.dataset.zh,el.hasAttribute('data-aria')?el.getAttribute('aria-label'):el.textContent]);
function topOffset(){return document.querySelector('.bar').offsetHeight+24}
// Anchor to an element present in both translations. Paragraph counts can differ.
function focusSpot(){
 if(scrollY<5)return ()=>window.scrollTo(0,0)
 const line=topOffset()
 const marks=all('.story,.story>h2[id],.story>h3[id],.story>figure[id],.story>section h3[id],.story>details.file,.refs li[id]',text)
 const i=marks.findLastIndex(n=>n.getBoundingClientRect().top<=line+1)
 if(i<0)return ()=>window.scrollTo(0,0)
 const start=marks[i],next=marks[i+1]
 const top=n=>n?n.getBoundingClientRect().top:text.getBoundingClientRect().bottom
 const ref=n=>!n?null:n.id?()=>by(n.id):()=>text.querySelector('details[data-source="'+n.dataset.source+'"]')
 const a=ref(start),b=ref(next)
 const fraction=(line-top(start))/Math.max(1,top(next)-top(start))
 return ()=>{
  if(!a())return
  const y=top(a())
  window.scrollBy(0,y-topOffset()+fraction*(top(b?.())-y))
 }
}
let last=null;
function syncDrawers(){
 const show=rail.classList.contains('show')||side.classList.contains('show');
 layer.hidden=!show;document.body.classList.toggle('drawer',show);
 by('menu').setAttribute('aria-expanded',side.classList.contains('show'));
 mapButton.setAttribute('aria-expanded',compact.matches?rail.classList.contains('show'):!document.body.classList.contains('nomap'));
}
function closeDrawers(restore=false){
 side.classList.remove('show');rail.classList.remove('show');syncDrawers();
 if(restore&&last)last.focus({preventScroll:true});
}
function drawer(el,btn){
 const open=el.classList.contains('show');closeDrawers();
 if(open)return;last=btn;el.classList.add('show');syncDrawers();
 el.querySelector('.dismiss').focus({preventScroll:true});
}
mapButton.onclick=()=>{
 if(compact.matches){drawer(rail,mapButton);return}
 const back=focusSpot();
 document.body.classList.toggle('nomap');syncDrawers();back();update();
};
by('menu').onclick=()=>drawer(side,by('menu'));
layer.onclick=()=>closeDrawers(true);
all('.dismiss').forEach(b=>b.onclick=()=>closeDrawers(true));
[phone,compact].forEach(m=>m.addEventListener('change',()=>closeDrawers()));

const parts=['theory','engineering','references','questions']
const partName=part=>part==='questions'?t('问题索引','Problems'):part==='theory'?t('理论篇','Theory'):part==='engineering'?t('工程篇','Engineering'):t('参考文献','References')
let lastChapter
try{lastChapter=legacyId(localStorage.getItem('qkv.lastChapter'))}catch{}
function directory(part){
 if(!parts.includes(part))part='theory'
 const groups={theory:[],engineering:[],references:db.catalog,questions:Object.entries(db.topics).map(([anchor,row])=>({...row,anchor,group:[meta[row.id].zh,meta[row.id].en]}))}
 for(const row of db.catalog)groups[row.id.startsWith('T')?'theory':'engineering'].push(row)
 by('parts').replaceChildren()
 for(const id of [...parts.slice(0,2),...(parts.indexOf(part)>1?[part]:[])]){
  const button=document.createElement('button')
  button.innerHTML=partName(id)+'<small>'+groups[id].length+'</small>'
  button.setAttribute('aria-pressed',id===part)
  button.onclick=()=>go(route('home',id).slice(1))
  by('parts').append(button)
 }
 let group='',n=0,html=''
 for(const row of groups[part]){
  const name=row.group[+!zh]
  if(group!==name){
   group=name
   html+='<h3><b>'+String(++n).padStart(2,'0')+'</b>'+safe(name)+'</h3>'
  }
  html+='<a href="'+route(row.id,part==='references'?'refs':row.anchor||'')+'"><code>'+(row.anchor||row.id)+'</code>'+safe(row[language])+'</a>'
 }
 by('chapters').innerHTML=html
}
function showHome(){
 document.title=t('全书目录','Contents')+' · The Book of QKV'
 navtargets=[];track='home'
 const resume=Object.hasOwn(meta,lastChapter)
 by('resume').textContent=resume?t('继续阅读','Continue')+' · '+lastChapter:t('开始阅读','Start reading')
 by('resume').href=route(resume?lastChapter:'preface')
 by('transformer').href=route('T12','fig-nine-1')
 all('#homeNav a').forEach((a,i)=>a.href=route('home',parts[i]))
 const shortcuts=[
  ['book',t('前言','Preface'),route('preface')],
  ['map',t('符号与阅读说明','Notation and reading guide'),route('guide')],
  ['fig',t('交互图解','Interactive figures')],
  ['code',t('问题索引','Problem index'),route('home','questions')],
  ['book',partName('references'),route('home','references')],
  ['lock',t('出处与署名','Attribution'),route('credits')]
 ]
 by('shortcuts').innerHTML=shortcuts.map(([icon,title,url])=>
  (url?'<a href="'+url+'">':'<button>')+'<svg class="ic"><use href="#i-'+icon+'"/></svg>'+title+(url?'</a>':'</button>')).join('')
 by('shortcuts').querySelector('button').onclick=()=>showFinder('figs')
 directory(resolve(location.hash.slice(1)).anchor)
}
let moeDemo
function render(id,lang){
 const moeState=id===key && moeDemo ? moeDemo.state() : {}
 moeDemo=undefined
 if(lang!==language)notice=''
 key=id;language=lang;zh=lang==='zh'
 document.documentElement.lang=lang
 by('chinese').setAttribute('aria-pressed',zh);by('english').setAttribute('aria-pressed',!zh)
 allLang.forEach(([el,attr,z,e])=>{if(attr)el.setAttribute(attr,t(z,e));else el.textContent=t(z,e)})
 document.body.classList.toggle('homepage',id==='home')
 by('home').hidden=id!=='home'
 document.querySelector('.brand').href=route('home')
 if(id==='home')return showHome()
 const article=k=>{
  const theory=k.startsWith('T')
  const eyebrow=meta[k]?'<div class="eyebrow"><b>'+(theory?t('第 '+Number(k.slice(1))+' 章','Chapter '+k.slice(1)):k)+'</b><i></i>'+safe(k==='T01'?t('神经网络基础','Neural networks'):meta[k].group[+!zh])+'</div>':''
  return '<article class="story" id="'+k+'">'+eyebrow+db.articles[lang][k]+'</article>'
 }
 text.innerHTML=(key==='T01'?article('preface'):'')+article(key)
 populateCode(text,db,lang)
 all('pre,.scroll',text).forEach(n=>n.tabIndex=0)
 all('.panel[data-figure]',text).forEach(el=>figs[el.dataset.figure](el,zh))
 if(key==='T12')window.mountNine(all('figure[data-nine]>div',text),lang)
 for(const f of all('figure[data-special],figure[data-plot]',text)){
  const el=f.lastElementChild;el.dataset.number=f.dataset.number
  if(f.dataset.special==='T20'){
   // Skip stale imports after a chapter change. Keep a readable fallback on network failure.
   const draw=()=>{if(el.isConnected)moeDemo=window.QKVMoe.mount(el,zh,moeState)}
   if(window.QKVMoe)draw()
   else import(/* @vite-ignore */ './'+db.moe).then(draw).catch(err=>{
    if(el.isConnected)console.warn('T20 MoE',err)
   })
  }else if(f.dataset.special)window.mountSpecial(f.dataset.special,el,zh)
  else window.mountPlot(f.dataset.plot,el,zh)
 }
 navigate();track=key;graph();rail.scrollTop=0
 // Copying links or opening a target in another tab preserves the language and page.
 for(const a of all('#text a[href^="#"],#sidenav a[href^="#"],#foot a,#work,.brand')){
  const {id,anchor}=resolve(a.hash.slice(1));a.href=route(id,anchor)
 }
}
function scrollToPart(target){
 if(!target||target==='preface'){window.scrollTo(0,0);return}
 let node=by(target)
 if(target.startsWith('listing-')){
  node=all('details.file',text)[Number(target.slice(8))]
  if(!node)return
  const exp=node.closest('.experiment')
  if(exp){
    exp.open=true;exp.dispatchEvent(new Event('toggle'))
    const index=all(':scope>details',exp).indexOf(node);all('[role=tab]',exp)[index]?.click()
    node=exp
  }else node.open=true
 }
 if(!node){window.scrollTo(0,0);return}
 const d=node.closest('details');if(d)d.open=true
 node.scrollIntoView({block:'start',behavior:'instant'})
 if(node.matches('.cite,li,.lab')){node.classList.remove('here');requestAnimationFrame(()=>node.classList.add('here'))}
}
function resolve(raw){
 let [_,lang,id,anchor]=raw.split('/')
 if(!raw)return {id:'home',lang:'en',anchor:''}
 id=legacyId(id)
 if(anchor)anchor=anchor.replace(/\b[QKV]\d{2,3}\b/g,legacyId)
 if(!raw.startsWith('/')){
   raw=legacyId(raw)
   lang=raw==='zh'?'zh':language
   if(raw==='home'||Object.hasOwn(db.articles.en,raw)){id=raw}
   else if(Object.hasOwn(db.topics,raw)){id=db.topics[raw].id;anchor=raw}
   else{id=key||'preface';anchor=raw}
 }
 if(id!=='home'&&!Object.hasOwn(db.articles.en,id))id='preface'
 if(!['zh','en'].includes(lang))lang='en'
 return {id,lang,anchor:anchor||''}
}
const requests=new Map()
function fetchPart(path){
 if(!requests.has(path))requests.set(path,fetch(path).then(async response=>{
  if(!response.ok)throw Error(response.status)
  return JSON.parse(bin.strFromU8(bin.gunzipSync(new Uint8Array(await response.arrayBuffer()))))
 }).finally(()=>requests.delete(path)))
 return requests.get(path)
}
let navigation=0
async function go(raw,write=true){
 const current=++navigation
 const {id,lang,anchor}=resolve(raw)
 const page=id==='preface'?'T01':id
 if(db.articles.en[page]===null){
  try{
   const part=await fetchPart(db.chunks[page])
   db.articles.en[page]=part.en
   db.articles.zh[page]=part.zh
   Object.assign(db.files,part.files)
  }catch{
   if(current===navigation)alert(t('章节加载失败，请重试。','Chapter could not load. Please retry.'))
   return
  }
  if(current!==navigation)return
 }
 const hash=route(id,anchor,lang)
 if(write&&location.hash!==hash){try{history.pushState(null,'',hash)}catch{location.hash=hash}}
 if(key!==page||lang!==language)render(page,lang)
 else if(id==='home')directory(anchor)
 if(id==='home'){
  if(anchor)by('directory').scrollIntoView({behavior:'instant'})
  else window.scrollTo(0,0)
  return
 }
 if(meta[id]){
  lastChapter=id
  try{localStorage.setItem('qkv.lastChapter',id)}catch{}
 }
 scrollToPart(anchor||id);update()
}
function changeLang(lang){
 if(!key){
  const {id,anchor}=resolve(location.hash.slice(1))
  return go(route(id,anchor,lang).slice(1))
 }
 if(lang===language)return
 if(key==='home'){
  const hash=route('home',resolve(location.hash.slice(1)).anchor,lang)
  history.replaceState(null,'',hash)
  render('home',lang)
  return
 }
 const back=focusSpot(),panels=all('details',text).map(d=>[d.open,all('[role=tab]',d).findIndex(b=>b.getAttribute('aria-selected')==='true')])
 const {id,anchor}=resolve(location.hash.slice(1))
 try{history.replaceState(null,'',route(id,anchor,lang))}catch{}
 render(key,lang)
 all('details',text).forEach((d,i)=>{
  const [open,j]=panels[i]||[false,-1];d.open=open
  if(open&&d.classList.contains('experiment')){d.dispatchEvent(new Event('toggle'));if(j>=0)all('[role=tab]',d)[j]?.click()}
 })
 back();update()
}
by('chinese').onclick=()=>changeLang('zh');by('english').onclick=()=>changeLang('en')


const dialog=by('finder'),query=by('query'),out=by('results')
let loadingSearch
let mode='',bucket='',index={}
function corpus(){
 const decode=document.createElement('textarea')
 const strip=html=>{
  decode.innerHTML=html.replace(/<[^>]*>/g,' ')
  return decode.value.replace(/\s+/g,' ').trim()
 }
 let rows=[]
 for(const [id,html] of Object.entries(db.articles[language])){
  let i=0
  const blocks=html.split(/(?=<(?:h2|h3)\b)/g)
  for(const block of blocks){
   let dest=block.match(/^<h[23][^>]* id="([^"]+)"/)?.[1]||''
   const data=strip(block.replace(/<details class="answer">[\s\S]*?<\/details>/g,''))
   rows.push({id,dest,data,match:data.toLowerCase()})
   for(const [_,file] of block.matchAll(/data-source="([^"]+)"/g)){
    const code=db.files[file]
    rows.push({id,dest:'listing-'+i++,match:code.toLowerCase(),code:true,data:code})
   }
   for(const [_,answer] of block.matchAll(/<details class="answer">([\s\S]*?)<\/details>/g)){
    const body=strip(answer)
    rows.push({id,dest,data:t('解答中包含搜索词，展开后查看','Match in a hidden answer'),match:body.toLowerCase(),answer:true})
   }
  }
 }
 return rows
}
function listResults(){
 const term=query.value.trim().toLowerCase();out.replaceChildren()
 const number=legacyId(term.toUpperCase()).toLowerCase()
 const fits=id=>!bucket||id[0]===bucket
 const add=(id,tag,title,dest='',active=false)=>{
  const a=document.createElement('a'),small=document.createElement('small')
  a.href=route(id,dest);small.textContent=tag
  if(active)a.setAttribute('aria-current','page')
  a.append(small,document.createTextNode(title));out.append(a)
 }
 const header=name=>{const p=document.createElement('h3');p.textContent=name;out.append(p)}
 let group=''
 if(mode==='figs'){
  for(const f of db.gallery[language]){
   if(!fits(f.id)||!([f.title,f.number,f.id,getTitle(f.id)].join(' ').toLowerCase().includes(term)))continue
   if(f.id!==group){group=f.id;header(group+'　'+getTitle(f.id))}
   add(f.id,f.number,f.title.replaceAll('&amp;','&'),f.anchor)
  }
 }else{
  if(!bucket&&!term)for(const id of ['preface','guide'])add(id,'·',getTitle(id))
  const shortlist=new Set()
  for(const row of db.catalog){
   const part=row.group[+!zh],id=row.id
   if(!fits(id)||!(id.toLowerCase()===number||[id,row[language],part,label(id)].join(' ').toLowerCase().includes(term)))continue
   if(group!==part){group=part;header(part)}
   add(id,id,row[language],'',id===key);shortlist.add(id)
  }
  if(!bucket&&!term)add('credits','·',getTitle('credits'))
  if(term&&mode==='search'){
   if(db.search){
    header(t('正在加载全文…','Loading full text…'))
    if(!loadingSearch)loadingSearch=fetchPart(db.search).then(data=>{
     Object.assign(db,data)
     delete db.search
     if(dialog.open)listResults()
    }).catch(()=>{
     loadingSearch=null
     if(dialog.open&&mode==='search')out.textContent=t('加载失败，请重试。','Load failed. Please retry.')
    })
    return
   }
   index[language]??=corpus()
   const hits=index[language].filter(x=>fits(x.id)&&x.match.includes(term))
   if(hits.length)header(t('正文、问题与代码','Text, questions and code')+' · '+hits.length)
   const dedup=new Set()
   for(const x of hits){
    if(dedup.has(x.id+x.dest))continue
    dedup.add(x.id+x.dest)
    const pos=Math.max(0,x.match.indexOf(term)-34)
    const sample=x.code?t('Python 代码中匹配，点击打开','Open matching Python listing'):x.answer?x.data:(pos?'…':'')+x.data.slice(pos,pos+118)+(pos+118<x.data.length?'…':'')
    add(x.id,x.id+(x.dest.startsWith('F')?' · '+x.dest:''),sample,x.dest)
   }
  }
 }
 if(!out.childElementCount){const p=document.createElement('p');p.textContent=t('没有找到匹配内容。','No matches.');out.append(p)}
 out.scrollTop=0
}
function showFinder(which){
 closeDrawers()
 mode=which;bucket=''
 const title=mode==='figs'?t('交互图解','Figures')+' · '+db.gallery[language].length:mode==='toc'?t('全书目录','Contents')+' · '+order.length:t('搜索全书','Search book')
 by('search_title').textContent=title
 query.value='';query.placeholder=mode==='figs'?t('搜索图名或编号','Find by figure or number'):mode==='toc'?t('输入章节名或题号，如 E14','Title or number, e.g. E14'):t('搜索概念、问题、代码…','Find a topic, question or code…')
 by('filters').replaceChildren()
 for(const [k,s] of [['',t('全部','All')],['T',t('理论','Theory')],['E',t('工程','Engineering')]]){
  const b=document.createElement('button');b.textContent=s;b.setAttribute('aria-pressed',k==='')
  b.onclick=()=>{bucket=k;all('#filters button').forEach(el=>el.setAttribute('aria-pressed',el===b));listResults()}
  by('filters').append(b)
 }
 listResults();dialog.showModal();query.focus()
}
by('contents').onclick=()=>{closeDrawers();go('home')}
by('guideJump').onclick=()=>by('readingGuide').scrollIntoView()
by('homeFigures').onclick=()=>showFinder('figs')
by('topsearch').onclick=by('search').onclick=()=>showFinder('search')
by('figs').onclick=by('figMobile').onclick=()=>showFinder('figs')
by('closefinder').onclick=()=>dialog.close();query.oninput=listResults
dialog.onclick=e=>{if(e.target===dialog){const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close()}}
// The preface and T01 share a document. Follow the visible reading position.
const readingOrder=['preface',...order,'credits']
document.addEventListener('keydown',e=>{
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
  if(!key||e.defaultPrevented||e.repeat||e.isComposing||e.altKey||e.ctrlKey||e.metaKey||e.shiftKey||
     dialog.open||document.body.classList.contains('drawer')||e.target.isContentEditable||
     e.target.closest('input,textarea,select,dialog,figure,.panel,pre,.scroll,[role=tablist],[role=slider],[role=spinbutton],[role=radio]')||
     !window.getSelection()?.isCollapsed)return
  const forward=e.key==='ArrowRight'
  if(key==='home'){if(forward){e.preventDefault();go('preface')}return}
  const current=track==='preface'?'preface':key
  const next=current==='guide'?(forward?'T01':'preface'):readingOrder[readingOrder.indexOf(current)+(forward?1:-1)]
  if(next){e.preventDefault();go(next)}
  return
 }
 if(e.key==='Escape'&&!dialog.open)closeDrawers(true)
 if((e.key==='/'||((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'))&&!dialog.open&&!e.target.closest('input,textarea')){
   e.preventDefault();showFinder('search')
 }
 if(e.key==='Enter'&&e.target===query){e.preventDefault();out.querySelector('a')?.click()}
 if(e.key==='ArrowDown'&&e.target===query){e.preventDefault();out.querySelector('a')?.focus()}
 if(e.key==='Tab'&&document.body.classList.contains('drawer')){
  const items=all('button,a,input,summary',document.querySelector('.show')).filter(n=>n.offsetWidth&&!n.disabled)
  if(e.shiftKey&&e.target===items[0]){e.preventDefault();items.at(-1).focus()}
  if(!e.shiftKey&&e.target===items.at(-1)){e.preventDefault();items[0]?.focus()}
 }
})
document.addEventListener('click',e=>{
 const a=e.target.closest('a[href^="#"]');if(!a||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return
 e.preventDefault();if(dialog.open)dialog.close();closeDrawers()
 go(a.hash.slice(1))
})
let pending=false
function schedule(){if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;update()})}}
window.addEventListener('scroll',schedule,{passive:true});window.addEventListener('resize',schedule)
if('scrollRestoration' in history)history.scrollRestoration='manual'
window.addEventListener('hashchange',()=>go(location.hash.slice(1),false))
new ResizeObserver(schedule).observe(text)
go(location.hash.slice(1),false);syncDrawers()
document.fonts.ready.then(schedule)
})();
