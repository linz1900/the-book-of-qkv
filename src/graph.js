// The cross-chapter map has one focused node and a pair of readable destinations.
// Selecting another ranked edge brings its destination onto the canvas.
function drawBookMap(db,key,zh,custom,limit,keepSelection){
 const t=(z,e)=>zh?z:e, lang=t('zh','en'), by=id=>document.getElementById(id)
 const {ranked,weights}=custom||db
 const short=k=>t(...db.labels[k])
 const title=k=>db.catalog.find(row=>row.id===k)[lang]
 // Expand the score only if rounding would suggest a higher level.
 function displayScore({score,level}){
  const upper=[0,0.54,0.70,Infinity][level]
  for(let digits=2;digits<=5;digits++){
   const shown=score.toFixed(digits)
   if(Number(shown)<upper)return shown
  }
  return '&lt;'+upper.toFixed(2)
 }
 const colors=['#8de6c8','#baa6ff','#a8d4ff','#f9abc9','#ffc48c']
 // Keep the first branch visually distinct even when K exceeds the palette.
 const tone=i=>i===0?colors[0]:colors[1+(i-1)%(colors.length-1)]
 const phrases={QK:t('相关基础','Background'),KQ:t('应用','Application'),QQ:t('共用基础','Shared basis'),KK:t('相近方法','Related ideas')}
 const kinds={QK:t('这章解释当前节点用到的知识。','This chapter explains a concept used here.'),KQ:t('这一页会用到刚读过的内容。','This page uses an idea introduced here.'),QQ:t('两章需要相似的前置知识。','Both chapters build on similar prerequisites.'),KK:t('两章从不同角度讲解相近的方法。','The two chapters teach closely related methods.')}
 const home={id:key,label:short(key),tag:key,title:title(key)}
 const network=by('network'),list=by('paths'),why=by('because')
 const total=ranked[key].length
 const previous=keepSelection?Number(list.querySelector('[aria-pressed=true]')?.dataset.edge||0):0
 const previousScroll=keepSelection?list.scrollTop:0
 const links=ranked[key].slice(0,limit).map(row=>({...row,tag:row.id,label:short(row.id),title:title(row.id),type:phrases[row.kind]}))
 network.replaceChildren();list.replaceChildren();why.replaceChildren()
 by('matchCount').textContent=t('显示 '+links.length+' / '+total+' 条',links.length+' of '+total+' shown')
 const empty=links.length===0
 network.hidden=empty;why.hidden=empty;by('rail').querySelector('.guide').hidden=empty
 if(empty){list.textContent=t('这组权重下没有达到推荐阈值的章节。','No chapter meets the threshold with these weights.');return}
 const nameOf=x=>db.terms[x]?.[+!zh]||x.replace(/([a-z])([A-Z])/g,'$1 $2').toLowerCase()
 function reason(row,details){
  const note=db.notes[key+'>'+row.id]||db.notes[row.id+'>'+key]
  if(!custom&&note)return note[lang]
  const termsLabel=details.terms.slice(0,2).map(x=>nameOf(x.k)).join(t('、',' and '))
  const stem={QK:t('这一页会讲到','This page explains '),KQ:t('在这里可以用到','This page draws on '),QQ:t('两页都用到了','Both pages draw on '),KK:t('两页都讲到了','Both pages cover ')}
  return stem[row.kind]+termsLabel+t('。','.')
 }
 const pathDefs=['M75 84 Q80 45 172 45','M75 144 Q80 183 172 183']
 const coords=[[15,85],[178,16],[178,154]]
 const a=(row,cls)=>{const anchor=document.createElement('a');anchor.className=cls;anchor.href='#/'+lang+'/'+row.id;anchor.title=row.title;return anchor}
 list.replaceChildren()
 links.forEach((row,i)=>{
   const btn=document.createElement('button');btn.dataset.edge=i;btn.style.setProperty('--tone',tone(i))
   btn.title=row.title
   btn.innerHTML='<span><i></i>'+row.type+'</span><code>'+row.tag+' <em>'+displayScore(row)+'</em>'+'</code>'
   btn.onclick=()=>select(i);list.append(btn)
 })
 function select(i){
  const pair=links.length===1?[0]:[0,i<=1?1:i]
  const nodes=[home,...pair.map(j=>links[j])]
  network.innerHTML='<svg class="maplines" viewBox="0 0 314 228" aria-hidden="true">'+pair.map((j,slot)=>{
   const c=tone(j),d=pathDefs[slot],x=120,y=slot?176:52
   return '<defs><marker id="tip'+j+'" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="10" refX="10" refY="5" orient="auto"><path d="M0 1L10 5 0 9Z" fill="'+c+'"/></marker></defs><g class="edge '+(j===i?'chosen':'')+'" data-edge="'+j+'"><path d="'+d+'" stroke="'+c+'" marker-end="url(#tip'+j+')"/><path class="catch" d="'+d+'"/>'+'<circle cx="'+x+'" cy="'+y+'" r="11" fill="#222141" stroke="'+c+'"/><text x="'+x+'" y="'+(y+4)+'" text-anchor="middle" fill="'+c+'" font-size="13">'+links[j].level+'</text></g>'
  }).join('')+'</svg>'
  nodes.forEach((r,j)=>{
   const node=a(r,'vertex');node.style.left=coords[j][0]/3.14+'%';node.style.top=coords[j][1]/2.28+'%'
   const b=document.createElement('b'),s=document.createElement('span');b.textContent=r.tag;s.textContent=r.label;node.append(b,s);network.append(node)
  })
  network.querySelectorAll('[data-edge]').forEach(el=>el.onclick=()=>select(+el.dataset.edge))
  Array.from(list.children).forEach((b,j)=>b.setAttribute('aria-pressed',j===i))
  const row=links[i]
  why.replaceChildren();why.style.setProperty('--tone',tone(i))
  const dest=a(row,'readlink');dest.textContent=row.tag+' · '+row.title+'\u00a0↗'
  const details=explainLink(weights,key,row.id,row.kind)
  const p=document.createElement('p');p.textContent=reason(row,details)
  why.append(dest,p)
  {
   const expl=document.createElement('details');expl.innerHTML='<summary>'+t('分数怎么看？','About this score')+'</summary>'
   const explanation=document.createElement('p');explanation.textContent=row.kind+' · '+kinds[row.kind]+' '+t('3、2、1 级依次表示优先、辅助、拓展。分数只用于阅读排序。','Levels 3, 2 and 1 mean priority, support and extension. The score ranks reading suggestions.')
   const shared=document.createElement('p')
   shared.className='matched-concepts'
   shared.textContent=t('共同命中 ','Matched ')+details.terms.map(x=>nameOf(x.k)+' '+x.u+'×'+x.v).join(t('、',', '))
   const note=document.createElement('p')
   note.textContent=t('整体相似度占 65%，最强单项占 35%。越常见的知识点，单项加分越小。最后乘以关系系数。','The score combines 65% cosine similarity and 35% strongest match, discounted for common topics. The last multiplier depends on the relation.')
   const calc=document.createElement('code')
   calc.textContent='(0.65 × '+details.cosine.toFixed(4)+' + 0.35 × '+details.peak.toFixed(4)+') × '+details.coefficient.toFixed(2)+' ≈ '+row.score.toFixed(5)
   const strongest=document.createElement('p')
   const best=details.terms[0]
   strongest.textContent=t('最强单项为 ','Strongest match · ')+nameOf(best.k)+' ('+best.u+' × '+best.v+' / 9 × '+best.factor.toFixed(4)+')'
   expl.append(explanation,shared,note,strongest,calc);why.append(expl)
  }
 }
 const active=previous<links.length?previous:0
 select(active)
 list.scrollTop=active===0?0:previousScroll
}
