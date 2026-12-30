// Display only. Tokens are inserted as text so copy/paste retains original bytes.
const pattern=/("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\n\\])*"|'(?:\\.|[^'\n\\])*'|#[^\r\n]*|\b(?:async|await|for|while|if|else|elif|and|or|not|in|class|def|yield|return|from|import|as|pass|except|raise|try|with|finally|assert|True|False|None|is|continue|break|lambda|del|global|nonlocal)\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/gi
function populateCode(root,db,lang){
 const safe=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
 const paint=raw=>safe(raw).replace(pattern,m=>{
  const type=/^#/.test(m)?'c1':/^['"]/.test(m)?'s1':/^\d/.test(m)?'mi':'k'
  return '<span class="'+type+'">'+m+'</span>'
 })
 for(const d of root.querySelectorAll('details[data-source]')){
  const key=d.dataset.source,raw=db.files[key],aliases=db.aliases[lang][key]||[]
  const list=aliases.length?Array.from(raw):null
  let result='',p=0
  for(const [pos,val,label] of aliases){
   result+=paint(list.slice(p,pos).join(''))+'<span class="alias" data-label="'+label+'"><span hidden>'+safe(val)+'</span></span>'
   p=pos+Array.from(val).length
  }
  d.querySelector('pre code').innerHTML=result+paint(list?list.slice(p).join(''):raw)
 }
}
function saveExamples(db,id){
 const folder=new Set([id,...Object.keys(db.topics).filter(f=>db.topics[f].id===id)])
 if(id==='T12')folder.add('model')
 const filemap={}
 for(const [key,text] of Object.entries(db.files)){
  if(folder.has(key.split('/')[0])||key==='environment.txt')filemap['examples/'+key]=bin.strToU8(text)
 }
 for(const [key,text] of Object.entries(db.supplements))filemap[key]=bin.strToU8(text)
 const url=URL.createObjectURL(new Blob([bin.zipSync(filemap,{level:5})],{type:'application/zip'}))
 const a=document.createElement('a')
 a.href=url;a.download='QKV-'+id+'.zip'
 document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000)
}
