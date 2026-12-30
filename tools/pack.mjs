// One self-contained payload for the Astro page and file:// edition.
import './rank.mjs'
import fs from 'node:fs'
import path from 'node:path'
import {gzipSync} from 'node:zlib'
import {marked} from 'marked'
import {build,transform} from 'esbuild'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const read=p=>fs.readFileSync(p,'utf8')
const data=name=>JSON.parse(read('data/'+name+'.json'))
const keys=(source,re)=>[...source.matchAll(re)].map(m=>m[1])
const catalog=data('catalog'),ids=catalog.map(x=>x.id)
const contents=['preface','guide',...ids,'credits']
const spec=JSON.parse(read('src/figures/special/items.json'))
const plots=JSON.parse(read('src/figures/plots/items.json'))
const files={}
function crawl(root,dir=''){
 for(const node of fs.readdirSync(path.join(root,dir),{withFileTypes:true})){
  if(node.name.startsWith('.')||node.name==='__pycache__'||node.name.endsWith('.pyc'))continue
  const rel=dir+node.name
  if(node.isDirectory())crawl(root,rel+'/')
  else{
   const body=read(path.join(root,rel))
   assert(!body.includes('\uFFFD'),'Only text files under examples/ please '+rel)
   files[rel]=body
  }
 }
}
crawl('examples')
const legacy=data('legacy-ids')
const engineering=ids.filter(id=>!id.startsWith('T'))
assert.deepEqual(engineering,engineering.map((_,i)=>'E'+String(i+1).padStart(2,'0')))
assert(Object.values(legacy).every(id=>engineering.includes(id)))
assert.equal(new Set(Object.values(legacy)).size,Object.keys(legacy).length)
const db={legacy,catalog,labels:data('labels'),ranked:data('ranked'),weights:data('QKV-weights'),notes:data('edges'),terms:data('terms'),topics:data('topics'),files,articles:{},aliases:{},gallery:{},
 supplements:{'assets/Upstream.txt':read('assets/Upstream.txt'),'RIGHTS.md':read('RIGHTS.md'),'verify.py':read('verify.py')}}
const metadata={}
for(const lang of ['en','zh']){
 const articles=db.articles[lang]={},gallery=db.gallery[lang]=[]
 const aliases=db.aliases[lang]=data('alias-'+lang)
 const listings=[],fids=[],targets=[],figureKeys=[]
 let tests=0,answers=0,refs=0
 for(const id of contents){
  const md=read('content/'+lang+'/'+id+'.md').trim()
  // Markdown for prose and headings, native HTML blocks for MathML and reader controls.
  const protectedMD=md.replace(/<pre\b[^>]*>[\s\S]*?<\/pre>/gi,m=>m.replace(/\n/g,'&#10;'))
  let discussion=0
  const html=marked.parse(protectedMD,{gfm:true}).trim().replace(/<h3 class="extra">/g,()=>'<h3 class="extra" id="discussion-'+(++discussion)+'">')
  assert(html.startsWith('<h1>'),lang+' '+id+' needs a title')
  assert(!/<script\b|<iframe\b|javascript\s*:| on(?:click|load|error)\s*=/i.test(html),'Use components for active content in '+id)
  articles[id]=html
  const local=keys(html,/\bid="([^"]+)"/g)
  assert.equal(new Set(local).size,local.length,'Duplicate anchor in '+id)
  for(const target of keys(html,/href="#([^"]+)"/g))targets.push([id,target])
  const src=keys(html,/data-source="([^"]+)"/g)
  listings.push(...src)
  const follow=keys(html,/class="lab" id="([^"]+)"/g)
  for(const f of follow)assert.equal(db.topics[f]?.id,id,'Bad follow-up '+f)
  fids.push(...follow)
  tests+=keys(html,/class="(badge)"/g).length
  answers+=keys(html,/class="(answer)"/g).length
  refs+=keys(html,/class="(cite)"/g).length
  for(const m of html.matchAll(/<figure id="([^"]+)"(.*?)>([\s\S]*?)<\/figure>/g)){
   const [_,anchor,attrs,body]=m
   const number=attrs.match(/data-number="([^"]+)"/)?.[1]||body.match(/<span>[^<]*?(\d+\.\d+)<\/span>/)?.[1]
   const kind=attrs.match(/data-(special|plot|nine)="([^"]+)"/)
   const title=attrs.match(/aria-label="([^"]+)"/)?.[1]||body.match(/<b>(.*?)<\/b>/)?.[1]
   assert(number&&title,'Incomplete caption '+id+' '+anchor)
   if(kind?.[1]==='special')assert(Object.hasOwn(spec,kind[2]),anchor)
   if(kind?.[1]==='plot')assert(plots.some(p=>p.id===kind[2]&&p.key===id),anchor)
   figureKeys.push(id+'/'+anchor)
   gallery.push({id,anchor,number,title})
  }
  if(ids.includes(id)){
   assert(html.includes('id="refs"'),'No references heading in '+id)
   assert(gallery.some(x=>x.id===id),'Missing illustration '+id)
   assert(src.length,'No code in '+id)
  }
 }
 for(const [id,target] of targets)assert(contents.includes(target)||articles[id].includes('id="'+target+'"')||db.topics[target],id+' broken #'+target)
 const allCode=Object.keys(files).filter(f=>f.endsWith('.py')).sort()
 assert.deepEqual(listings.sort(),allCode,'Python listings in '+lang)
 assert.deepEqual(fids.sort(),Object.keys(db.topics).sort())
 for(const [source,changes] of Object.entries(aliases)){
  const body=Array.from(files[source])
  for(const [pos,value] of changes)assert.equal(body.slice(pos,pos+[...value].length).join(''),value,'Update display alias for '+source)
 }
 assert.equal(gallery.length,plots.length+Object.keys(spec).length+14)
 metadata[lang]={nodes:ids.length,tests,answers,refs,diagrams:gallery.length,files:listings.length,followUps:fids.length}
 console.log(lang,metadata[lang])
 if(lang==='zh')assert.deepEqual(figureKeys,db.gallery.en.map(x=>x.id+'/'+x.anchor),'Check figure pairing')
}
assert.deepEqual(metadata.zh,metadata.en)
assert(['理论篇','47 章','工程篇','109 道','Python',metadata.zh.diagrams+' 幅','章节关系图'].every(s=>db.articles.zh.preface.includes(s)))
assert(['Apparently, a human and a Transformer wrote a book about Transformers— and organized it a little like one.','self-attention','Query','Key','Value','🤖'].every(s=>db.articles.en.preface.includes(s)))
fs.mkdirSync('.book',{recursive:true})
fs.writeFileSync('.book/db.txt',gzipSync(JSON.stringify(db),{level:9,mtime:0}).toString('base64'))
const js=await build({stdin:{contents:"import {rankBook,explainLink} from './src/ranking.js';window.rankBook=rankBook;window.explainLink=explainLink;import {gunzipSync,strFromU8,strToU8,zipSync} from 'fflate';window.bin={gunzipSync,strFromU8,strToU8,zipSync}",resolveDir:process.cwd()},bundle:true,minify:true,write:false})
fs.writeFileSync('.book/bin.js',js.outputFiles[0].text)
// T20 is inline for dev and the standalone reader. Pages extracts this script on publish.
const moe=await transform(read('src/figures/moe.js'),{minify:true,charset:'utf8',target:'es2020'})
fs.writeFileSync('.book/moe.js',moe.code)
fs.writeFileSync('.book/coverage.json',JSON.stringify(metadata,null,2))
fs.writeFileSync('.book/listings.json',JSON.stringify(Object.fromEntries(Object.entries(files).map(([name,s])=>[name,createHash('sha256').update(s).digest('hex')])),null,2))

