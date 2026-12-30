import fs from 'node:fs'
import {gzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'

// Keep the standalone export intact. The Pages reader starts with T01 and
// fetches both languages together so toggling languages stays synchronous.
export function publish(page, db, encoded) {
  function asset(bytes, ext='bin') {
    const name=createHash('sha256').update(bytes).digest('hex').slice(0,24)+'.'+ext
    fs.writeFileSync('dist/'+name,bytes)
    return name
  }
  const {articles,files,...core}=db
  const pack=value=>gzipSync(JSON.stringify(value),{level:9})
  const book={...core,articles:{},files:{},chunks:{},search:asset(pack({articles,files}))}
  for(const lang of ['en','zh']){
    book.articles[lang]=Object.fromEntries(Object.entries(articles[lang]).map(([id,html])=>
      [id,id!=='T01' && db.catalog.some(c=>c.id===id) ? null : html]))
  }
  for(const {id} of db.catalog){
    const folders=new Set([id,...Object.keys(db.topics).filter(f=>db.topics[f].id===id)])
    if(id==='T12')folders.add('model')
    const sources=Object.fromEntries(Object.entries(files).filter(([path])=>folders.has(path.split('/')[0])))
    for(const lang of ['en','zh']){
      for(const [,path] of articles[lang][id].matchAll(/data-source="([^"]+)"/g)) sources[path]=files[path]
    }
    if(id==='T01')Object.assign(book.files,sources)
    else book.chunks[id]=asset(pack({en:articles.en[id],zh:articles.zh[id],files:sources}))
  }
  book.files['environment.txt']=files['environment.txt']
  const fonts=[]
  // Give this chapter its own hashed asset. The offline file already contains it.
  const script=/<script id="qkv-moe">([\s\S]*?)<\/script>/
  const body=page.match(script)?.[1]
  if(!body)throw new Error('Missing T20 MoE script')
  book.moe=asset(body,'js')
  const web=page.replace(script,'').replace(encoded,pack(book).toString('base64'))
    .replace(/data:font\/(woff2?);base64,([\w+/=]+)/g,(_,ext,data)=>{
      const path=asset(Buffer.from(data,'base64'),ext)
      fonts.push('<link rel="preload" as="font" crossorigin href="'+path+'">')
      return path
    })
    .replace('</title>',()=>'</title>'+fonts.join(''))
  fs.writeFileSync('dist/index.html',web)
  console.log('Pages HTML:',Buffer.byteLength(web),'bytes')
}
