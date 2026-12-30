import fs from 'node:fs'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {publish} from './pages.mjs'
import vm from 'node:vm'
const page=fs.readFileSync('dist/index.html','utf8')
assert(!/<(?:script|iframe|img)\b[^>]*\bsrc=["'](?!data:)|<link[^>]*href=["'](?!data:)|url\(["']?https?:/i.test(page),'The standalone reader has a remote dependency')
const encoded=page.match(/<script[^>]*id="db"[^>]*>([^<]+)<\/script>/)[1]
assert.equal(encoded,fs.readFileSync('.book/db.txt','utf8'),'Stale page')
const db=JSON.parse(gunzipSync(Buffer.from(encoded,'base64')))
for(const m of page.matchAll(/<script>([\s\S]*?)<\/script>/g))new vm.Script(m[1])
assert(page.includes('window.mountNine=') && page.includes('window.mountPlot=') && page.includes('window.mountSpecial'))
for(const id of Object.keys(db.ranked)){
 const reached=new Set([id])
 for(const origin of reached)for(const link of db.ranked[origin])reached.add(link.id)
 if(reached.size!==db.catalog.length)console.warn(id+' reaches '+reached.size+' of '+db.catalog.length+' pages via recommendations')
}
fs.mkdirSync('output',{recursive:true})
fs.copyFileSync('dist/index.html','output/The-Book-of-QKV.html')
publish(page,db,encoded)
console.log('Verified offline export:',db.catalog.length,'nodes,',db.gallery.en.length,'figures')
