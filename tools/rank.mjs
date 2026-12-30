import fs from 'node:fs'
import assert from 'node:assert/strict'
import {rankBook} from '../src/ranking.js'
const data=new URL('../data/',import.meta.url)
const read=name=>JSON.parse(fs.readFileSync(new URL(name+'.json',data),'utf8'))
const json=value=>JSON.stringify(value,null,2)+'\n'
const nodes=read('catalog').map(x=>x.id)
assert.equal(new Set(nodes).size,nodes.length)
const labels=read('labels')
assert.deepEqual(Object.keys(labels).sort(),[...nodes].sort())
for(const id of nodes)assert(labels[id].length===2&&labels[id].every((s,i)=>s.trim()&&[...s].length<=[6,14][i]),id)
const weights={Q:read('Q'),K:read('K')}
const file=process.argv.find(s=>s.startsWith('--matrix='))?.slice(9)
const {ranked,matrices}=rankBook(weights,nodes,{matrices:!!file})
fs.writeFileSync(new URL('ranked.json',data),json(ranked))
fs.writeFileSync(new URL('QKV-weights.json',data),json(weights))
if(file)fs.writeFileSync(file,JSON.stringify(matrices)+'\n')
const dims=new Set([weights.Q,weights.K].flatMap(m=>Object.values(m).flatMap(v=>Object.keys(v))))
console.log('Map:',nodes.length,'nodes,',dims.size,'topics,',nodes.length*(nodes.length-1),'ordered pairs,',Object.values(ranked).flat().length,'links')
