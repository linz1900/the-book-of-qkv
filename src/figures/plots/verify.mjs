// Run with node src/figures/plots/verify.mjs after editing a plot.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import vm from 'node:vm'
const read=name=>fs.readFileSync(new URL(name,import.meta.url),'utf8')
const items=JSON.parse(read('items.json'))
const ids=items.map(it=>it.id)
const win={}
vm.runInNewContext(read('index.js').replace('window.mountPlot=', 'window.plot=plot;window.mountPlot='), {window:win,TextEncoder})
const {plot}=win
assert.equal(ids.length,new Set(ids).size,'duplicate chart IDs')
let errors=0,n=0
const bounds = c=>c.map(({min,max,step=1,v})=>[min,max,step,v])
for(const id of ids) for(const lang of [0,1]){
 const draw=v=>plot(id,lang,v)
 try{
  const x=draw([]),c=x.controls,v=c.map(s=>s.v)
  if(lang) assert.deepEqual(bounds(c),bounds(plot(id,0,[]).controls),'different controls')
  const probes=[v,c.map(s=>s.max),c.map(s=>s.min)]
  c.forEach(({min,max,step=1},i)=>{
   const mid=Number((min+step*Math.floor((max-min)/(2*step))).toPrecision(12))
   probes.push(v.with(i,min),v.with(i,max),v.with(i,mid))
  })
  if(id==='F63') for(let k=1;k<=6;k++)probes.push([k])
  for(const u of probes){
   const y=draw(u)
   if(!y.title||!y.svg||!y.controls.length||/NaN|undefined|Infinity/.test(JSON.stringify(y)))throw Error('invalid chart '+u)
   // F63 teaches code points. Only the exact quoted input may contain Han text in English.
   if(lang){
    let visible=y
    if(id==='F63'){
     assert.equal(y.read,'“'+'北京 AI！'.slice(0,u[0])+'”')
     visible={...y,read:''}
    }
    const han=JSON.stringify(visible).match(/.{0,15}\p{Script=Han}.{0,25}/u)
    if(han)throw Error('untranslated '+han[0])
   }
   n++
  }
 }catch(e){console.log(id,lang,e.message);errors++}
}
// Include failure cases whose numerical answers can look plausible with the wrong convention.
const checks=[
 ['F01',[],'÷ 3 = 5'],['F01',[0,0,0,3],'÷ 3 = 0'],['F01',[0,0,0,0],'mean([]) → None'],
 ['F125',[3,2],'Δy = [5, 10]'],['F127',[8,4,3],'= 36 · mn = 32'],['F128',[6,2],'× 2 = 16'],
 ['F148',[],'loss 0.693 ∂loss / ∂Δ -0.3'],['F150',[1,0],'chosen -0.5 rejected 0.5'],['F150',[1,1],'chosen 0 rejected 0'],
 ['F261',[0,0],'accuracy (%) 99 recall (%) 0'],
 ['E12',[1,0],'P₂ → A₁'],['E12',[1,1],'P₁ → A₁'],['E49',[-2,.01],'Mean g 0 Moments 0 0 Weight 1 1'],
 ['E57',[3,1],'Restore step 9'],['E57',[4,1],'Restore step 10'],['E57',[4,0],'Restore step 9'],
 ['E85',[],'Offset 3 · 2 × 3 = 6'],['E91',[],'Labels -100 -100 -100 8'],
 ['E104',[2,5],'Indices 0 1 -1 -1 -1'],['E104',[0,5],'Indices -1 -1 -1 -1 -1 Valid 0 0 0 0 0'],
 ['E82',[1,0],'8 → 4'],['E82',[0,0],'6 → 4'],
 ['E93',[2,0],'Second image starts at 3'],['E93',[2,1],'Second image starts at 4'],
 ['E87',[3,.5,0],'Divisor 2 Caption loss 2'],['E87',[3,.5,1],'Divisor 4 Caption loss 1'],
 ['E108',[40,20],'y = [8, 10, 16]'],['E108',[41,20],'y = [8, 8, 18]']
]
for(const [id,v,expected] of checks){
 const p=plot(id,1,v),text=(p.read+' '+p.svg.replace(/<[^>]+>/g,' ')).replace(/\s+/g,' ')
 if(!text.includes(expected)){console.error(id,v,expected,text);errors++}
}
console.log('panels',ids.length,'cases',n,'reference assertions',checks.length,'errors',errors)
if(errors)process.exitCode=1

// A minimal DOM verifies both locales, in-place remounts, adjustments and resets.
// It deliberately does not provide a network, a browser, or a document global.
class Element{
  constructor(tag){this.tag=tag;this.ownerDocument=doc;this.attr={};this.events={};this.dataset={};this.children=[]}
  append(x){this.children.push(x)}
  replaceChildren(...children){this.children=children}
  addEventListener(name,fn){this.events[name]=fn}
  setAttribute(key,value){this.attr[key]=value}
  tree(){return [this,...this.children.flatMap(c=>c.tree())]}
  find(cls){return this.tree().find(c=>c.className==='ql-'+cls)}
}
const doc={createElement:tag=>new Element(tag),getElementById:id=>doc.head.children.find(c=>c.id===id)}
doc.head=doc.createElement('head')
const container=doc.createElement('div')
let mounts=0,updates=0
for(const {id,zh,en} of items)for(const lang of [0,1]){
  win.mountPlot(id,container,!lang)
  assert.equal(container.children.length,1,id)
  assert.equal(doc.head.children.length,1,id)
  const first=plot(id,lang)
  assert.equal(first.title,lang?en:zh,id)
  const view=container.find('view'),readout=container.find('read'),note=container.find('note')
  const check=v=>{
    const expected=plot(id,lang,v)
    assert.equal(view.innerHTML,expected.svg,id)
    assert.equal(container.find("heading").children[1].textContent,expected.title,id)
    assert.equal(readout.textContent,expected.read,id)
    assert.ok(note.textContent,id+' missing note')
    assert.equal(note.textContent,expected.desc,id)
    assert.ok(!/fill="(?:white|#fff)"/i.test(view.innerHTML),id+' white fill')
  }
  check([])
  const state=first.controls.map(c=>c.v)
  const groups=container.find('controls').children
  assert.equal(groups.length,state.length,id)
  for(const [i,g] of groups.entries()){
    const {min,max}=first.controls[i],input=g.tree().find(c=>c.tag==='input')
    for(const value of [min,max]){
      if(input){input.value=String(value);input.events.input()}
      else g.find('set').children[value-min].events.click()
      state[i]=value;check(state);updates++
    }
  }
  for(const [_,row] of first.svg.matchAll(/data-row="(\d+)"/g)){
    view.events.click({target:{closest:()=>({dataset:{row}})}})
    state[0]=Number(row);check(state);updates++
  }
  container.find('reset').events.click()
  check([]);mounts++
}
console.log('mounts and resets',mounts,'live control events',updates)
