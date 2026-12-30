import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import {rankBook,explainLink} from '../src/ranking.js'
const read = key => JSON.parse(fs.readFileSync(new URL('../data/'+key+'.json',import.meta.url)))
const nodes = read('catalog').map(x=>x.id)
const weights = read('QKV-weights')
const {ranked,matrices} = rankBook(weights,nodes,{matrices:true})

test('the exported vectors and built-in ranking match the sources',()=>{
  assert.deepEqual(weights,{Q:read('Q'),K:read('K')})
  assert.deepEqual(ranked,read('ranked'))
  const terms = read('terms')
  for(const role of [weights.Q,weights.K]){
    assert.deepEqual(Object.keys(role).sort(),[...nodes].sort())
    for(const row of Object.values(role))for(const key of Object.keys(row)){
      assert(terms[key]?.length===2 && terms[key].every(x=>x.trim()),key)
    }
  }
})

test('reconstruct the recommendations from all four matrices, including every whole page',()=>{
  assert.deepEqual(matrices.nodes,nodes)
  for(const [i,from] of nodes.entries()){
    const candidates=[]
    for(const [j,id] of nodes.entries()){
      const {QK,KQ,QQ,KK}=matrices
      assert.equal(QK[i][j],KQ[j][i])
      assert.equal(QQ[i][j],QQ[j][i])
      assert.equal(KK[i][j],KK[j][i])
      if(i===j)continue
      const scores={QK:QK[i][j],KQ:0.97*KQ[i][j],QQ:0.92*QQ[i][j],KK:0.92*KK[i][j]}
      const top=Math.max(...Object.values(scores))
      const kind=Object.keys(scores).find(k=>top-scores[k]<1e-10)
      const score=scores[kind]
      if(score>=0.33)candidates.push({id,kind,score,level:score>=0.7?3:score>=0.54?2:1})
    }
    const expected=candidates.sort((a,b)=>b.score-a.score)
    for(const row of expected)row.score=+row.score.toFixed(5)
    assert.deepEqual(ranked[from],expected,from)
  }
})

test('a new topic can connect chapters with no pre-existing note',()=>{
  const custom=structuredClone(weights)
  custom.Q.Q15={onlyTestConcept:3}
  custom.K.Q15={secondTestConcept:2}
  assert.deepEqual(rankBook(custom,nodes).ranked.Q15,[])
  custom.K.Q87={onlyTestConcept:3}
  const result=rankBook(custom,nodes).ranked
  assert.deepEqual(result.Q15,[{id:'Q87',kind:'QK',score:1,level:3}])
  assert.equal(result.Q87[0].id,'Q15')
  assert.equal(result.Q87[0].kind,'KQ')
  assert.equal(result.Q87[0].score,0.97)
})

test('reject partial imports, subsection IDs and invalid values',()=>{
  for(const change of [
    v=>delete v.Q.Q15,v=>v.K['Q15/refs']={a:1},v=>v.Q.Q15={},
    v=>v.K.Q15={bad:4},v=>v.Q.Q15={bad:'3'},v=>v.K.Q15={constructor:2},
    v=>v.Q.Q15={'':2},v=>v.Q.Q15=Array(4).fill(1),v=>v.extras={}
  ]){
    const copy=structuredClone(weights)
    change(copy)
    assert.throws(()=>rankBook(copy,nodes))
  }
})

test('the displayed score breakdown agrees with every qualified match',()=>{
  for (const [source,rows] of Object.entries(ranked)) for(const row of rows){
    const details=explainLink(weights,source,row.id,row.kind)
    assert.equal(+details.score.toFixed(5),row.score)
    assert(details.terms.length>0)
    const first=details.terms[0]
    assert(Math.abs(first.u*first.v*first.factor/9-details.peak)<1e-10)
  }
})

test('discount only the peak and count a topic once per page',()=>{
  const testIds=['A','B','C','D','E','F','G','H']
  const side=Object.fromEntries(testIds.map(id=>[id,{shared:3,...('AB'.includes(id)?{rare:3}:{})}]))
  const w={Q:side,K:side}
  const {ranked}=rankBook(w,testIds)
  assert.equal(ranked.A.length,7)
  assert.equal(ranked.A[0].id,'B')
  assert.equal(ranked.A[0].score,1)
  const common=explainLink(w,'C','D','QQ')
  assert.equal(common.terms[0].df,8)
  assert.equal(common.peak,0.5)
  assert.equal(common.cosine,1)
  assert.equal(common.score,0.92*(0.65+0.35*0.5))
  assert.deepEqual(ranked.C.slice(0,5).map(x=>x.id),['D','E','F','G','H'])
})

