// The same scorer runs in the build and offline. All rows correspond to catalog pages.
const scale = { QK:1, KQ:0.97, QQ:0.92, KK:0.92 }
const roles = Object.keys(scale)
const cache = new WeakMap()

function prepare(weights, nodes) {
  const record = x => x !== null && typeof x==='object' && !Array.isArray(x)
  const invalid = label => { throw new Error(label || 'JSON') }
  if (!record(weights) || Object.keys(weights).sort().join(',')!=='K,Q') invalid('Q / K')
  const seen = nodes.map(()=>new Set())
  const vectors = {}
  for (const role of ['Q','K']) {
    const input = weights[role]
    if (!record(input)) invalid(role)
    for (const id of nodes) if (!Object.hasOwn(input,id)) invalid(role+' · '+id)
    if (Object.keys(input).length !== nodes.length) invalid(role+' · IDs')
    const rows = Object.create(null)
    nodes.forEach((id,i)=>{
      const w=input[id], label=role+' · '+id
      if (!record(w)) invalid(label)
      const keys=Object.keys(w).sort()
      if (!keys.length || keys.length>512) invalid(label)
      for (const k of keys) {
        if (!/^[a-zA-Z][a-zA-Z0-9]{0,63}$/.test(k) || Object.hasOwn(Object.prototype,k) || ![1,2,3].includes(w[k])) invalid(label)
        seen[i].add(k)
      }
      rows[id]={w,keys,norm:Math.hypot(...keys.map(k=>w[k]))}
    })
    vectors[role]=rows
  }
  // Count a topic just once on a page even if it occurs on both sides.
  const counts=Object.create(null), rarity=Object.create(null)
  for (const page of seen) for (const k of page) counts[k]=(counts[k]||0)+1
  const n=nodes.length
  for (const [k,df] of Object.entries(counts)) {
    // Two pages are the smallest possible cross-page match. Only discount the peak.
    rarity[k]=df<=2 ? 1 : Math.max(0.5,Math.sqrt(Math.log((n+1)/(df+1))/Math.log((n+1)/3)))
  }
  const ctx={vectors,counts,rarity}
  cache.set(weights,ctx)
  return ctx
}

function compare(ctx,from,to,role,details) {
  const a=ctx.vectors[role[0]][from], b=ctx.vectors[role[1]][to]
  let dot=0,peak=0
  for (const k of a.keys) if (Object.hasOwn(b.w,k)) {
    const product=a.w[k]*b.w[k]
    dot+=product
    peak=Math.max(peak,product*ctx.rarity[k])
    if (details) details.terms.push({k,u:a.w[k],v:b.w[k],df:ctx.counts[k],factor:ctx.rarity[k]})
  }
  const cosine=dot/(a.norm*b.norm)
  if (details) Object.assign(details,{cosine,peak:peak/9,coefficient:scale[role]})
  return Math.min(1,0.65*cosine+0.35*peak/9)
}

// Readers replace the entire weight object on import. Cache only the active objects.
export function explainLink(weights,from,to,kind) {
  const ctx=cache.get(weights) || prepare(weights,Object.keys(weights.Q))
  const result={terms:[]}
  result.score=compare(ctx,from,to,kind,result)*scale[kind]
  result.terms.sort((a,b)=>b.u*b.v*b.factor-a.u*a.v*a.factor || (a.k<b.k?-1:1))
  return result
}

export function rankBook(weights,nodes,{matrices=false}={}) {
  const ctx=prepare(weights,nodes)
  const result={ranked:{}}
  if (matrices) result.matrices={nodes,...Object.fromEntries(roles.map(role=>[role,nodes.map(()=>[])]))}
  for (const [i,from] of nodes.entries()) {
    const scores=[]
    for (const [j,id] of nodes.entries()) {
      let kind='',best=0
      for (const role of roles) {
        const sim=compare(ctx,from,id,role)
        if (matrices) result.matrices[role][i][j]=sim
        const value=sim*scale[role]
        if (value>best+1e-10) {kind=role;best=value}
      }
      if (i===j || best<0.33) continue
      scores.push({id,kind,score:best,level:best>=0.70?3:best>=0.54?2:1})
    }
    // Stable sorting preserves catalog order on exact ties. Slice only in the reader.
    result.ranked[from]=scores.sort((a,b)=>b.score-a.score).map(row=>({...row,score:+row.score.toFixed(5)}))
  }
  return result
}
