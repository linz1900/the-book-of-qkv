"""Independent NumPy recomputation. The exported states describe post-rotation Q and K."""
import json, math
from pathlib import Path
import numpy as np
p=Path(__file__).parent
records=json.loads((p/'traces.json').read_text())['records']
w=np.asarray(json.loads((p/'model.json').read_text())['blocks.0.out.weight'])[0]
def soft(x):
 e=np.exp(x-np.max(x,axis=-1,keepdims=True))
 return e/e.sum(-1,keepdims=True)
def scan(seq):
 h=0
 for x in seq:h=math.tanh(x+.5*h)
 return h
print('RNN',scan([1,0,-1]),scan([0,1,-1]))
for row in records:
 a={k:np.array(v) for k,v in row['layers'][0].items()}
 x=np.array(row['embedding'])[2]
 print(row['tokens'], 'x',x,'u-x',a['u'][2]-x,'u',a['u'][2], 'h',a['h'][2])
 s=a['q']@a['k'].transpose(0,2,1)/2
 wts=soft(np.where(np.tri(3),s,-np.inf))
 y=wts@a['v']
 np.testing.assert_allclose(y,a['heads'],atol=2e-7)
 print('head one',s[0,2],wts[0,2],a['v'][0,:,0], wts[0,2]*a['v'][0,:,0])
 print('second query',s[0,1],wts[0,1],soft(s[0,1]))
 terms=(w.reshape(2,4)*y[:,2]).sum(1)
 exported=(w.reshape(2,4)*a['heads'][:,2]).sum(1)
 print('saved heads (printed table)',[format(v,'.9f') for v in exported])
 np.testing.assert_allclose(terms,exported,atol=2e-7)
 print('terms',terms,x[0]+terms.sum(),soft(np.array(row['logits'])[-1]).max())
 np.testing.assert_allclose(x[0]+terms.sum(),a['u'][2,0],atol=2e-7)
for r in records:
 for v in records:
  a=r['layers'][0]
  wts=soft(np.asarray(a['k'][0])@np.asarray(a['q'][0][2])/2)
  out=wts*np.array(v['layers'][0]['v'][0])[:,0]
  print(r['tokens'][0],v['tokens'][0],wts[0],out[0],out.sum())
for q in [1,2]:
 for end in [4,10]:
  a=soft(np.array([0,0,math.log(2)*q])); print(q,end,a,a@[2,6,end])
