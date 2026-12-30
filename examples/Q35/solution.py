"""A causal retrieval experiment. Run once per method in a new Linux process."""
import math, time, statistics
import torch
from torch import nn
import torch.nn.functional as F

METHODS=('sine','table','rope','alibi')

def rotate(x, cs):
    c,s=cs
    a,b=x[...,::2],x[...,1::2]
    return torch.stack((c*a-s*b,s*a+c*b),dim=-1).flatten(-2)

class CopyHead(nn.Module):
    def __init__(self, kind, width=16, limit=128):
        super().__init__()
        if kind not in METHODS or any(type(x)!=int or x<=0 for x in (width,limit)) or width%2:
            raise ValueError('unknown method, odd width or nonpositive dimension')
        self.kind,self.width,self.limit=kind,width,limit
        self.tokens=nn.Embedding(8,width)
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.out=nn.Linear(width,8,bias=False)
        self.pos=nn.Embedding(limit,width) if kind=='table' else None
        self.cache={}

    def prepare(self,n):
        p=torch.arange(n)
        if self.pos is not None:
            if n>self.limit: raise IndexError('position table exhausted')
            return p
        if self.kind=='alibi': return -.25*(p[:,None]-p[None,:])
        a=p[:,None]*10000.**(-torch.arange(0,self.width,2)/self.width)
        return (a.cos(),a.sin()) if self.kind=='rope' else torch.stack((a.sin(),a.cos()),-1).flatten(-2)

    def forward(self,ids):
        if not isinstance(ids,torch.Tensor) or ids.device.type!='cpu' or ids.dtype!=torch.long or ids.ndim!=2 or not ids.numel():
            raise ValueError('nonempty CPU int64 matrix required')
        n=ids.shape[1]
        if n not in self.cache:
            with torch.inference_mode(False):self.cache[n]=self.prepare(n)
        pos=self.cache[n]
        x=self.tokens(ids)
        if self.kind=='sine':x=x+pos
        if self.kind=='table':x=x+self.pos(pos)
        q,k,v=self.qkv(x).chunk(3,-1)
        if self.kind=='rope':q,k=rotate(q,pos),rotate(k,pos)
        scores=(q@k.mT)/math.sqrt(self.width)
        if self.kind=='alibi':scores=scores+pos
        blocked=torch.ones(n,n,dtype=torch.bool).triu(1)
        return self.out(scores.masked_fill(blocked,-torch.inf).softmax(-1)@v)

def batch(n,seed):
    return torch.randint(8,(8,n),generator=torch.Generator().manual_seed(seed))

def previous_targets(ids, count):
    """Return the predecessors of the last count positions."""
    if type(count) is not int or not 0 < count < ids.shape[1]:
        raise ValueError("each target needs a predecessor")
    return ids[:, -count-1:-1]


def experiment(kind):
    import resource
    torch.set_num_threads(1)
    torch.manual_seed(226)
    m=CopyHead(kind)
    opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=0)
    for step in range(100):
        x=batch(128,3000+step)
        y=m(x)
        loss=F.cross_entropy(y[:,1:].reshape(-1,8),x[:,:-1].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    result={'kind':kind,'version':str(torch.__version__),'parameters':sum(t.numel() for t in m.parameters()),'rows':[]}
    m.eval()
    with torch.no_grad():
        for n in [64,128,256]:
            if m.pos is not None and n>m.limit:
                result['rows'].append({'n':n,'status':'out of range'})
                continue
            x=batch(n,5000+n)
            m.cache.clear()
            samples=[]
            for _ in range(31):
                start=time.perf_counter_ns()
                y=m(x)
                samples.append((time.perf_counter_ns()-start)/1e6)
            acc=(y[:,-32:].argmax(-1)==previous_targets(x, 32)).float().mean().item()
            result['rows'].append(dict(n=n,acc=acc,cold_ms=samples[0],warm_ms=statistics.median(samples[1:]),ms=samples))
    result['process_peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result

if __name__=='__main__':
    import sys,json
    print(json.dumps(experiment(sys.argv[1]),indent=2))
