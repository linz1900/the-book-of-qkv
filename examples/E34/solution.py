"""Independent adjacent-pair axial rotations, NumPy."""
import numpy as np

def axial(q,k,coords,widths=None,base=10000.):
    q,k,p=map(np.asarray,(q,k,coords))
    if q.ndim!=4 or q.shape!=k.shape or q.dtype!=k.dtype or q.dtype not in (np.float32,np.float64):
        raise ValueError('matching floating [B,H,N,D] required')
    if p.ndim!=2 or p.shape[0]!=q.shape[2] or p.shape[1]<1 or p.dtype.kind not in 'iu' or np.any(p<0) or np.any(p>2**31-1):
        raise ValueError('one nonnegative integer coordinate tuple per token, int32 range')
    if not isinstance(base,(float,int,np.floating,np.integer)) or not np.isfinite(float(base)) or base<=1:raise ValueError('base must exceed one')
    axes=p.shape[1]
    d=q.shape[-1]
    if widths is None: widths=(d//axes,)*axes
    if not isinstance(widths,(list,tuple)) or len(widths)!=axes or any(type(w)!=int or w<=0 or w%2 for w in widths) or sum(widths)!=d:
        raise ValueError('allocate whole pairs and cover D exactly')
    phases=[]
    for a,w in enumerate(widths):
        unique,lookup=np.unique(p[:,a],return_inverse=True)
        angles=unique.astype(np.float64)[:,None]*base**(-np.arange(0,w,2)/w)
        phases.append(angles[lookup])
    phase=np.concatenate(phases,axis=1)
    c,s=np.cos(phase),np.sin(phase)
    def apply(x):
        u,v=x[...,0::2],x[...,1::2]
        return np.stack((u*c-v*s,u*s+v*c),axis=-1).reshape(x.shape).astype(x.dtype)
    return apply(q),apply(k)
