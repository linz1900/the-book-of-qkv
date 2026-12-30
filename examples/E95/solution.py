"""An explicit visible-only path, with user-supplied encoder and decoder."""
import numpy as np

def reconstruct(image,ratio,encode,decode,*,seed=0,order=None):
    x=np.asarray(image)
    if x.ndim!=3 or x.dtype.kind!='f' or not x.size or not np.isfinite(x).all():
        raise ValueError('finite floating H,W,C required')
    h,w,c=x.shape
    if (h%16 or w%16 or type(ratio) is bool or not isinstance(ratio,(int,float,np.integer,np.floating)) or not 0<=ratio<=1):raise ValueError('partial patch or invalid ratio')
    patches=x.reshape(h//16,16,w//16,16,c).transpose(0,2,1,3,4).reshape(-1,256*c).astype(float)
    n=len(patches)
    m=int(n*ratio)
    p=np.random.default_rng(seed).permutation(n) if order is None else np.asarray(order)
    if p.dtype.kind not in 'iu' or p.shape!=(n,) or not np.array_equal(np.sort(p),np.arange(n)):
        raise ValueError('order must be a permutation')
    p=p.astype(np.intp)
    inverse=np.empty_like(p)
    inverse[p]=np.arange(n)
    seen=n-m
    z=np.asarray(encode(patches[p[:seen]],p[:seen].copy()),float)
    if z.ndim!=2 or z.shape[0]!=seen or not z.shape[1] or not np.isfinite(z).all():
        raise ValueError('one finite code per visible patch')
    full=np.zeros((n,z.shape[1]))
    full[:seen]=z
    mask=inverse>=seen
    rc=np.column_stack(np.divmod(np.arange(n),w//16))
    pred=np.asarray(decode(full[inverse],rc,mask.copy()),float)
    if pred.shape!=patches.shape or not np.isfinite(pred).all():raise ValueError('invalid predicted patches')
    with np.errstate(over='ignore',invalid='ignore'):
        loss=float(np.mean((pred[mask]-patches[mask])**2)) if m else 0.
    if not np.isfinite(loss):
        raise ValueError('reconstruction loss overflow')
    return pred,mask,loss

def assemble(pred,h,w):
    if h<=0 or w<=0 or h%16 or w%16:raise ValueError('whole patches only')
    p=np.asarray(pred)
    if p.ndim!=2 or len(p)!=h*w//256 or p.shape[1]%256 or not p.size:raise ValueError('invalid patch grid')
    return p.reshape(h//16,w//16,16,16,-1).transpose(0,2,1,3,4).reshape(h,w,-1)
