"""Convert a legacy PyTorch checkpoint to .npz without running any code from it: only tensors and dicts are accepted."""
import pickle,struct,sys,collections,numpy as np
D={'FloatStorage':np.float32,'LongStorage':np.int64,'DoubleStorage':np.float64}
class S:
    def __init__(s,n): s.n=n
def rebuild(st,off,size,stride,*a): return ('T',st,off,size,stride)
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if m=='collections' and n=='OrderedDict': return collections.OrderedDict
        if m=='torch._utils' and n in('_rebuild_tensor_v2','_rebuild_tensor'): return rebuild
        if m=='torch._utils' and n=='_rebuild_parameter': return lambda t,*a:t
        if m=='torch' and n in D: return S(n)
        raise ValueError(f'refused {m}.{n}')
    def persistent_load(s,p): return (p[1].n,str(p[2]))
f=open(sys.argv[1],'rb');[U(f).load() for _ in range(3)];sd=U(f).load();keys=U(f).load();kind={}
def walk(o):
    for v in o.values(): kind[v[1][1]]=v[1][0]
walk(sd);st={}
for k in keys:
    n=struct.unpack('<q',f.read(8))[0];t=D[kind.get(str(k),'FloatStorage')];st[str(k)]=np.frombuffer(f.read(n*np.dtype(t).itemsize),t)
out={}
for k,(_,(t,key),off,size,stride) in sd.items():
    a=st[key];out[k]=np.lib.stride_tricks.as_strided(a[off:],size,[q*a.itemsize for q in stride]).copy() if len(size) else a[off:off+1].reshape(()).copy()
np.savez(sys.argv[2],**out);print(len(out),'tensors')
