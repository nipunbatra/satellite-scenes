"""Score images against real aerial scenes.

KID: squared maximum mean discrepancy with a cubic kernel on Inception features (Binkowski et al. 2018),
on 256 px patches with a stride of 128 px. It is unbiased for small samples; FID is not.
Colour KID uses the image as it is. Structure KID first turns each image to grey with fixed mean and spread,
so that the colour style of one sensor does not count.
"""
import pathlib as _p;ROOT=_p.Path(__file__).resolve().parents[1];FLOWSAT=__import__('os').environ.get('FLOWSAT',str(ROOT/'flowsat-satellite-image'))+'/docs/static/'
import cv2,json,sys,pathlib,hashlib,numpy as np,torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent));import pf_inception as PF
torch.set_num_threads(2);HERE=pathlib.Path(__file__).resolve().parent;CACHE=pathlib.Path('/tmp/feat');CACHE.mkdir(exist_ok=True)
_net=None
def net():
    global _net
    if _net is None:
        PF.load_state_dict_from_url=lambda *a,**k:{k:torch.from_numpy(np.array(v)) for k,v in np.load(HERE/'inception.npz').items()};_net=PF.InceptionV3([3],resize_input=True,normalize_input=True).eval()
    return _net
def patches(im,s=256,t=128): return [im[y:y+s,x:x+s] for y in range(0,im.shape[0]-s+1,t) for x in range(0,im.shape[1]-s+1,t)]
def grey(im): g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32);g=(g-g.mean())/(g.std()+1e-6)*42+118;return cv2.cvtColor(np.clip(g,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
def feats(im):
    k=CACHE/(hashlib.sha1(im.tobytes()+bytes(str(im.shape),'ascii')).hexdigest()+'.npy')
    if k.exists(): return np.load(k)
    P=np.stack(patches(im))[...,::-1].transpose(0,3,1,2).astype(np.float32)/255
    with torch.no_grad(): f=np.concatenate([net()(torch.from_numpy(P[i:i+16].copy()))[0][:,:,0,0].numpy() for i in range(0,len(P),16)])
    np.save(k,f);return f
def mmd(X,Y):
    d=X.shape[1];k=lambda a,b:(a@b.T/d+1)**3;m,n=len(X),len(Y);a,b,c=k(X,X),k(Y,Y),k(X,Y)
    return (a.sum()-np.trace(a))/(m*(m-1))+(b.sum()-np.trace(b))/(n*(n-1))-2*c.mean()
def kid(ims,refs,mode,boot=0):
    f=(lambda i:i) if mode=='colour' else grey
    X=np.concatenate([feats(f(i)) for i in ims]).astype(np.float64);v=float(np.mean([mmd(X,feats(f(r)).astype(np.float64)) for r in refs]));return v*1000
def stats(im):
    y=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32);b,g,r=[c.astype(np.float32) for c in cv2.split(im)];rg,yb=r-g,.5*(r+g)-b
    s=min(y.shape);z=y[:s,:s];w=np.hanning(s);F=np.abs(np.fft.fftshift(np.fft.fft2((z-z.mean())*np.outer(w,w))));v,u=np.indices(F.shape);q=np.hypot(u-s//2,v-s//2).astype(int);a=np.bincount(q.ravel(),F.ravel())/np.maximum(1,np.bincount(q.ravel()))
    e=np.geomspace(4,s*.4,13);c=np.sqrt(e[1:]*e[:-1]);p=[np.log(a[(np.arange(len(a))>=lo)&(np.arange(len(a))<hi+1)].mean()) for lo,hi in zip(e[:-1],e[1:])]
    return dict(slope=float(-np.polyfit(np.log(c),p,1)[0]),contrast=float(y.std()),colour=float(np.hypot(rg.std(),yb.std())+.3*np.hypot(rg.mean(),yb.mean())),dark=float(np.percentile(y,2)),bright=float(np.percentile(y,98)))
N=ROOT/'real';rd=lambda p:cv2.imread(str(p))
REAL={'port':dict(tune=['port_oak_0.6'],test=['port_nwk_0.6'],unseen=['port_sav_0.6']),'farm':dict(tune=['farm_in_0.6','farm_wi_0.6'],test=['farm_oh_0.6','farm_mi_0.6'],unseen=['farm_ia_0.6'])}
def floor(kind,mode):
    a=[rd(N/f'{n}.png') for n in REAL[kind]['tune']];b=[rd(N/f'{n}.png') for n in REAL[kind]['test']];return float(np.mean([kid([x],b,mode) for x in a]))
def pairs(kind,mode):
    L=REAL[kind]['tune']+REAL[kind]['test']+REAL[kind]['unseen'];return {f'{a}|{b}':round(kid([rd(N/f'{a}.png')],[rd(N/f'{b}.png')],mode),1) for i,a in enumerate(L) for b in L[i+1:]}
def floor_unseen(kind,mode):
    """Average distance from the unseen place to every other real place of that kind."""
    return float(np.mean([kid([rd(N/f'{a}.png')],[rd(N/f'{b}.png') for b in REAL[kind]['unseen']],mode) for a in REAL[kind]['tune']+REAL[kind]['test']]))
def score(kind,ims):
    o={}
    for mode in('colour','structure'):
        for part in('tune','test','unseen'):
            e=[kid([i],[rd(N/f'{n}.png') for n in REAL[kind][part]],mode) for i in ims];o[f'{mode}_{part}']=round(float(np.mean(e)),1);o[f'{mode}_{part}_each']=[round(x,1) for x in e]
    S=[stats(i) for i in ims];o.update({k:round(float(np.mean([s[k] for s in S])),2) for k in S[0]});return o
