"""Sensor model from version 0.2: reflectance to display values, with parameters fitted to real scenes used for tuning."""
import numpy as np,cv2,json,sys,pathlib
from scipy.optimize import least_squares
def apply(r,p,px=None,seed=0):
    """p: gain x3, haze x3, gamma, saturation, blur (output pixels), noise."""
    w,h=px;f=r.shape[1]/w;r=cv2.GaussianBlur(np.minimum(r,1.2).astype(np.float32),(0,0),max(.05,p[8]*f));r=cv2.resize(r,(w,h),interpolation=cv2.INTER_AREA);return tone(r+np.random.default_rng(seed).normal(0,1,r.shape)*p[9]*np.sqrt(np.maximum(r,.02)/.1),p)
def tone(r,p):
    g=r.mean(-1,keepdims=True);r=g+(r-g)*p[7];r=np.clip(r*np.array(p[:3])+np.array(p[3:6]),0,None);r=r/(1+.35*r);return np.clip(r**(1/p[6])*255,0,255).astype(np.uint8)
def expand(x):
    """Few, physical parameters: one gain with small colour trims, and haze that can only rise from red to blue."""
    g,tr,tb,h,d1,d2,gam,sat=x;return [g*tr,g,g*tb,h,h+d1,h+d1+d2,gam,sat]
def fit(r,refs,px):
    """Match channel quantiles and colour spread of the tuning scenes. r: reflectance, refs: list of RGB images."""
    q=np.linspace(4,96,13);T=np.concatenate([i.reshape(-1,3)[::7] for i in refs]).astype(float);Q=np.percentile(T,q,axis=0);sd=np.std(np.c_[T[:,0]-T[:,1],T[:,2]-T[:,1]],0)
    small=cv2.resize(r.astype(np.float32),(px[0]//2,px[1]//2),interpolation=cv2.INTER_AREA).reshape(-1,3)[::3]
    def f(x):
        y=tone(small,[*expand(x),.4,0.]).astype(float);s=np.std(np.c_[y[:,0]-y[:,1],y[:,2]-y[:,1]],0);return np.r_[(np.percentile(y,q,axis=0)-Q).ravel(),2.*(s-sd)]
    x=expand(least_squares(f,[1.8,1.,1.,.02,.01,.01,2.1,.95],bounds=([.5,.88,.88,0,.002,.002,1.7,.80],[3.5,1.12,1.12,.12,.05,.05,2.5,1.2]),diff_step=.02).x)
    hf=lambda a:(lambda g:float(np.std(g-cv2.GaussianBlur(g,(0,0),1.))/np.std(g)))(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype(np.float32));t=np.mean([hf(i) for i in refs])
    B=np.linspace(.25,1.1,18);b=min(B,key=lambda b:abs(hf(apply(r,[*x,b,.0015],px))-t));return [round(float(v),4) for v in x]+[round(float(b),3),.0015]
