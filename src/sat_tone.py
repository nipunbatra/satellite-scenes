import numpy as np,cv2
def old(r,size,haze=(.016,.024,.038),white=.42,black=(.012,.018,.026),gamma=2.0,noise=.0016,mtf=.42,sat=1.12,seed=0):
    """Hand-set sensor of version 0.1."""
    f=r.shape[1]/size[0];r=cv2.GaussianBlur(r.astype(np.float32),(0,0),mtf*f);r=cv2.resize(r,size,interpolation=cv2.INTER_AREA);r=r*.93+np.array(haze)+np.random.default_rng(seed).normal(0,noise,r.shape)*np.sqrt(np.maximum(r,.02)/.1)
    r=(r-np.array(black))/(white-np.array(black));g=r.mean(2,keepdims=True);r=g+(r-g)*sat;return (np.clip(r,0,1)**(1/gamma)*255+.5).astype(np.uint8)
