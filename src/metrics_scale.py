import cv2,numpy as np
def scale(fine,coarse):
    """Shrink factor at which the middle of the finer image is best found in the coarser one."""
    c=fine[96:416,96:416];best=[]
    for k in np.geomspace(.8,3.2,57):
        s=int(round(320/k));
        if s>500: continue
        t=cv2.resize(cv2.GaussianBlur(c,(0,0),max(.01,.45*max(k-1,0)+.01)),(s,s),interpolation=cv2.INTER_AREA);best.append((float(cv2.matchTemplate(coarse,t,cv2.TM_CCOEFF_NORMED).max()),float(320/s)))
    v,k=max(best);return dict(found=k,match=v)
