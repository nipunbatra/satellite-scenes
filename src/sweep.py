import pathlib as _p;ROOT=_p.Path(__file__).resolve().parents[1];FLOWSAT=__import__('os').environ.get('FLOWSAT',str(ROOT/'flowsat-satellite-image'))+'/docs/static/'
import sys;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np,cv2,json,sensor
N=str(ROOT/'real')+'/';rgb=lambda p:cv2.imread(p)[...,::-1]
w=np.load('renders/port_wide_v0.5.npy').astype(np.float32);p=sensor.fit(w,[rgb(N+'port_oak_0.6.png')],(1280,768));print(p)
F=FLOWSAT+'sweeps/';rows=[]
for g in('0.3','0.6','1.5','3.0'):
    a=sensor.apply(np.load(f'renders/port_{g}_v0.5.npy').astype(np.float32),p,(512,512),seed=int(float(g)*10))[...,::-1];cv2.imwrite(f'renders/sweep_{g}.png',a);r=None
    if g!='0.3': r=cv2.imread(N+f'port_oak_{g}.png')[128:640,384:896];cv2.imwrite(f'renders/real_sweep_{g}.png',r)
    rows.append(np.hstack([a,r if r is not None else a*0+230,cv2.imread(F+f'gsd_{g}.jpg')]))
cv2.imwrite('renders/t.png',cv2.resize(np.vstack(rows[1:]),None,fx=.75,fy=.75,interpolation=cv2.INTER_AREA));cv2.imwrite('renders/t3.png',rows[0])
from metrics_scale import scale
G=lambda im:cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)
S={'render':lambda g:G(cv2.imread(f'renders/sweep_{g}.png')),'real':lambda g:G(cv2.imread(f'renders/real_sweep_{g}.png')),'flowsat':lambda g:G(cv2.imread(F+f'gsd_{g}.jpg'))};o={}
for n,f in S.items():
    for a,b in(('0.3','0.6'),('0.6','1.5'),('1.5','3.0')):
        if n=='real' and a=='0.3': continue
        o.setdefault(n,{})[f'{a}->{b}']=dict(expected=float(b)/float(a),**scale(f(a),f(b)))
print(json.dumps(o));json.dump(o,open(ROOT/'data/scale.json','w'))
