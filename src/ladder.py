"""Turn renders into images for every version, score them, and write history.json."""
import pathlib as _p;ROOT=_p.Path(__file__).resolve().parents[1];FLOWSAT=__import__('os').environ.get('FLOWSAT',str(ROOT/'flowsat-satellite-image'))+'/docs/static/'
import sys,json,glob,os;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np,cv2,sensor,score
from sat_tone import old
N=str(ROOT/'real')+'/';rgb=lambda p:cv2.imread(p)[...,::-1];TUNE={'port':['port_oak_0.6'],'farm':['farm_in_0.6','farm_wi_0.6']}
def make(kind,v,npy,E=None):
    r=np.load(npy).astype(np.float32);r=r/np.load(E) if E else r;size=(1280,768) if r.shape[1]!=r.shape[0] else (512,512)
    if v=='0.1': return old(r,size,white=.42 if kind=='port' else .44,sat=.98 if kind=='port' else 1.05),None
    p=sensor.fit(r,[rgb(N+f'{x}.png') for x in TUNE[kind]],size);return sensor.apply(r,p,size),p
SRC={'port':{'0.1':['renders/port_wide_v0.1'],'0.2':['renders/port_wide_v0.1'],**{v:[f'renders/port_wide_v{v}'] for v in('0.3','0.4','0.5') if os.path.exists(f'renders/port_wide_v{v}.npy')},**{v:[f'renders/port_wide_s{s}_v{v}' for s in(1,2,3) if os.path.exists(f'renders/port_wide_s{s}_v{v}.npy')] for v in('0.6',) if os.path.exists(f'renders/port_wide_s1_v{v}.npy')}},
     'farm':{'0.1':['renders/farm_v0.1'],'0.2':['renders/farm_v0.1'],**{v:[f'renders/farm_wide_s{s}_v{v}' for s in(1,2,3) if os.path.exists(f'renders/farm_wide_s{s}_v{v}.npy')] for v in('0.3','0.4','0.5','0.6') if os.path.exists(f'renders/farm_wide_s1_v{v}.npy')}}}
F=FLOWSAT+'sweeps/';H=dict(floor={},flowsat={},versions={})
for kind in SRC:
    H['floor'][kind]={m:round(score.floor(kind,m),1) for m in('colour','structure')};H.setdefault('pairs',{})[kind]={m:score.pairs(kind,m) for m in('colour','structure')}
    H.setdefault('floor_unseen',{})[kind]={m:round(score.floor_unseen(kind,m),1) for m in('colour','structure')}
    H['flowsat'][kind]=score.score(kind,[cv2.imread(F+x) for x in(['gsd_0.6.jpg'] if kind=='port' else ['month_07.jpg'])])
    print(kind,'floor',H['floor'][kind],'\n  flowsat',H['flowsat'][kind])
    for v,L in SRC[kind].items():
        ims=[];P=[]
        for i,s in enumerate(L):
            im,p=make(kind,v,s+'.npy',s+'_E.npy' if os.path.exists(s+'_E.npy') else None);cv2.imwrite(f'renders/{kind}_s{i+1}_{v}.png',im[...,::-1]);ims.append(im[...,::-1].copy());P.append(p)
        o=score.score(kind,ims);H['versions'].setdefault(v,{})[kind]=dict(scores=o,sensor=P);print(' ',v,o,flush=True)
json.dump(H,open(ROOT/'data/history.json','w'),indent=1)
