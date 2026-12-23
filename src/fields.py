"""Farmland generator from version 0.3: a seeded mosaic of fields, roads, woods, tree lines and farmsteads.
usage: fields.py <version> <seed> <samples>"""
import sys,math,json,os,time,pathlib;sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import numpy as np,cv2,bpy;from sat import *
V=float(sys.argv[1]);SEED=int(sys.argv[2]);spp=int(sys.argv[3]);GSD,PW,PH=.6,1280,768
reset();R=np.random.default_rng(SEED);SX,SY=860.,560.;S=860.;res=.2;n=int(S/res)
ax=((np.arange(n)+.5)*res-S/2).astype(np.float32);X,Y=np.meshgrid(ax,ax);px=lambda q:(q+S/2)/res
C=lambda *a:np.array(a,np.float32);noise=lambda seed,f,g=.6:fractal(n,SEED*1000+seed,[q/res for q in f],g)
big=noise(1,[260,110,45,18]);mid=noise(2,[14,6,2.6]);fine=np.random.default_rng(SEED+9).standard_normal((n,n)).astype(np.float32);fine=cv2.GaussianBlur(fine,(0,0),.9);fine/=fine.std()
warp=noise(3,[180,80,30])
dt=lambda m:cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)*res
labels=[];so=Soup()
def lab(k,x,y,l,w,a,z=0.): labels.append([k,x,y,l,w,a,z])
# ---- layout ----
rx=R.uniform(-300,300);ry=R.uniform(-190,190);two=R.random()<.55;rects=[]
xs=[-S/2,rx,S/2];ys=[-S/2,ry,S/2] if two else [-S/2,S/2]
def split(a,b,c,d,k):
    w,h=b-a,d-c
    if k==0 or (w<190 and h<190) or R.random()<.10: rects.append((a,b,c,d));return
    if (w>h*1.1) if R.random()<.8 else R.random()<.5: m=a+w*R.uniform(.3,.7);split(a,m,c,d,k-1);split(m,b,c,d,k-1)
    else: m=c+h*R.uniform(.3,.7);split(a,b,c,m,k-1);split(a,b,m,d,k-1)
for i in range(len(xs)-1):
    for j in range(len(ys)-1): split(xs[i],xs[i+1],ys[j],ys[j+1],3)
droad=np.abs(X-rx-1.2*np.sin(Y/160))
if two: droad2=np.abs(Y-ry-1.0*np.sin(X/190));droad_=np.minimum(droad,droad2)
else: droad_=droad
GR=C(.072,.098,.038);A=GR[None,None]*(1+.16*mid+.13*fine+.14*big)[...,None];H=.12+.06*fine+.05*mid
SOIL,DRY,GREEN,LEAF,HAY=C(.185,.148,.112),C(.300,.250,.180),C(.055,.092,.036),C(.036,.078,.026),C(.115,.128,.055)
def streak(horizontal,seed,along,across,g=1.):
    a,b=(across,along) if horizontal else (along,across);q=np.random.default_rng(SEED*77+seed).standard_normal((int(S/a)+3,int(S/b)+3)).astype(np.float32);q=cv2.resize(q,(n,n),interpolation=cv2.INTER_CUBIC);return q/q.std()*g
woods=np.zeros((n,n),bool);lawn=np.zeros((n,n),bool);sites=[]
def blob(cx,cy,a,b,sd):
    th=np.linspace(0,2*np.pi,90,endpoint=False);rr=1+.16*np.sin(2*th+sd)+.11*np.sin(3*th+2*sd)+.07*np.sin(5*th+sd*3)+.03*np.sin(11*th+sd);P=np.c_[cx+a*rr*np.cos(th),cy+b*rr*np.sin(th)];m=np.zeros((n,n),np.uint8);cv2.fillPoly(m,[np.round(px(P)).astype(np.int32)],1);return m.astype(bool)
for _ in range(R.integers(2,5)):
    a,b,c,d=rects[R.integers(len(rects))];cx=R.choice([a+45,b-45,(a+b)/2]);cy=R.choice([c+45,d-45,(c+d)/2]);woods|=blob(cx,cy,R.uniform(32,85),R.uniform(28,70),R.uniform(0,6))
if R.random()<.7:                                             # wooded stream
    t=np.linspace(-S/2,S/2,200);base=R.uniform(-250,250);yy=base+45*np.sin(t/95+R.uniform(0,6))+22*np.sin(t/41);P=np.c_[t,yy] if R.random()<.5 else np.c_[yy,t];m=np.zeros((n,n),np.uint8);cv2.polylines(m,[np.round(px(P)).astype(np.int32)],False,1,int(R.uniform(16,34)/res));woods|=m.astype(bool)&(noise(6,[45,18])>-.9)
woods&=droad_>9
for _ in range(R.integers(2,5)):
    sd=R.choice([-1,1]);y=R.uniform(-250,250);L_,W_=R.uniform(48,85),R.uniform(42,75)
    if any(abs(y-q[1])<95 for q in sites): continue
    x=rx+sd*(6+L_/2);sites.append((x,y,L_,W_,sd));lawn|=(np.abs(X-x)<L_/2)&(np.abs(Y-y)<W_/2)
if V>=.4:
    for x,y,L_,W_,sd in sites: lawn|=blob(x+sd*L_*.3,y+W_*.3,20,16,x)
lawn&=~woods&(droad_>5)
dw=dt(~woods);free=(droad_>R.uniform(6.5,10))&(dw>4.5)&(dt(~lawn)>2)
def field(a,b,c,d,k):
    global A,H
    gap=R.uniform(.8,2.4);m=np.zeros((n,n),np.uint8);i=np.round(px(np.array([a+gap,b-gap,c+gap,d-gap]))).astype(int).clip(0,n);m[i[2]:i[3],i[0]:i[1]]=1;m=(m>0)&free
    if m.sum()<6000: return
    y0,y1,x0,x1=[f(v) for v,f in zip([np.where(m.any(1))[0]]*2+[np.where(m.any(0))[0]]*2,[np.min,np.max]*2)]
    if V>=.4: m=cv2.GaussianBlur(m.astype(np.float32),(0,0),3.2/res)>.5                      # machines leave rounded corners
    hz=(b-a)>(d-c) if R.random()<.8 else R.random()<.5;e=dt(m);crop=R.choice(['emerge','emerge','bare','bare','green','green','stubble','hay']);v=Y if hz else X
    pitch=R.choice([9.1,12.2,18.3]);ph_=R.uniform(0,9);hd=V>=.4;head=(e<pitch*2.0) if hd else np.zeros_like(m);v=np.where(head,e,v)
    st=streak(hz,k,46,.5);st2=streak(hz,k+50,110,2.2);swath=np.sign(np.sin(2*np.pi*(v+ph_)/pitch/2));edge=np.exp(-(((v+ph_)%pitch-pitch/2)/.45)**2)
    row=np.sin(2*np.pi*v/.76);wet=np.clip(.5+.42*big+.20*warp,0,1.3);tone_=R.uniform(.86,1.14);ft=(.055*st+.035*st2)*(1. if V<.4 else 1.15)
    base=SOIL*R.uniform(.85,1.2)*C(1,R.uniform(.96,1.03),R.uniform(.93,1.06))
    if crop=='bare': a_=base*(1.0);f=ft+.025*swath-.17*(wet-.5)+.045*mid+.055*fine;h=.05+.03*fine+.02*st;col=a_[None,None]*(1+f)[...,None]
    elif crop=='stubble': col=(DRY*tone_)[None,None]*(1+ft*1.2+.035*swath-.12*(wet-.5)+.05*mid+.05*fine+.06*edge)[...,None];h=.12+.04*fine
    elif crop=='emerge':
        cov=np.clip(R.uniform(.12,.5)+.30*(wet-.5)+.09*st+.07*mid+.05*fine,0,.9)[...,None];s_=(base*1.05)[None,None]*(1+ft-.13*(wet-.5)+.05*fine)[...,None];col=s_*(1-cov)+(GREEN*C(1.05,1,1))[None,None]*(1+.10*fine)[...,None]*cov;h=.08+.05*fine+.05*cov[...,0]
    elif crop=='green':
        col=(LEAF*C(R.uniform(1,1.5),R.uniform(.95,1.2),R.uniform(.9,1.3)))[None,None]*(1+.8*ft+.05*swath+.12*(wet-.5)+.05*mid+.09*fine)[...,None];h=.75+.10*fine+.05*st
        bad=np.clip((-.9*big+.5*mid-1.75)*1.4,0,.75)[...,None];col=col*(1-bad)+DRY[None,None]*.8*bad
    else: col=(HAY*tone_)[None,None]*(1+.07*st2+.05*swath+.15*big+.09*mid+.09*fine)[...,None];h=.12+.05*fine
    if hd:                                                       # headland passes, turning marks and wheel tracks
        turn=np.exp(-((e-pitch*2)/1.0)**2)*.10+np.exp(-((e-pitch)/.7)**2)*.06;col=col*(1+turn*np.where(crop=='green',-1,1))[...,None]
        for _ in range(R.integers(1,4)):
            p0,p1=np.array([R.uniform(a,b),R.uniform(c,d)]),np.array([R.uniform(a,b),R.uniform(c,d)]);pm_=(p0+p1)/2+R.normal(0,25,2);t=np.linspace(0,1,60)[:,None];P=(1-t)**2*p0+2*t*(1-t)*pm_+t*t*p1;ln=np.ones((n,n),np.uint8);cv2.polylines(ln,[np.round(px(P)).astype(np.int32)],False,0,1);q=cv2.distanceTransform(ln,cv2.DIST_L2,3)*res;col=col*(1-(.12 if crop!='bare' else -.08)*np.exp(-((q-1.)/.4)**2))[...,None]
    if V>=.5:
        worn=np.clip(1.3-e/3.0+.5*mid,0,1)*np.clip(noise(k+200,[60,25])*.6,0,1);col=col*(1-worn[...,None]*.6)+(DRY*.95)[None,None]*worn[...,None]*.6
        if crop!='green': clod=np.clip(noise(k+300,[3.2,1.4])-1.4,0,1.5);col=col*(1-.16*clod)[...,None]
    if V>=.4 and (b-a)*(d-c)>30000 and R.random()<.5 and crop!='hay':                        # grassed waterway
        t=np.linspace(0,1,80);x_=a+(b-a)*(t if hz else .5+.2*np.sin(t*5+k));y_=c+(d-c)*(.5+.22*np.sin(t*5+k) if hz else t);ln=np.ones((n,n),np.uint8);cv2.polylines(ln,[np.round(px(np.c_[x_,y_])).astype(np.int32)],False,0,1);q=cv2.distanceTransform(ln,cv2.DIST_L2,3)*res;w_=np.clip((R.uniform(4,8)+1.6*mid-q)/1.2,0,1);col=col*(1-w_[...,None])+(GREEN*1.15)[None,None]*(1+.15*mid+.1*fine)[...,None]*w_[...,None]
    w=np.clip(e/.6,0,1).astype(np.float32);A=A*(1-w[...,None])+col*w[...,None];H=H*(1-w)+h*w
for k,q in enumerate(rects): field(*q,k)
def blend(w,a,h):
    global A,H;w=np.clip(w,0,1).astype(np.float32);A=A*(1-w[...,None])+a*w[...,None];H=H*(1-w)+h*w
sh=lambda c,f:C(*c)[None,None]*np.clip(1+f,.3,2)[...,None]
blend(dt(lawn)/.8,sh((.078,.108,.040),.10*mid+.08*fine+.05*np.sin(2*np.pi*X/3.4)+.12*big),.08+.02*fine)
blend(1-dw/3.5,sh((.050,.055,.030),.2*mid+.2*fine),.15)
for d,w_,g in((droad,3.3,(.215,.210,.200)),)+(((droad2,3.0,(.205,.200,.190) if R.random()<.5 else (.33,.30,.25)),) if two else ()):
    if V>=.4: blend((w_+1.7-d+.35*mid)*1.5,sh((.24,.215,.165),.10*mid+.08*fine),.04)
    blend((w_-d)*3,sh(g,.06*mid+.05*fine-.10*np.exp(-((d-1.6)/.45)**2)-(.12*np.clip(noise(8,[9,3])-1.2,0,1) if V>=.4 else 0)),.05)
    if V>=.5 and g[0]<.3: blend((.11-d)*8,sh((.40,.36,.16),0*X),.05)
if V>=.6:                                                     # animal paths and trampled ground, ponds, bright verges at field gates
    for x,y,L_,W_,sd in sites:
        blend((1.0-np.hypot((X-x-sd*L_*.3)/(L_*.33),(Y-y+W_*.2)/(W_*.36))+.35*mid+.12*big)*2.2,sh((.225,.195,.150),.18*mid+.10*fine),.04)
    if R.random()<.6:
        q=rects[R.integers(len(rects))];pd=blob((q[0]+q[1])/2+20,(q[2]+q[3])/2,R.uniform(9,20),R.uniform(7,15),R.uniform(0,6))&(droad_>12)&~woods;blend(2.2-dt(~pd)*.7,sh((.07,.09,.04),.2*mid),.1);blend(dt(pd)/1.2,sh((.022,.034,.030),.10*big),.0)
# ---- farmsteads ----
def hip(x,y,l,w,h,rise,a,c,wall=(.42,.40,.37)):
    if V<.5 or R.random()<.4: so.gable(x,y,0,l,w,h,rise,a,c,wall)
    else:
        so.box(x,y,0,l,w,h,a,wall);M=np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]]);o=.45;P=np.array([[-l/2-o,-w/2-o],[l/2+o,-w/2-o],[l/2+o,w/2+o],[-l/2-o,w/2+o],[-l/2+w/2,0],[l/2-w/2,0]])@M+[x,y];Z=[h-.05]*4+[h+rise]*2;so.add(np.c_[P,Z],[[0,1,5,4],[2,3,4,5],[1,2,5,5],[3,0,4,4]],np.asarray(c)*np.array([[1.],[.97],[1.03],[.95]]))
    lab('building',x,y,l+.9,w+.9,a,h+rise/2)
def silo(x,y,r_,h):
    th=np.linspace(0,2*np.pi,24,endpoint=False);so.poly(np.c_[x+r_*np.cos(th),y+r_*np.sin(th)],0,h,(.46,.47,.48),(.40,.40,.40));so.poly(np.c_[x+r_*.55*np.cos(th),y+r_*.55*np.sin(th)],h,h+r_*.45,(.50,.50,.51),(.44,.45,.46));lab('silo',x,y,2*r_,2*r_,0,h)
def car(x,y,a):
    c=[(.50,.50,.50),(.06,.06,.07),(.28,.28,.29),(.22,.03,.03),(.05,.08,.16)][R.integers(5)];so.box(x,y,.35,4.7,1.85,.75,a,c);so.box(x-.2*math.cos(a),y-.2*math.sin(a),1.1,2.4,1.65,.55,a,np.array(c)*.9,(.03,.035,.04));lab('vehicle',x,y,4.7,1.85,a)
trees=[]
for x,y,L_,W_,sd in sites:
    dv=np.where((np.abs(Y-y+W_*.18+2*np.sin((X-rx)/14))<1.9)&((X-rx)*sd>0)&((X-rx)*sd<L_*.78),1,0);dr=cv2.GaussianBlur(dv.astype(np.float32),(0,0),1.5);grav=(.36,.335,.29) if R.random()<.6 else (.17,.17,.17);blend(dr*1.6,sh(grav,.07*mid+.07*fine),.05)
    farm=R.random()<.6;roof=[(.13,.125,.12),(.19,.17,.155),(.24,.23,.22),(.16,.09,.065)][R.integers(4)]
    hx,hy=x-sd*L_*.16,y+W_*.10;q=R.choice([0,math.pi/2])+R.normal(0,.03);hip(hx,hy,R.uniform(13,18),R.uniform(8,10),3.4,2.6,q,roof)
    if R.random()<.7: hip(hx+6*math.sin(q)+3,hy-7*abs(math.cos(q)),7,6.5,3,1.9,q+math.pi/2,roof)
    if farm:
        blend((1.05-np.hypot((X-x-sd*L_*.26)/(L_*.24),(Y-y+W_*.12)/(W_*.30))+.12*mid)*4,sh((.275,.245,.195),.12*mid+.09*fine),.04)
        for _ in range(R.integers(1,4)):
            c=[(.46,.46,.45),(.40,.41,.42),(.24,.055,.045),(.10,.20,.17),(.33,.31,.27)][R.integers(5)];hip(x+sd*R.uniform(.08,.42)*L_,y+R.uniform(-.40,.18)*W_,R.uniform(14,32),R.uniform(9,15),4.6,2.4,q+R.choice([0,math.pi/2]),c,(.40,.38,.35))
        if R.random()<.7:
            for i in range(R.integers(1,4)): silo(x+sd*L_*.40,y-W_*.30+9*i,R.uniform(2.4,4.2),R.uniform(7,17))
        for _ in range(int(R.integers(6,22)*(1 if V<.6 else 2)*(1 if V>=.4 else .3))): so.box(x+sd*R.uniform(.05,.45)*L_,y+R.uniform(-.45,.10)*W_,0,R.uniform(1,7),R.uniform(1,2.8),R.uniform(.6,2.6),R.uniform(0,3),np.array([(.38,.38,.37),(.25,.10,.06),(.10,.16,.10),(.16,.16,.16),(.36,.27,.08)][R.integers(5)])*R.uniform(.7,1.2))
        if V>=.6:
            a_=R.uniform(0,3);bx,by=x+sd*L_*R.uniform(.2,.4),y-W_*R.uniform(.30,.46)
            for i in range(R.integers(5,18)): so.box(bx+1.9*i*math.cos(a_)*.7,by+1.9*i*math.sin(a_)*.7,0,1.6,1.4,1.4,a_,np.array((.44,.44,.42) if i%5 else (.33,.27,.17)))
            for _ in range(R.integers(1,4)): car(x+sd*L_*R.uniform(.1,.4),y-W_*R.uniform(-.05,.35),R.uniform(0,3))
    for _ in range(R.integers(1,4)): car(x-sd*L_*R.uniform(.02,.34),y-W_*.18+R.uniform(-3,3),R.uniform(0,3))
    for _ in range(R.integers(5,14)): trees.append((x+R.uniform(-.5,.5)*L_,y+R.uniform(-.5,.5)*W_,R.uniform(.45,1.25),0))
for _ in range(R.integers(1,5)): s_=R.choice([-1.6,1.6]);car(rx+1.2*math.sin(0)+s_,R.uniform(-280,280),math.pi/2)
if V>=.4:                                                     # poles along the road
    for y in np.arange(-280,290,46): so.box(rx+7.5,y,0,.32,.32,10.5,0,(.20,.17,.14));so.box(rx+7.5,y,9.4,2.4,.2,.2,0,(.2,.17,.14))
# ---- trees ----
for a,b,c,d in rects:                                         # tree lines on some boundaries
    if R.random()<.33:
        vert=R.random()<.5;s_=np.arange(0,(d-c) if vert else (b-a),R.uniform(4.5,7.5));g=noise(int(a)%97+400,[70,30])
        for q in s_:
            x,y=(a,c+q) if vert else (a+q,c);x+=R.normal(0,.9);y+=R.normal(0,.9);j,i=int(px(y)),int(px(x))
            if 0<=i<n and 0<=j<n and droad_[j,i]>7 and g[j,i]>-.5: trees.append((x,y,R.uniform(.45,1.05),0))
sp=noise(700,[70,32]);sz=noise(701,[38,16]);er=dt(woods)>1.2;ij=np.argwhere(er[::6,::6])*6;R.shuffle(ij);cell={};gap=5.4
for j,i in ij:
    x,y=i*res-S/2,j*res-S/2
    if abs(y)>SY/2+10: continue
    key=(int(x//gap),int(y//gap))
    g_=gap if V<.6 else float(np.clip(5.6+1.7*sz[j,i],3.9,gap*1.75))
    if V>=.6: key=(int(x//10),int(y//10))
    if any((x-p)**2+(y-q)**2<g_**2*.72 for dx in(-1,0,1) for dy in(-1,0,1) for p,q in cell.get((key[0]+dx,key[1]+dy),[])): continue
    cell.setdefault(key,[]).append((x,y));trees.append((x,y,float(np.clip(R.lognormal(-.02,.24),.5,1.6)) if V<.6 else float(np.clip(g_/5.6*R.lognormal(0,.20),.45,1.9)),1 if V<.6 else 2+int(np.clip(1.5+1.3*sp[j,i],0,2.99))))
tr=np.random.default_rng(5);LC=(.036,.066,.021) if V<.4 else (.038,.062,.024)
np_=5 if V<.4 else 9;dec=[mesh_obj(f'd{j}',*(tree_leafy(tr) if V<.4 else tree_leafy(tr,R=4.5,H=float(tr.uniform(7.5,11.5)),n=5600,leaf=float(tr.uniform(.36,.52)))),mat_leaf(f'l{j}',tuple(np.array(LC)*(tr.uniform(.85,1.2) if V<.6 else [.78,1.0,1.32][j//3]*tr.uniform(.93,1.07))*np.array([tr.uniform(.85,1.25),1,tr.uniform(.8,1.2)])),.30,.32),link=False) for j in range(np_)]
con=[mesh_obj(f'c{j}',*tree_leafy(tr,3.6,12,5200,.34,True),mat_leaf(f'mc{j}',(.024,.046,.024),.2,.15),link=False) for j in range(2)]
for x,y,s_,w in trees:
    if V>=.6 and w>=2: grp=[0,1,2] if w==2 else [3,4,5] if w==3 else [6,7,8];place(dec[grp[R.integers(3)]],x,y,0,s_,R.uniform(0,6.3),s_*R.uniform(.85,1.3))
    elif R.random()<.05: place(con[R.integers(2)],x,y,0,s_,R.uniform(0,6.3))
    else: place(dec[R.integers(np_)],x,y,0,s_,R.uniform(0,6.3),s_*R.uniform(.85,1.3))
    if abs(x)<PW*GSD/2 and abs(y)<PH*GSD/2: lab('tree',x,y,8.6*s_,8.6*s_,0.,6*s_)
if V>=.5:                                                     # shrubs under and around the woods
    ed=np.argwhere(((dw>0)&(dw<3.2))[::7,::7])*7;R.shuffle(ed)
    for j,i in ed[:900]:
        x,y=i*res-S/2,j*res-S/2
        if abs(y)<SY/2: place(dec[R.integers(np_)],x+R.normal(0,.6),y+R.normal(0,.6),-.8,R.uniform(.18,.42),R.uniform(0,6.3))
# ---- ground mesh ----
k=2;N=n//k;h=cv2.resize(H.astype(np.float32),(N,N),interpolation=cv2.INTER_AREA);g=((np.arange(N)+.5)*res*k-S/2);b0,b1=int((S/2-SY/2)/res/k),int((S/2+SY/2)/res/k);gx,gy=np.meshgrid(g,g[b0:b1]);Vt=np.c_[gx.ravel(),gy.ravel(),h[b0:b1].ravel()];M_=b1-b0;i=(np.arange(M_-1)[:,None]*N+np.arange(N-1)).ravel()
m,t,o=nt('ground');b=t.nodes.new('ShaderNodeBsdfDiffuse');b.inputs[1].default_value=.6;t.links.new(world_tex(t,image_from(np.clip(A,0,1),'alb'),S),b.inputs[0]);t.links.new(b.outputs[0],o.inputs[0]);mesh_obj('ground',Vt,np.c_[i,i+1,i+1+N,i+N],m,smooth=True)
so.obj('built',mat_attr(amt=.16,scale=1.2))
el,az=sun_position(41.,196,R.uniform(9.6,15.2) if V>=.4 else 10.4);E=light(el,az);tilt=(R.uniform(2,8),R.uniform(0,360)) if V>=.4 else (0.,0.);out=os.environ.get('OUT','v');tag=f'farm_wide_s{SEED}_v{V}'
t0=time.time();L=render2(f'/tmp/{tag}.exr',GSD,PW,PH,1.5,spp,(0,0),*tilt)/E;os.remove(f'/tmp/{tag}.exr');sec=time.time()-t0;np.save(f'{out}/{tag}.npy',L.astype(np.float16))
_,X_,Y_=camera((0,0),*tilt);lb=[]
for k_,x,y,l,w_,a_,z in labels:
    d=np.array([x,y,z]);sx,sy=float(d@X_),float(d@Y_)
    if abs(sx)<GSD*PW/2 and abs(sy)<GSD*PH/2: lb.append([k_]+[round(float(q),2) for q in(sx,sy,l,w_,a_)])
json.dump(dict(scene='farmland',version=V,seed=SEED,gsd=GSD,size=[PW,PH],sun_elevation=el,sun_azimuth=az,off_nadir=tilt[0],seconds=round(sec,1),complexity=complexity(),labels=lb),open(f'{out}/{tag}.json','w'));print('done',tag,len(lb),round(sec),complexity(),flush=True)
