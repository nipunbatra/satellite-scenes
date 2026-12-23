import sys,math,json,os,numpy as np,cv2,bpy;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)));from sat import *
V=float(sys.argv[1]);gsds=[] if sys.argv[2]=='-' else [float(g) for g in sys.argv[2].split(',')];spp=int(sys.argv[3]);WIDE=len(sys.argv)>4;LAT,LON,DOY=22.8,69.7,20
PS=int(os.environ.get('PSEED','1'));reset();r=np.random.default_rng(3 if V<.6 else 100+PS);G6=np.random.default_rng(900+PS)   # G6: what differs between ports from 0.6
if V>=.6: STYLE=['dense','straddle','mixed'][(PS+1)%3];HOUR=G6.uniform(9.6,15.2);GLINT=G6.uniform(.25,1.);WHITE=G6.uniform(.6,2.4)
S=2300.;res=.5;n=int(S/res);TH=math.radians(-11 if V<.6 else G6.uniform(-55,55));ct,st=math.cos(TH),math.sin(TH)
W=lambda u,v:(u*ct-v*st,u*st+v*ct)                        # terminal frame: u inland, v along the quay
labels=[];so=Soup()
def box(u,v,z,l,w,h,a=0.,c=(.3,.3,.3),side=None): so.box(*W(u,v),z,l,w,h,a+TH,c,side)
def lab(k,u,v,l,w,a=0.,z=3.2): x,y=W(u,v);labels.append([k,x,y,l,w,a+TH,z])
ax=(np.arange(n)+.5)*res-S/2;X,Y=np.meshgrid(ax.astype(np.float32),ax.astype(np.float32));U=X*ct+Y*st;Vv=-X*st+Y*ct
_o=0 if V<.6 else 1000*PS
big=fractal(n,1+_o,[1400,500,180,70]);mid=fractal(n,2+_o,[60,24,10]);fine=fractal(n,3,[4,1.6],.9)
C=lambda *a:np.array(a,np.float32);sh=lambda c,f:c[None,None]*np.clip(1+f,.3,2)[...,None]
Z0=3.2
coast=8+0*U;east=(U>8)&(Vv>-560)
west=U<-470+34*np.sin(Vv/150)+16*np.sin(Vv/57+1)+4*big
land=east|west
CONC,ASPH,DIRT,VEG=C(.235,.228,.212),(C(.105,.105,.107) if V<.5 else C(.165,.165,.165)),C(.245,.205,.150),C(.070,.092,.036)
A=sh(C(.215,.200,.172),.08*big+.07*mid+.05*fine)
def put(m,c,f,w=1.):
    global A;m=np.clip(np.asarray(m,np.float32)*w,0,1)[...,None];A=A*(1-m)+sh(C(*c),f)*m
R=lambda u0,u1,v0,v1:(U>u0)&(U<u1)&(Vv>v0)&(Vv<v1)
put(R(8,78,-560,900),CONC,.05*big+.06*mid+.05*fine);put(R(78,372,-520,640),(.165,.162,.156),.06*big+.08*mid+.05*fine)
slab=((np.abs((U-8)%12-6)>5.75)|(np.abs(Vv%12-6)>5.75))&R(8,78,-560,900);put(slab,(.15,.145,.135),0*U,.6)
put(west,(.20,.165,.110),.10*big+.12*mid+.08*fine);put(west,VEG,.15*mid+.1*fine,np.clip(.35+.5*big+.25*mid,0,1))
roads=[(56,18),(386,16),(452,13),(760,13),(905,13)]
for u,w in roads: put((np.abs(U-u)<w/2)&east,ASPH,.06*mid+.05*fine)
cross=[-500,-262,-14,234,482,730,960]
for v in cross: put((np.abs(Vv-v)<8.5)&(U>70)&east,ASPH,.06*mid+.05*fine)
for v in range(-450,1000,82):put((np.abs(Vv-v)<4)&(U>610)&east,ASPH,.06*mid+.05*fine)
put(R(398,440,-560,1100),(.155,.135,.115) if V<.5 else (.190,.182,.170),.08*mid+.12*fine)
stain=fractal(n,9,[40,16,7]);A*=(1-.10*np.clip(stain-.8,0,2)*R(8,372,-560,900))[...,None]
for u0_ in(-512,-820): put((np.abs(U-u0_-14*np.sin(Vv/150))<4)&west,ASPH*1.2,.06*mid+.05*fine)
for v0_ in(-392,-20,210,470): put((np.abs(Vv-v0_-9*np.sin(U/90))<3.2)&west&(U<-505),(.24,.20,.15),.06*mid+.08*fine)
if V>=.3:
    pr=np.random.default_rng(77);pat=np.zeros_like(U)
    for _ in range(420):
        u,v=pr.uniform(8,372),pr.uniform(-540,900);l,w=pr.uniform(8,70),pr.uniform(6,40);pat+=(np.abs(U-u)<w/2)*(np.abs(Vv-v)<l/2)*pr.choice([-.16,-.10,.07,.12,.15] if V<.5 else [-.24,-.17,-.10,.07,.11])
    A*=(1+np.clip(pat,-.3,.3))[...,None];A*=(1.18 if V>=.3 else 1)
    if V>=.4:
        for u in np.arange(12,47,2.9): A*=(1+.20*np.sin(u*9)*np.exp(-((U-u)/.55)**2)*R(9,48,-560,900))[...,None]
tyre=np.zeros_like(U)
for u in(48,53,58,63):tyre+=np.exp(-((U-u-.35*big)/.7)**2)
A*=(1-.16*tyre*R(40,72,-560,900))[...,None]
m,t,o=nt('land');b=t.nodes.new('ShaderNodeBsdfDiffuse');t.links.new(grime(t,world_tex(t,image_from(np.clip(A,0,1),'alb'),S),.12,1.3,8),b.inputs[0]);t.links.new(b.outputs[0],o.inputs[0]);E2=1300
def slab_mesh(name,P): P=np.array([[*W(*p),Z0] for p in P]);mesh_obj(name,P,[list(range(len(P)))],m)
slab_mesh('east',[(8,-560),(E2,-560),(E2,E2),(8,E2)])
vs=np.linspace(-1300,1300,400);sc=-470+34*np.sin(vs/150)+16*np.sin(vs/57+1);a=np.array([[*W(p,q),Z0-1] for p,q in zip(sc,vs)]);b_=np.array([[*W(-1400,q),Z0-1] for q in vs]);c_=np.array([[*W(p+7,q),-1.5] for p,q in zip(sc,vs)]);i=np.arange(399);k=400
mesh_obj('west',np.vstack([a,b_,c_]),np.vstack([np.c_[i,i+1,i+1+k,i+k],np.c_[i,i+2*k,i+2*k+1,i+1]]),m)
box((8+E2)/2,(E2-560)/2,-6,E2-8,E2+560,Z0+5.9,0,(.17,.165,.155))
# water: diffuse volume colour plus a rough mirror of the sky
wake=np.zeros((n//2,n//2),np.float32);wp=lambda u,v:tuple(int((q+S/2)/res/2*16) for q in W(u,v))
ships=[(-205,-330,1.62,30,'tug'),(-215,300,1.50,24,'tug'),(-120,520,-1.45,70,'coaster')]
for u,v,a_,L,kk in ships:
    for j in range(260):
        q=j/260;d=q*L*7;w_=1+.13*d;s=(1-q)**1.5
        for sg in(-1,1):
            off=sg*w_*.55;cv2.circle(wake,wp(u-math.cos(a_)*(d+L*.4)-math.sin(a_)*off,v-math.sin(a_)*(d+L*.4)+math.cos(a_)*off),int((.8+.03*d)*16),.55*s,-1,cv2.LINE_AA,4)
        cv2.circle(wake,wp(u-math.cos(a_)*(d*.6+L*.45),v-math.sin(a_)*(d*.6+L*.45)),int((L*.06+.012*d)*16),.8*s,-1,cv2.LINE_AA,4)
wake=cv2.GaussianBlur(wake,(0,0),1.6)*np.clip(.75+.35*fractal(n//2,12,[14,5,2],.8),0,1.6)
B=cv2.resize(big,(n//2,n//2));sed=np.clip(1-np.abs((cv2.resize(U,(n//2,n//2))+470)/120),0,1);swirl=fractal(n//2,14,[260,90,40,16])
wc=C(.026,.066,.066)[None,None]*(1+.10*B+.12*swirl)[...,None]+C(.050,.056,.036)[None,None]*(sed*np.clip(.6+.3*swirl,0,1.4))[...,None]
if V>=.4:
    q_=(np.arange(n//2)+.5)*2*res-S/2;xx,yy=np.meshgrid(q_.astype(np.float32),q_.astype(np.float32));wa=cv2.resize(fractal(n//2,31,[90,40,18]),(n//2,n//2));pt=fractal(n//2,32,[150,60,26,11]);sp=np.random.default_rng(5).standard_normal(wake.shape).astype(np.float32);sp=cv2.GaussianBlur(sp,(0,0),.8)*2.2
    ph=lambda th,lam,k_:np.sin(2*np.pi*(xx*math.cos(th)+yy*math.sin(th)+k_*wa)/lam)
    if V>=.5:
        fn=lambda sd,s1,s2:(lambda g:g/g.std())(cv2.GaussianBlur(np.random.default_rng(sd).standard_normal(wake.shape).astype(np.float32),(0,0),s1)-cv2.GaussianBlur(np.random.default_rng(sd).standard_normal(wake.shape).astype(np.float32),(0,0),s2))
        g1=fn(41,.7,1.9);swirl=swirl*.55+.55*fractal(n//2,43,[28,12,5]);B=B*.35
    rip=np.clip(.6*ph(1.0,5.6,7)+.4*ph(1.35,8.1,11)+.35*sp,0,2)**1.7;near_quay=np.exp(-np.clip(8-cv2.resize(U,(n//2,n//2)),0,None)/55);rip=rip if V<.5 else np.clip(.55*ph(1.05,4.1,1.6)+.28*ph(1.42,6.3,2.4)+.75*g1,0,3)**1.5*.8;pt=pt if V<.5 else .65*pt+.5*fractal(n//2,44,[36,15,7]);pm=np.clip((pt+.55*near_quay-.75)*1.3,0,1.3)
    if V>=.6: pm=np.clip((pt+.45*near_quay+.25)/2.6,0,1);pm=pm*pm*(3-2*pm)*1.15*GLINT
    wc=C(.013,.046,.042)[None,None]*(1+.16*B+.13*swirl)[...,None]+C(.040,.046,.030)[None,None]*(sed*np.clip(.6+.3*swirl,0,1.4))[...,None]+(np.array([.17,.20,.20],np.float32)*(pm*(.12+.75*rip)+(.020 if V<.5 else .075)*np.clip(rip-.5,0,1.5)+(.05 if V<.5 else .02)*np.clip(sp-(2.1 if V<.5 else 2.9),0,1))[...,None])
wc=wc*(1-wake[...,None].clip(0,1))+.55*wake[...,None].clip(0,1)
mw,t,o=nt('water');d=t.nodes.new('ShaderNodeBsdfDiffuse');g=t.nodes.new('ShaderNodeBsdfGlossy');g.inputs['Roughness'].default_value=.12;fr=t.nodes.new('ShaderNodeFresnel');fr.inputs[0].default_value=1.33;x_=t.nodes.new('ShaderNodeMixShader')
pos=t.nodes.new('ShaderNodeNewGeometry');h=None
for sc_,dist_,stg in((.9,.05,.8),(.16,.25,.7)):
    nz=t.nodes.new('ShaderNodeTexNoise');nz.inputs['Scale'].default_value=sc_;nz.inputs['Detail'].default_value=5;bp=t.nodes.new('ShaderNodeBump');bp.inputs['Distance'].default_value=dist_;bp.inputs['Strength'].default_value=stg;t.links.new(pos.outputs['Position'],nz.inputs['Vector']);t.links.new(nz.outputs[0],bp.inputs['Height'])
    if h: t.links.new(h.outputs[0],bp.inputs['Normal'])
    h=bp
for z in(d,g,fr): t.links.new(h.outputs[0],z.inputs['Normal'])
t.links.new(world_tex(t,image_from(wc,'wat'),S),d.inputs[0]);t.links.new(fr.outputs[0],x_.inputs[0]);t.links.new(d.outputs[0],x_.inputs[1]);t.links.new(g.outputs[0],x_.inputs[2]);t.links.new(x_.outputs[0],o.inputs[0])
mesh_obj('water',[[-1400,-1400,0],[1400,-1400,0],[1400,1400,0],[-1400,1400,0]],[[0,1,2,3]],mw)
# containers
PAL=np.array([(.30,.045,.030),(.035,.075,.21),(.28,.105,.030),(.40,.40,.38),(.045,.16,.12),(.17,.05,.045),(.06,.12,.26),(.33,.27,.10),(.16,.17,.18),(.03,.20,.25),(.46,.46,.45)]);PAL=PAL*.74+PAL.mean(1,keepdims=True)*.26+.012;PW=np.array([.17,.17,.11,.15,.07,.10,.07,.03,.06,.04,.03])
def cont(u,v,z,a=math.pi/2,f=1.,c=None):
    c=PAL[r.choice(11,p=PW)]*r.uniform(.75,1.2) if c is None else c;L=12.19*f;box(u,v,z,L-(.12 if V<.5 else .05),2.44,2.55,a,(c*1.02+.012) if V<.5 else c*.80+.045,c*.8)
if V>=.3:
    PAL=np.array([(.21,.075,.07),(.27,.07,.05),(.045,.085,.17),(.38,.28,.13),(.50,.50,.48),(.36,.17,.06),(.07,.17,.28),(.07,.16,.11),(.22,.23,.24),(.15,.09,.07),(.42,.36,.26)]);PW=np.array([.20,.09,.21,.13,.12,.05,.05,.04,.04,.03,.04])
    if V>=.6: PW=PW*G6.uniform(.5,1.6,11);PW[4]*=WHITE;PW/=PW.sum();PAL=PAL*.92+PAL.mean(1,keepdims=True)*.08
near=lambda u,v,q:max(abs(k_) for k_ in W(u,v))<q
def ribs(u,v,z,a,L=12.):                                    # corrugation is only visible in the finest view
    for q in(-L/2+.1,L/2-.1): box(u+q*math.cos(a),v+q*math.sin(a),z,.16,2.4,.05,a,(.12,.12,.12))
lanes=[92+34*i for i in range(8)]
def lines(u,v,l,w,a=0.,c=(.42,.42,.40)): box(u,v,Z0+.015,l,w,.012,a,c)
def truck(u,v,a,load=True):
    d=lambda q:(u+q*math.cos(a),v+q*math.sin(a));box(*d(7.6),Z0+.6,2.4,2.45,2.5,a,PAL[r.integers(11)]*1.1);box(*d(6.0),Z0+.6,1.4,2.2,.6,a,(.06,.06,.06));box(*d(-.6),Z0+1.0,12.6,2.4,.3,a,(.13,.13,.14))
    if load: cont(*d(-.4),Z0+1.3,a)
    lab('truck',*d(.7),16.2,2.5,a)
def clutter(u,v):
    q=r.random();a=r.uniform(0,6.3) if r.random()<.3 else r.choice([0,math.pi/2])
    if q<.42: c=[(.5,.5,.5),(.5,.5,.49),(.07,.07,.08),(.3,.3,.31),(.22,.05,.04)][r.integers(5)];box(u,v,Z0+.35,5.2,2.,.8,a,c);box(u-.3*math.cos(a),v-.3*math.sin(a),Z0+1.1,2.2,1.8,.6,a,c,(.04,.04,.05));lab('vehicle',u,v,5.2,2.,a)
    elif q<.62: box(u,v,Z0+1,12.4,.5,.3,a,(.12,.12,.13));[box(u+d*math.cos(a),v+d*math.sin(a),Z0+.3,.6,2.4,.8,a,(.10,.10,.10)) for d in(-5.2,-4,4.6)]
    elif q<.80: box(u,v,Z0,r.uniform(1,4),r.uniform(.8,2.5),r.uniform(.5,2.2),a,np.array([(.4,.4,.4),(.42,.32,.08),(.2,.2,.2),(.3,.12,.06)][r.integers(4)]))
    else: box(u,v,Z0,r.uniform(4,14),.5,.9,a,(.36,.35,.33))
def handler(u,v):                                            # top handler
    c=(.40,.30,.06) if r.random()<.5 else (.07,.12,.10);box(u,v,Z0+.8,7.5,3.6,1.8,0,c);box(u-2,v,Z0+2.6,2,2,1.6,0,(.1,.1,.11));box(u+4,v,Z0+1,.9,3.2,11,0,(.13,.13,.13));box(u+5,v,Z0+8,2.4,12,.6,0,c);lab('container handler',u,v,9,4,0,Z0+4)
def mast(u,v): box(u,v,Z0,.55,.55,31,0,(.35,.35,.35));box(u,v,Z0+31,3,3,.6,0,(.45,.45,.45));box(u,v,Z0,2.2,2.2,1,0,(.4,.38,.34))
def yard():
    ave=np.arange(-528,650,118.);nr=0
    for va in ave:
        va,vb=va+9,va+109;u=86
        put_lines=near(u+140,va+50,700)
        while u<372:
            q=r.random();kind=('pair' if q<.42 else 'single' if q<.72 else 'wheeled' if q<.88 else 'open') if V<.5 else ('pair' if q<.50 else 'single' if q<.82 else 'wheeled' if q<.95 else 'open')
            if V>=.6 and (STYLE=='straddle' or (STYLE=='mixed' and (va//118)%2)): kind='straddle' if q<.86 else 'wheeled' if q<.95 else 'open'
            nlen=int(r.integers(3,7)) if V>=.6 and kind=='straddle' else 1
            deep=2 if kind=='pair' else 1;depth=12.3*deep if kind!='straddle' else 12.5*nlen
            if V>=.6 and kind=='straddle':
                while u+depth>374 and nlen>1: nlen-=1;depth=12.5*nlen
                fill=r.uniform(.45,.92)
                for v in np.arange(va+1,vb,r.uniform(3.7,4.3)):
                    if r.random()<.07: continue
                    tc=PAL[r.choice(11,p=PW)];on=r.random()<fill
                    for d in range(nlen):
                        if r.random()<.22: on=r.random()<fill;tc=PAL[r.choice(11,p=PW)]
                        if not on: continue
                        h=int(r.choice([1,2,3],p=[.42,.40,.18]));uu=u+6.1+12.5*d+r.normal(0,.08);c=(tc if r.random()<.35 else PAL[r.choice(11,p=PW)])*r.uniform(.82,1.15)
                        if h>1: box(uu,v,Z0,12.1,2.4,2.6*(h-1),0,(.15,.12,.11))
                        cont(uu,v+r.normal(0,.06),Z0+2.6*(h-1),0.,c=c);lab('container',uu,v,12.19,2.44,0.,Z0+2.6*h)
                    lines(u+depth/2,v+2,depth,.10)
            if u+depth>374: break
            if kind in('pair','single'):
                for d in range(deep):
                    v=va+r.uniform(0,4);H=int(r.integers(2,6))
                    while v<vb:
                        n_=int(r.integers(2,10));gap=r.random()<(.16 if deep==2 else .28);H=int(np.clip(H+r.integers(-2,3),1,5));tc=PAL[r.choice(11,p=PW)]
                        PT=2.62 if V<.5 else 2.49
                        if gap: v+=PT*r.integers(2,7 if V<.5 else 5);continue
                        for _ in range(n_):
                            if v>vb: break
                            h=max(1,H-(r.random()<.18));uu=u+6.1+12.35*d
                            if h>1: box(uu,v,Z0,12.1,2.4,2.6*(h-1),0,(.15,.12,.11))
                            c=(tc if r.random()<.62 else PAL[r.choice(11,p=PW)])*r.uniform(.82,1.15);cont(uu,v,Z0+2.6*(h-1),0.,c=c);lab('container',uu,v,12.19,2.44,0.,Z0+2.6*h);v+=PT
                        v+=r.choice([0,0,.3,1.4])
            elif kind=='wheeled':
                pc=PAL[4] if r.random()<.6 else None
                for v in np.arange(va,vb,3.7):
                    if r.random()<.80: box(u+6.5,v,Z0+.4,13,2.3,.9,0,(.12,.12,.12));(cont(u+6.4,v,Z0+1.3,0.,c=pc*r.uniform(.85,1.05) if pc is not None and r.random()<.85 else None),lab('container',u+6.4,v,12.19,2.44,0.,Z0+3.9)) if r.random()<.72 else 0
                    lines(u+6.3,v+1.85,12.6,.13)
            else:
                for v in np.arange(va,vb,3.3): lines(u+6.3,v,11,.13)
            for _ in range(r.integers(0,4)): clutter(u+depth+r.uniform(3,11),r.uniform(va,vb))
            if r.random()<.22 and kind!='open': handler(u+depth+6,r.uniform(va+8,vb-8))
            for v in np.arange(va,vb,2.9): lines(u-.7,v,.12,1.2) if r.random()<.7 else 0
            u+=depth+(r.uniform(11.5,17) if V<.5 else r.uniform(8.5,14))
        for uu in np.arange(100,372,88): mast(uu,va-9)
        for uu in np.arange(86,372,46):
            for z_ in range(6): lines(uu+1.3*z_,va-9,.55,6,.6)
    for _ in range(170): clutter(r.uniform(12,82),r.uniform(-540,880))
    for _ in range(260): clutter(r.uniform(84,440),r.uniform(-540,880))
if V>=.3: yard()
else:
    for bi in range(len(cross)-3):
        v0,v1=cross[bi]+16,cross[bi+1]-16;nb=int((v1-v0)/12.9)
        for li,u0 in enumerate(lanes):
            kind=r.random();fill=r.uniform(.45,.95)
            for b in range(nb):
                v=v0+6.5+b*12.9;prof=np.clip(fill+r.normal(0,.22),0,1);tc=PAL[r.choice(11,p=PW)]
                for w in range(6):
                    u=u0+w*2.65;H=int(np.clip(round(5*prof+r.normal(0,.7)),0,5))
                    if r.random()<.05:H=0
                    for z in range(max(0,H-2),H):
                        cont(u,v,Z0+2.6*z,c=tc*r.uniform(.85,1.1) if r.random()<.4 else None)
                    if H>2: box(u,v,Z0,12,2.4,2.6*(H-2),math.pi/2,(.15,.12,.11))
                    if H: lab('container',u,v,12.19,2.44,math.pi/2);(near(u,v,170) and ribs(u,v,Z0+2.6*H-.05,math.pi/2))
                    else: [lines(u,v+q,2.3,.1) for q in(-6.2,6.2)] if near(u,v,420) else 0
            for e in(-2.2,15.6): lines(u0+e,(v0+v1)/2,v1-v0,.18,math.pi/2,(.40,.33,.06))
            for q in range(r.integers(1,3)):                    # rubber-tyred gantry
                v=r.uniform(v0+15,v1-15);c=(.42,.30,.035) if li%2 else (.40,.41,.42);ua,ub=u0-3.4,u0+21.2
                for dv in(-3.6,3.6):
                    box((ua+ub)/2,v+dv,Z0+19.5,ub-ua+1,1.0,1.6,0,c)
                    for uu in(ua,ub): box(uu,v+dv,Z0,.8,.8,19.5,0,c)
                for uu in(ua,ub): box(uu,v,Z0+.2,11.5,1.1,1.5,math.pi/2,np.array(c)*.7)
                uu=r.uniform(u0+2,u0+13);box(uu,v,Z0+21,4.5,6.2,1.9,0,(.33,.34,.35));box(uu,v,Z0+15,12.2,2.4,.4,math.pi/2,(.40,.30,.03));lab('gantry crane',(ua+ub)/2,v,ub-ua+1,11.5)
for k_ in range(74): truck(r.choice([48,53,58,63])+r.normal(0,.2),r.uniform(-520,860),r.choice([1,-1])*math.pi/2,r.random()<.7)
for v in cross[1:6]:
    for k_ in range(8): s_=r.choice([-1,1]);truck(r.uniform(90,370),v+3.4*s_,0 if s_<0 else math.pi,r.random()<.7)
for i_ in range(3): 
    for v in np.arange(-520,900,9): lines(50.5+5*i_,v,4,.16,math.pi/2) if near(50,v,900) else 0
# quay furniture
for u in(13,43): 
    for q in(-.5,.5): box(u+q,170,Z0+.02,1460,.13,.05,math.pi/2,(.16,.15,.14))
lines(10,170,1460,.3,math.pi/2,(.45,.37,.05))
for v in np.arange(-550,890,18): box(9.2,v,Z0,.8,.8,.7,0,(.40,.30,.03));box(7.4,v+6,.5,1.4,3,2.4,0,(.02,.02,.02))
def sts(v,c,up=False):                                      # ship-to-shore crane
    c=np.array(c);D=np.minimum(c*1.05,.6);z=Z0
    for u in(13,43):
        for dv in(-9,9): box(u,v+dv,z,1.5,1.3,46,0,c)
        box(u,v,z+.3,26,1.5,1.6,math.pi/2,c*.8);box(u,v,z+14,18,1.3,1.4,math.pi/2,c);box(u,v,z+44,18,1.2,1.4,math.pi/2,c)
    for dv in(-9,9): box(28,v+dv,z+14,30,1.1,1.3,0,c);so.beam((*W(13,v+dv),z+15),(*W(43,v+dv),z+44),.8,c)
    u0,u1=(-50,62) if not up else (10,62);zb=z+43
    for dv in(-3.2,3.2): box((u0+u1)/2,v+dv,zb,u1-u0,.95,1.9,0,D)
    for u in np.arange(u0,u1+.1,6.2): box(u,v,zb+.8,6.4,.45,.5,math.pi/2,D)
    for u in np.arange(u0,u1-6,6.2): so.beam((*W(u,v-3.2),zb+1.9),(*W(u+6.2,v+3.2),zb+1.9),.28,D)
    box((u0+u1)/2,v+4.7,zb+.4,u1-u0,1.0,.15,0,(.24,.24,.24))
    top=z+70
    for dv in(-3.4,3.4): so.beam((*W(13,v+dv*2.4),z+46),(*W(15,v+dv*.4),top),1.,c);so.beam((*W(43,v+dv*2.4),z+46),(*W(15,v+dv*.4),top),.8,c)
    if up: [so.beam((*W(9,v+dv),zb),(*W(-3,v+dv),zb+56),1.1,D) for dv in(-3.2,3.2)]
    else:
        for uu in(-22,-46): [so.beam((*W(15,v+dv*.4),top),(*W(uu,v+dv),zb+2),.35,D) for dv in(-3.2,3.2)]
        q=r.uniform(-34,2);box(q,v,zb-.8,6,6.4,1.6,0,(.38,.39,.40));box(q,v,zb-13,12.2,2.4,.5,math.pi/2,(.42,.32,.03))
    box(51,v,zb+1.9,13,7.6,5,0,(.44,.45,.46));lab('ship-to-shore crane',(u0+u1)/2,v,u1-u0,26)
BL,RD,WH=((.05,.12,.27),(.33,.055,.035),(.42,.43,.44)) if V<.3 else ((.46,.47,.47),(.43,.45,.47),(.50,.50,.49))
for v,c in(((-150,BL),(-98,BL),(-36,RD),(22,BL),(84,RD),(128,BL),(330,WH),(392,WH),(455,WH)) if V<.3 else ((-104,BL),(-20,BL),(12,RD),(83,BL),(352,WH),(418,WH))): sts(v,c)
for v in(-300,-245,560): sts(v,BL,True)
def ship(u,v,L,Wd,a,hull,deck,box_=True,bays=None,z=0.):
    ca,sa=math.cos(a),math.sin(a);T=lambda p,q:(u+p*ca-q*sa,v+p*sa+q*ca);s_=np.linspace(0,1,14)
    side=[(-L/2,Wd*.40),(-L*.44,Wd/2),(L*.30,Wd/2)]+[(L*.30+L*.20*q,Wd/2*(1-q**2.4)) for q in s_[1:]];P=side+[(p,-q) for p,q in side[::-1][1:]]
    fb=L*.045+2;so.poly([W(*T(*p)) for p in P],-3,fb,deck,hull);so.poly([W(*T(p*.985,q*.94)) for p,q in P],fb-.2,fb+.05,np.array(deck)*.9,deck)
    lab('ship',u,v,L,Wd,a);d=lambda p,q,zz,l,w,h_,c,sd=None:box(*T(p,q),zz,l,w,h_,a,c,sd)
    if box_:
        bp_=-L*.24;d(bp_,0,fb,12,Wd*.94,27,(.46,.46,.45));d(bp_+2,0,fb+27,5,Wd*1.02,3,(.48,.48,.47),(.10,.11,.12));d(bp_-10,0,fb,8,13,24,(.10,.13,.28));d(bp_-10,0,fb+24,5,5,2.5,(.05,.05,.05));d(bp_+1,0,fb+30,1,9,3,(.4,.4,.4));nr=int(Wd*.96/2.5)
        for p in np.arange(-L*.46,L*.40,14.4):
            if abs(p-bp_+4)<17: continue
            f=np.clip((L*.5-p)/(L*.2),0,1);rr=int(nr*(1-(1-f)**2.2));run=0;base=r.choice([0,2,4,5,6],p=[.10,.14,.26,.30,.20]);tc=PAL[r.choice(11,p=PW)];d(p+7.2,0,fb,.8,Wd*.96*(rr/nr),2.6*3,(.22,.12,.08))
            if base==0:
                for q in(-.32,0,.32): d(p,q*Wd,fb,12.4,Wd*.29,1.2,(.21,.10,.065))
            for w in range(rr):
                H=max(0,int(base+r.choice([0,0,0,-1,-1,-2]))) if base else 0;q=(w-(rr-1)/2)*2.5
                if H: 
                    d(p,q,fb+.2,12,2.35,2.6*(H-1)+.01,(.14,.10,.09))
                    
                    if V>=.3:
                        if run<=0: rc=PAL[r.choice([0,3,3,10,0,2,1,4,5,6])];run=int(r.integers(1,7))
                        run-=1;c=rc*r.uniform(.88,1.1)
                    else: c=(tc*r.uniform(.85,1.1) if r.random()<.45 else PAL[r.choice(11,p=PW)]*r.uniform(.75,1.2))
                    d(p,q,fb+.2+2.6*(H-1),12.07,2.38,2.55,c*1.02+.012,c*.8);x,y=W(*T(p,q));labels.append(['container',x,y,12.19,2.44,a+TH,fb+2.6*H]);near(*T(p,q),170) and ribs(*T(p,q),fb+.17+2.6*H-.05,a)
    else:
        d(-L*.33,0,fb,L*.16,Wd*.7,L*.10+3,(.46,.46,.45));d(-L*.36,0,fb+L*.10+3,L*.05,Wd*.2,3,(.30,.05,.03));
        if L>50: [d(p*L,0,fb,L*.15,Wd*.66,1.4,(.10,.19,.15)) for p in(-.12,.06,.24)]
        else: d(L*.12,0,fb,L*.2,Wd*.4,.8,(.25,.12,.06))
ship(-16.5,-10,334,42.8,math.pi/2,(.03,.05,.12),(.17,.075,.05) if V<.3 else (.24,.12,.11));ship(-12,398,228,32.2,-math.pi/2,(.20,.03,.025),(.10,.17,.13));ship(-9.5,-420,142,23,math.pi/2,(.03,.03,.035),(.20,.09,.06),False)
for u,v,a_,L,k_ in ships: ship(u,v,L,L*(.33 if L<50 else .17),a_,(.05,.06,.10) if L<50 else (.25,.05,.03),(.24,.10,.06),False)
# rail, sheds, town
for u in(404,410,416,422,428,434):
    for q in(-.75,.75): box(u+q,270,Z0+.02,1660,.12,.12,math.pi/2,(.20,.17,.15))
    v=-540.
    while v<1050:
        ln=r.integers(6,24)
        for k_ in range(ln):
            if r.random()<.93 and u in(404,416,422,434): box(u,v,Z0+.8,13.6,2.7,.5,math.pi/2,(.12,.10,.09)) if r.random()<.25 else (cont(u,v,Z0+1.1),lab('container',u,v,12.19,2.44,math.pi/2))
            v+=14.6
        v+=r.uniform(60,260)
roofs=[(.40,.41,.41),(.33,.35,.36),(.10,.18,.28),(.42,.40,.34),(.27,.12,.075),(.22,.28,.27)]
for v0,v1 in zip(cross[:-1],cross[1:]):
    v=v0+34
    while v<v1-26:
        w=r.uniform(30,44);c=np.array(roofs[r.integers(6)])*r.uniform(.85,1.1);so.gable(*W(530,v),Z0,120,w-7,9,3.2,TH,c,c*.7);lab('building',530,v,121,w-6)
        for q in np.arange(-55,56,10): box(530+q,v,Z0+12.05,1.6,1.6,1.0,0,(.42,.42,.42))
        for q in np.arange(-58,59,3.0): [so.beam((*W(530+q,v+s_*(w-7)/2),Z0+9.05),(*W(530+q,v),Z0+12.15),.16,c*.82) for s_ in(-1,1)]
        v+=w+3
    for k_ in range(30): truck(r.uniform(470,474),r.uniform(v0+20,v1-20),0,r.random()<.5) if r.random()<.35 else 0
kinds=[(.30,.30,.30),(.42,.41,.40),(.22,.20,.19),(.14,.14,.15),(.47,.47,.46),(.24,.17,.14),(.33,.32,.29)] if V>=.3 else [(.30,.29,.27),(.36,.34,.30),(.25,.105,.065),(.20,.20,.20),(.40,.39,.37),(.28,.15,.10),(.12,.22,.30)]
vb=list(range(-450,1000,82))
for v0,v1 in zip(vb[:-1],vb[1:]):
    for u0,u1 in((615,752),(768,897),(913,1060)):
        v=v0+6
        for row in range(3):
            u=u0+3;dp=(v1-v0-14)/3
            while u<u1-8:
                w=r.uniform(8,20)
                if r.random()<.86 and u+w<u1:
                    l_,d_=w-r.uniform(.6,2.4),dp-r.uniform(2,6);h_=r.choice([3.5,6.5,9.5,13,17],p=[.25,.33,.24,.12,.06]);c=np.array(kinds[r.integers(7)])*r.uniform(.8,1.15);cu,cv_=u+w/2,v+dp/2
                    if r.random()<.22: so.gable(*W(cu,cv_),Z0,l_,d_,h_,2.4,TH,np.array((.24,.10,.06) if V<.3 else (.17,.15,.14))*r.uniform(.7,1.3),(.33,.31,.28))
                    else:
                        box(cu,cv_,Z0,l_,d_,h_,0,c,(.33,.31,.28))
                        for q,e in((-1,0),(1,0),(0,-1),(0,1)): box(cu+q*l_/2,cv_+e*d_/2,Z0+h_,.25 if q else l_,d_ if q else .25,.8,0,c*1.12)
                        for q in range(r.integers(1,5)): box(cu+r.uniform(-.35,.35)*l_,cv_+r.uniform(-.35,.35)*d_,Z0+h_,*r.uniform(.8,2.6,2),r.uniform(.6,1.8),0,np.array(kinds[r.integers(7)])*1.1)
                    lab('building',cu,cv_,l_,d_)
                u+=w
            v+=dp+1
for k_ in range(240):
    u=r.choice([386,452,760,905])+r.choice([-3,3]);v=r.uniform(-500,1000);l_=r.uniform(3.9,4.8);c=[(.5,.5,.5),(.05,.05,.06),(.28,.28,.29),(.25,.03,.03),(.06,.09,.18)][r.integers(5)];box(u,v,Z0+.35,l_,1.8,.7,math.pi/2,c);box(u,v,Z0+1.,l_*.5,1.6,.5,math.pi/2,c,(.03,.03,.04));lab('vehicle',u,v,l_,1.8,math.pi/2)
def cyl(u,v,R_,h_,c):
    th=np.linspace(0,2*np.pi,40,endpoint=False);so.poly([W(u+R_*math.cos(q),v+R_*math.sin(q)) for q in th],Z0-1,Z0+h_,c,np.array(c)*.8);so.poly([W(u+R_*.93*math.cos(q),v+R_*.93*math.sin(q)) for q in th],Z0+h_-.4,Z0+h_+.02,np.array(c)*.86,c);lab('tank',u,v,2*R_,2*R_)
for iu in range(5):
    for iv in range(6):
        if r.random()<.88: cyl(-560-52*iu,-330+52*iv,r.choice([13,17,20]),13,np.array((.45,.45,.43))*r.uniform(.85,1.05))
for v in range(30,200,34):
    for u in(-560,-625,-690):
        c=np.array([(.40,.41,.41),(.30,.13,.08),(.33,.35,.36)][r.integers(3)]);so.gable(*W(u,v),Z0-1,48,22,8,2.8,TH,c,c*.7);lab('building',u,v,49,23)
jet=[(-452,120),(-330,120)];box(-392,120,3,130,7,1.2,0,(.24,.23,.21));[box(q,120,-3,1.4,9,6,0,(.18,.17,.16)) for q in range(-450,-330,14)];box(-328,120,3,60,13,1.4,math.pi/2,(.26,.25,.23));ship(-308,120,176,27,math.pi/2,(.05,.05,.055),(.26,.085,.055),False)
so.obj('built',mat_attr(rough=.55,amt=.20,scale=.9))
tr=np.random.default_rng(5);pal=mat_leaf('ml',(.042,.070,.020));T=[mesh_obj(f'd{j}',*tree_leafy(tr,n=1500,leaf=.75),pal,link=False) for j in range(4)]
f=np.random.default_rng(8);cnt=0
while cnt<4200:
    u,v=f.uniform(-1050,-500),f.uniform(-1000,1000);x,y=W(u,v);j,i_=int((y+S/2)/res),int((x+S/2)/res)
    if not(0<=j<n and 0<=i_<n) or not west[j,i_] or(-800<u<-535 and-365<v<-45) or(-505+9<u<0) or abs(u+512+14*math.sin(v/150))<8 or(-700<u<-530 and 20<v<200): continue
    if big[j,i_]+.5*mid[j,i_]>-.1+f.random()*.8: place(T[f.integers(4)],x,y,Z0-1,f.uniform(.45,1.2),f.uniform(0,6.3))
    cnt+=1
for v in vb:
    for u in np.arange(612,1050,11):
        if f.random()<.42: place(T[f.integers(4)],*W(u,v+4.6),Z0,f.uniform(.35,.8),f.uniform(0,6.3))
if V>=.4: DOY=172
el,az=sun_position(LAT if V<.3 else 37.8,DOY,10.6 if V<.3 else 10.2 if V<.5 else 14.6 if V<.6 else HOUR);E=light(el,az);out=os.environ.get('OUT','out');cen=W(6,2);tilt=(G6.uniform(2,9),G6.uniform(0,360)) if V>=.6 else (6.5,115.) if V>=.4 else (0.,0.)
import time
def shoot(tag,g,w,h,ss,centre):
    t=time.time();L=render2(f'/tmp/p_{tag}.exr',g,w,h,ss,spp,centre,*tilt)/E;os.remove(f'/tmp/p_{tag}.exr');sec=time.time()-t;np.save(f'{out}/{tag}.npy',L.astype(np.float16))
    _,X_,Y_=camera(centre,*tilt);lb=[]
    for k_,x,y,l,w_,a_,*z in labels:
        d=np.array([x-centre[0],y-centre[1],z[0] if z else Z0]);sx,sy=float(d@X_),float(d@Y_)
        if abs(sx)<g*w/2 and abs(sy)<g*h/2: lb.append([k_]+[round(float(q),2) for q in (sx,sy,l,w_,a_)])
    json.dump(dict(scene='port',version=V,gsd=g,size=[w,h],sun_elevation=el,sun_azimuth=az,off_nadir=tilt[0],seconds=round(sec,1),complexity=complexity(),labels=lb),open(f'{out}/{tag}.json','w'));print('done',tag,len(lb),round(sec),complexity(),flush=True)
if WIDE: shoot(f'port_wide_v{V}' if V<.6 else f'port_wide_s{PS}_v{V}',.6,1280,768,1.5,W(112,0) if V<.6 else W(G6.uniform(60,170),G6.uniform(-170,110)))
for g in gsds: shoot(f'port_{g}_v{V}',g,512,512,2,cen)
