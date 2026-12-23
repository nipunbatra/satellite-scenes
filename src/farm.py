import os,sys,math,json,numpy as np,cv2,bpy;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)));from sat import *
month=int(sys.argv[1]);px=int(sys.argv[2]);spp=int(sys.argv[3]);LAT,LON=45.,5.;DOY={7:196,9:258,12:349,2:46}[month]
S=340.;res=.125;n=int(S/res);reset();rng=np.random.default_rng(7)
P=lambda pts:np.round((np.array(pts,float)+S/2)/res*16).astype(np.int32)
def mask(pts): m=np.zeros((n,n),np.uint8);cv2.fillPoly(m,[P(pts)],1,cv2.LINE_8,4);return m.astype(bool)
def spline(pts,k=24):
    p=np.array(pts,float);p=np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]);t=np.linspace(0,1,k,endpoint=False)[:,None];o=[]
    for i in range(1,len(p)-2):
        a,b,c,d=p[i-1:i+3];o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t**2+(3*b-a-3*c+d)*t**3))
    return np.vstack(o+[p[-2:-1]])
def dist(line): m=np.ones((n,n),np.uint8);cv2.polylines(m,[P(line)],False,0,1,cv2.LINE_8,4);return cv2.distanceTransform(m,cv2.DIST_L2,5)*res
ax=(np.arange(n)+.5)*res-S/2;X,Y=np.meshgrid(ax.astype(np.float32),ax.astype(np.float32))
road=spline([(-180,-42),(-120,-28),(-60,-14),(0,-4),(60,14),(110,34),(180,58)]);track=spline([(44,9),(52,40),(63,78),(66,120),(74,180)]);drive=spline([(86,24),(90,14),(97,6)])
dr,dt,dd=dist(road),dist(track),dist(drive)
wood=spline([(-52,180),(-40,120),(-34,86),(-22,54),(-4,48),(8,66),(24,84),(38,104),(46,140),(50,180)]);wm=mask(np.vstack([wood,[(50,190),(-52,190)]]))
copse=spline([(78,-2),(76,-26),(88,-52),(108,-66),(140,-60),(180,-50),(180,40),(128,28),(104,-4),(78,-2)]);cm=mask(copse)
north=np.interp(X,road[:,0],road[:,1])<Y
soil=fractal(n,1,[1100,420,160,60],.75);mid=fractal(n,2,[90,36,14,6]);fine=fractal(n,3,[5,2.2,1.05],.9)
def rows(theta,seed,L=14.):                               # streaks along the drilling direction
    c,s=math.cos(theta),math.sin(theta);g=np.random.default_rng(seed).standard_normal((int(S*1.5/.16),int(S*1.5/L))).astype(np.float32)
    u=((X*c+Y*s)+S*.75)/L;v=((-X*s+Y*c)+S*.75)/.16;return cv2.remap(g,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)*1.5,-X*s+Y*c,X*c+Y*s
def tram(v,pitch=24.,w=.28,gap=1.8): q=np.abs((v+500)%pitch-pitch/2);return np.exp(-((q-gap/2)/w)**2)
C=lambda *a:np.array(a,np.float32)
WHEAT,STUB,SOIL,SEED,MAIZE,SENE,GRASS=C(.315,.252,.150),C(.325,.268,.182),C(.150,.108,.070),C(.075,.115,.038),C(.036,.078,.020),C(.17,.140,.066),C(.075,.112,.040)
grass={7:C(.082,.112,.040),9:C(.088,.108,.042),12:C(.086,.096,.046),2:C(.090,.097,.047)}[month]
A=grass[None,None]*(1+.13*mid+.10*fine+.10*soil)[...,None];H=.10+.05*fine+.05*mid
def shade(rgb,f): return rgb[None,None]*np.clip(1+f,.25,2)[...,None]
def field(m,crop,theta,seed,pitch=24.):
    global A,H
    d=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)*res;st,v,u=rows(theta,seed);head=d<16;v=np.where(head,d,v);tr=tram(v,pitch) if crop in('wheat','seed') else 0
    if crop=='wheat': a=shade(WHEAT,.06*st+.085*soil+.06*mid+.06*fine);a=a*(1-.38*tr[...,None]);lod=np.clip((mid+soil*.6-2.1)*1.2,0,1);a*=(1+.12*lod)[...,None];h=.75+.05*fine-.6*tr-.25*lod
    if crop=='stubble': sw=np.sign(np.sin(v*2*np.pi/15.));straw=np.exp(-(((v+500)%7.5-3.75)/.55)**2);a=shade(STUB,.04*sw+.07*st+.085*soil+.04*mid+.06*fine+.11*straw);h=.12+.03*fine+.08*straw
    if crop=='soil': a=shade(SOIL,.09*st+.20*soil+.07*mid+.09*fine+.05*np.sin(v*2*np.pi/3.));h=.1+.045*fine+.05*np.sin(v*2*np.pi/3.)+.03*st
    if crop=='seed':
        cov=np.clip({9:0,12:.42,2:.62}.get(month,.5)+.13*soil+.05*mid+.13*st,0,1)[...,None];a=shade(SOIL,.10*soil+.08*fine)*(1-cov)+shade(SEED,.05*fine)*cov;a=a*(1-tr[...,None]*.9)+shade(SOIL,.05*fine)*1.15*tr[...,None]*.9;h=.06+.03*fine-.05*tr
    if crop in('maize','sene'):
        r75=.5+.5*np.sin(v*2*np.pi/.75);c=MAIZE if crop=='maize' else SENE;a=shade(c,.08*st+.10*soil+.08*mid+.12*fine);h=2.1+.22*fine+.12*mid-.25*(1-r75)+.12*soil
    e=np.clip(d/.5,0,1);A=A*(1-e[...,None])+a*e[...,None];H=H*(1-e)+h*e
verge=(dr>7.5)&(dt>3.2)
f3=(~north)&verge&(cv2.distanceTransform((~cm).astype(np.uint8),cv2.DIST_L2,5)*res>5)
wf=cv2.distanceTransform((~wm).astype(np.uint8),cv2.DIST_L2,5)*res>5.5
split=mask([(-190,190),(-190,64),(-52,96),(-44,190)])      # pasture in the north-west corner
f1=north&verge&wf&(X<np.interp(Y,[-40,48,200],[-30,-20,-20]))&~split;f1&=cv2.distanceTransform((~split).astype(np.uint8),cv2.DIST_L2,5)*res>1.5
f2=north&verge&wf&(X>np.interp(Y,[-40,48,200],[-10,-2,0]))&(X<np.interp(Y,track[:,1],track[:,0]));f4=north&verge&(X>np.interp(Y,track[:,1],track[:,0]))&(X>44)
crop={7:('wheat','maize','stubble','wheat'),9:('soil','sene','soil','stubble'),12:('seed','soil','seed','soil'),2:('seed','soil','seed','soil')}[month]
for m,c,th,s in((f1,crop[0],math.radians(106),11),(f2,crop[1],math.radians(20),12),(f3,crop[2],math.radians(97),13),(f4,crop[3],math.radians(24),14)): field(m,c,th,s)
def blend(w,a,h):
    global A,H;w=np.clip(w,0,1).astype(np.float32);A=A*(1-w[...,None])+a*w[...,None];H=H*(1-w)+h*w
litter=shade(C(.055,.050,.028) if month in(7,9) else C(.135,.098,.066),.12*mid+.18*fine);blend(np.clip(1-cv2.distanceTransform((~(wm|cm)).astype(np.uint8),cv2.DIST_L2,5)*res/3,0,1),litter,.15+.05*fine)
yard=np.hypot((X-97)/17,(Y-2)/12);blend((1.05-yard+.08*mid)*6,shade(C(.27,.235,.18),.10*mid+.08*fine),.02)
for d,w in((dt,1.7),(dd,1.8)): blend((w-d+.12*mid)*3,shade(C(.29,.25,.185),.07*mid+.09*fine),.02);blend((.38-d+.12*fine)*3*(.6 if d is dt else 0),shade(grass,.1*fine),.06)
s_=cv2.distanceTransform(np.ones((2,2),np.uint8),cv2.DIST_L2,3) if 0 else None
blend((4.0-dr+.2*fine)*3,shade(C(.22,.19,.135),.1*mid+.1*fine),.03);wheel=np.exp(-((dr-1.55)/.5)**2)
blend((3.2-dr)*6,shade(C(.128,.128,.130),.05*mid+.05*fine-.10*wheel),.05);blend((.12-np.abs(dr-2.95))*9,C(.42,.42,.40),.05);blend((.09-dr)*9*((X%9)<3.2),C(.45,.45,.43),.05)
def relief(x,y): return 1.3*np.sin(x/70+.6)*np.cos(y/85)+.6*np.sin(y/43+1)
k=2;h=cv2.resize(H.astype(np.float32),(n//k,n//k),interpolation=cv2.INTER_AREA);gx,gy=np.meshgrid((np.arange(n//k)+.5)*res*k-S/2,(np.arange(n//k)+.5)*res*k-S/2);V=np.c_[gx.ravel(),gy.ravel(),(h+relief(gx,gy)).ravel()];N=n//k;i=(np.arange(N-1)[:,None]*N+np.arange(N-1)).ravel()
m,t,o=nt('ground');b=t.nodes.new('ShaderNodeBsdfDiffuse');b.inputs[1].default_value=.6;t.links.new(world_tex(t,image_from(np.clip(A,0,1),'alb'),S),b.inputs[0]);t.links.new(b.outputs[0],o.inputs[0]);mesh_obj('ground',V,np.c_[i,i+1,i+1+N,i+N],m,smooth=True)
# vegetation
leaf={7:(.040,.082,.018),9:(.062,.086,.020)}.get(month);tr=np.random.default_rng(5);con=[mesh_obj(f'c{j}',*tree_leafy(tr,3.6,12,5200,.34,True),mat_leaf(f'mc{j}',(.020,.042,.018),.2,.15),link=False) for j in range(2)]
bark=mat_leaf('bark',(.150,.125,.100),.25,0.);brown=mat_leaf('brown',(.150,.085,.038),.25,.2)
if leaf: dec=[mesh_obj(f'd{j}',*tree_leafy(tr),mat_leaf('ml',leaf) if j==0 else bpy.data.materials['ml'],link=False) for j in range(5)]
else: dec=[mesh_obj(f'd{j}',*tree_bare(tr),bark,link=False) for j in range(5)]
marc=mesh_obj('marc',*tree_leafy(tr,4.5,9,2300,.34),brown,link=False)
labels=[]
def tree(x,y,s,kind):
    r_=tr.uniform(0,6.28);z=relief(x,y)
    if kind=='con': place(con[tr.integers(2)],x,y,z,s,r_)
    else:
        place(dec[tr.integers(5)],x,y,z,s,r_,s*tr.uniform(.85,1.2))
        if not leaf and kind=='marc': place(marc,x,y,z,s*.95,r_)
    labels.append(['tree',x,y,8.6*s,8.6*s,0.])
def scatter(m,gap,lo,hi,seed):
    r=np.random.default_rng(seed);pts=[];ij=np.argwhere(m[::8,::8])*8;r.shuffle(ij)
    for j,i_ in ij:
        x,y=i_*res-S/2,j*res-S/2
        if all((x-a)**2+(y-b)**2>gap**2 for a,b,_ in pts): pts.append((x,y,r.uniform(lo,hi)))
        if len(pts)>420:break
    return pts
er=lambda m,d:cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)*res>d
houses=(np.hypot((X-97)/20,(Y-2)/15)>1)&(np.hypot((X-88)/19,(Y+7)/14)>1)&(np.hypot((X-110)/9,(Y+10)/8)>1)
kr=np.random.default_rng(9)
for m_,g,s in((er(wm,1.5),5.6,21),(er(cm,1.5)&houses,5.8,22)):
    for x,y,sc in scatter(m_,g,.68,1.32,s):
        q=kr.random();tree(x,y,sc,'con' if q<.07 or(x<-22 and y>110 and q<.6) else 'marc' if q<.22 else 'dec')
for f in np.linspace(.02,.98,26):                           # hedge along the pasture edge
    x=-190+138*f;y=64+32*f
    if kr.random()<.86: tree(x+kr.normal(0,.5),y+kr.normal(0,.5),kr.uniform(.45,.95),'dec')
for x,y,sc in((-92,-36,.95),(-20,-19,.8),(26,-7,1.05),(70,32,.7),(-140,82+30,.9),(66,-9,.75),(112,22,.85),(118,14,1.),(-112,118,1.1),(-78,124,.8)): tree(x,y,sc,'dec')
# buildings, vehicles, bales
so=Soup();z=lambda x,y:float(relief(x,y));A_=math.radians(17)
def bld(x,y,l,w,h,rise,a,roof,wall): so.gable(x,y,z(x,y)-.3,l,w,h+.3,rise,a,roof,wall);labels.append(['building',x,y,l+.8,w+.8,a])
bld(96,9,17,8.5,5,3.2,A_,(.235,.085,.050),(.42,.38,.31));bld(105.5,1.,9,7,4,2.6,A_+math.pi/2,(.250,.095,.058),(.42,.38,.31));bld(87,-6.5,20,11,5.5,2.4,A_,(.31,.32,.33),(.30,.29,.27));bld(110,-10,8,5,3,1.2,A_+.1,(.17,.15,.13),(.25,.22,.18))
so.box(99,7.4,z(99,7)+7.2,.9,.7,1.9,A_,(.28,.12,.08))
for i_ in range(26):                                        # seams on the metal roof
    q=-9.6+i_*.768;so.beam((87+q*math.cos(A_)+5.6*math.sin(A_),-6.5+q*math.sin(A_)-5.6*math.cos(A_),z(87,-6)+5.45),(87+q*math.cos(A_),-6.5+q*math.sin(A_),z(87,-6)+7.75),.07,(.24,.25,.26))
def car(x,y,a,c,l=4.4,w=1.8): so.box(x,y,z(x,y)+.35,l,w,.65,a,c);so.box(x-.2*math.cos(a),y-.2*math.sin(a),z(x,y)+1.,l*.52,w*.86,.5,a,np.array(c)*.9,(.03,.035,.04));labels.append(['vehicle',x,y,l,w,a])
car(98,-2.5,1.2,(.55,.55,.56));car(102.5,-4,1.35,(.16,.03,.03))
for f,c in((40,(.6,.6,.6)),(98,(.05,.06,.10))):
    p,q=road[f],road[f+1];a=math.atan2(*(q-p)[::-1]);sd=1.55 if f==40 else -1.55;car(p[0]-sd*math.sin(a),p[1]+sd*math.cos(a),a,c)
if month==7:
    b=np.random.default_rng(31);k=0
    for vx in np.arange(-150,70,22.5):
        for vy in np.arange(-160,-20,31):
            x,y=vx+b.normal(0,2),vy+b.normal(0,8);iy=int((y+S/2)/res);ix=int((x+S/2)/res)
            if 0<=iy<n and 0<=ix<n and f3[iy,ix] and b.random()<.8:
                th=np.linspace(0,2*np.pi,14,endpoint=False);a=b.uniform(0,3.1);d=np.array([math.cos(a),math.sin(a)]);e=np.array([-d[1],d[0]]);ring=lambda s_:np.array([[*(np.array([x,y])+e*.75*np.cos(q)+d*s_*.62),z(x,y)+.85+.75*np.sin(q)] for q in th]);i_=np.arange(14);j_=(i_+1)%14
                so.add(np.vstack([ring(-1),ring(1)]),np.c_[i_,j_,j_+14,i_+14],(.40,.31,.17));labels.append(['bale',x,y,1.5,1.3,a])
so.obj('man',mat_attr(amt=.18,scale=1.5))
el,az=sun_position(LAT,DOY,10.5);E=light(el,az);VIEW=float(os.environ.get('VIEW','256'));L=render(f'/tmp/farm_{month}.exr',VIEW,px,spp);np.save(f'/tmp/farm_{month}.npy',L);np.save(f'/tmp/farm_{month}_E.npy',E)
out=os.environ.get('OUT','out');cv2.imwrite(f'{out}/farm_{month:02d}.png',sensor(L,E,min(px,512),seed=month,white=.44,sat=1.05)[...,::-1])
json.dump(dict(complexity=complexity(),scene='farmland',lat=LAT,lon=LON,month=month,gsd=.5,sun_elevation=el,sun_azimuth=az,labels=[l for l in labels if abs(l[1])<128 and abs(l[2])<128]),open(f'{out}/farm_{month:02d}.json','w'))
print('done',month,round(el,1),round(az,1),L.shape,(L/E).mean((0,1)))
