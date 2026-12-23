"""Shared pieces: meshes, sun geometry, materials, render, sensor model. Colours are linear reflectance."""
import bpy, numpy as np, cv2, math, datetime
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
def sun_position(lat, doy, solar_hour):
    d=math.radians(23.45*math.sin(math.radians(360*(284+doy)/365))); la=math.radians(lat); h=math.radians(15*(solar_hour-12))
    el=math.asin(math.sin(la)*math.sin(d)+math.cos(la)*math.cos(d)*math.cos(h))
    az=math.atan2(-math.sin(h)*math.cos(d), math.sin(d)*math.cos(la)-math.cos(d)*math.sin(la)*math.cos(h))
    return math.degrees(el), math.degrees(az)%360          # azimuth clockwise from north
def fractal(n, seed, scales, gain=.6):
    r=np.random.default_rng(seed); out=np.zeros((n,n),np.float32); a=1.
    for s in scales:                                      # s: feature size in pixels, coarse to fine
        k=max(2,int(math.ceil(n/s))+3); g=r.standard_normal((k,k)).astype(np.float32)
        out+=a*cv2.resize(g,(int(k*s)+1,)*2,interpolation=cv2.INTER_CUBIC)[:n,:n] if int(k*s)+1>=n else a*cv2.resize(g,(n,n),interpolation=cv2.INTER_CUBIC); a*=gain
    return (out-out.mean())/out.std()
def mesh_obj(name, V, F, mat, col=None, smooth=False, link=True):
    V=np.asarray(V,np.float32); F=np.asarray(F,np.int32); m=bpy.data.meshes.new(name)
    m.vertices.add(len(V)); m.vertices.foreach_set('co',V.ravel())
    k=F.shape[1]; m.loops.add(F.size); m.loops.foreach_set('vertex_index',F.ravel())
    m.polygons.add(len(F)); m.polygons.foreach_set('loop_start',np.arange(0,F.size,k,dtype=np.int32))
    if col is not None:
        a=m.attributes.new('col','FLOAT_COLOR','FACE'); c=np.ones((len(F),4),np.float32); c[:,:3]=col; a.data.foreach_set('color',c.ravel())
    if smooth: m.polygons.foreach_set('use_smooth',np.ones(len(F),bool))
    m.update(calc_edges=True); m.materials.append(mat); o=bpy.data.objects.new(name,m)
    if link: bpy.context.scene.collection.objects.link(o)
    return o
class Soup:
    """Accumulates coloured boxes, prisms and roofs into one mesh."""
    BF=np.array([[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]])
    def __init__(s): s.V=[];s.F=[];s.C=[];s.n=0
    def add(s,V,F,C):
        V=np.asarray(V,float);F=np.asarray(F);s.V.append(V);s.F.append(F+s.n);s.C.append(np.broadcast_to(np.asarray(C,float),(len(F),3)));s.n+=len(V)
    def box(s,x,y,z,l,w,h,a=0.,c=(.3,.3,.3),side=None):
        q=np.array([[-l/2,-w/2],[l/2,-w/2],[l/2,w/2],[-l/2,w/2]]);R=np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]]);q=q@R+[x,y]
        C=np.tile(np.asarray(c,float),(5,1)); 
        if side is not None: C[:4]=side
        s.add(np.vstack([np.c_[q,np.full(4,z)],np.c_[q,np.full(4,z+h)]]),s.BF,C)
    def beam(s,p,q,t,c):
        p=np.array(p,float);q=np.array(q,float);d=q-p;d/=np.linalg.norm(d);u=np.cross(d,[0,0,1.]);u=np.array([1.,0,0]) if np.linalg.norm(u)<1e-3 else u/np.linalg.norm(u);v=np.cross(d,u);t/=2
        K=[(-1,-1),(1,-1),(1,1),(-1,1)];V=[p+t*(i*u+j*v) for i,j in K]+[q+t*(i*u+j*v) for i,j in K]
        s.add(V,[[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7],[3,2,1,0]],c)
    def gable(s,x,y,z,l,w,h,rise,a,roof,wall,over=.4):
        s.box(x,y,z,l,w,h,a,wall);R=np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
        L=l/2+over;W=w/2+over;P=np.array([[-L,-W],[L,-W],[L,0],[-L,0],[L,W],[-L,W]])@R+[x,y];e=z+h-.1;Z=[e,e,e+rise,e+rise,e,e]
        r=np.asarray(roof);s.add(np.c_[P,Z],[[0,1,2,3],[3,2,4,5]],[r,r]); s.add(np.c_[P,Z],[[0,3,5,5],[1,4,2,2]],[wall,wall])
    def poly(s,P,z0,z1,top,side):
        P=np.asarray(P,float);n=len(P);c=P.mean(0);V=np.vstack([np.c_[P,np.full(n,z0)],np.c_[P,np.full(n,z1)],[[*c,z1]]]);i=np.arange(n);j=(i+1)%n
        s.add(V,np.vstack([np.c_[i,j,j+n,i+n],np.c_[i+n,j+n,np.full(n,2*n),np.full(n,2*n)]]),np.vstack([np.tile(side,(n,1)),np.tile(top,(n,1))]))
    def obj(s,name,mat): 
        F=np.vstack(s.F);V=np.vstack(s.V);C=np.vstack(s.C); t=F[:,2]==F[:,3]
        if (~t).any(): mesh_obj(name,V,F[~t],mat,C[~t])
        if t.any(): mesh_obj(name+'_t',V,F[t][:,:3],mat,C[t])
def nt(name):
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputMaterial'); return m,t,o
def grime(t,colour,amt=.25,scale=.5,detail=6):
    p=t.nodes.new('ShaderNodeNewGeometry');n=t.nodes.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=detail;n.inputs['Roughness'].default_value=.7
    t.links.new(p.outputs['Position'],n.inputs['Vector']);r=t.nodes.new('ShaderNodeMapRange');r.inputs[1].default_value=.25;r.inputs[2].default_value=.75;r.inputs[3].default_value=1-amt;r.inputs[4].default_value=1+amt
    t.links.new(n.outputs[0],r.inputs[0]);v=t.nodes.new('ShaderNodeVectorMath');v.operation='SCALE';t.links.new(colour,v.inputs[0]);t.links.new(r.outputs[0],v.inputs['Scale']);return v.outputs[0]
def mat_attr(name='paint',rough=.6,amt=.22,scale=.6):
    m,t,o=nt(name);a=t.nodes.new('ShaderNodeAttribute');a.attribute_name='col';b=t.nodes.new('ShaderNodeBsdfPrincipled');b.inputs['Roughness'].default_value=rough;b.inputs['Specular IOR Level'].default_value=.25
    t.links.new(grime(t,a.outputs['Color'],amt,scale),b.inputs['Base Color']);t.links.new(b.outputs[0],o.inputs[0]);return m
def image_from(arr,name):
    h,w=arr.shape[:2];im=bpy.data.images.new(name,w,h,float_buffer=True,alpha=False);im.colorspace_settings.name='Non-Color'
    a=np.ones((h,w,4),np.float32);a[...,:3]=arr;im.pixels.foreach_set(a.ravel());im.update();return im
def world_tex(t,im,size):
    p=t.nodes.new('ShaderNodeNewGeometry');mp=t.nodes.new('ShaderNodeMapping');mp.inputs['Location'].default_value=(.5,.5,0);mp.inputs['Scale'].default_value=(1/size,1/size,1)
    i=t.nodes.new('ShaderNodeTexImage');i.image=im;i.extension='EXTEND';t.links.new(p.outputs['Position'],mp.inputs[0]);t.links.new(mp.outputs[0],i.inputs[0]);return i.outputs[0]
def mat_leaf(name,rgb,var=.35,trans=.35):
    m,t,o=nt(name);oi=t.nodes.new('ShaderNodeObjectInfo');h=t.nodes.new('ShaderNodeHueSaturation');h.inputs['Color'].default_value=(*rgb,1)
    for sock,lo,hi in (('Hue',.5-.035,.5+.03),('Value',1-var,1+var)):
        r=t.nodes.new('ShaderNodeMapRange');r.inputs[3].default_value=lo;r.inputs[4].default_value=hi
        if sock=='Hue':
            w=t.nodes.new('ShaderNodeMath');w.operation='FRACT';k=t.nodes.new('ShaderNodeMath');k.operation='MULTIPLY';k.inputs[1].default_value=7.31;t.links.new(oi.outputs['Random'],k.inputs[0]);t.links.new(k.outputs[0],w.inputs[0]);t.links.new(w.outputs[0],r.inputs[0])
        else: t.links.new(oi.outputs['Random'],r.inputs[0])
        t.links.new(r.outputs[0],h.inputs[sock])
    d=t.nodes.new('ShaderNodeBsdfDiffuse');tr=t.nodes.new('ShaderNodeBsdfTranslucent');mx=t.nodes.new('ShaderNodeMixShader');mx.inputs[0].default_value=trans
    t.links.new(h.outputs[0],d.inputs[0]);t.links.new(h.outputs[0],tr.inputs[0]);t.links.new(d.outputs[0],mx.inputs[1]);t.links.new(tr.outputs[0],mx.inputs[2]);t.links.new(mx.outputs[0],o.inputs[0]);return m
def tree_leafy(r,R=4.5,H=9,n=5200,leaf=.42,cone=False):
    """Crown of leaf cards clustered into lobes, as seen from above."""
    if cone:
        z=r.uniform(.05,1,n)**.8;rad=R*.75*(1-z)*(.55+.45*np.sqrt(r.random(n)))+.1;th=r.uniform(0,2*np.pi,n);th=np.round(th*9/(2*np.pi)+z*14)*2*np.pi/9+r.normal(0,.22,n)
        P=np.c_[rad*np.cos(th),rad*np.sin(th),H*(.12+1.0*z)];N=np.c_[np.cos(th),np.sin(th),np.full(n,.9)]
    else:
        k=34;d=r.standard_normal((k,3));d[:,2]=np.abs(d[:,2])*.9;d/=np.linalg.norm(d,axis=1)[:,None];c=d*[R*.68,R*.68,H*.30]*r.uniform(.75,1.05,(k,1))+[0,0,H*.60];br=r.uniform(.22,.40,k)*R
        i=r.integers(0,k,n);e=r.standard_normal((n,3));e/=np.linalg.norm(e,axis=1)[:,None];P=c[i]+e*br[i][:,None]*r.uniform(.7,1.05,(n,1));N=e+[0,0,.5]
    N=N+r.normal(0,.45,(n,3));N/=np.linalg.norm(N,axis=1)[:,None];U=np.cross(N,r.standard_normal((n,3)));U/=np.linalg.norm(U,axis=1)[:,None];W=np.cross(N,U);s=leaf*r.uniform(.6,1.3,(n,1))/2*(R/4.5)
    V=np.stack([P-U*s-W*s,P+U*s-W*s,P+U*s+W*s,P-U*s+W*s],1).reshape(-1,3);return V,np.arange(4*n).reshape(-1,4)
def tree_bare(r,R=4.5,H=9,levels=6):
    segs=[]
    def grow(p,d,L,t,k):
        q=p+d*L;segs.append((p,q,t));
        if k==0:return
        for _ in range(3 if k>1 else 4):
            e=d+r.normal(0,.55,3);e[2]=e[2]*.7+.18;e/=np.linalg.norm(e);grow(p+d*L*r.uniform(.6,1),e,L*r.uniform(.62,.82),t*.56,k-1)
    grow(np.array([0,0,0.]),np.array([0,0,1.]),H*.26,.34,levels)
    A=np.array([s[0] for s in segs]);B=np.array([s[1] for s in segs]);T=np.maximum(np.array([s[2] for s in segs]),.035)[:,None]
    f=R/np.percentile(np.linalg.norm(B[:,:2],axis=1),96);A[:,:2]*=f;B[:,:2]*=f;z=H/B[:,2].max();A[:,2]*=z;B[:,2]*=z
    D=B-A;D/=np.linalg.norm(D,axis=1)[:,None]+1e-9;U=np.cross(D,[.31,.2,.93]);U/=np.linalg.norm(U,axis=1)[:,None]+1e-9;W=np.cross(D,U);V=[];n=len(A)
    for P,k in ((A,1.),(B,.6)):
        for a in range(3):V.append(P+k*T*(np.cos(a*2.094)*U+np.sin(a*2.094)*W))
    V=np.stack(V,1).reshape(-1,3);i=np.arange(n)[:,None]*6
    return V,np.vstack([i+[0,1,4,3],i+[1,2,5,4],i+[2,0,3,5]])
def place(o,x,y,z,s,rot,sz=None):
    q=bpy.data.objects.new(o.name+'i',o.data);q.location=(x,y,z);q.scale=(s,s,sz or s);q.rotation_euler=(0,0,rot);bpy.context.scene.collection.objects.link(q);return q
def light(el,az):
    """Returns horizontal irradiance used to convert radiance to reflectance."""
    s=bpy.context.scene;e=math.radians(el);T=math.exp(-.22/math.sin(e));sc=np.array([1.,.96-.10*(1-T),.90-.25*(1-T)]);E=3.0*T/.8
    L=bpy.data.lights.new('sun','SUN');L.energy=E;L.color=sc;L.angle=math.radians(.6);o=bpy.data.objects.new('sun',L);s.collection.objects.link(o)
    o.rotation_euler=(math.pi/2-e,0,math.pi-math.radians(az))        # sun direction: light travels away from azimuth az
    w=bpy.data.worlds.new('w');s.world=w;w.use_nodes=True;b=w.node_tree.nodes.get('Background') or w.node_tree.nodes.new('ShaderNodeBackground');sky=np.array([.50,.68,1.])*.135
    b.inputs[0].default_value=(*sky,1);b.inputs[1].default_value=1.
    if not b.outputs[0].links: 
        out=w.node_tree.nodes.new('ShaderNodeOutputWorld');w.node_tree.links.new(b.outputs[0],out.inputs[0])
    return E*sc*math.sin(e)/math.pi+sky
def render(path,extent,px,spp,centre=(0,0)):
    s=bpy.context.scene;c=bpy.data.cameras.new('cam');c.type='ORTHO';c.ortho_scale=extent;c.clip_end=2000;o=bpy.data.objects.new('cam',c);o.location=(*centre,900);s.collection.objects.link(o);s.camera=o
    s.render.engine='CYCLES';y=s.cycles;y.device='CPU';y.samples=spp;y.use_denoising=False;y.max_bounces=5;y.diffuse_bounces=3;y.glossy_bounces=2;y.transmission_bounces=3;y.use_adaptive_sampling=False;y.sample_clamp_indirect=4
    s.render.resolution_x=s.render.resolution_y=px;s.render.resolution_percentage=100;s.render.image_settings.file_format='OPEN_EXR';s.render.image_settings.color_depth='32';s.render.filepath=path;bpy.ops.render.render(write_still=True)
    im=bpy.data.images.load(path);a=np.empty(px*px*im.channels,np.float32);im.pixels.foreach_get(a);bpy.data.images.remove(im);return a.reshape(px,px,-1)[::-1,:,:3].copy()
def sensor(L,E,px=512,haze=(.016,.024,.038),white=.42,black=(.012,.018,.026),gamma=2.0,noise=.0016,mtf=.42,sat=1.12,seed=0):
    """Radiance to reflectance, optics blur, detector sampling, path radiance, noise, display stretch."""
    r=L/E;f=r.shape[0]/px;r=cv2.GaussianBlur(r,(0,0),mtf*f);r=cv2.resize(r,(px,px),interpolation=cv2.INTER_AREA)
    r=r*.93+np.array(haze)+np.random.default_rng(seed).normal(0,noise,r.shape)*np.sqrt(np.maximum(r,.02)/.1)
    r=(r-np.array(black))/(white-np.array(black));g=r.mean(2,keepdims=True);r=g+(r-g)*sat
    return (np.clip(r,0,1)**(1/gamma)*255+.5).astype(np.uint8)

# ---- 0.2: sensor calibrated to real scenes, any frame shape; 0.4: off-nadir view ----
from mathutils import Matrix, Vector
def camera(centre,tilt=0.,towards=0.):
    """Orthographic view. tilt: degrees off nadir, towards: compass bearing of the sensor. Returns image axes."""
    t,p=math.radians(tilt),math.radians(towards);D=Vector((math.sin(t)*math.sin(p),math.sin(t)*math.cos(p),math.cos(t)));X=Vector((0,1,0)).cross(D).normalized();Y=D.cross(X)
    M=Matrix((X,Y,D)).transposed().to_4x4();M.translation=Vector((*centre,0))+D*900;return M,np.array(X),np.array(Y)
def render2(path,gsd,w,h,ss,spp,centre=(0,0),tilt=0.,towards=0.):
    s=bpy.context.scene;c=bpy.data.cameras.new('cam');c.type='ORTHO';c.ortho_scale=gsd*max(w,h);c.clip_end=2500;o=bpy.data.objects.new('cam',c);s.collection.objects.link(o);s.camera=o;M,_,_=camera(centre,tilt,towards);o.matrix_world=M
    s.render.engine='CYCLES';y=s.cycles;y.device='CPU';y.samples=spp;y.use_denoising=False;y.max_bounces=5;y.diffuse_bounces=3;y.glossy_bounces=2;y.transmission_bounces=3;y.use_adaptive_sampling=False;y.sample_clamp_indirect=4
    W,H=int(w*ss),int(h*ss);r=s.render;r.resolution_x,r.resolution_y=W,H;r.resolution_percentage=100;r.image_settings.file_format='OPEN_EXR';r.image_settings.color_depth='32';r.filepath=path;bpy.ops.render.render(write_still=True)
    im=bpy.data.images.load(path);a=np.empty(W*H*im.channels,np.float32);im.pixels.foreach_get(a);bpy.data.images.remove(im);return a.reshape(H,W,-1)[::-1,:,:3].copy()
def complexity():
    """What the scene is made of, counted from the Blender file itself."""
    tri=0;seen=set();inst=0
    for o in bpy.context.scene.objects:
        if o.type!='MESH': continue
        inst+=1;m=o.data;n=len(m.loops)-2*len(m.polygons);tri+=n;seen.add(m.name)
    return dict(objects=inst,meshes=len(seen),triangles=int(tri),stored=int(sum(len(bpy.data.meshes[n].loops)-2*len(bpy.data.meshes[n].polygons) for n in seen)),materials=len([m for m in bpy.data.materials if m.users]))
