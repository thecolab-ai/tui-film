"""Inside Blender, for frames from dusk.N0 on: the same sky as world.look(), but every number can move; shells as lamps; fairy lights in the tree; boats at anchor."""
from bl import *; import world as W, dusk as DU, fw, json
H={}                                                           # name -> list of sockets (or ramp elements) to set each frame
def reg(k,q): H.setdefault(k,[]).append(q); return q
def val(g,k): q=g.t.nodes.new('ShaderNodeValue'); reg(k,q.outputs[0]); return S(g,q.outputs[0])
def vec(g,k): q=g.t.nodes.new('ShaderNodeCombineXYZ'); reg(k,q); return S(g,q.outputs[0])
def sky_nodes(sc,cloud=.6,air=1.25,dust=.85,beta=1/3600.,low=1.,cc=None,**_):
    w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes.clear(); g=G(w.node_tree); q=g.n('ShaderNodeTexSky',None); reg('tex',q); q.sun_disc=True; q.sun_size=math.radians(.6); q.air_density=air
    for a in ('aerosol_density','dust_density'):
        if hasattr(q,a): setattr(q,a,dust)
    q.altitude=5; S_=S(g,q.outputs[0]); d=g.n('ShaderNodeTexCoord',0); x,y,z=g.xyz(d); sun=vec(g,'sun'); sunh=vec(g,'sunh'); base,warm,cw,cc=(vec(g,k) for k in ('base','warm','cw','cc'))
    cs=g.vm('DOT_PRODUCT',d,sun).max(0.); hs=g.vm('DOT_PRODUCT',g.vm('NORMALIZE',g.vec(x,y,0.)),sunh); pr=(hs*.5+.5); col=g.vm('SCALE',S_,sc=val(g,'sky'))
    a_=(z/.42).sat(); r=g.mix(g.ss(0.,.10,a_),vec(g,'s0'),vec(g,'s1')); r=g.mix(g.ss(.10,.42,a_),r,vec(g,'s2')); r=g.mix(g.ss(.38,1.,a_),r,vec(g,'s3')); col=g.vm('ADD',col,g.vm('SCALE',r,sc=val(g,'tw')))
    zz=z.max(0.)+.10; p=g.vm('ADD',g.vec(x/zz,y/zz,0.),vec(g,'drift')); wv=g.noise(g.vm('SCALE',p,sc=.5),1.,3,out=1); p2=g.vm('ADD',g.vm('MULTIPLY',g.n('ShaderNodeVectorRotate',0,{'rotation_type':'Z_AXIS'},Vector=p,Angle=.65),(.55,1.7,1.)),g.vm('SCALE',wv,sc=.7)); n=g.noise(p2,1.05,9,.62); n2=g.noise(g.vm('SCALE',p2,sc=.33),1.,3)
    dn=g.ss(.60-cloud*.18,.86-cloud*.12,n+(n2-.5)*.7)*g.ss(-.005,.05,z)*g.ss(.95,.45,z,0.,1.); bar=g.noise(g.vec(g.math('ARCTAN2',y,x)*2.2,z*26.,3.),1.6,7,.58); db=g.ss(.56,.70,bar)*g.ss(.004,.03,z)*g.ss(.19,.07,z)*cloud*1.3*val(g,'bars')
    tw=val(g,'tw'); lit=g.math('MAXIMUM',(pr**3.)*g.ss(.7,.0,z,.0,1.),tw*.75*g.ss(.5,.0,z,.35,1.)); cl=g.mix(lit,cc,cw); cl=g.vm('ADD',cl,g.vm('SCALE',cw,sc=(cs**24.)*1.6)); col=g.mix((dn*.55).sat(),col,cl); col=g.mix((db*.8).sat(),col,g.mix(lit*.75,g.vm('SCALE',cc,sc=.55),cw))
    hz=g.ss(.045,.0,z); hc=g.vm('ADD',base,g.vm('SCALE',warm,sc=((hs.max(0.))**10.)*.55)); col=g.mix(hz*.55,col,hc); gr=g.ss(.0,-.02,z); col=g.mix(gr,col,g.vm('SCALE',base,sc=.35))
    bg=g.n('ShaderNodeBackground',0,{},Color=col,Strength=1.); o=g.t.nodes.new('ShaderNodeOutputWorld'); g.t.links.new(bg.k,o.inputs[0]); w.cycles.sampling_method='MANUAL'; w.cycles.sample_map_resolution=2048
    G_=bpy.data.node_groups.new('haze','ShaderNodeTree'); G_.interface.new_socket('Shader',in_out='INPUT',socket_type='NodeSocketShader'); G_.interface.new_socket('Shader',in_out='OUTPUT',socket_type='NodeSocketShader'); h=G(G_); gi=h.n('NodeGroupInput',0); lpn=h.n('ShaderNodeLightPath',None); cam=S(h,lpn.outputs['Is Camera Ray']); rl=S(h,lpn.outputs['Ray Length'])
    f=cam*(1.-h.math('EXPONENT',(rl*-beta))); inc=h.n('ShaderNodeNewGeometry',4); c=(h.vm('DOT_PRODUCT',inc,h.vm('SCALE',vec(h,'sun'),sc=-1.))).max(0.); e=h.vm('ADD',vec(h,'base'),h.vm('SCALE',vec(h,'warm'),sc=((c**5.)*.30+(c**60.)*.8))); em=h.n('ShaderNodeEmission',0,{},Color=e,Strength=1.); go=h.t.nodes.new('NodeGroupOutput'); h.t.links.new(h.mixs(f,gi,em).k,go.inputs[0])
    def hz_(gg,sh): q=gg.t.nodes.new('ShaderNodeGroup'); q.node_tree=G_; gg.t.links.new(sh.k,q.inputs[0]); return S(gg,q.outputs[0])
    HAZE[0]=hz_; sc.cycles.volume_bounces=0; sc.render.film_transparent=True
def setx(k,v):
    for q in H.get(k,[]):
        if hasattr(q,'inputs'): [setattr(q.inputs[i],'default_value',float(v[i])) for i in range(3)]
        else: q.default_value=float(v)
def sky_at(t):
    az,el=DU.at('az',t),DU.at('el',t); 
    for q in H['tex']: q.sun_elevation=math.radians(el); q.sun_rotation=math.radians(az); q.sun_disc=DU.at('disc',t)>.001; q.sun_intensity=max(DU.at('disc',t),.001)
    setx('sun',DU.sunv(az,el)); setx('sunh',DU.sunv(az,0)); setx('drift',np.array([.8,-.5,0])*DU.at('drift',t)); setx('bars',1-DU.at('tw',t)*.6)
    for k in ('sky','tw','base','warm','cw','cc','s0','s1','s2','s3'): setx(k,DU.at(k,t))
P=[]; FILL=[]; BULB=[]; BOATS=[]
def fairy(C,e,hd):
    """a string of small warm bulbs wound along three of the perches"""
    PF=json.load(open(ROOT+'/lib/perches.json')); q=lambda k: (PF[k][0],PF[k][1],PF[k][2]-.0075); fv,lv=np.array([np.cos(hd),np.sin(hd),0]),np.array([-np.sin(hd),np.cos(hd),0]); Wd=lambda a: e+np.asarray(a)[...,0:1]*fv+np.asarray(a)[...,1:2]*lv+np.asarray(a)[...,2:3]*np.array([0,0,1.]); sit=Wd(np.array(PF,float))
    L=[[(1.6,2.9,-1.1),(1.85,1.9,-.52),q(0),q(1),(2.2,.42,-.185),(2.3,.18,-.11)],[(1.9,-3.2,-1.38),(2.2,-2.2,-.73),q(2),q(3),(2.36,-.86,-.365),(2.42,-.62,-.30)],[(2.7,2.7,-2.0),(3.1,1.7,-1.35),(3.4,.95,-.86),q(6),q(5),(3.3,-.35,-.60)]]
    import props; A=props.Acc(); g=np.random.default_rng(8); B=[]
    for l in L:
        w=Wd(np.array(l,float)); s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(w,axis=0),axis=1))]); u=np.arange(0,s[-1],.012); from pchip import PI; p=PI(s,w)(u); a=u*34+g.uniform(0,6); r=np.interp(u,[0,s[-1]],[.024,.008]); p=p+np.stack([np.cos(a)*r,0*a,np.sin(a)*r],1); A.tube(p,.0011,0,4,False); k=5
        while k<len(p): 
            if np.linalg.norm(sit-p[k],axis=1).min()>.075: B.append(p[k]+[0,0,-.012])
            k+=int(g.uniform(8,13))
    for q_ in B: r=.0064; th=np.linspace(0,np.pi,7); a=np.linspace(0,2*np.pi,9)[:-1]; A.add(np.array([[r*np.sin(x)*np.cos(y),r*np.sin(x)*np.sin(y),1.5*r*np.cos(x)] for x in th for y in a])+q_,[[i*8+j,i*8+(j+1)%8,(i+1)*8+(j+1)%8,(i+1)*8+j] for i in range(6) for j in range(8)],1)
    m,g_=mat('bulb'); g_.haze=False; em=g_.n('ShaderNodeEmission',None,{},Color=(1.,.50,.17)); reg('bulb',em.inputs['Strength']); g_.surface(S(g_,em.outputs[0])); m.cycles.emission_sampling='NONE'; o=A.out('fairy',[props.simple('wire',(.01,.02,.012),.6),m],C); BULB.append(o); print('bulbs',len(B))
    for q_ in B[::3]: ld=bpy.data.lights.new('fl','POINT'); ld.shadow_soft_size=.012; ld.color=(1.,.50,.17); o=bpy.data.objects.new('fl',ld); o.location=q_-np.array([0,0,.02]); o.visible_camera=False; C.objects.link(o); BULB.append(o)
ROUGH=float(os.environ.get('ROUGH_','.10')); LAMP=dict(dry=1.,wet=1.,sheen=.45,rim=float(os.environ.get('RIM','7')))
def rim(C):
    """the birds, once they exist"""
    for o in C.objects:
        if o.type=='MESH' and o.name.startswith(('bird','bw')): RIM.objects.link(o)
    for q in RIM.collection_objects: q.light_linking.link_state='INCLUDE'
    print('birds with a rim',len(RIM.objects))
def build(C,e,hd,sea):
    """sea: the sea object. The shells' reflection is not rendered: lib/water.py works it out from the same stars, with the mask and the slope of the water saved here"""
    g=G(bpy.data.materials['sea'].node_tree); vl=bpy.context.scene.view_layers[0]; a_=vl.aovs.add(); a_.name='sea'; a_.type='COLOR'; q=g.t.nodes.new('ShaderNodeOutputAOV'); q.aov_name='sea'; nx,ny,_=g.xyz(S(g,g.t.nodes.new('ShaderNodeNewGeometry').outputs['Normal'])); g.t.links.new(g.vec(nx,ny,1.).k,q.inputs['Color'])
    for l in list(g.t.links):                                     # a night air on the water: the boats' lights smear down towards us instead of lying in bars
        if l.to_socket.name=='Roughness' and l.to_node.type=='BSDF_PRINCIPLED': a=S(g,l.from_socket); g.t.links.new((a+val(g,'rough')).k,l.to_socket)
    def link(nm,st,obs):
        c=bpy.data.collections.new(nm)
        for o in obs: c.objects.link(o)
        for q in c.collection_objects: q.light_linking.link_state=st
        return c
    ld_=C.objects['near']; global RIM; RIM=link('rim','INCLUDE',[]); LK=dict(dry=link('dry','EXCLUDE',[sea,ld_]),wet=link('wet','INCLUDE',[sea,ld_]),sheen=link('sheen','INCLUDE',[ld_]),rim=RIM)
    fairy(C,e,hd)
    for s in fw.S:                                                # four lamps to a shell. dry: what feathers and leaves see and mirror. wet: plain light on sand and foam. sheen: a weak gleam on the wet sand. rim: a stronger edge on the birds, from a little higher
        for k in LAMP: ld=bpy.data.lights.new('shell','POINT'); ld.shadow_soft_size=s['R']*.42; o=bpy.data.objects.new('shell',ld); o.visible_camera=False; o.visible_glossy=k!='wet'; o.visible_diffuse=k!='sheen'; o.light_linking.receiver_collection=LK[k]; C.objects.link(o); P.append((s,o,k))
    f0=np.array([np.cos(hd),np.sin(hd),0]); l0=np.array([-np.sin(hd),np.cos(hd),0])
    for a,b,c_,g_ in ((1.0,6.6,4.6,.62),(5.2,5.2,3.0,1.),(5.6,-5.6,3.3,1.)):                       # what the lit smoke and the trees around throw back on the near bough
        ld=bpy.data.lights.new('fill','POINT'); ld.shadow_soft_size=1.3; o=bpy.data.objects.new('fill',ld); o.location=tuple(e+f0*a+l0*b+np.array([0,0,c_])); o.visible_camera=False; C.objects.link(o); FILL.append((o,g_))
    for x,d,c in BOAT:                                            # yachts at anchor, watching: only their lights show
        ld=bpy.data.lights.new('boat','POINT'); ld.shadow_soft_size=.6; ld.color=c; o=bpy.data.objects.new('boat',ld); o.location=boat_at(x,d); o.visible_camera=False; C.objects.link(o); BOATS.append(o)
from night_consts import BOAT,boat_at
POWER=1.6e7
def frame(n):
    t=(n+.5)/24.; sky_at(t); nt=DU.at('night',t); setx('rough',ROUGH*nt); f=DU.at('fairy',t); setx('bulb',f*7.)
    for o in BULB: 
        o.hide_render=f<=.002
        if o.type=='LIGHT': o.data.energy=.060*f
    for j,(o,q) in enumerate(zip(BOATS,BOAT)): o.location=tuple(boat_at(q[0]+.12*math.sin(t*.9+j*2),q[1],5.+.5*math.sin(t*1.3+j)))
    for o in BOATS: o.hide_render=f<=.002; o.data.energy=700.*f
    # never hide a lamp: with persistent data the beach keeps the old list of which lamps reach it, and the sand flickers (every fourth frame of one whole render did). Zero power costs nothing
    for s,o,k in P:
        c=fw.lamp(s,t); m=float(c.max()); o.data.energy=POWER*LAMP[k]*m*(m>=1e-4); o.data.color=tuple(float(v) for v in c/max(m,1e-9)); o.location=tuple(s['C']-fw.UP*(fw.fall(s,max(t-s['t'],0))*.6-(130. if k=='rim' else 0.)))
    c=sum(fw.lamp(s,t) for s in fw.S); m=float(c.max())
    for o,g_ in FILL: o.data.energy=820.*g_*m*(m>=1e-4); o.data.color=tuple(float(v) for v in c/max(m,1e-9))
