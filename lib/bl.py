"""Blender helpers: npz -> mesh, small node-graph builder, render settings, materials."""
import bpy, numpy as np, os, math
from mathutils import Matrix, Vector
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..')); GEO=ROOT+'/build/geo/'
def reset(): bpy.ops.wm.read_factory_settings(use_empty=True)
def coll(n,parent=None,hide=False):
    c=bpy.data.collections.get(n) or bpy.data.collections.new(n)
    if not hide and c.name not in (parent or bpy.context.scene.collection).children: (parent or bpy.context.scene.collection).children.link(c)
    return c
def mesh(name,v,f,uv=None,m=None,mats=(),attrs={},smooth=True,c=None):
    me=bpy.data.meshes.new(name); v=np.asarray(v,'f4'); f=np.asarray(f,'i4'); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.ravel())
    n=f.shape[1]; me.loops.add(f.size); me.loops.foreach_set('vertex_index',f.ravel()); me.polygons.add(len(f)); me.polygons.foreach_set('loop_start',np.arange(len(f),dtype='i4')*n); me.polygons.foreach_set('loop_total',np.full(len(f),n,'i4'))
    if m is not None: me.polygons.foreach_set('material_index',np.asarray(m,'i4'))
    me.polygons.foreach_set('use_smooth',np.full(len(f),smooth))
    if uv is not None: l=me.uv_layers.new(name='uv'); l.data.foreach_set('uv',np.asarray(uv,'f4')[f.ravel()].ravel())
    for k,a in attrs.items():
        a=np.asarray(a,'f4'); t='FLOAT' if a.ndim==1 else 'FLOAT_VECTOR'; q=me.attributes.new(k,t,'POINT'); q.data.foreach_set('value' if a.ndim==1 else 'vector',a.ravel())
    for x in mats: me.materials.append(x)
    me.update(); 
    ob=bpy.data.objects.new(name,me)
    if c is not None: c.objects.link(ob)
    return ob
def npz(n,mats,c=None,name=None):
    d=np.load(GEO+n+'.npz'); return mesh(name or n,d['v'],d['f'],d['uv'],d['m'],mats,{'rnd':d['a']},c=c)
class S:                                       # socket wrapper with arithmetic
    def __init__(s,g,k): s.g,s.k=g,k
    def _m(s,op,b=None,c=None): return s.g.math(op,s,b,c)
    def __add__(s,b): return s._m('ADD',b)
    __radd__=__add__
    def __sub__(s,b): return s._m('SUBTRACT',b)
    def __rsub__(s,b): return s.g.math('SUBTRACT',b,s)
    def __mul__(s,b): return s._m('MULTIPLY',b)
    __rmul__=__mul__
    def __truediv__(s,b): return s._m('DIVIDE',b)
    def __rtruediv__(s,b): return s.g.math('DIVIDE',b,s)
    def __pow__(s,b): return s._m('POWER',b)
    def max(s,b): return s._m('MAXIMUM',b)
    def min(s,b): return s._m('MINIMUM',b)
    def abs(s): return s._m('ABSOLUTE')
    def sat(s): return s.max(0.).min(1.)
class G:
    def __init__(s,tree): s.t=tree
    def n(s,typ,out=0,props={},**inp):
        q=s.t.nodes.new(typ)
        for k,v in props.items(): setattr(q,k,v)
        for k,v in inp.items():
            k=int(k[1:]) if k[0]=='_' else k.replace('_',' '); s.put(q.inputs[k],v)
        return q if out is None else S(s,q.outputs[out])
    def put(s,i,v):
        if isinstance(v,S): s.t.links.new(v.k,i)
        elif v is not None:
            if hasattr(i,'default_value') and hasattr(i.default_value,'__len__') and not isinstance(v,str):
                v=tuple(v) if hasattr(v,'__len__') else (v,)*3; n=len(i.default_value); v=(v+(1.,))[:n] if len(v)<n else v[:n]
            i.default_value=v
    def math(s,op,a,b=None,c=None):
        q=s.t.nodes.new('ShaderNodeMath'); q.operation=op
        for i,x in enumerate((a,b,c)):
            if x is not None: s.put(q.inputs[i],x)
        return S(s,q.outputs[0])
    def vm(s,op,a,b=None,sc=None):
        q=s.t.nodes.new('ShaderNodeVectorMath'); q.operation=op; s.put(q.inputs[0],a)
        if b is not None: s.put(q.inputs[1],b)
        if sc is not None: s.put(q.inputs[3],sc)
        return S(s,q.outputs[1 if op in('DOT_PRODUCT','LENGTH','DISTANCE') else 0])
    def attr(s,n,out=2,inst=False): return s.n('ShaderNodeAttribute',out,{'attribute_name':n,'attribute_type':'INSTANCER' if inst else 'GEOMETRY'})
    def noise(s,v,scale,detail=4,rough=.55,dist=0.,out=0,dim='3D',w=None): 
        q=s.n('ShaderNodeTexNoise',None,{'noise_dimensions':dim},Vector=v,Scale=scale,Detail=detail,Roughness=rough,Distortion=dist)
        if w is not None: s.put(q.inputs['W'],w)
        return S(s,q.outputs[out])
    def ss(s,a,b,x,lo=0.,hi=1.): return s.n('ShaderNodeMapRange',0,{'interpolation_type':'SMOOTHSTEP'},Value=x,From_Min=a,From_Max=b,To_Min=lo,To_Max=hi)
    def mix(s,f,a,b,mode='MIX'): 
        q=s.t.nodes.new('ShaderNodeMix'); q.data_type='RGBA'; q.blend_type=mode; q.clamp_factor=True; s.put(q.inputs[0],f); s.put(q.inputs[6],a); s.put(q.inputs[7],b); return S(s,q.outputs[2])
    def ramp(s,f,pts):
        q=s.t.nodes.new('ShaderNodeValToRGB'); e=q.color_ramp.elements
        while len(e)<len(pts): e.new(.5)
        for i,(p,c) in enumerate(pts): e[i].position=p; e[i].color=(*c,1)
        s.put(q.inputs[0],f); return S(s,q.outputs[0])
    def bump(s,h,dist,strength=1.,normal=None): return s.n('ShaderNodeBump',0,{},Height=h,Distance=dist,Strength=strength,**({'Normal':normal} if normal else {}))
    def xyz(s,v): q=s.t.nodes.new('ShaderNodeSeparateXYZ'); s.put(q.inputs[0],v); return [S(s,o) for o in q.outputs]
    def vec(s,x,y,z): return s.n('ShaderNodeCombineXYZ',0,{},X=x,Y=y,Z=z)
    def bsdf(s,**k): return s.n('ShaderNodeBsdfPrincipled',0,{},**k)
    def add(s,a,b): return s.n('ShaderNodeAddShader',0,{},_0=a,_1=b)
    def mixs(s,f,a,b): return s.n('ShaderNodeMixShader',0,{},_0=f,_1=a,_2=b)
    def pos(s): return s.n('ShaderNodeNewGeometry',0)
    def uv(s): return s.n('ShaderNodeUVMap',0,{'uv_map':'uv'})
    def surface(s,x): o=s.t.nodes.new('ShaderNodeOutputMaterial'); s.t.links.new(x.k,o.inputs[0]); return o
HAZE=[None]
def mat(name,haze=True):
    m=bpy.data.materials.new(name); m.use_nodes=True; m.node_tree.nodes.clear(); g=G(m.node_tree); g.m=m; g.haze=haze; return m,g
def finish(g,sh):
    g.m.cycles.emission_sampling='NONE'                     # the air's glow is not a lamp: without this Cycles builds a light tree over every leaf (20 s a frame)
    if g.haze and HAZE[0]: sh=HAZE[0](g,sh)
    return g.surface(sh)
def gpu(sc):
    p=bpy.context.preferences.addons['cycles'].preferences
    try:
        p.compute_device_type='OPTIX'; p.get_devices(); on=[d for d in p.devices if d.type=='OPTIX']
        for d in p.devices: d.use=d.type=='OPTIX'
        if on: sc.cycles.device='GPU'; return True
    except TypeError: pass
    sc.cycles.device='CPU'; return False
def settings(sc,w=1920,h=1080,spp=64,scale=100,exr=False,passes=False):
    sc.render.engine='CYCLES'; gpu(sc); c=sc.cycles; c.samples=spp; c.use_adaptive_sampling=True; c.adaptive_threshold=.015; c.adaptive_min_samples=min(spp,24)
    c.use_denoising=True; c.denoiser='OPENIMAGEDENOISE'; c.denoising_input_passes='RGB_ALBEDO_NORMAL'; c.denoising_prefilter='ACCURATE'
    try: c.denoising_use_gpu=True
    except Exception: pass
    c.max_bounces=7; c.diffuse_bounces=3; c.glossy_bounces=3; c.transmission_bounces=5; c.transparent_max_bounces=12; c.sample_clamp_indirect=6; c.sample_clamp_direct=0; c.caustics_reflective=False; c.caustics_refractive=False; c.blur_glossy=.5; c.use_light_tree=True
    r=sc.render; r.resolution_x,r.resolution_y,r.resolution_percentage=w,h,scale; r.fps=24; r.use_persistent_data=True; r.film_transparent=False; sc.view_settings.view_transform='AgX'; sc.view_settings.look='AgX - Medium High Contrast'; r.use_motion_blur=False
    if exr: sc.view_layers[0].use_pass_z=True; r.image_settings.media_type='MULTI_LAYER_IMAGE'; r.image_settings.file_format='OPEN_EXR_MULTILAYER'; r.image_settings.color_depth='16'; r.image_settings.exr_codec='DWAB'
    else: r.image_settings.file_format='JPEG'; r.image_settings.quality=92
def aim(ob,loc,target,roll=0.):
    loc,target=Vector(loc),Vector(target); q=(target-loc).to_track_quat('-Z','Y'); ob.matrix_world=Matrix.Translation(loc)@q.to_matrix().to_4x4()@Matrix.Rotation(roll,4,'Z')
def camera(sc,fov=80.,name='cam'):
    d=bpy.data.cameras.new(name); d.sensor_width=36; d.lens=18/math.tan(math.radians(fov/2)); d.clip_start=.002; d.clip_end=60000; o=bpy.data.objects.new(name,d); sc.collection.objects.link(o); sc.camera=o; return o
