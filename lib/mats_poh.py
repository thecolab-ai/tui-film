from bl import *
def poh():
    """[leaf, twig, stamen, anther, cup, bark, nectar]"""
    R=[]
    m,g=mat('leaf'); r=g.attr('rnd'); ir=g.n('ShaderNodeObjectInfo',5); uv=g.uv(); u,v,_=g.xyz(uv); back=g.n('ShaderNodeNewGeometry',6)
    mid=((v-.5).abs()*2.); vein=g.n('ShaderNodeTexWave',1,{'wave_type':'BANDS','bands_direction':'X'},Vector=g.vec(u*1.+mid*-.22,0.,0.),Scale=6.5,Distortion=.6,Detail=1.)
    rib=g.ss(.0,.07,mid,1.,0.); pos=g.pos(); blot=g.noise(g.vm('ADD',g.vec(u*3.,v*1.6,0.),g.vm('SCALE',g.vec(1.,1.7,2.3),sc=r*40.)),2.5,3)
    age=(r*.75+ir*.25); top=g.ramp(age,[(0,(.007,.030,.017)),(.45,(.011,.043,.023)),(.8,(.018,.060,.030)),(.985,(.060,.100,.032)),(1,(.20,.14,.035))]); top=g.mix(g.ss(.55,.75,blot)*.35,top,(.075,.085,.025)); top=g.mix(rib*.45,top,(.10,.13,.05))
    und=g.mix(rib*.5,g.mix(blot,(.12,.155,.13),(.20,.235,.20)),(.42,.42,.28)); b=g.bump(vein*.10+rib*-1.3+blot*1.0+g.noise(uv,60.,3)*.25,.0005,.45)
    A=g.bsdf(Base_Color=top,Roughness=g.math('ADD',.30,blot*.22),Normal=b,Specular_IOR_Level=.22,Coat_Weight=.0); B=g.bsdf(Base_Color=und,Roughness=.85,Sheen_Weight=.35,Sheen_Roughness=.5,Normal=b,Specular_IOR_Level=.2)
    t=g.n('ShaderNodeBsdfTranslucent',0,{},Color=g.mix(rib*.6,(.045,.12,.020),(.012,.03,.006))); finish(g,g.mixs(.16,g.mixs(back,A,B),t)); R.append(m)
    m,g=mat('twig'); p=g.pos(); n=g.noise(p,260.,4); c=g.mix(n,(.060,.040,.028),(.17,.13,.10)); finish(g,g.bsdf(Base_Color=c,Roughness=.8,Normal=g.bump(n,.0008,.6))); R.append(m)
    m,g=mat('stamen'); r=g.attr('rnd'); ir=g.n('ShaderNodeObjectInfo',5); c=g.ramp((r*.6+ir*.4),[(0,(.30,.001,.045)),(.5,(.48,.002,.075)),(1,(.60,.005,.10))]); finish(g,g.mixs(.45,g.bsdf(Base_Color=c,Roughness=.5,Specular_IOR_Level=.12),g.n('ShaderNodeBsdfTranslucent',0,{},Color=g.mix(.6,c,(.72,.002,.11))))); R.append(m)
    m,g=mat('anther'); r=g.attr('rnd'); finish(g,g.bsdf(Base_Color=g.mix(r,(.26,.09,.025),(.50,.27,.06)),Roughness=.7)); R.append(m)
    m,g=mat('cup'); r=g.attr('rnd'); n=g.noise(g.pos(),900.,2); finish(g,g.bsdf(Base_Color=g.mix(n,(.26,.28,.18),(.46,.47,.35)),Roughness=.9,Sheen_Weight=.4,Normal=g.bump(n,.0004,.5))); R.append(m)
    R.append(bark())
    m,g=mat('nectar'); finish(g,g.bsdf(Base_Color=(.10,.16,.03),Roughness=.12,Specular_IOR_Level=.6)); R.append(m)
    return R
def bark(name='bark',dist=.022):
    R=[]
    m,g=mat(name); co=g.n('ShaderNodeTexCoord',3); uv=g.uv(); u,v,_=g.xyz(uv); x,y,z=g.xyz(co)
    fz=1. if name=='bark' else 3.4; st=g.vm('MULTIPLY',co,(1.,1.,.32) if name=='bark' else (fz,fz,fz*.9)); w=g.noise(co,1.6,3); a=g.noise(st,16.,8,.62,.5); f=g.n('ShaderNodeTexVoronoi',0,{'feature':'DISTANCE_TO_EDGE'},Vector=g.vm('ADD',st,g.vm('SCALE',g.noise(co,7.,3,out=1),sc=.10)),Scale=19.); cr=g.ss(.0,.10,f)
    if name!='bark': st=g.vec(g.math('COSINE',u*6.283)*1.,g.math('SINE',u*6.283)*1.,v*9.); a=g.noise(st,2.2,8,.7,.6); cr=g.ss(.30,.46,g.noise(g.vec(g.math('COSINE',u*6.283),g.math('SINE',u*6.283),v*4.),3.6,6,.72)); w=g.noise(g.vec(0.,0.,v*1.),7.,3)
    fine=g.noise(co,140.,5,.65); h=cr*.7+a*.9+fine*.16; c=g.ramp(a*.62+w*.38,[(.25,(.050,.038,.030)),(.45,(.13,.105,.085)),(.62,(.22,.19,.16)),(.8,(.34,.315,.275))]); c=g.mix(cr,g.vm('SCALE',c,sc=.58),c); li=g.noise(co,5. if name=='bark' else 38.,6,.7); c=g.mix(g.ss(.60,.68,li)*.75,c,(.40,.43,.34)); c=g.mix(g.ss(.69,.74,g.noise(co,9.,5,.7))*.6,c,(.36,.25,.05)); c=g.mix(fine,g.vm('SCALE',c,sc=.75),g.vm('SCALE',c,sc=1.2))
    finish(g,g.bsdf(Base_Color=c,Roughness=.9,Specular_IOR_Level=.25,Normal=g.bump(g.noise(st,70.,5,.7),.004*min(1.,dist/.022*2),.8,g.bump(h,dist,.9)))); R.append(m)
    return R[0]
KIND=[('leaf',6),('flower',7),('half',3),('bud',3)]
def tree_mats(M):
    """for whole trees: at that size the gold tips and pale cups only muddy the crimson"""
    m,g=mat('cupT'); finish(g,g.bsdf(Base_Color=(.05,.045,.03),Roughness=.9)); n,g=mat('stamT'); r=g.attr('rnd'); ir=g.n('ShaderNodeObjectInfo',5); c=g.ramp((r*.6+ir*.4),[(0,(.26,.001,.055)),(.5,(.44,.002,.095)),(1,(.56,.004,.13))]); finish(g,g.mixs(.45,g.bsdf(Base_Color=c,Roughness=.7,Specular_IOR_Level=.05),g.n('ShaderNodeBsdfTranslucent',0,{},Color=(.70,.002,.13)))); return [M[0],M[1],n,n,m]+list(M[5:])
def shoots(mats,T=''):
    """Hidden collection per kind with the detailed shoots."""
    out=[]
    for k,n in KIND:
        c=bpy.data.collections.new('sh'+T+'_'+k); [npz(f'shoot{T}_{k}{j}',mats,c) for j in range(n)]; out.append(c)
    return out
def scatter(name,P,N,K,spin,scale,cols,c,wind=.05):
    """Instances of shoots on points, slowly stirred by the wind."""
    from mathutils import Quaternion
    P=np.asarray(P,'f4'); me=bpy.data.meshes.new(name); me.vertices.add(len(P)); me.vertices.foreach_set('co',P.ravel())
    N=np.asarray(N,float); N=N/np.linalg.norm(N,axis=1,keepdims=True); a=me.attributes.new('dir','FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',N.astype('f4').ravel())
    for n,v in (('spin',spin),('sc',scale)): a=me.attributes.new(n,'FLOAT','POINT'); a.data.foreach_set('value',np.asarray(v,'f4'))
    a=me.attributes.new('kind','INT','POINT'); a.data.foreach_set('value',np.asarray(K,'i4')); a=me.attributes.new('pick','INT','POINT'); a.data.foreach_set('value',np.random.default_rng(5).integers(0,1000,len(P)).astype('i4'))
    ob=bpy.data.objects.new(name,me); c.objects.link(ob); t=bpy.data.node_groups.new(name,'GeometryNodeTree'); t.interface.new_socket('G',in_out='INPUT',socket_type='NodeSocketGeometry'); t.interface.new_socket('G',in_out='OUTPUT',socket_type='NodeSocketGeometry'); g=G(t)
    gi=g.n('NodeGroupInput',0); at=lambda n,ty,o=0: g.n('GeometryNodeInputNamedAttribute',o,{'data_type':ty},Name=n)
    d=at('dir','FLOAT_VECTOR'); sp=at('spin','FLOAT'); sc=at('sc','FLOAT'); kd=at('kind','INT'); pk=at('pick','INT'); tm=g.n('GeometryNodeInputSceneTime',0); p=g.n('GeometryNodeInputPosition',0)
    if wind:
        gust=g.noise(g.vm('ADD',g.vm('SCALE',p,sc=.35),g.vec(tm*-.45,tm*.18,0.)),1.,2,out=1); fl=g.noise(g.vm('ADD',g.vm('SCALE',p,sc=6.),g.vec(tm*1.1,0.,tm*.9)),1.,1,out=1)
        d=g.vm('ADD',d,g.vm('ADD',g.vm('SCALE',g.vm('SUBTRACT',gust,(.5,.5,.5)),sc=wind*3.),g.vm('SCALE',g.vm('SUBTRACT',fl,(.5,.5,.5)),sc=wind*1.6)))
    r=g.n('FunctionNodeAlignRotationToVector',0,{'axis':'Z'},Vector=d); r=g.n('FunctionNodeRotateRotation',0,{'rotation_space':'LOCAL'},Rotation=r,Rotate_By=g.n('FunctionNodeAxisAngleToRotation',0,{},Axis=(0,0,1),Angle=sp)); J=g.t.nodes.new('GeometryNodeJoinGeometry')
    for k,cl in enumerate(cols):
        ci=g.n('GeometryNodeCollectionInfo',0,{},_0=cl,_1=True,_2=True); cmp=g.n('FunctionNodeCompare',0,{'data_type':'INT','operation':'EQUAL'}); 
        for i in cmp.k.node.inputs:
            if i.name=='A' and i.type=='INT': g.put(i,kd)
            if i.name=='B' and i.type=='INT': i.default_value=k
        ip=g.n('GeometryNodeInstanceOnPoints',0,{},Points=gi,Selection=cmp,Instance=ci,Pick_Instance=True,Instance_Index=pk,Rotation=r,Scale=sc); g.t.links.new(ip.k,J.inputs[0])
    o=g.t.nodes.new('NodeGroupOutput'); g.t.links.new(J.outputs[0],o.inputs[0]); mo=ob.modifiers.new('s','NODES'); mo.node_group=t; return ob
