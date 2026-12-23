import sys,os,time; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib'))
from bl import *; from mats_bird import *; import bird as B
reset(); sc=bpy.context.scene; settings(sc,960,540,96); R=bird_mats(); C=coll('main')
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes.clear(); g=G(w.node_tree); q=g.n('ShaderNodeTexSky',None); q.sun_elevation=.5; q.sun_rotation=-.9; bg=g.n('ShaderNodeBackground',0,{},Color=S(g,q.outputs[0]),Strength=.10); o=g.t.nodes.new('ShaderNodeOutputWorld'); g.t.links.new(bg.k,o.inputs[0])
def put(M,name,loc,rot,pose=None,head=None):
    v,f,uv,c,i,m=M.out(); 
    if head: v=B.turn_head(v,*head)
    a=mesh(name,v,f,uv,m,R,{'col':c,'iri':i},c=C); obs=[a]
    if pose:
        for sd in (1,-1): W=B.Wing(sd,seed=2+sd); P=B.folded(W,sd) if pose.get('fold') else W.pts(**pose); obs.append(mesh(name+'w%d'%sd,P,W.f,W.uv,None,R[:1],{'col':W.col,'iri':W.iri},c=C))
    e=bpy.data.objects.new(name+'e',None); C.objects.link(e)
    for o in obs: o.parent=e
    e.location=loc; e.rotation_euler=rot
    return e
t=time.time(); M=B.body(); B.beak(M,gape=0.); put(M,'a',(0,.16,0),(0,-.75,0),dict(fold=1.,flap=-1.15,twist=0.,root=(.024,.031,.018)),(.4,-.65,0.)); print('body',time.time()-t)
M=B.body(tailspread=.7); B.beak(M,gape=.3); put(M,'b',(.05,-.30,.05),(0,0,0),dict(flap=.35,hand=.15,twist=.1)); put(M,'c',(.05,-.30,.30),(0.9,0,0),dict(flap=-.5,hand=-.15,twist=.1,bend=.1))
M=B.Mesh()
for p,r,m in B.foot(): B.scutes(M,p,r,m) if m==2 else M.add(*B.tube(p,r,8),None,(.01,.01,.01),0,1)
v,f=B.tube(np.array([[0,-.05,-.0105],[0,.05,-.0105]]),.0075,20); M.add(v,f,None,(.1,.07,.05),0,2); put(M,'foot',(.4,.16,0),(0,0,.6))
cam=camera(sc,30); sc.view_settings.exposure=.4
for n,l,t_,f in (('side',(.05,1.0,.06),(0,.16,.0),22),('front',(.6,.55,.12),(.02,.16,.01),20),('head',(.22,.42,.07),(.085,.16,.055),16),('fly',(.6,-1.05,.35),(.05,-.3,.10),26),('top',(-.35,-.3,.75),(.05,-.3,.05),38),('wing',(-.12,-.22,.19),(.10,-.50,.05),50),('foot',(.50,.32,.05),(.4,.16,-.005),14)):
    cam.data.lens=18/math.tan(math.radians(f/2)); aim(cam,l,t_); sc.render.filepath=ROOT+'/tmp/still/b_'+n+'.jpg'; bpy.ops.render.render(write_still=True)
