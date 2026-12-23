import sys,os,time; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib'))
from bl import *; from mats_poh import *
reset(); sc=bpy.context.scene; settings(sc,1280,720,96); M=poh(); cols=shoots(M); C=coll('main')
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes.clear(); g=G(w.node_tree); sk=g.n('ShaderNodeTexSky',0); sk.k.node.sun_elevation=.35; sk.k.node.sun_rotation=2.2; bg=g.n('ShaderNodeBackground',0,{},Color=sk,Strength=.25); o=g.t.nodes.new('ShaderNodeOutputWorld'); g.t.links.new(bg.k,o.inputs[0])
d=np.load(GEO+'tA_shoots.npz'); npz('tA_wood',M,C); scatter('lv',d['p'],d['n'],d['k'],d['spin'],d['s'],cols,C); far=npz('tB_far',M,C); far.location=(22,14,0)
mesh('gr',[[-90,-90,0],[90,-90,0],[90,90,0],[-90,90,0]],[[0,1,2,3]],c=C)
cam=camera(sc,60); T0=time.time()
P=d['p'];K=d['k']; i=np.where((K==1)&(P[:,2]>3)&(P[:,2]<5)&(P[:,1]<-3))[0][7]; q=P[i]
for n,l,t,f in (('tree',(4,-19,3.2),(2,0,4.2),60),('fl',tuple(q+d['n'][i]*.30+np.array([.02,-.10,.02])),tuple(q+d['n'][i]*.14),50),('mid',tuple(q+np.array([.4,-1.3,.3])),tuple(q),60)):
    cam.data.lens=18/math.tan(math.radians(f/2)); aim(cam,l,t); sc.render.filepath=ROOT+'/tmp/still/'+n+'.jpg'; t1=time.time(); bpy.ops.render.render(write_still=True); print(n,round(time.time()-t1,1),'s')
