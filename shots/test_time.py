import sys,os,time; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib'))
from world import *
reset(); sc=bpy.context.scene; settings(sc,1280,720,64); L=look(sc,el=3.2); M_=poh(); cols=shoots(M_); C=coll('main')
land(C,ROW); grass(C); S_=sea(C); sea_time(S_,20.); trees(C,M_,cols,detail=[0],wind=0.)

cam=camera(sc,75); sc.render.filepath=ROOT+'/tmp/still/t.jpg'; o=bpy.data.objects['sh0']
for k in range(4):
    sc.frame_set(k); o.rotation_euler[0]=.002*k; t1=time.time(); aim(cam,(30,40,26+k*.1),(400,-160,2)); bpy.ops.render.render(write_still=True); print('static GN, moving object',k,round(time.time()-t1,1),flush=True)
sc.render.use_motion_blur=True
for k in range(3):
    sc.frame_set(k+5); o.rotation_euler[0]=.002*k; t1=time.time(); aim(cam,(30,40,26+k*.1),(400,-160,2)); bpy.ops.render.render(write_still=True); print('+ motion blur',k,round(time.time()-t1,1),flush=True)
