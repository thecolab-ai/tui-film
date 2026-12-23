import sys,os,time; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib'))
from world import *
A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; pick=A[0].split(',') if A else None
reset(); sc=bpy.context.scene; settings(sc,1280,720,96); L=look(sc,el=3.2); M_=poh(); cols=shoots(M_); C=coll('main')
t=time.time(); land(C,ROW); print('land',time.time()-t); grass(C); print('grass',time.time()-t); S_=sea(C); sea_time(S_,20.); print('sea',time.time()-t); trees(C,M_,cols,detail=[0]); print('trees',time.time()-t)
cam=camera(sc,75); z=near_z(); sc.view_settings.exposure=.6
V={'beach':((46,60,3.2),(66,-40,1.2),75,.6),'vista':((30,40,26),(400,-160,2),75,.3),'perch':((5.5,-1.,9.0),(60,-31,5.5),80,.6),'sand':((44,6,2.1),(60,-14,.6),70,.6),'wide':((-30,110,60),(300,-260,0),75,.3),'back':((60,-60,6),(0,0,5),70,.3)}
for n,(l,tg,f,e) in V.items():
    if pick and n not in pick: continue
    cam.data.lens=18/math.tan(math.radians(f/2)); aim(cam,l,tg); sc.view_settings.exposure=e; sc.render.filepath=ROOT+'/tmp/still/w_'+n+'.jpg'; t1=time.time(); bpy.ops.render.render(write_still=True); print(n,round(time.time()-t1,1),'s')
