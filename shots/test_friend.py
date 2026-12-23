import sys,os,time; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib'))
from world import *; from rig import *
A=sys.argv[sys.argv.index('--')+1:]; reset(); sc=bpy.context.scene; settings(sc,960,540,int(A[1])); C=coll('main'); LK=dict(air=1.5,dust=1.15,el=6.,az=116.2,sky=1.,cloud=.45,base=(.30,.35,.42),warm=(1.,.58,.28),low=1.,cw=(1.1,.62,.38),cc=(.34,.36,.45),beta=1/9000.); look(sc,**LK); R=bird_mats(); M_=poh(); cols=shoots(M_); npz('boughD_wood',M_,C); q=np.load(GEO+'boughD_shoots.npz')
for j in range(len(q['p'])):
    cl=cols[q['k'][j]].objects; o=bpy.data.objects.new(f's{j}',cl[j%len(cl)].data); C.objects.link(o); Q=Vector(q['n'][j]).to_track_quat('Z','X')@Matrix.Rotation(q['spin'][j],4,'Z').to_quaternion(); o.rotation_mode='QUATERNION'; o.rotation_quaternion=Q; o.location=q['p'][j]; o.scale=(q['s'][j],)*3
fr=[int(k) for k in A[0].split(',')]; oth=Others(R,C,fr,'D'); cam=camera(sc,24); b=[b for b in pickle.load(open(ROOT+'/build/birds.pkl','rb')) if b['shot']=='D'][0]; P=np.array(b['P']); sc.view_settings.exposure=-.5
mesh('g',np.array([[-60,-60,0],[60,-60,0],[60,60,0],[-60,60,0]],float),[[0,1,2,3]],mats=[mat('gg')[0]],c=C)
for n in fr:
    oth.frame(n); aim(cam,TR['eye'][n,1],P+[0,0,.105]); sc.render.filepath=f'{ROOT}/tmp/friend_{n}.jpg'; bpy.ops.render.render(write_still=True)
