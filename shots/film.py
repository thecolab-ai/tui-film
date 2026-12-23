"""blender -b -P shots/film.py -- SHOT FRAMES OUTDIR [scale spp]     FRAMES: a:b:step or a,b,c. Linear EXR per frame, resumable."""
import sys,os,time; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib'))
from world import *; from rig import *; import props
CLK=0.
A=sys.argv[sys.argv.index('--')+1:]; SHOT=A[0]; fr=A[1]; out=A[2] if A[2][0]=='/' else ROOT+'/'+A[2]; scale=int(A[3]) if len(A)>3 else 50; spp=int(A[4]) if len(A)>4 else 48
sh=TR['shot']
if ':' in fr: a,b,s=(fr.split(':')+['1'])[:3]; frames=list(range(int(a or 0),min(int(b or 9999),len(sh)),int(s or 1)))
else: frames=[int(k) for k in fr.split(',')]
frames=[n for n in frames if 'ABCDEF'[sh[n]]==SHOT and TR['lid'][n,1]<.995]; os.makedirs(out,exist_ok=True); todo=[n for n in frames if not os.path.exists(f'{out}/f{n:04d}.exr')]; print('SHOT',SHOT,len(frames),'todo',len(todo),flush=True)
if not todo: sys.exit(0)
t0=time.time(); reset(); sc=bpy.context.scene; settings(sc,1920,1080,spp,scale,exr=True); sc.render.use_motion_blur=True; sc.render.motion_blur_shutter=dict(A=.5,D=.5,F=.5,E=.22).get(SHOT,.27); sc.render.motion_blur_position='CENTER'
LK=dict(A=dict(el=-3.5,az=121,twilight=.11,cloud=.55,base=(.034,.046,.076),warm=(.10,.040,.018),low=1.,cw=(.16,.060,.045),cc=(.030,.036,.062),beta=1/3600.),
 B=dict(air=1.15,dust=.75,el=3.8,az=118.4,sky=1.,cloud=.80,base=(.25,.24,.31),warm=(1.,.42,.16),low=.9,cw=(1.25,.50,.33),cc=(.33,.28,.40),beta=1/3600.),
 D=dict(air=1.1,dust=.75,el=6.4,az=116.2,sky=1.,cloud=.45,base=(.30,.35,.42),warm=(1.,.58,.28),low=1.,cw=(1.1,.62,.38),cc=(.34,.36,.45),beta=1/3600.),
 E=dict(air=1.25,dust=.85,el=4.6,az=117.4,sky=1.,cloud=.6,base=(.27,.30,.37),warm=(1.,.50,.21),low=1.,cw=(1.2,.55,.28),cc=(.30,.31,.41),beta=1/3600.)); LK['C']=LK['B']; LK['F']=dict(LK['E'],el=5.2,az=117.2); LK=LK[SHOT]
import dusk,night; NT=SHOT=='F' and todo[-1]>=dusk.N0 and not os.environ.get('TUI_DAY')      # the new ending
if NT: todo=[n for n in todo if n>=dusk.N0]; night.sky_nodes(sc,**LK)
else: look(sc,**LK)
M_=poh(); cols=shoots(M_); colsT=shoots(tree_mats(M_),'T'); C=coll('main'); R=bird_mats(); E=TR['eye'][:,1]; ef=E[frames]
land(C,ROW); bush(C); gb=dict(A=(-10,46,-60,60),B=(-40,46,-160,40),C=(-40,46,-160,40),D=(-10,46,-70,40),E=(-60,46,-140,150),F=(-10,46,-60,60))[SHOT]; props.build(C,SHOT,M_)
grass(C,mask=props.clear,dens=dict(A=2.,B=3.6,C=3.6,D=1.5,E=2.2,F=2.)[SHOT]*1.6,box=gb,short=(-30,12,-130,40) if SHOT in 'BC' else None)
if SHOT in 'BCE': debris(C)
S_=sea(C,yr=dict(A=(-160,120),B=(-190,60),C=(-190,60),D=(-160,120),E=(-260,170),F=(-160,120))[SHOT],dense=dict(B=.24,C=.24).get(SHOT,.4))
det=list(range(len(ROW)))
import world_row as WR; gz=near_z(); PE=TR['eye'][np.isin(sh,[1,2]) if SHOT in 'BC' else sh==sh[frames[0]]][:,1]; e0=TR['eye'][int(1.3*24)][1] if SHOT in 'AF' else PE[int(.7*24)]; hd=np.radians(-28 if SHOT in 'AF' else -24); f0=np.array([np.cos(hd),np.sin(hd),0]); 
def near_mask(p,wood=False):
    """what to keep of the trees, so the view stays open and nothing sits inside the lens"""
    if SHOT in 'ADF':
        d=p-e0; r=np.linalg.norm(d,axis=1); c=(d@f0)/(r+1e-6); return ~(((c>.72)&(r<9.))|(r<.75)|((c>.30)&(r<1.7)))
    k=np.full(len(p),9.); 
    for q in PE[::2]: k=np.minimum(k,np.linalg.norm(p-q,axis=1)) if len(p)<200000 else k
    return k>(.05 if wood else .19)
import world as WW
def ms(q,i): RR,o,s=WR.place(ROW[i],gz); return near_mask(q['p']*s@RR.T+o)
_sc=WW.scatter
def scatter_masked(nm,P,N,K,spin,scale,cols_,c,wind=0.):
    if nm.startswith('sh'): k=near_mask(np.asarray(P)); P,N,K,spin,scale=P[k],N[k],K[k],spin[k],scale[k]
    return _sc(nm,P,N,K,spin,scale,cols_,c,wind=0.)
WW.scatter=scatter_masked; trees(C,M_,colsT,detail=det)
if SHOT in 'ADF':                                      # cut wood out of the view
    for i in [k for k in det if np.hypot(ROW[k][1]-e0[0],ROW[k][2]-e0[1])<26]:
        o=[x for x in C.objects if x.name.endswith(f'_wood{i}')][0]; me=o.data.copy(); o.data=me; v=np.empty(len(me.vertices)*3,'f4'); me.vertices.foreach_get('co',v); v=v.reshape(-1,3); RR,oo,s=WR.place(ROW[i],gz); k=near_mask(v*s@RR.T+oo); 
        import bmesh; bm=bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm,geom=[bm.verts[j] for j in np.where(~k)[0]],context='VERTS'); bm.to_mesh(me); bm.free()
    q=np.load(GEO+f'bough{SHOT}_shoots.npz'); M2=list(M_); M2[5]=bark('bark2',.0045); W=npz(f'bough{SHOT}_wood',M2,C); SH_=[]
    for j in range(len(q['p'])):                       # every spray on its own, so the breeze can move it
        cl=cols[q['k'][j]].objects; o=bpy.data.objects.new(f'spray{j}',cl[int(np.random.default_rng(j).integers(len(cl)))].data); C.objects.link(o); n=Vector(q['n'][j]); Q=n.to_track_quat('Z','X')@Matrix.Rotation(q['spin'][j],4,'Z').to_quaternion(); o.rotation_mode='QUATERNION'; o.location=q['p'][j]; o.scale=(q['s'][j],)*3; SH_.append((o,Q,j))
    al=np.array([-np.sin(hd),np.cos(hd),0]); P=F_P=np.array(props.PERCH[SHOT]); feet_mesh(R,C,P,al,f0,own=True)
    lin()
    for o,Q,j in SH_:
        g=np.random.default_rng(j+99); f1,f2=g.uniform(.25,.5),g.uniform(1.1,2.2); p1,p2=g.uniform(0,6.28,2); amp=.030
        for n in range((todo[0]-2)//2*2,todo[-1]+4,2):
            t=n/24.; gust=.55+.45*np.sin(t*.55+q['p'][j][1]*1.5); ax=Vector((np.sin(j),np.cos(j),.2)).normalized(); an=amp*gust*(np.sin(6.28*f1*t+p1)+.35*np.sin(6.28*f2*t+p2)); o.rotation_quaternion=Matrix.Rotation(an,4,ax).to_quaternion()@Q; o.keyframe_insert('rotation_quaternion',frame=n)
if SHOT=='D':                                      # pollen and gnats adrift in the low sun
    g=np.random.default_rng(61); m,gg=mat('mote'); gg.haze=False; finish(gg,gg.n('ShaderNodeEmission',0,{},Color=(1.,.72,.36),Strength=4.5)); a=np.linspace(0,np.pi,6); b=np.linspace(0,2*np.pi,9)[:-1]; V=np.array([[np.sin(x)*np.cos(y),np.sin(x)*np.sin(y),np.cos(x)] for x in a for y in b]); F_=[[i*8+j,i*8+(j+1)%8,(i+1)*8+(j+1)%8,(i+1)*8+j] for i in range(5) for j in range(8)]; mm=mesh('mote',V,F_,mats=[m]).data; lin(); lf0=np.array([-f0[1],f0[0],0])
    for i in range(190):
        o=bpy.data.objects.new(f'mote{i}',mm); C.objects.link(o); d=g.uniform(.24,1.8); p0=e0+f0*d+lf0*d*g.uniform(-1.0,1.0)+np.array([0,0,d*g.uniform(-.55,.6)]); v=np.array([-.035,.012,.004])+g.normal(0,.018,3); r=g.uniform(.00022,.00055)*(1 if i%9 else 1.7); o.scale=(r,)*3; w,ph=g.uniform(1.,4.),g.uniform(0,6.28,3); amp=g.uniform(.004,.03); f_=np.arange((todo[0]-2)//2*2,todo[-1]+4,2)
        for n in f_: t=(n-840)/24.; o.location=p0+v*t+amp*np.sin(w*t+ph); o.keyframe_insert('location',frame=int(n))
if SHOT=='A':                                      # the pale of the eastern sky on what is close to the eye
    ld=bpy.data.lights.new('fill','AREA'); ld.size=.9; ld.energy=.45; ld.color=(.62,.74,1.); lo=bpy.data.objects.new('fill',ld); C.objects.link(lo); aim(lo,tuple(e0+f0*.9+np.array([0,0,.75])),tuple(e0-np.array([0,0,.12])))
if NT: night.build(C,e0,hd,S_.ob)
cam=cam_rig(sc,todo); own=Own(R,C,todo,SHOT); oth=Others(R,C,todo,SHOT); NT and night.rim(C); print('built',round(time.time()-t0,1),'s',flush=True)
for n in todo:
    t1=time.time(); sea_time(S_,dict(A=100.,B=67.8+CLK,C=67.8+CLK,D=200.,E=260.,F=300.)[SHOT]+n/24.); ta=time.time(); own.frame(n); oth.frame(n); props.frame(n); NT and night.frame(n); tb=time.time(); sc.frame_set(n); tc=time.time(); sc.render.filepath=f'{out}/.tmp{n:04d}.exr'; bpy.ops.render.render(write_still=True); os.replace(sc.render.filepath,f'{out}/f{n:04d}.exr'); print('frame',n,round(time.time()-t1,1),'sea',round(ta-t1,1),'birds',round(tb-ta,1),'set',round(tc-tb,1),'render',round(time.time()-tc,1),flush=True)
