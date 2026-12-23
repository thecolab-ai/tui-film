"""The performance. One bake, read by picture, finishing and sound.
python lib/film.py -> build/track.npz (camera at 3 shutter moments, lens, focus, exposure, lids, events) and build/pc2/*.npz (wings, other birds)."""
import numpy as np,os,sys,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from pchip import PI; from scipy.ndimage import gaussian_filter1d as gf; from scipy.spatial import cKDTree
import bird as B, sea as SEA
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); GEO=ROOT+'/build/geo/'
FPS=24; END=57.6 if os.environ.get('TUI_DAY') else 73.7; NF=int(round(END*FPS)); SH=.25; DT=1/240.
# name, start, end (film time), start in the shot's own clock. B and C are one continuous flight, split only for the renderer.
SHOTS=[('A',0.,8.4,0.),('B',8.4,16.,13.2),('C',16.,25.6,20.8),('D',25.6,34.2,31.),('E',34.2,45.2,34.2),('F',45.2,END,51.)]
DAY=bool(os.environ.get('TUI_DAY')); N0=1277 if DAY else 1181                                                     # from here on it goes dark. Up to here nothing may change: frames 0..1180 are rendered and kept
CUT=53.3                                                    # shot F's own clock stood still here in the first film (its last bake ended there)
def fclock(t):
    """film time -> shot F's clock for the new ending: starts from rest at N0"""
    u=t-N0/FPS; return CUT+u-.4*(1-np.exp(-np.clip(u,0,None)/.4))
LOOKUP=fclock(51.45)                                         # the head follows the first rocket up
def shot_at(t): return [q for q in SHOTS if t>=q[1]][-1]
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def mj(x): x=np.clip(x,0,1); return x**3*(10-15*x+6*x*x)
def keys(T,K,sm=0.): o=PI([k[0] for k in K],np.array([k[1] for k in K],float))(T); return gf(o,sm/DT,axis=0,mode='nearest') if sm else o
def sacc(T,K,v0):
    v0=np.asarray(v0,float); o=np.zeros((len(T),)+v0.shape)+v0; p=v0
    for t,v,d in K: e=mj((T-t)/d); v=np.asarray(v,float); o=o+(e[(...,)+(None,)*v0.ndim]*(v-p)); p=v
    return o
def wob(T,f,seed):
    g=np.random.default_rng(seed); return sum(np.sin(2*np.pi*f*k*T+g.uniform(0,6.28))*w for k,w in ((.31,.5),(.73,.45),(1.,.4),(1.63,.25)))
unit=B.unit
_ln=np.load(GEO+'land_near.npz')
def ground(x,y): return SEA.bil(_ln['Z'],float(_ln['xs'][0]),float(_ln['ys'][0]),np.asarray(x,float),np.asarray(y,float),.4)
def look_mat(yaw,pitch,roll):
    """columns: forward, left, up of the head. yaw from east towards north, radians"""
    cy,sy,cp,sp=np.cos(yaw),np.sin(yaw),np.cos(pitch),np.sin(pitch); f=np.stack([cy*cp,sy*cp,sp],-1); l=np.stack([-sy,cy,0*cy],-1); u=np.cross(f,l); c,s=np.cos(roll)[...,None],np.sin(roll)[...,None]; return np.stack([f,l*c+u*s,u*c-l*s],-1)
D=np.radians; Z=np.array([0,0,1.])
PIV=np.array([.046,0,.014]); EYEC=np.array([.0895,0,.0350]); EO=EYEC-PIV                     # eye in the head, from the neck pivot
# ---------------- perches
PA=np.array([5.9,-1.6,float(ground(5.9,-1.6))+5.3])          # A: the singing perch, top of the branch
PD=np.array([4.9,-15.4,float(ground(4.9,-15.4))+4.9])         # D: among the blossom of the next tree
def perched(T,P,heading,bodypitch,crouch):
    """body frame while perched: feet at P, facing heading (radians). returns origin, matrix(fwd,left,up)"""
    R=look_mat(heading,bodypitch,0*T); hip=np.array([-.004,0,-.030]); fw=np.array([np.cos(heading),np.sin(heading),0*heading]).T; o=P+Z*(.052-crouch)[:,None]-(R@hip)-fw*.062; return o,R
def shotA():
    T=np.arange(0,8.6,DT); hd=D(-28)+0*T; t0=7.86; cr=.026*ss(t0-.5,t0-.08,T)-.03*ss(t0,t0+.12,T); bp=D(46)-D(26)*ss(t0-.5,t0-.1,T)+D(1.)*wob(T,.25,1); sg=ss(1.55,1.75,T)*(1-ss(5.4,5.75,T)); bp=bp+D(6)*sg
    o,R=perched(T,PA,hd,bp,cr); o[:,2]+=.0008*np.sin(2*np.pi*1.05*T)
    yaw=sacc(T,[(.50,3,.35),(1.45,-5,.22),(5.78,-20,.17),(6.75,-17,.14),(7.30,-9,.22)],9.); pit=sacc(T,[(.50,-1,.4),(1.45,3,.25),(5.78,0,.2),(7.30,-6,.22),(7.80,5,.18)],-5.); rol=sacc(T,[(.50,2,.4),(1.45,-1,.25),(5.78,6,.17),(6.75,2,.14),(7.30,0,.22)],7.)
    pit=pit+sg*(.02*wob(T,2.6,3)+.42*wob(T,.8,4))+.16*wob(T,1.1,5); yaw=yaw+sg*.16*wob(T,.9,6)+.2*wob(T,.9,7); rol=rol+sg*.25*wob(T,.8,8)+.2*wob(T,.8,9)
    H=look_mat(hd+D(yaw),D(pit),D(rol)); eye=o+(R@PIV)+(H@EO); e=np.clip(T-t0,0,None); v=np.array([np.cos(D(-24))*3.4,np.sin(D(-24))*3.4,1.1]); d=v*e[:,None]-Z*(.5*5*e**2)[:,None]; eye=eye+d; o=o+d
    foc=np.exp(sacc(T,[(.30,np.log(30.),.6),(5.8,np.log(3.3),.28),(7.3,np.log(30.),.3)],np.log(.5)))
    return dict(T=T,eye=eye,H=H,fov=80+0*T,foc=foc,ap=.0013+0*T,ev=keys(T,[(0,3.7),(8.5,3.35)]),lid=keys(T,[(0,.50),(.12,.42),(.30,.60),(.62,0),(8.20,0),(8.36,1),(8.6,1)]),bo=o,bR=R,gape=0*T,air=ss(t0,t0+.08,T),flap=keys(T,[(t0-.12,0),(t0,1),(8.6,1)]),hz=9.5+0*T,brake=0*T+1.)
def path(T,W,sm):
    """waypoints (t,x,y,z) -> smooth position"""
    w=np.array(W,float); p=PI(w[:,0],w[:,1:])(T); return gf(p,sm/DT,axis=0,mode='nearest')
def avoid(P,ids,R0,ROW,lock,it=60):
    """push the flight path away from branches thicker than a finger"""
    import world_row as WR; pts=[];rad=[]
    for i in ids: q,r=WR.nodes(ROW[i],ground); m=r>.016; pts.append(q[m]); rad.append(r[m])
    pts,rad=np.concatenate(pts),np.concatenate(rad); k=cKDTree(pts); P=P.copy(); s=max(1,len(P)//400); Q=P[::s].copy(); lk=lock[::s]
    for _ in range(it):
        d,i=k.query(Q,k=6); v=Q[:,None]-pts[i]; need=np.clip(R0+rad[i]-d,0,None); push=(v/d[...,None]*need[...,None]).sum(1)*.5; Q=Q+gf(push,1.5,axis=0)*lk[:,None]; Q=gf(Q,.8,axis=0,mode='nearest')*lk[:,None]+Q*(1-lk[:,None])
    d,i=k.query(Q); print('closest branch along the path %.3f m'%(d-rad[i]).min()); return PI(np.arange(len(P))[::s],Q)(np.arange(len(P)))
def flight(T,p,yawadd,pitadd,roladd,seed,bank=1.,stab=.75):
    """a flying head: looks along the path a little ahead, keeps level while the body banks"""
    v=np.gradient(p,DT,axis=0); v=gf(v,.06/DT,axis=0); la=int(.16/DT); va=np.concatenate([v[la:],np.repeat(v[-1:],la,0)]); hd=np.unwrap(np.arctan2(va[:,1],va[:,0])); el=np.arctan2(va[:,2],np.hypot(va[:,0],va[:,1])); sp=np.linalg.norm(v,axis=1); tr=gf(np.gradient(np.unwrap(np.arctan2(v[:,1],v[:,0])),DT),.08/DT); bk=-np.arctan(tr*sp/9.81)*bank
    yaw=hd+D(yawadd)+D(.25)*wob(T,1.7,seed); pit=el*.8+D(pitadd)+D(.3)*wob(T,2.1,seed+1); rol=bk*(1-stab)+D(roladd)+D(.4)*wob(T,1.5,seed+2); H=look_mat(yaw,pit,-rol); bR=look_mat(hd,el*.7+D(4),-bk*.9); return H,bR,sp,bk
def flaps(T,sched,hz):
    """wing stroke phase and strength: sched = [(t0,t1,amp)] bursts with glides between"""
    a=np.zeros_like(T)
    for t0,t1,k in sched: a=np.maximum(a,k*ss(t0-.05,t0+.06,T)*(1-ss(t1-.08,t1+.08,T)))
    return a,np.cumsum(hz)*DT*2*np.pi
def shotBC():
    """one take: down the row of trees, out over the dune, turning along the swash, up to a crown in flower"""
    import world_row as WR; T=np.arange(13.1,30.8,DT)
    W=[(13.0,7.8,-2.6,8.6),(13.5,9.6,-5.2,7.3),(14.2,9.2,-10.4,6.4),(14.9,6.6,-15.6,6.5),(15.6,4.0,-20.8,6.7),(16.3,4.4,-26.6,7.0),(17.1,8.6,-32.0,6.9),(17.9,10.6,-38.8,6.6),(18.7,11.6,-45.0,6.4),(19.5,16.5,-50.0,5.6),(20.3,25.5,-50.6,4.0),(21.1,35.5,-50.2,2.3),(21.9,44.0,-52.6,1.05),(22.8,47.6,-59.6,.66),(23.7,45.6,-68.2,.58),(24.7,42.2,-77.0,.56),(25.7,38.4,-85.4,.72),(26.6,34.0,-92.8,1.25),(27.5,28.6,-99.4,2.4),(28.4,21.6,-104.4,4.3),(29.3,14.2,-106.4,6.4),(30.0,9.6,-106.4,7.5),(30.9,7.0,-106.,7.9)]
    p=path(T,W,.18); p=avoid(p,[0,6,7,8,9,10,16],.30,WR.ROW,np.ones(len(T))); p=gf(p,.10/DT,axis=0,mode='nearest')
    yaw=sacc(T,[(14.2,5,.3),(15.4,-3,.3),(16.8,4,.3),(19.0,6,.4),(20.6,-4,.4),(23.2,3,.3),(24.9,-17,.35),(26.2,1,.4)],3.); pit=sacc(T,[(14.3,1,.3),(16.,-2,.3),(18.,2,.4),(20.6,-6,.5),(22.4,-5,.4),(24.9,1,.35),(26.2,-4,.4),(28.,1,.6)],-4.)
    H,bR,sp,bk=flight(T,p,yaw,pit,0*T,20); sch=[(13.0,13.7,1.),(14.3,14.75,.7),(15.6,16.0,.8),(17.0,17.4,.7),(18.2,18.6,.8),(19.6,20.0,.7),(22.4,22.8,.8),(24.2,24.55,.6),(25.7,26.1,.6),(27.1,28.0,.9),(28.6,29.2,.8),(29.6,30.8,1.)]; hz=8.4+0*T; a,ph=flaps(T,sch,hz); eye=p+Z*(a*.010*np.sin(ph+.6))[:,None]; print('BC speed %.1f..%.1f'%(sp.min(),sp.max()))
    lid=keys(T,[(13.1,1),(13.2,1),(13.34,0),(30.22,0),(30.38,1),(30.8,1)]); ev=keys(T,[(13.1,1.05),(17,.95),(20.2,.85),(22,.65),(27,.7),(30.6,.85)])
    return dict(T=T,eye=eye,H=H,fov=86+0*T,foc=8.+0*T,ap=.0012+0*T,ev=ev,lid=lid,bo=eye-np.einsum('nij,j->ni',bR,EYEC),bR=bR,gape=0*T,air=1+0*T,flap=a,hz=hz,ph=ph,brake=ss(28.8,29.8,T))
def shotD():
    T=np.arange(30.9,40.7,DT); hd=D(-24)+0*T; dip=mj((T-32.7)/.5)*(1-mj((T-34.2)/.35)); cr=.018*ss(38.3,38.7,T)-.03*ss(38.86,38.98,T)
    bp=D(38)-D(34)*dip-D(16)*ss(38.3,38.7,T)+D(1.)*wob(T,.3,51); o,R=perched(T,PD,hd,bp,cr+.004*dip); o[:,2]+=.012*np.exp(-np.clip(T-31.,0,None)*3)*np.cos((T-31)*17)+.0008*np.sin(2*np.pi*1.05*T)
    yaw=sacc(T,[(31.75,10,.14),(32.35,2,.14),(34.3,-4,.15),(34.75,-33,.17),(36.3,-30,.14),(38.0,-22,.2),(38.5,0,.2)],-6.)
    pit=sacc(T,[(31.75,-8,.14),(32.35,-26,.2),(34.3,2,.2),(34.75,3,.17),(36.3,1,.14),(38.0,6,.2),(38.5,11,.18)],-3.); rol=sacc(T,[(32.35,5,.2),(34.75,-4,.17),(36.3,5,.15),(38.0,0,.2)],0.)
    q=dip*ss(32.9,33.1,T); pit=pit+q*.55*np.sin(2*np.pi*1.7*T)+.16*wob(T,1.1,55); yaw=yaw+.2*wob(T,.9,57); H=look_mat(hd+D(yaw),D(pit),D(rol)); eye=o+(R@PIV)+(H@EO)
    t0=38.86; e=np.clip(T-t0,0,None); v=np.array([1.9,-1.3,3.2]); eye=eye+(v*e[:,None]); o=o+v*e[:,None]
    foc=np.exp(sacc(T,[(31.8,np.log(.30),.3),(32.4,np.log(.085),.35),(34.35,np.log(.5),.3),(34.8,np.log(.80),.3),(38.5,np.log(8.),.3)],np.log(.6)))
    blift=.0130*ss(32.4,32.9,T)*(1-ss(34.2,34.5,T))
    lid=keys(T,[(30.9,1),(31.0,1),(31.12,0),(39.38,0),(39.54,1),(40.7,1)]); ev=0*T+keys(T,[(30.9,.35),(34,.3),(40,.2)])
    return dict(T=T,eye=eye,H=H,blift=blift,fov=68+0*T,foc=foc,ap=keys(T,[(30.9,.0030),(32.3,.0030),(32.9,.0020),(34.2,.0020),(34.7,.0032),(38.4,.0032),(39,.0020),(40.7,.0020)]),ev=ev,lid=lid,bo=o,bR=R,gape=0*T,air=ss(38.86,38.95,T),flap=keys(T,[(38.75,0),(38.88,1),(40.7,1)]),hz=9.5+0*T,brake=0*T+1.)
def shotE():
    """over the crown, down across the dune and out to sea into the sun, in the middle of everyone"""
    T=np.arange(34.1,45.4,DT); W=[(33.8,-14.5,9.5,11.0),(34.6,-9.0,6.0,12.9),(35.4,-2.8,2.6,13.9),(36.2,4.0,-1.0,13.2),(37.2,13.5,-6.2,10.2),(38.4,25.5,-12.6,6.8),(39.8,39.5,-20.2,5.0),(41.4,55.0,-28.4,4.3),(43.2,71.5,-37.0,4.6),(45.5,92.,-47.6,5.6)]
    p=path(T,W,.30); yaw=sacc(T,[(35.6,-1,.6),(37.6,2,.7),(40.0,0,.8)],3.)+.25*wob(T,.5,72); pit=sacc(T,[(35.5,2,.6),(36.4,3,.6),(38.6,4,.8),(41.,3.5,1.)],-6.)+.12*wob(T,.6,71); H,bR,sp,bk=flight(T,p,yaw,pit,.35*wob(T,.5,73),60); a,ph=flaps(T,[(34.0,35.0,1.),(35.7,36.1,.8),(38.2,38.6,.7),(40.2,40.6,.7),(42.3,42.7,.7)],8.+0*T); eye=p+Z*(a*.012*np.sin(ph+.6))[:,None]; print('E speed %.1f..%.1f'%(sp.min(),sp.max()))
    return dict(T=T,eye=eye,H=H,fov=80+0*T,foc=30.+0*T,ap=.001+0*T,ev=.35+0*T,lid=keys(T,[(34.1,1),(34.2,1),(34.34,0),(45.0,0),(45.16,1),(45.4,1)]),bo=eye-np.einsum('nij,j->ni',bR,EYEC),bR=bR,gape=0*T,air=1-ss(36.6,36.7,T),flap=a,hz=8+0*T,ph=ph,brake=0*T)
def shotF():
    """home again: the first branch, now at sunrise, and not alone"""
    T=np.arange(50.9,78.5,DT); hd=D(-28)+0*T; bp=D(46)+D(1.)*wob(T,.25,81); o,R=perched(T,PA,hd,bp,0*T); o[:,2]+=.0008*np.sin(2*np.pi*1.05*T)+.007*np.exp(-np.clip(T-51.,0,None)*3.2)*np.cos((T-51)*16)
    yaw=sacc(T,[(51.10,0,1.3)],5.)+.18*wob(T,.6,82); pit=sacc(T,[(51.10,1.5,1.2),(LOOKUP,1.5 if DAY else 2.9,1.5)],-1.5)+.14*wob(T,.7,83); rol=sacc(T,[(51.10,0,1.2)],4.)+.18*wob(T,.5,84); H=look_mat(hd+D(yaw),D(pit),D(rol)); eye=o+(R@PIV)+(H@EO)
    lid=keys(T,[(50.9,1),(51.0,1),(51.16,0),(58.1,0)])
    return dict(T=T,eye=eye,H=H,fov=80+0*T,foc=3.2+0*T,ap=.0013+0*T,ev=.3+0*T,lid=lid,bo=o,bR=R,gape=0*T,air=0*T,flap=0*T,hz=8+0*T,brake=0*T,blift=0*T-.02)
# ------------------------------------------------------------------ wings: stroke -> joint angles
from film_pose import pose
def birds(S):
    """the others. fly: follow our own cleared path, ahead in time and off to a side; perch: a pose and head moves"""
    L=[]
    def val(k,T,sm=.6): return keys(T,k,sm) if isinstance(k,(list,tuple)) else k+0*T
    def fly(shot,lead,l,u,t0,t1,seed,side=1,hz=8.6,duty=.55):
        """keeps station on our own cleared path, `lead` seconds ahead, l metres to the left, u up; comes in from `side`"""
        q=S[shot]; T=q['T']; p=gf(q['eye'],.05/DT,axis=0,mode='nearest'); tt=T+val(lead,T); P=np.stack([np.interp(tt,T,p[:,k]) for k in range(3)],1); over=np.clip(tt-T[-1],0,None); v=gf(np.gradient(p,DT,axis=0),.15/DT,axis=0,mode='nearest'); P=P+over[:,None]*v[-1]; V=np.stack([np.interp(tt,T,v[:,k]) for k in range(3)],1); hd=np.unwrap(np.arctan2(V[:,1],V[:,0])); lf=np.stack([-np.sin(hd),np.cos(hd),0*hd],1); come=1-mj((T-t0)/1.5)
        P=P+lf*(val(l,T)+side*7.*come+.13*wob(T,.6,seed))[:,None]+Z*(val(u,T)+1.6*come+.10*wob(T,.7,seed+1))[:,None]; Vt=gf(np.gradient(P,DT,axis=0),.10/DT,axis=0,mode='nearest'); hd=np.unwrap(np.arctan2(Vt[:,1],Vt[:,0])); el=np.arctan2(Vt[:,2],np.hypot(Vt[:,0],Vt[:,1])); g=np.random.default_rng(seed); a=ss(-.2,.2,np.sin(2*np.pi*T*.9*g.uniform(.8,1.2)+g.uniform(0,6))+(duty-.5)*2); ph=(np.cumsum(hz*g.uniform(.93,1.07)+0*T)*DT+g.random())*2*np.pi; tr=gf(np.gradient(hd,DT),.1/DT); P=P+Z*(.012*a*np.sin(ph+.6))[:,None]; R=look_mat(hd+D(13)*wob(T,.30,seed+5),el*.8+D(12),-np.arctan(tr*np.linalg.norm(Vt,axis=1)/9.81)*.7+D(10)*wob(T,.5,seed+2)); L.append(dict(kind='fly',shot=shot,T=T,bo=P,bR=R,ph=ph,amp=a,t0=t0,t1=t1,seed=seed))
    for sh in 'BC':
        fly(sh,[(13,.34),(18,.30),(23,.27),(28,.30),(30.8,.45)],[(13,.45),(18,.3),(21,-.55),(26,-.8),(30.8,-.4)],[(13,-.25),(18,-.05),(22,.15),(30.8,.1)],11.,31.,101)
        fly(sh,[(18,.55),(23,.44),(30.8,.6)],[(18,1.0),(22,.75),(30.8,1.0)],.30,18.3,31.,102,side=1); fly(sh,.60,[(19,-.9),(24,.1),(30.8,.3)],[(19,.6),(24,.72),(30.8,.6)],19.4,31.,103,side=-1); fly(sh,[(22,.8),(30.8,.7)],-1.7,.45,23.4,31.,104,side=-1)
    def perch(shot,P,hd,bp,yaw,pit,rol,gape,seed): L.append(dict(kind='perch',shot=shot,T=S[shot]['T'],P=P,hd=hd,bp=bp,yaw=yaw,pit=pit,rol=rol,gape=gape,seed=seed))
    e=S['A']['eye'][int(1.3/DT)]; h=D(-28); fw,lf=np.array([np.cos(h),np.sin(h),0]),np.array([-np.sin(h),np.cos(h),0]); T=S['A']['T']; sg=ss(5.35,5.5,T)*(1-ss(7.5,7.7,T))
    perch('A',e+fw*2.75-lf*1.90+Z*.03,D(75)+0*T,D(48)+D(10)*sg,sacc(T,[(1.9,22,.15),(3.4,-8,.13),(5.2,18,.15),(6.7,34,.12)],-10.),sacc(T,[(1.9,6,.15),(3.4,0,.15),(5.2,16,.15),(7.6,2,.2)],0.)+sg*2*wob(T,3,7),sacc(T,[(3.4,-8,.13),(6.7,8,.12)],0.),sg*(.5+.5*np.sin(2*np.pi*6*T))*.32,131)
    e=S['D']['eye'][int((31.6-30.9)/DT)]; h=D(-24); fw,lf=np.array([np.cos(h),np.sin(h),0]),np.array([-np.sin(h),np.cos(h),0]); T=S['D']['T']; sg=ss(35.5,35.6,T)*(1-ss(37.0,37.1,T))
    perch('D',e+fw*.505-lf*.700+Z*-.012,D(78)+0*T,D(38)+D(9)*sg-D(26)*mj((T-32.6)/.4)*(1-mj((T-34.3)/.35)),sacc(T,[(32.5,-6,.2),(34.9,-22,.16),(35.42,-36,.12),(36.3,-26,.11),(37.3,-12,.13),(38.25,-30,.14),(39.2,-20,.13)],-14.),D(6)+sacc(T,[(32.5,-36,.25),(34.4,0,.2),(35.42,15,.13),(37.1,2,.15)],0.)+sg*1.6*wob(T,3.2,17),sacc(T,[(34.95,15,.13),(35.42,-3,.12),(37.3,-14,.13),(38.25,5,.14)],0.),sg*np.clip(.5+.6*wob(T,3.,19),0,1)*.50,132)
    e=S['A']['eye'][int(1.3/DT)]; h=D(-28); fw,lf=np.array([np.cos(h),np.sin(h),0]),np.array([-np.sin(h),np.cos(h),0]); T=S['F']['T']; g=np.random.default_rng(300)
    import json; PF=json.load(open(ROOT+'/lib/perches.json')) if os.path.exists(ROOT+'/lib/perches.json') else []
    for i,(f,l,u) in enumerate(PF):
        a0=g.uniform(40,120)*(1 if l<0 else -1)+g.normal(0,14); t=51.; ky=[];kp=[];kr=[]
        while t<58: t+=g.uniform(.5,1.7); ky.append((t,g.normal(0,28),g.uniform(.10,.17))); kp.append((t,g.normal(4,8),.14)); kr.append((t,g.normal(0,7),.14))
        q_=[[k for k in K_ if k[0]<54.6] for K_ in (ky,kp,kr)]; g2=np.random.default_rng(900+i); to=np.clip(-28.-a0+g2.normal(0,16),-68,68); t2=LOOKUP+g2.uniform(-.1,.7)      # settle with the light, then watch the sky, calmly
        q_[0]+=[(54.75+g2.uniform(0,.5),.45*to,.5),(t2,to,.4)]; q_[1]+=[(54.9+g2.uniform(0,.5),2,.5),(t2,g2.uniform(12,20),.45)]; q_[2]+=[(54.9,g2.normal(0,3),.5)]
        while t2<77: t2+=g2.uniform(1.6,3.4); q_[0].append((t2,to+g2.normal(0,9),.22)); q_[1].append((t2,g2.uniform(10,21),.25))
        if i in(5,6): w_=(62. if i==5 else -118.)-a0; w_=float(np.clip((w_+180)%360-180,-75,75)); q_[0]=[k for k in q_[0] if not 61.7<k[0]<63.9]+[(61.9+.35*(i-5),w_,.2),(63.4+.3*(i-5),to,.25)]; q_[0].sort()      # the pair turn to each other for a moment
        t3=LOOKUP+g2.uniform(.2,1.9); up_=D(g2.uniform(8,15))*ss(t3,t3+.55,T)*(1-.6*ss(t3+3.5,t3+5.,T))*(not DAY); ky,kp,kr=(ky,kp,kr) if DAY else q_; s0=51.4+i*.37+g.uniform(0,.5); s1=s0+g.uniform(1.0,2.2); sg=ss(s0,s0+.12,T)*(1-ss(s1,s1+.15,T))*(1-ss(CUT+.1,CUT+.5,T)*(not DAY)); perch('F',e+fw*f+lf*l+Z*u,D(a0)+0*T,D(g.uniform(42,54))+up_+D(9)*sg,sacc(T,ky,0.),sacc(T,kp,3.)+14*sg+sg*1.6*wob(T,3.,i),sacc(T,kr,0.),sg*np.clip(.5+.6*wob(T,3.3,i+40),0,1)*.32,310+i)
    return L
def flock(S,n=92):
    """E: everyone. Each keeps a loose station round us and drifts; they catch us up from behind, a few at first, then dozens. Seven wing beats shared"""
    q=S['E']; T=q['T']; p=gf(q['eye'],.25/DT,axis=0,mode='nearest'); v=gf(np.gradient(p,DT,axis=0),.3/DT,axis=0,mode='nearest'); hd=np.unwrap(np.arctan2(v[:,1],v[:,0])); f=np.stack([np.cos(hd),np.sin(hd),0*hd],1); l=np.stack([-np.sin(hd),np.cos(hd),0*hd],1); g=np.random.default_rng(78); out=[]; sts=[]; cl=np.array([(4.2,1.7,.75),(5.2,-2.6,.55),(7.,3.6,1.5),(7.5,-1.2,1.6),(9.,-5.2,.2),(10.,1.2,2.6),(12.,6.2,.9),(14.,-3.2,3.0),(16.,3.,2.2),(19.,-7.,2.4),(8.5,5.2,-1.5),(9.5,-5.6,-1.8)]); sway=D(9)*wob(T,.22,1500)
    for i in range(n):
        for _ in range(200):
            k=g.integers(len(cl)); d,la,up=cl[k]+g.normal(0,1,3)*[1.5,1.15,.62]*(cl[k][0]/8)**.5; a_,u_=abs(la)/d,up/d
            if 2.3<d<24 and a_<.85 and -.30<u_<.40 and not (a_<.46 and .13<u_<.44) and (abs(la)>.55 or d>6) and all(np.linalg.norm(np.subtract((d,la,up),x))>1.1 for x in sts): break
        sts.append((d,la,up)); tj=33. if i<9 else 34.4+7.2*(i/n)**.70+g.uniform(-.3,.3); back=1-mj((T-tj)/g.uniform(2.0,3.2)); dd=d-(d+5.)*back+d*.10*wob(T,.22,500+i); ll=la*(1+.25*back)+np.sign(la)*.8*back+(.25+.03*d)*wob(T,.30,700+i); uu=up*(1-.4*back)+(.14+.022*d)*wob(T,.36,900+i)
        P=p+f*dd[:,None]+l*ll[:,None]+Z*uu[:,None]; P[:,2]=np.maximum(P[:,2],1.1+.3*g.random()); V=gf(np.gradient(P,DT,axis=0),.10/DT,axis=0,mode='nearest'); h=np.unwrap(np.arctan2(V[:,1],V[:,0])); el=np.arctan2(V[:,2],np.hypot(V[:,0],V[:,1])); R=look_mat(h+D(g.normal(0,7))+.8*sway,el*.8+D(11),sway*1.6-np.clip(gf(np.gradient(h,DT),.1/DT)*.9,-.9,.9)+D(9)*wob(T,.5,1100+i)); out.append(dict(kind='flock',shot='E',T=T,bo=P,bR=R,group=i%7,t0=tj,t1=46.,seed=200+i))
    return out
def bake_birds(S):
    import pickle; O=[]
    for b in birds(S)+flock(S):
        T=b['T']; s=[q for q in SHOTS if q[0]==b['shot']][0]; of=s[3]-s[1]; tc=lambda n,d: (n+.5+d)/FPS+of if s[0]!='F' else (min((n+.5+d)/FPS+of,CUT) if n<N0 else float(fclock((n+.5+d)/FPS))); fr=[n for n in range(NF) if shot_at((n+.5)/FPS)[0]==s[0] and b.get('t0',0)<=tc(n,0)<=b.get('t1',99)]; ix=np.array([[int(np.clip(round((tc(n,d)-T[0])/DT),0,len(T)-1)) for d in (-SH,0,SH)] for n in fr])
        if not len(fr): continue
        o={k:(v[ix] if isinstance(v,np.ndarray) and len(v)==len(T) else v) for k,v in b.items() if k!='T'}; o['fr']=np.array(fr); O.append(o)
    pickle.dump(O,open(ROOT+'/build/birds.pkl','wb')); print('birds',len(O))
def main():
    os.makedirs(ROOT+'/build/pc2',exist_ok=True); S={}
    for k,f in (('A',shotA),('B',shotBC),('D',shotD),('E',shotE),('F',shotF)): q=f(); q.setdefault('ph',np.cumsum(q['hz'])*DT*2*np.pi); S[k]=q
    S['C']=S['B']
    bake_birds(S)
    # beak: opens with the recorded song (amplitude envelope measured from the DOC file)
    env=np.load(ROOT+'/build/song_env.npy') if os.path.exists(ROOT+'/build/song_env.npy') else np.zeros((int(END*240)+99,))
    S['A']['gape']=np.interp(S['A']['T'],np.arange(len(env))/240.,env)*.30
    for q in S.values(): q.setdefault('blift',0*q['T'])
    K=['blift','eye','H','fov','foc','ap','ev','lid','bo','bR','gape','air','flap','ph','brake']; out={k:[] for k in K}; shot=[]
    for n in range(NF):
        t=(n+.5)/FPS; nm=shot_at(t); t=t-nm[1]+nm[3]; q=S[nm[0]]; shot.append('ABCDEF'.index(nm[0]))
        c=[(t+d/FPS if nm[0]!='F' else min(t+d/FPS,CUT) if n<N0 else float(fclock((n+.5+d)/FPS))) for d in (-SH,0,SH)]
        for k in K: out[k].append([q[k][min(len(q['T'])-1,int(round((c_-q['T'][0])/DT)))] for c_ in c])
    out={k:np.array(v).astype('f8') for k,v in out.items()}; out['shot']=np.array(shot)
    e,H=out['eye'],out['H']; a=[np.degrees(np.arccos(np.clip((np.trace(H[i,1].T@H[i+1,1])-1)/2,-1,1))) for i in range(NF-1)]; same=np.diff(out['shot'])==0; a=np.array(a)*same; print('biggest turn per frame',a.max().round(1),'at',a.argmax()/FPS)
    np.savez(ROOT+'/build/track.npz',**out)
    # own wings, world space
    for side in (1,-1):
        w=B.Wing(side,seed=3+side); V=[];fr=[]
        for n in range(NF):
            if out['air'][n,1]<=0: continue
            fr.append(n); V.append([w.pts(**pose(out['ph'][n,k],out['flap'][n,k],0,out['brake'][n,k]))@out['bR'][n,k].T+out['bo'][n,k] for k in range(3)])
        np.savez(ROOT+'/build/pc2/own%d.npz'%side,V=np.array(V,'f4'),fr=np.array(fr),f=w.f,uv=w.uv,col=w.col,iri=w.iri); print('own wing',side,np.shape(V))
if __name__=='__main__': main()
