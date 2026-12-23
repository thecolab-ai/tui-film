"""Finishing: .venv/bin/python lib/post.py EXRDIR OUTDIR [scale%] [a:b:step]. Linear EXR -> graded PNG with lids, glare, type, grain."""
import sys,os,numpy as np,cv2,OpenEXR,numba as nb
from PIL import Image,ImageDraw,ImageFont
HERE=os.path.dirname(os.path.abspath(__file__)); R=HERE+'/..'; sys.path.insert(0,HERE)
import script as SC, edit as ED
PNG=0 if os.environ.get('PNG') else 100; TR=dict(np.load(R+'/build/track.npz')); LUTF=np.load(R+'/build/agx.npz'); LO,HI=float(LUTF['lo']),float(LUTF['hi']); LUT=LUTF['mhc'].astype('f4'); FPS=24; NF=len(TR['shot'])
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def load(p):
    c=None
    for part in OpenEXR.File(p).parts:
        for k,ch in part.channels.items():
            if 'Combined' in k or 'Combined' in part.name(): return np.nan_to_num(np.asarray(ch.pixels,np.float32)[...,:3],posinf=2000).clip(0,3000)
@nb.njit(fastmath=True,parallel=False)
def tone(c,lut,lo,hi):
    h,w,_=c.shape; o=np.empty_like(c); n=lut.shape[0]-1; f=n/(hi-lo); mn=2.**lo
    for y in range(h):
        for x in range(w):
            q=[0,0,0]; p=[0.,0.,0.]
            for k in range(3): v=(np.log2(max(c[y,x,k],mn))-lo)*f; v=min(max(v,0.),n-1e-3); q[k]=int(v); p[k]=v-q[k]
            for z in range(3):
                s=0.
                for a in range(2):
                    for b in range(2):
                        for d in range(2): s+=lut[q[0]+a,q[1]+b,q[2]+d,z]*(p[0] if a else 1-p[0])*(p[1] if b else 1-p[1])*(p[2] if d else 1-p[2])
                o[y,x,z]=s
    return o
def glare(c,k):
    h,w=c.shape[:2]; s=cv2.resize(c,(w//2,h//2),interpolation=cv2.INTER_AREA); hot=np.minimum(np.maximum(s-3.,0),60); o=0
    for sg,a in ((w/500,.035),(w/130,.035),(w/34,.028),(w/10,.020)): q=cv2.resize(hot,(w//8,h//8),interpolation=cv2.INTER_AREA) if sg>w/60 else hot; g=cv2.GaussianBlur(q,(0,0),sg/2/(4 if sg>w/60 else 1)); o=o+a*cv2.resize(g,(w//2,h//2),interpolation=cv2.INTER_LINEAR)
    soft=cv2.GaussianBlur(cv2.resize(np.minimum(s,8),(w//8,h//8),interpolation=cv2.INTER_AREA),(0,0),w/8/40); return c+k*cv2.resize(o,(w,h),interpolation=cv2.INTER_LINEAR)*np.array([1,.80,.58],'f4')+(.035*k)*(cv2.resize(soft,(w,h),interpolation=cv2.INTER_LINEAR)-np.minimum(c,8)).clip(-.2,None)
def halo(c):
    """the sun itself, before the highlights are rolled off: a wide soft bloom that swallows the disc"""
    h,w=c.shape[:2]; s=cv2.resize(c,(w//4,h//4),interpolation=cv2.INTER_AREA); hot=np.minimum(np.maximum(s-6.,0),90.); o=0
    for sg,a in ((w/300,.040),(w/95,.030),(w/32,.021),(w/11,.017)): o=o+a*cv2.GaussianBlur(hot,(0,0),sg/4)*(sg/4)**.35
    core=cv2.GaussianBlur(np.minimum(np.maximum(s-40.,0),60.),(0,0),w/300/4)*.16       # the disc itself: clipped and hot
    return cv2.resize(o,(w,h),interpolation=cv2.INTER_LINEAR)*np.array([1.,.80,.55],'f4')+cv2.resize(core,(w,h),interpolation=cv2.INTER_LINEAR)*np.array([1.,.95,.84],'f4')
def lids(c,k):
    if k<=0: return c
    h,w=c.shape[:2]; y,x=np.mgrid[0:h,0:w].astype('f4'); u=(x-w/2)/(w/2); o=(1-k)**.8; s=.075*h; mid=h*(.52+.13*k); up=mid-(o*h*.80-s+ -0)*(1-.22*u*u); lo=mid+(o*h*.66-s)*(1-.18*u*u); m=ss(up-s,up+s,y)*(1-ss(lo-s,lo+s,y)); m=(m**1.4)[...,None]; return c*m+(1-m)*np.array([.0042,.0018,.0012],'f4')
_g=np.random.default_rng(5)
def grain(h,w,n):
    g=np.random.default_rng(n); a=g.normal(size=(h,w)).astype('f4'); a=cv2.GaussianBlur(a,(0,0),.6*w/1920+.2); return (a/a.std())[...,None]
def grade(x,shot,k,own):
    l=(x@np.array([.2126,.7152,.0722],'f4'))[...,None]; sat=SC.SAT[shot]; x=l+(x-l)*sat; r_,g_,b_=x[...,0:1],x[...,1:2],x[...,2:3]; x=np.concatenate([r_*(1-.04*k),g_*(1-.40*k),b_+k*(.18*g_+.03*r_)],-1)      # the film curve bends crimson to orange: bend it back, only where the light itself is crimson
    w=np.array(SC.WARM[shot],'f4'); x=x+w*ss(.3,.95,l)+np.array(SC.COOL[shot],'f4')*(1-ss(0,.42,l))
    r_,g_,b_=np.maximum(x[...,0:1],0),np.maximum(x[...,1:2],0),np.maximum(x[...,2:3],0); q=ss(1.50,2.05,r_/(g_+.012))*ss(.10,.24,r_)*own; q=q.astype('f4')      # blossom among leaves, warmed by the grade: back to crimson. Sand and sky (red under 1.4 x green) are left alone
    return np.concatenate([r_*(1-.03*q),g_*(1-.30*q),b_+(np.maximum(g_*.80,b_)-b_)*q],-1)
def dawn(t):
    """the first seconds of flight still carry the pink of the opening"""
    k=float(1-ss(8.4,12.2,t))*(8.35<t<12.3); return np.array([1-.20*k,1-.27*k,1-.10*k],'f4')
def finish(c,n,w,h,text=True,t_out=None):
    t=(n+.5)/FPS; t_out=ED.ED(t) if t_out is None else t_out; shot=int(TR['shot'][n]); lid=float(TR['lid'][n,1])*(0. if n<15 else 1.); lid=ED.LID.get(n,lid)            # frame 0 is the still people see before it plays
    if c is None: c=np.zeros((h,w,3),'f4')
    c=np.maximum(c,0)*np.array(SC.TINT[shot],'f4')*dawn(t)*np.float32(2.**(TR['ev'][n,1]+SC.EV[shot])); own=ss(1.50,2.05,c[...,0:1]/(c[...,1:2]+1e-4)).astype('f4'); own=cv2.GaussianBlur(own[...,0],(0,0),w/1600)[...,None]; glow=halo(c) if shot else 0.; m=c.max(-1,keepdims=True)+1e-6; kn=.62; c=c*np.where(m>kn,kn*(m/kn)**SC.ROLL[shot],m)/m; lm=c.mean(-1,keepdims=True); c=c+glow*(.30+.70*ss(.02,.30,lm)).astype('f4') if shot else c; c=glare(c,SC.GLARE[shot]); y,x=np.mgrid[0:h,0:w].astype('f4'); r=np.hypot((x-w/2)/(w/2),(y-h/2)/(h/2)*.8); c=c*(1-.34*ss(.45,1.35,r))[...,None]
    c=lids(c,lid); mx=c.max(-1,keepdims=True); k=(1-ss(.09,.24,np.maximum(c[...,1:2],c[...,2:3])/(c[...,0:1]+1e-5)))*ss(.004,.03,mx)*(1-ss(.9,1.6,mx)); k=k.astype('f4')
    x=grade(tone(np.ascontiguousarray(c.astype('f4')),LUT,LO,HI),shot,k,own)
    if text: x=SC.type_on(x,t,w,h,t_out)
    l=x.mean(-1,keepdims=True); x=x+grain(h,w,n)*(.0020+.0042*np.sqrt(np.clip(l,0,1))*(1-.7*np.clip(l,0,1))); return (np.clip(x,0,1)*255+.5).astype('u1')
def job(a):
    d,o,m,sc=a; n=int(ED.KEEP[m]); cv2.setNumThreads(1); w,h=1920*sc//100,1080*sc//100; w-=w%2; h-=h%2; p=f'{d}/f{n:04d}.exr'; c=None
    if os.path.exists(p): c=load(p); c=cv2.resize(c,(w,h),interpolation=cv2.INTER_AREA if c.shape[1]>w else cv2.INTER_LINEAR) if c.shape[1]!=w else c
    elif TR['lid'][n,1]<.995: return m,False
    q=f'{o}/p{m:04d}.{"png" if sc>=PNG else "jpg"}'; cv2.imwrite(q,finish(c,n,w,h,True,(m+.5)/FPS)[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2] if sc>=PNG else [cv2.IMWRITE_JPEG_QUALITY,93]); return m,True
if __name__=='__main__':
    from multiprocessing import Pool
    a=sys.argv[1:]; sc=int(a[2]) if len(a)>2 else 100; r=(a[3] if len(a)>3 else ':').split(':'); ids=list(range(int(r[0] or 0),min(int(r[1] or 9999),int((ED.KEEP<ED.NIGHT0).sum())),int(r[2]) if len(r)>2 else 1)); os.makedirs(a[1],exist_ok=True)
    with Pool(int(os.environ.get('PROCS','12'))) as P: res=P.map(job,[(a[0],a[1],n,sc) for n in ids],chunksize=4)
    miss=[n for n,k in res if not k]; print('finished',len(ids)-len(miss),'missing',len(miss),miss[:12])
