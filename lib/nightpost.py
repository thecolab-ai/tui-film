"""Finishing for the new ending (source frames dusk.N0 on): foreground over sky over stars, smoke and sparks, one exposure that opens as it darkens, then the film's own curve, grade, type and grain.
.venv/bin/python lib/nightpost.py FGDIR SKYDIR OUTDIR scale a:b[:step] | n,n,n [names from]"""
import sys,os,numpy as np,cv2,OpenEXR
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import post,script as SC,dusk as DU,fw,fwdraw as FD,water as WA
TR=post.TR; PNG=post.PNG; ss=post.ss; FPS=24
def load4(p):
    c=z=e=None
    for part in OpenEXR.File(p).parts:
        for k,ch in part.channels.items():
            a=np.asarray(ch.pixels,np.float32)
            if 'Combined' in k or 'Combined' in part.name(): c=np.nan_to_num(a,posinf=2000).clip(0,3000)
            elif 'sea' in k or 'sea' in part.name(): e=np.nan_to_num(a[...,:3])
            elif 'Depth' in k or 'Depth' in part.name() or k.endswith('Z'): z=a if a.ndim==2 else a[...,0]
    return c,z,e                                             # e: slope of the water (x,y) and how much of the pixel is water
_s={}; WKW={}
def starfield(eye,H,fov,w,h,t):
    if 'st' not in _s:
        g=np.random.default_rng(77); n=2600; a=fw.HD+g.uniform(-1.0,1.0,n); e=np.arcsin(g.uniform(.0,.62,n)); m=g.pareto(1.25,n)+1; m=np.minimum(m,38.); k=g.random(n)[:,None]; c=(1-k)*np.array([.75,.86,1.])+k*np.array([1.,.88,.74]); _s['st']=(np.stack([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)],1),m*ss(.0,.16,e),c)
    d,m,c=_s['st']; B=np.zeros((h,w,3),'f4'); x,y,z,f=FD.project(eye+d*9000,eye,H,fov,w,h); k=w/1920.; tw=1+.18*np.sin(t*7+np.arange(len(m))*2.4); FD.splat(B,x.astype('f4'),y.astype('f4'),np.full(len(m),max(.42,.62*k),'f4'),(c*(m*tw*.042*k*k)[:,None]).astype('f4')); return B
def bloom(c):
    """glow of small hot things: tight, medium and very wide, never coloured differently from the light itself"""
    h,w=c.shape[:2]; o=np.zeros_like(c); hot=np.minimum(np.maximum(c-.10,0),14.); q=cv2.resize(hot,(w//2,h//2),interpolation=cv2.INTER_AREA)
    for sg,a in ((w/900,.10),(w/260,.055)): o+=a*cv2.resize(cv2.GaussianBlur(q,(0,0),sg/2),(w,h),interpolation=cv2.INTER_LINEAR)
    q=cv2.resize(hot,(w//8,h//8),interpolation=cv2.INTER_AREA)
    for sg,a in ((w/70,.040),(w/22,.026),(w/8,.016)): o+=a*cv2.resize(cv2.GaussianBlur(q,(0,0),sg/8),(w,h),interpolation=cv2.INTER_CUBIC)
    return o
def horizon(H,fov,w,h):
    """the row of the horizon in every column"""
    f=w/2/np.tan(np.radians(fov/2)); a=-(np.arange(w)+.5-w/2)/f; return (h/2+f*(H[2,0]+H[2,1]*a)/H[2,2]).astype('f4')
def air(t,eye,H,fov,w,h):
    """the air itself lights up with every shell, as it does in every real film of a display: haze round the burst, and a low bank of old smoke over the water by the barge that thickens as the show goes on. Returns light (h,w,3) above the horizon, mirrored softly below it"""
    L=[(q,fw.lamp(q,t)) for q in fw.S]; L=[(q,l) for q,l in L if l.max()>2e-3]
    if not L: return None
    W,Q=480,270; f=W/2/np.tan(np.radians(fov/2)); hz=horizon(H,fov,W,Q)[None]; yy,xx=np.mgrid[0:Q,0:W].astype('f4'); dn=yy+.5-hz; y_=np.where(dn>0,hz-dn*1.05,yy).astype('f4'); up=hz-y_; bx=float(FD.project(fw.BARGE[None],eye,H,fov,W,Q)[0][0]); of=((-fw.WIND@H[:,1])*(t-50.)*f/fw.DIST)
    n=FD.fbm(270,960,11,6,3); mx=(xx-bx-of*.8+200+W*.49).astype('f4'); my=((y_-hz)*2.1+314+(t-50)*.6).astype('f4'); nz=cv2.remap(n,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); th=.30+.70*float(ss(53.0,62.,t)); hump=1+.55*np.clip(nz,-1.2,1.8); bank=np.exp(-np.maximum(up,0)/(17*hump.clip(.35)))*np.exp(-((xx-bx-of*.5)/(W*.30))**2)*np.clip(.62+.42*nz,.05,2)*th; o=np.zeros((Q,W,3),'f4')
    for q,l in L:
        x,y,_,_=FD.project((q['C']-fw.UP*fw.fall(q,max(t-q['t'],0))*.4)[None],eye,H,fov,W,Q); r=q['R']/fw.DIST*f; d2=(xx-x[0])**2+(y_-y[0])**2; o+=l.astype('f4')*((AIR[0]*np.exp(-d2/(1.55*r)**2)+AIR[1]*np.exp(-d2/(3.6*r)**2))*np.clip(1+.22*nz,.4,1.6)+AIR[2]*bank*np.exp(-((xx-x[0])/(W*.24))**2))[...,None]
    for q in fw.S:                                            # the flash of a break, for an instant, on the air all round it
        age=t-q['t']
        if 0<=age<.7: x,y,_,_=FD.project(q['C'][None],eye,H,fov,W,Q); r=q['R']/fw.DIST*f; d1=np.hypot(xx-x[0],y_-y[0])/r; wm=.85*np.exp(-age/.10); o+=((np.array([1.,.90,.78])*wm+q['head']*(1-wm))*np.exp(-age/.12)*(1.5 if q['i']==0 else .8)).astype('f4')*((.30*np.exp(-d1/.17)+.052*np.exp(-d1/.62)+.013*np.exp(-d1/2.4))*np.clip(1+.16*nz,.6,1.5))[...,None]
    o*=np.where(dn>0,.42,1.)[...,None]; return cv2.resize(o,(w,h),interpolation=cv2.INTER_CUBIC).clip(0)
AIR=(.024,.0095,.115)
def deep(L,lim,p):
    """smoke takes a shell's light and keeps its colour: it soon stops getting brighter, and goes deeper instead of paler"""
    m=L.max(-1,keepdims=True)+1e-6; return ((L/m)**p*(m/(1+m/lim))).astype('f4')
def streak(c,z,wat,X,keep,hy,w,h,R=40):
    """a yacht's light lying on the water and the wet sand: whatever is brighter there than the same wave to either side is turned down to `keep` (0 = gone). Waves run at a slant, so "the same wave" is looked up along the line to the point where they all meet the horizon"""
    k=w/1920.; x0,x1=int(X-(R+12)*k),int(X+(R+12)*k); y0=int(hy[int(np.clip(X,0,w-1))])+int(5*k)
    if x0<int(130*k) or x1>w-int(130*k): return c
    yy=np.arange(h)[:,None]; far=(cv2.erode((z>5).astype('u1'),np.ones((max(1,int(5*k))|1,)*2,'u1'))>0)
    def shore(a,b): q=(wat[:,a:b]>.5)&(z[:,a:b]>5)&(yy<.79*h); v=np.where(q.any(0),h-1-np.argmax(q[::-1],0),0); v=v[v>.62*h]; return float(np.median(v)) if len(v)>4 else None
    L,Q=shore(max(0,x0-int(170*k)),x0-int(20*k)),shore(x1+int(20*k),min(w,x1+int(170*k)))
    if L is None or Q is None: L=Q=.72*h
    e=(L+Q)/2; sl=(Q-L)/((x1-x0)+190*k); y1=min(h,int(e+46*k)); X_,Y_=np.meshgrid(np.arange(x0,x1,dtype='f4'),np.arange(y0,y1,dtype='f4')); g=sl*np.clip((Y_-y0)/(e-y0),0,1.15); V,M=[],[]
    for o in (-116,-103,-90,-77,-64,64,77,90,103,116):
        mx,my=(X_+o*k).astype('f4'),(Y_+g*o*k).astype('f4'); V.append(cv2.remap(c,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)); M.append(cv2.remap(far.astype('f4'),mx,my,cv2.INTER_LINEAR,borderValue=0)>.99)
    V=np.where(np.array(M)[...,None],np.array(V),np.nan); n=np.array(M).sum(0)
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore',RuntimeWarning); bg=np.nan_to_num(np.nanmedian(V,0)); hi=np.nan_to_num(np.nanpercentile(V,80,axis=0))
    q=c[y0:y1,x0:x1]; F=(np.clip(((R+12)*k-np.abs(X_+.5-X))/(12*k),0,1)*(n>=3)*(z[y0:y1,x0:x1]>5))[...,None]; new=np.where(q>hi,bg+(hi-bg)*.5+(q-hi)*keep,q); c=c.copy(); c[y0:y1,x0:x1]=q*(1-F)+new*F; return c
BIB=((7.44,-4.55,8.50,.050),(6.80,-3.55,8.28,.052),(7.32,-3.945,8.005,.050),(7.46,-3.69,8.03,.050))      # where the lamps strike four breasts, and how wide
def bibs(fg,a,z,k_,eye,H,fov,w,h):
    """a tūī is pale at the throat, not down the front: breast feathers that catch a shell full on are held back and kept teal"""
    x,y,zz,f=FD.project(np.array([b[:3] for b in BIB]),eye,H,fov,w,h); fg=fg.copy()
    for i,b in enumerate(BIB):
        R=b[3]/zz[i]*f; x0,x1,y0,y1=int(max(0,x[i]-R*1.5)),int(min(w,x[i]+R*1.5)),int(max(0,y[i]-R*1.5)),int(min(h,y[i]+R*1.5))
        if x1-x0<4 or y1-y0<4: continue
        q=fg[y0:y1,x0:x1]; yy,xx=np.mgrid[y0:y1,x0:x1].astype('f4'); m=(1-ss(.80,1.35,np.hypot(xx+.5-x[i],yy+.5-y[i])/R))*np.minimum(1.,1.35*cv2.GaussianBlur((np.abs(z[y0:y1,x0:x1]-zz[i])<.30).astype('f4'),(0,0),.9)); L=(q@np.array([.2126,.7152,.0722],'f4')).astype('f4'); L=cv2.GaussianBlur(cv2.dilate(L,np.ones((5,5),'u1')),(0,0),1.2); u=cv2.GaussianBlur(q,(0,0),2.); pale=np.maximum(ss(.24,.46,u.min(-1)/(u.max(-1)+1e-6)),ss(1.15,1.7,u[...,2]/(u[...,0]+1e-6)))*.5+.5      # from the neighbourhood, so no bright rim is left at the edge
        L0=.018; g=np.where(L>L0,(L/L0+1e-9)**-.78,1.); g=1-(1-g)*m*pale*k_; fg[y0:y1,x0:x1]=q*(g[...,None]*(1-(1-g[...,None])*np.array([.30,.0,-.04],'f4')))
    return fg
def haze_sun(c,a,t,n,eye,H,fov,w,h):
    """the renderer keeps the disc pure white until the frame it drops it. Paint it out and draw one that yellows, dulls and is lost in the haze over a second"""
    B=float(ss(1186,1198,n)); A=11.*np.exp(-float(np.clip(n-1189,0,None))*.090)*float(1-ss(1204,1219,n))
    if B<=0 or n>1219: return c
    k=w/1920.; x,y,_,_=FD.project((eye+DU.sunv(DU.at('az',t),DU.at('el',t))*9000)[None],eye,H,fov,w,h); X,Y=float(x[0]),float(y[0]); R=int(64*k); x0,x1,y0,y1=max(0,int(X)-R),min(w,int(X)+R),max(0,int(Y)-R),min(h,int(Y)+R); q=c[y0:y1,x0:x1]; yy,xx=np.mgrid[y0:y1,x0:x1].astype('f4'); r=np.hypot(xx+.5-X,yy+.5-Y)/k
    ok=((r>21)&(a[y0:y1,x0:x1,0]<.02)).astype('f4'); g=lambda v: cv2.GaussianBlur(v,(0,0),9*k); bg=np.stack([g(q[...,j]*ok) for j in range(3)],-1)/(g(ok)[...,None]+1e-4); warm=np.array([1.,.88-.36*min(1,(n-1187)/26.),.66-.60*min(1,(n-1187)/26.)],'f4')
    prof=(1-ss(4.6,10.4,r))+.16*np.exp(-(r/15)**2); new=bg*(1+A*prof[...,None]*warm); m=((1-ss(19,25,r))*B)[...,None]*(1-a[y0:y1,x0:x1]); c=c.copy(); c[y0:y1,x0:x1]=q*(1-m)+new*m; return c
LAMPS=[(-28.6,520.,3.2,1.),(-27.7,540.,3.,.7),(-26.4,560.,3.4,1.2),(-25.2,600.,3.,.5)]
def finish(c4,z,sky,n,w,h,text=True,wet=None):
    t=(n+.5)/FPS; nt=DU.at('night',t); eye,H,fov=TR['eye'][n,1],TR['H'][n,1],float(TR['fov'][n,1]); shot=5; mixv=lambda a,b: np.array(a,'f4')*(1-nt)+np.array(b,'f4')*nt
    fg,a=c4[...,:3],c4[...,3:4].clip(0,1); day=mixv(SC.TINT[shot],(1.,1.,1.))*np.float32(2.**(TR['ev'][n,1]+SC.EV[shot]+DU.at('ev',t)))
    ad=float(ss(52.72,53.7,t)); s=sky*day*(1-.30*ad); st=DU.at('stars',t); q=FD.smoke_layer(t,eye,H,fov,w,h)      # the eye closes down a little when the first shell opens
    if st>0: s=s+starfield(eye,H,fov,w,h,t)*st*(1-.55*ad)*(1-.55*min(1.,sum(float(fw.lamp(s_,t).max()) for s_ in fw.S)))*(1. if q is None else (1-q[1][...,None]).clip(0,1)**4)
    if q: q=(deep(q[0]*.30,.21,1.42),q[1]); s=s*(1-.55*q[1][...,None])+q[0]+q[1][...,None]*np.array([.0022,.0030,.0055],'f4')*nt
    ai=air(t,eye,H,fov,w,h) if nt>0 else None
    if ai is not None: ai=deep(ai,.24,1.25); s=s+ai
    hr=None
    if nt>0: hy=horizon(H,fov,w,h); k_=h/1080.; hr=np.stack([s[np.clip((hy-d_*k_).astype(int),0,h-1),np.arange(w)] for d_ in (5,8,12,16,21,27)]).mean(0); hr=cv2.GaussianBlur(hr[None].astype('f4'),(0,0),sigmaX=26*k_,sigmaY=.01)[0]      # the sky just above the horizon: what far water shows
    if hr is not None and ai is not None:                     # and, being ruffled, some of the lit smoke higher up
        G=ai if q is None else ai+q[0]; row=lambda D: np.stack([G[np.clip((hy-d_*k_).astype(int),0,h-1),np.arange(w)] for d_ in D]).mean(0); hr=hr+cv2.GaussianBlur(np.maximum(row((40,64,92,124,160))-row((5,12,21)),0)[None].astype('f4'),(0,0),sigmaX=60*k_,sigmaY=.01)[0]
    if nt>.5 and z is not None and t>52.6: fg=bibs(fg,a,z,nt,eye,H,fov,w,h)
    s=s+FD.spark_layer(t,eye,H,fov,w,h); lf=(fg*day)@np.array([.2126,.7152,.0722],'f4'); fg=fg*((1+.9*nt*np.exp(-lf/.030))*2.**(.42*float(ss(64.2,65.8,t))))[...,None]; c=fg*day+s*(1-a)      # a little lift in the deepest shade, so the birds stay birds
    if nt>0 and z is not None:                                # colour drains out of far land at night
        f_=w/2/np.tan(np.radians(fov/2)); yy_,xx_=np.mgrid[0:h,0:w].astype('f4'); hgt=eye[2]+np.minimum(z,4000)*(H[2,0]-H[2,1]*(xx_-w/2)/f_+H[2,2]*(h/2-yy_)/f_); la=cv2.GaussianBlur(((z>150)&(z<4000)&(hgt>.8)).astype('f4'),(0,0),1.0)[...,None]*nt; lu=(c@np.array([.2126,.7152,.0722],'f4'))[...,None]; c=c*(1-la)+la*.72*(lu*.62+c*.38)
        if wet is not None:
            import night_consts as NC
            m_=wet[...,2].clip(0,1)*(1-ss(1.,2.4,hgt-np.minimum(z,4000)*.0010)*(z<2600)); bx=[float(FD.project(NC.boat_at(q_[0],q_[1],0.)[None],eye,H,fov,w,h)[0][0]) for q_ in NC.BOAT]
            for i_,X in enumerate(bx): c=streak(c,z,m_,X,0. if i_==0 else 1-.68*ad,hy,w,h)      # the first lay exactly on a bird's head, so it is gone; the others give way once the shells burn
            m_=m_*nt; k_=1/np.maximum(wet[...,2],.05)
            lu=(c@np.array([.2126,.7152,.0722],'f4'))[...,None]; tx=np.clip(lu[...,0]/(cv2.GaussianBlur(lu[...,0],(0,0),14*w/1920.)+1e-5),.5,1.7)[...,None]**.6; fa=(m_*ss(110.,620.,z))[...,None]; c=c*(1-fa)+fa*hr[None]*.80*tx      # far water shows the low sky, not its own colour
            if ai is not None: c=c+ai*(m_[...,None]*(1-fa)*.8+la*.16)
            c=c+WA.layer(t,eye,H,fov,w,h,m_,wet[...,0]*k_,wet[...,1]*k_,**WKW)*m_[...,None]      # the bursts on the water
    fr=DU.at('fairy',t)
    if fr>0 and z is not None:                                # yachts' riding lights: a point each, behind whatever is near
        import night_consts as NC
        P=np.array([NC.boat_at(x,d,6.) for x,d,_ in NC.BOAT[1:]]); x,y,zz,f=FD.project(P,eye,H,fov,w,h); B=np.zeros((h,w,3),'f4'); k=w/1920.; FD.splat(B,x.astype('f4'),y.astype('f4'),np.full(len(P),max(.45,.85*k),'f4'),np.array([q_[2] for q_ in NC.BOAT[1:]],'f4')*(26*k*k*fr)); far=(z>60)|(a[...,0]<.5); c=c+B*far[...,None]
    day_=max(0.,1-nt*1.25); hz_=haze_sun(c,a,t,n,eye,H,fov,w,h); gk=float(ss(1188,1202,n)); glow=(post.halo(c)*(1-gk)+(post.halo(hz_)*gk if gk>0 else 0.))*day_ if day_>0 else 0.; own=ss(1.50,2.05,c[...,0:1]/(c[...,1:2]+1e-4)).astype('f4'); own=cv2.GaussianBlur(own[...,0],(0,0),w/1600)[...,None]*(1-.6*nt)*(1-(1-a)*nt)*((1-nt*(z>30))[...,None] if z is not None else 1)
    c=hz_; m=c.max(-1,keepdims=True)+1e-6; kn=.62; ro=SC.ROLL[shot]*(1-nt)+.86*nt; g_=bloom(c)*nt; c=c*np.where(m>kn,kn*(m/kn)**ro,m)/m; lm=c.mean(-1,keepdims=True); c=c+glow*(.30+.70*ss(.02,.30,lm)).astype('f4'); c=post.glare(c,1-nt) if nt<1 else c; c=c+g_
    y,x=np.mgrid[0:h,0:w].astype('f4'); r=np.hypot((x-w/2)/(w/2),(y-h/2)/(h/2)*.8); c=c*(1-.34*ss(.45,1.35,r))[...,None]; mx=c.max(-1,keepdims=True); k=(1-ss(.09,.24,np.maximum(c[...,1:2],c[...,2:3])/(c[...,0:1]+1e-5)))*ss(.004,.03,mx)*(1-ss(.9,1.6,mx))*(1-(1-a)*nt)*((1-nt*(z>30))[...,None] if z is not None else 1)
    keep={k_:getattr(SC,k_)[shot] for k_ in('SAT','WARM','COOL')}; N_=dict(SAT=1.10,WARM=(.006,0.,-.006),COOL=(-.002,.0,.004))
    for k_ in keep: getattr(SC,k_)[shot]=(tuple(mixv(keep[k_],N_[k_])) if k_!='SAT' else float(keep[k_]*(1-nt)+N_[k_]*nt))
    x=post.grade(post.tone(np.ascontiguousarray(c.astype('f4')),post.LUT,post.LO,post.HI),shot,k.astype('f4'),own.astype('f4'))
    for k_ in keep: getattr(SC,k_)[shot]=keep[k_]
    if text: x=SC.type_end(x,t,w,h)
    l=x.mean(-1,keepdims=True); x=x+post.grain(h,w,n)*(.0020+.0042*np.sqrt(np.clip(l,0,1))*(1-.7*np.clip(l,0,1))); x=x*float(1-ss(SC.FADE[0],SC.FADE[1],t)); return (np.clip(x,0,1)*255+.5).astype('u1')
def rs(c,w,h): return c if c is None or c.shape[1]==w else cv2.resize(c,(w,h),interpolation=cv2.INTER_AREA if c.shape[1]>w else cv2.INTER_LINEAR)
def job(a):
    fgd,skd,o,sc,n,name,text=a; cv2.setNumThreads(1); w,h=1920*sc//100//2*2,1080*sc//100//2*2; p=f'{fgd}/f{n:04d}.exr'
    if not os.path.exists(p) and os.environ.get('ROUGH'): p=f'{fgd}/f{n-1:04d}.exr'
    if not os.path.exists(p): return n,False
    c,z,e=load4(p); s=n
    while s>DU.N0 and not os.path.exists(f'{skd}/f{s:04d}.exr'): s-=1
    k=load4(f'{skd}/f{s:04d}.exr')[0][...,:3]; q=finish(rs(c,w,h),None if z is None else cv2.resize(z,(w,h),interpolation=cv2.INTER_NEAREST),rs(k,w,h),n,w,h,text,rs(e,w,h)); cv2.imwrite(f'{o}/p{name:04d}.'+('png' if sc>=PNG else 'jpg'),q[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2] if sc>=PNG else [1,93]); return n,True
if __name__=='__main__':
    from multiprocessing import Pool
    fgd,skd,o,sc,r=sys.argv[1:6]; off=int(sys.argv[6]) if len(sys.argv)>6 else 0; os.makedirs(o,exist_ok=True); L=list(range(*[int(k) for k in r.split(':')])) if ':' in r else [int(k) for k in r.split(',')]
    with Pool(int(os.environ.get('PROCS','14'))) as P: R=P.map(job,[(fgd,skd,o,int(sc),n,n-off,not os.environ.get('NOTEXT')) for n in L],chunksize=2)
    miss=[n for n,k in R if not k]; print('night finished',len(L)-len(miss),'missing',len(miss),miss[:12])
