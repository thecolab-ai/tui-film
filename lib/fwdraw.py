"""Draws the baked fireworks through the film's own camera: sparks as tiny soft points of light, smoke as torn puffs lit by the shells."""
import numpy as np,numba as nb,cv2,fw
@nb.njit(fastmath=True,cache=True)
def splat(B,x,y,s,c):
    h,w,_=B.shape
    for i in range(len(x)):
        sg=s[i]; r=int(3*sg+1.5); X,Y=x[i],y[i]
        if not(-9<X<w+9 and -9<Y<h+9): continue
        ix,iy=int(X),int(Y); q=1/(2*sg*sg); nrm=1/(6.2832*sg*sg)
        for yy in range(max(0,iy-r),min(h,iy+r+1)):
            fy=np.exp(-(yy+.5-Y)**2*q)
            for xx in range(max(0,ix-r),min(w,ix+r+1)):
                k=nrm*fy*np.exp(-(xx+.5-X)**2*q); B[yy,xx,0]+=c[i,0]*k; B[yy,xx,1]+=c[i,1]*k; B[yy,xx,2]+=c[i,2]*k
def project(P,eye,H,fov,w,h):
    v=(P-eye)@H; f=w/2/np.tan(np.radians(fov/2)); z=np.maximum(v[:,0],1e-3); return w/2-v[:,1]/z*f,h/2-v[:,2]/z*f,z,f
def spark_layer(t,eye,H,fov,w,h):
    P,C,Z=fw.sparks(t); B=np.zeros((h,w,3),'f4')
    if len(P): x,y,z,f=project(P,eye,H,fov,w,h); k=w/1920.; splat(B,x.astype('f4'),y.astype('f4'),np.maximum(Z*k,.42),(C*(k*k*(640./z)[:,None]*5.2)).astype('f4'))
    return B
_n={}
def fbm(h,w,seed,o=6,b=2):
    k=(h,w,seed,b)
    if k not in _n:
        g=np.random.default_rng(seed); a=0; s=0
        for i in range(o): q=2**(i+b); u=cv2.resize(g.random((q*h//w+3,q+3)).astype('f4'),(w,h),interpolation=cv2.INTER_CUBIC); a=a+u*.62**i; s+=.62**i
        a=a/s; _n[k]=(a-a.mean())/a.std()
    return _n[k]
def turn(t,h,w,seed,o=6,b=2,T=3.6):
    """smoke turns over: one pattern gives way to the next every few seconds, so no burst has the last one's cloud behind it"""
    q=max(0.,(t-50.)/T); i=int(q); u=(q-i)*np.pi/2; return (fbm(h,w,seed+17*i,o,b)*np.cos(u)+fbm(h,w,seed+17*(i+1),o,b)*np.sin(u)).astype('f4')
soft=lambda u,k: .5*(u+np.sqrt(u*u+k))                          # like max(u,0) without the corner: smoke thins out, it has no holes with edges
A0=(471.,140.)
def smoke_layer(t,eye,H,fov,w,h):
    """returns light and thickness (both h x w), worked at half the size"""
    q=fw.puffs(t); W,HH=960,540
    if q is None: return None
    P,R,A,L,K=q; x,y,z,f=project(P,eye,H,fov,W,HH); r=R/z*f; area=6.2832*r*r; o=((-fw.WIND@H[:,1])*(t-50.)*f/fw.DIST); yy,xx=np.mgrid[0:HH,0:W].astype('f4'); n1=turn(t,HH,W*2,1,7); n2=turn(t,HH,W*2,2,7); ax,ay=(float(v[0]) for v in project((fw.BARGE+fw.UP*190)[None],eye,H,fov,W,HH)[:2]); mx=(xx-ax-o+W*.4+A0[0]).astype('f4'); up=(yy-ay+(t-50)*1.2+A0[1]).astype('f4');      # hung in the air over the barge, so it moves with the view and not with the lens
    rm=lambda n,a,b: cv2.remap(n,a.astype('f4'),b.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); wx=rm(n2,mx,up)
    n=rm(n1,mx+wx*13,up+wx*10); n3=turn(t,HH,W*2,3,5,6); cu=lambda dx=0,dy=0: rm(n3,mx+dx+wx*6+n*5,up+dy+wx*5); fine=cu(); lit=0; den=0
    for kind in (0,1):
        i=K==kind
        if not i.any(): continue
        D=np.zeros((HH,W,3),'f4'); T=np.zeros((HH,W,3),'f4'); a=(x[i].astype('f4'),y[i].astype('f4'),np.maximum(r[i],.6).astype('f4')); splat(D,*a,(L[i]*(A[i]*area[i])[:,None]).astype('f4')); splat(T,*a,np.repeat((A[i]*area[i])[:,None],3,1).astype('f4')); th=T[...,0]
        if kind==0: tex=np.minimum(soft(.42+.60*n+.36*fine,.13)*.95,2.8)*np.clip(th*1.5,0,1)**.5; d=1-np.exp(-th*tex*.40); sh=1.
        else: g=np.minimum(th,1.1)*np.minimum(soft(.50+.42*fine+.22*n,.14)*.93,2.); d=fw.ss(.10,1.35,g)*.55; sh=np.clip(.85+.7*(fine-cu(3.,4.)),.35,1.9)[...,None]*1.25      # lumps with a lit side
        l=D/(T+1e-4)*d[...,None]*sh; lit=lit*(1-d[...,None]*.6)+l; den=den+(1-den)*d
    return cv2.resize(np.asarray(lit,'f4'),(w,h),interpolation=cv2.INTER_CUBIC).clip(0),cv2.resize(np.asarray(den,'f4'),(w,h),interpolation=cv2.INTER_CUBIC).clip(0,1)
