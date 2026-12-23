"""The shells' light on the water, worked out in finishing from the same baked stars.
Every pixel of sea is a handful of small mirrors, tilted by travelling waves (plus the slope of the rendered swell when there is one). Each mirror looks up into the picture of the bursts, hung 640 m out over the barge.
That is all a real reflection is, so it breaks into dashes, stretches towards us, and has the colour and the gaps of the burst above it."""
import numpy as np,numba as nb,cv2,fw,fwdraw as FD
G=9.81; U0,V1,TX=520,520,1.                                    # the picture of the bursts: 1040 m wide, 520 m high, a metre a texel
def waves(seed=5,n=54,l0=.20,l1=9.,rms=.057,spread=.5):
    """a light air on a sheltered bay: as much slope in every octave of wavelength, crests mostly along the shore, tapering off for the long ones (the rendered swell has those)"""
    g=np.random.default_rng(seed); u=(np.arange(n)+g.random(n))/n; lam=l0*(l1/l0)**u; k=2*np.pi/lam; a=(1.-.55*u)**.5; a*=rms*np.sqrt(2/np.sum(a**2)); d=np.arctan2(-fw.FW[1],-fw.FW[0])+g.normal(0,spread,n)
    return (k*np.cos(d)).astype('f4'),(k*np.sin(d)).astype('f4'),np.sqrt(G*k+7.4e-5*k**3).astype('f4'),a.astype('f4'),np.cos(d).astype('f4'),np.sin(d).astype('f4'),g.uniform(0,6.283,n).astype('f4')
_g=np.random.default_rng(12); GUST=np.stack([(lambda l,d: [6.283/l*np.cos(d),6.283/l*np.sin(d),.25+.5*_g.random(),6.283*_g.random()])(l,d) for l,d in zip((95.,62.,41.,28.,19.,14.),np.arctan2(fw.FW[1],fw.FW[0])+_g.normal(0,.5,6))]).astype('f4')      # longer across our view than along it
def halton(n,b):
    o=np.zeros(n)
    for i in range(n):
        f,r,k=1.,0.,i+1
        while k: f/=b; r+=f*(k%b); k//=b
        o[i]=r
    return o
def samples(m,cap):
    """fixed sub-pixel places and the slopes of ripples too small to draw"""
    a,b,c,d=(halton(m,k) for k in (2,3,5,7)); r=cap*np.sqrt(-2*np.log(np.maximum(1-c,1e-4))); return np.stack([a,b,r*np.cos(6.283*d),r*np.sin(6.283*d)],1).astype('f4')
@nb.njit(fastmath=True,cache=True)
def shade(M,NX,NY,eye,H,f,w,h,y0,y1,x0,x1,T,Wk,Q,gs,t,J,far,sig,FWv,LFv,bx,by,o):
    KX,KY,OM,A,CX,CY,PH=Wk; n=len(KX); m=len(J); th,tw,_=T.shape
    for y in range(y0,y1):
        for x in range(x0,x1):
            if M[y,x]<=.004: continue
            q_=.06711056*x+.00583715*y; q_=52.9829189*(q_-int(q_)); h1=q_-int(q_); q_=.06711056*(y+37)+.00583715*(x+17); q_=52.9829189*(q_-int(q_)); h2=q_-int(q_); r0=g0=b0=0.; gu=-1.      # neighbours get different places, evenly spread
            for i in range(m):
                jx=J[i,0]+h1; jy=J[i,1]+h2; jx-=int(jx); jy-=int(jy); a=-(x+jx-w*.5)/f; b=(h*.5-y-jy)/f
                dx=H[0,0]+H[0,1]*a+H[0,2]*b; dy=H[1,0]+H[1,1]*a+H[1,2]*b; dz=H[2,0]+H[2,1]*a+H[2,2]*b; q=1/np.sqrt(dx*dx+dy*dy+dz*dz); dx*=q; dy*=q; dz*=q
                if dz>-1e-3: continue
                s=-eye[2]/dz; X=eye[0]+dx*s; Y=eye[1]+dy*s; dd=(X-eye[0])*FWv[0]+(Y-eye[1])*FWv[1]
                if dd>far-12.: continue
                if gu<0:                                            # cat's paws: patches of ruffled and of smoother water, drifting slowly
                    gu=0.
                    for k in range(len(Q)): gu+=np.sin(Q[k,0]*X+Q[k,1]*Y+Q[k,2]*t+Q[k,3])
                    gu=min(1.9,max(.40,1+gs*gu/np.sqrt(len(Q)*.5)))
                fx=np.float32(X); fy=np.float32(Y); ft=np.float32(t); ax=np.float32(0); ay=np.float32(0)
                for k in range(n):                                  # a sum of cosines, written out so the processor can do eight at a time
                    p=(KX[k]*fx+KY[k]*fy-OM[k]*ft+PH[k])*np.float32(.15915494); p-=np.floor(p+np.float32(.5)); v2=p*p
                    c=A[k]*(np.float32(1)+v2*(np.float32(-19.739209)+v2*(np.float32(64.939394)+v2*(np.float32(-85.456817)+v2*(np.float32(60.244641)-v2*np.float32(26.426257)))))); ax+=c*CX[k]; ay+=c*CY[k]
                sx=float(ax); sy=float(ay)
                sx=(sx+J[i,2])*gu-NX[y,x]; sy=(sy+J[i,3])*gu-NY[y,x]
                nz=1/np.sqrt(1+sx*sx+sy*sy); nx=-sx*nz; ny=-sy*nz; co=-(dx*nx+dy*ny+dz*nz)
                if co<=0: continue                                 # faces away from us
                rx=dx+2*co*nx; ry=dy+2*co*ny; rz=dz+2*co*nz; e=rx*FWv[0]+ry*FWv[1]
                if rz<=0 or e<=.05: continue
                l=(far-dd)/e; u=-((X+rx*l-bx)*LFv[0]+(Y+ry*l-by)*LFv[1])+U0; v=rz*l
                if u<1 or v<1 or u>tw-3 or v>th-3: continue
                iu=int(u); iv=int(v); fu=u-iu; fv=v-iv; q=(1-co)**5; g=(.02+.98*q)*co/(nz*-dz)
                for c_ in range(3):
                    L=(T[iv,iu,c_]*(1-fu)+T[iv,iu+1,c_]*fu)*(1-fv)+(T[iv+1,iu,c_]*(1-fu)+T[iv+1,iu+1,c_]*fu)*fv
                    if c_==0: r0+=L*g
                    elif c_==1: g0+=L*g
                    else: b0+=L*g
            a=h*.5-y-.5; de=max(eye[2]/800.,-(H[2,0]+H[2,2]*a/f)); sg=sig*max(gu,.4); z=de/sg; E=(de*(.5+.5*np.tanh(1.2*z))+sg*.3989*np.exp(-.5*z*z))/de*m      # what the mirrors that face us add up to
            o[y,x,0]=r0/E; o[y,x,1]=g0/E; o[y,x,2]=b0/E
def picture(t,f,soft=1.6):
    """the bursts as seen from the water: hung in a plane over the barge"""
    P,C,Z=fw.sparks(t); T=np.zeros((V1,2*U0,3),'f4')
    if not len(P): return None
    d=P-fw.BARGE; FD.splat(T,(-(d@fw.LF)+U0).astype('f4'),d[:,2].astype('f4'),np.full(len(P),soft,'f4'),(C*(5.2*(fw.DIST/f)**2)).astype('f4')); return T
_w={}
def layer(t,eye,H,fov,w,h,mask,nx=None,ny=None,m=72,cap=.016,gain=2.4,gs=.5,wv={}):
    """light the bursts throw back off the sea, same units as fwdraw.spark_layer"""
    f=w/2/np.tan(np.radians(fov/2)); o=np.zeros((h,w,3),'f4'); T=picture(t,f*1920./w)
    if T is None or T.max()<1e-4: return o
    u=np.nonzero(T.max((0,2))>1e-3)[0]
    if not len(u): return o
    e=[]                                                      # only the columns under a burst, with room to spare
    for q in (u[0]-U0-140,u[-1]-U0+140): p=fw.BARGE-fw.LF*q; e.append(FD.project(p[None],eye,H,fov,w,h)[0][0])
    x0,x1=int(max(0,min(e))),int(min(w,max(e)+1)); ys=np.nonzero(mask[:,x0:x1].max(1)>.01)[0] if x1>x0 else []
    if not len(ys): return o
    k_=tuple(sorted(wv.items())); Wk=_w.setdefault(k_,waves(**wv)); sig=float(np.sqrt((Wk[3]**2*(Wk[4]*fw.FW[0]+Wk[5]*fw.FW[1])**2).sum()/2+cap**2)); Z=np.zeros((h,w),'f4')
    shade(mask.astype('f4'),Z if nx is None else nx.astype('f4'),Z if ny is None else ny.astype('f4'),np.asarray(eye,'f8'),np.asarray(H,'f8'),f,w,h,int(ys[0]),int(ys[-1])+1,x0,x1,T,Wk,GUST,gs,t,samples(m,cap),fw.DIST,sig,fw.FW.astype('f8'),fw.LF.astype('f8'),float(fw.BARGE[0]),float(fw.BARGE[1]),o)
    return cv2.GaussianBlur(o,(0,0),sigmaX=max(.55*w/1920,.01),sigmaY=max(.40*w/1920,.01))*gain      # a lens is not a grid of pixels
